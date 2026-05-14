"""
BankNifty / Nifty / Sensex Options Paper Trading WebApp
========================================================
File 1 of 2: app.py  — FastAPI backend

Run:  python app.py
Open: http://localhost:8000

Dependencies:
    pip install fastapi uvicorn websockets neo-api-client pyotp requests
"""

import asyncio
import json
import math
import os
import re
import threading
import time
import uuid
from datetime import date, datetime, timedelta
from typing import Optional

import pyotp
import requests
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from neo_api_client import NeoAPI
from pydantic import BaseModel

# ═══════════════════════════════════════════════════════════════
#  CREDENTIALS  — edit these
# ═══════════════════════════════════════════════════════════════
# Load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ═══════════════════════════════════════════════════════════════
#  CREDENTIALS  — stored in .env, never hardcoded
# ═══════════════════════════════════════════════════════════════
UCC          = os.getenv("UCC",          "")
MOBILE       = os.getenv("MOBILE",       "")
MPIN         = os.getenv("MPIN",         "")
CONSUMER_KEY = os.getenv("CONSUMER_KEY", "")
TOTP_SECRET  = os.getenv("TOTP_SECRET",  "")
ENVIRONMENT  = os.getenv("ENVIRONMENT",  "prod")

# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════
EXCHANGE       = "nse_fo"
STRIKE_STEP    = 100          # BankNifty / Nifty step; Sensex = 100
ATM_SCAN_RANGE = 3000         # ± points around spot to show in chain
CHAIN_STRIKES  = 20           # strikes each side of ATM
LOG_FILE       = "trade_log.json"

# Supported underlyings and their approximate spot (updated at runtime)
UNDERLYINGS = {
    "BANKNIFTY": {"exchange": "nse_fo", "step": 100},
    "NIFTY":     {"exchange": "nse_fo", "step": 50},
    "SENSEX":    {"exchange": "bse_fo", "step": 100},
}

# ═══════════════════════════════════════════════════════════════
#  APP STATE
# ═══════════════════════════════════════════════════════════════
@asynccontextmanager
async def lifespan(app_instance):
    global _event_loop
    _event_loop = asyncio.get_event_loop()
    _load_trade_log()
    yield

app = FastAPI(title="Options Paper Trader", lifespan=lifespan)

_client: Optional[NeoAPI] = None
_logged_in = False
_login_error = ""
_event_loop = None   # set at startup, used by tick thread to schedule broadcasts

# token → {"ltp": float, "symbol": str, "strike": int, "type": "CE"|"PE", "expiry": str}
token_registry: dict = {}
latest_ltp:     dict = {}       # token → float
tick_lock = threading.Lock()

# WebSocket clients
ws_clients: list[WebSocket] = []

# Positions: id → position dict
positions: dict = {}
trade_log: list = []
total_pnl = 0.0

# Currently subscribed tokens
subscribed_tokens: set = set()

# ─── Month map ────────────────────────────────────────────────
_MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4,
    "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8,
    "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


# ═══════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════

def _last_thursday(year: int, month: int) -> date:
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    offset = (last.weekday() - 3) % 7
    return last - timedelta(days=offset)


def parse_expiry(ts_str: str, sym: str) -> datetime:
    today = date.today()
    if ts_str:
        try:
            ts = int(float(ts_str))
            dt = datetime.fromtimestamp(ts)
            if dt.date() >= today:
                return dt
        except (ValueError, OSError, OverflowError):
            pass
    # Try symbol name  e.g. BANKNIFTY25JUN or NIFTY25MAY
    m = re.match(r'(?:BANKNIFTY|NIFTY|SENSEX)(\d{2})([A-Z]{3})', sym.upper())
    if m:
        num = _MONTHS.get(m.group(2))
        if num:
            thu = _last_thursday(2000 + int(m.group(1)), num)
            return datetime(thu.year, thu.month, thu.day, 15, 30)
    return datetime.max


def parse_strike(sym: str, suffix: str) -> Optional[int]:
    try:
        base = sym.upper().rsplit(suffix, 1)[0]
        digits = ""
        for ch in reversed(base):
            if ch.isdigit():
                digits = ch + digits
            else:
                break
        return int(digits) if digits else None
    except Exception:
        return None


def get_price(token: str) -> Optional[float]:
    """Return cached LTP or fetch via quotes API."""
    with tick_lock:
        ltp = latest_ltp.get(token)
    if ltp:
        return ltp
    if _client:
        try:
            result = _client.quotes(
                instrument_tokens=[{"instrument_token": str(token),
                                    "exchange_segment": EXCHANGE}],
                quote_type=None,
            )
            data = result.get("data", result) if isinstance(result, dict) else result
            if isinstance(data, list) and data:
                v = float(data[0].get("last_traded_price",
                           data[0].get("ltp", 0)))
                if v > 0:
                    with tick_lock:
                        latest_ltp[token] = v
                    return v
        except Exception:
            pass
    return None


# ═══════════════════════════════════════════════════════════════
#  BLACK-SCHOLES GREEKS
# ═══════════════════════════════════════════════════════════════

def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_greeks(S: float, K: float, T: float, r: float,
              sigma: float, option_type: str) -> dict:
    """
    S = spot, K = strike, T = time to expiry (years),
    r = risk-free rate, sigma = IV (e.g. 0.20 for 20%)
    """
    if T <= 0 or sigma <= 0 or S <= 0:
        return {"delta": 0, "gamma": 0, "theta": 0, "vega": 0, "iv": sigma}
    try:
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        nd1 = _norm_cdf(d1)
        nd2 = _norm_cdf(d2)
        npd1 = math.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi)

        if option_type == "CE":
            delta = nd1
            price = S * nd1 - K * math.exp(-r * T) * nd2
        else:
            delta = nd1 - 1
            price = K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)

        gamma = npd1 / (S * sigma * math.sqrt(T))
        vega  = S * npd1 * math.sqrt(T) / 100          # per 1% IV change
        theta = (-(S * npd1 * sigma) / (2 * math.sqrt(T))
                 - r * K * math.exp(-r * T) * nd2) / 365

        return {
            "delta": round(delta, 4),
            "gamma": round(gamma, 6),
            "theta": round(theta, 4),
            "vega":  round(vega,  4),
            "iv":    round(sigma, 4),
            "theo":  round(price, 2),
        }
    except Exception:
        return {"delta": 0, "gamma": 0, "theta": 0, "vega": 0, "iv": sigma, "theo": 0}


def implied_vol(option_price: float, S: float, K: float,
                T: float, r: float, option_type: str) -> float:
    """Binary-search IV from market price."""
    if T <= 0 or option_price <= 0:
        return 0.20
    lo, hi = 0.001, 5.0
    for _ in range(50):
        mid = (lo + hi) / 2
        g   = bs_greeks(S, K, T, r, mid, option_type)
        if g["theo"] > option_price:
            hi = mid
        else:
            lo = mid
        if hi - lo < 0.0001:
            break
    return (lo + hi) / 2


# ═══════════════════════════════════════════════════════════════
#  LOGIN
# ═══════════════════════════════════════════════════════════════

def do_login() -> NeoAPI:
    client = NeoAPI(
        consumer_key=CONSUMER_KEY,
        environment=ENVIRONMENT,
        access_token=None,
        neo_fin_key=None,
    )
    totp = pyotp.TOTP(TOTP_SECRET).now()
    client.totp_login(mobile_number=MOBILE, ucc=UCC, totp=totp)
    client.totp_validate(mpin=MPIN)
    return client


# ═══════════════════════════════════════════════════════════════
#  SCRIP MASTER — load option chain for a symbol + expiry
# ═══════════════════════════════════════════════════════════════

def load_scrip_master(underlying: str):
    """
    Returns dict keyed by expiry_label →
      { strike → {"CE": {...}, "PE": {...}} }
    """
    if not _client:
        return {}

    exchange = UNDERLYINGS.get(underlying, {}).get("exchange", EXCHANGE)

    try:
        url   = _client.scrip_master(exchange_segment=exchange)
        resp  = requests.get(url.strip(), timeout=30)
        lines = resp.text.strip().split("\n")
        header = [h.strip() for h in lines[0].split(",")]

        sym_idx    = header.index("pTrdSymbol")
        tok_idx    = header.index("pSymbol")
        strike_col = next((header.index(c) for c in
                           ["dStrikePrice;", "dStrikePrice", "nStrikePrice",
                            "strikePrice", "strike_price"]
                           if c in header), None)
        expiry_col = next((header.index(c) for c in
                           ["pExpiryDate", "nExpiryDate", "lExpiryDate"]
                           if c in header), None)

        today      = date.today()
        by_expiry  = {}

        for line in lines[1:]:
            cols = line.split(",")
            if len(cols) <= max(sym_idx, tok_idx):
                continue
            sym = cols[sym_idx].strip().strip('"').upper()
            tok = cols[tok_idx].strip().strip('"')

            if underlying not in sym:
                continue
            is_ce = sym.endswith("CE")
            is_pe = sym.endswith("PE")
            if not (is_ce or is_pe):
                continue

            suffix = "CE" if is_ce else "PE"

            strike = None
            if strike_col is not None and len(cols) > strike_col:
                try:
                    v = float(cols[strike_col].strip().strip('"'))
                    if v > 500000:
                        v /= 100
                    strike = int(round(v))
                except ValueError:
                    pass
            if not strike:
                strike = parse_strike(sym, suffix)
            if not strike:
                continue

            ts_str = ""
            if expiry_col is not None and len(cols) > expiry_col:
                ts_str = cols[expiry_col].strip().strip('"')
            expiry_dt = parse_expiry(ts_str, sym)

            if expiry_dt != datetime.max and expiry_dt.date() < today:
                continue

            label = expiry_dt.strftime("%d-%b-%Y") if expiry_dt != datetime.max else "Unknown"
            entry = {"symbol": sym, "token": tok, "expiry_dt": expiry_dt}
            by_expiry.setdefault(label, {}).setdefault(strike, {})[suffix] = entry

        # Sort each expiry's strikes
        result = {}
        for label in sorted(by_expiry.keys(),
                            key=lambda l: by_expiry[l]
                            [next(iter(by_expiry[l]))].get("CE",
                            by_expiry[l][next(iter(by_expiry[l]))]
                            .get("PE", {})).get("expiry_dt", datetime.max)):
            result[label] = dict(sorted(by_expiry[label].items()))

        return result

    except Exception as e:
        print(f"Scrip master error: {e}")
        return {}


def find_spot(underlying: str, strike_data: dict) -> float:
    """Estimate spot from put-call parity on a few liquid strikes."""
    implied = []
    all_strikes = sorted(strike_data.keys())
    step = max(1, len(all_strikes) // 15)

    for i in range(0, len(all_strikes), step):
        s = all_strikes[i]
        ced = strike_data[s].get("CE")
        ped = strike_data[s].get("PE")
        if not ced or not ped:
            continue
        ce_ltp = get_price(ced["token"])
        pe_ltp = get_price(ped["token"])
        if ce_ltp and pe_ltp:
            implied.append(s + (ce_ltp - pe_ltp) / 2)
            if len(implied) >= 5:
                break

    return sum(implied) / len(implied) if implied else all_strikes[len(all_strikes) // 2]


# ═══════════════════════════════════════════════════════════════
#  KOTAK WEBSOCKET CALLBACKS
# ═══════════════════════════════════════════════════════════════

def _on_tick(message):
    try:
        if isinstance(message, str):
            message = json.loads(message)
        if not isinstance(message, dict):
            return
        updates = []
        for tick in message.get("data", []):
            token   = str(tick.get("tk", ""))
            ltp_raw = tick.get("ltp")
            if not token or ltp_raw is None:
                continue
            ltp = float(ltp_raw)
            if ltp <= 0:
                continue
            with tick_lock:
                latest_ltp[token] = ltp
            updates.append({"token": token, "ltp": ltp})

        if updates:
            # Update unrealised P&L on open positions
            _update_pnl(updates)
            # Broadcast to all browser clients
            if _event_loop:
                asyncio.run_coroutine_threadsafe(
                    _broadcast(json.dumps({"type": "tick", "data": updates})),
                    _event_loop
                )

    except Exception as e:
        print(f"Tick error: {e}")


def _on_error(e):   print(f"WS error: {e}")
def _on_open(m):    print(f"WS open: {m}")
def _on_close(m):   print(f"WS closed: {m}")


def _subscribe_tokens(tokens: list):
    if not _client or not tokens:
        return
    inst = [{"instrument_token": t, "exchange_segment": EXCHANGE}
            for t in tokens if t not in subscribed_tokens]
    if inst:
        _client.subscribe(instrument_tokens=inst, isIndex=False, isDepth=False)
        subscribed_tokens.update(t["instrument_token"] for t in inst)


# ═══════════════════════════════════════════════════════════════
#  P&L ENGINE
# ═══════════════════════════════════════════════════════════════

def _update_pnl(updates: list):
    global total_pnl
    for u in updates:
        token = u["token"]
        ltp   = u["ltp"]
        for pid, pos in positions.items():
            if pos["status"] == "OPEN" and pos["token"] == token:
                pos["ltp"]        = ltp
                pos["unrealised"] = round((ltp - pos["avg_price"]) * pos["qty"], 2)


def _calc_total_pnl():
    realised   = sum(p["realised"] for p in positions.values() if "realised" in p)
    unrealised = sum(p.get("unrealised", 0) for p in positions.values()
                     if p["status"] == "OPEN")
    return round(realised + unrealised, 2)


# ═══════════════════════════════════════════════════════════════
#  BROADCAST TO BROWSER
# ═══════════════════════════════════════════════════════════════

async def _broadcast(message: str):
    dead = []
    for ws in ws_clients:
        try:
            await ws.send_text(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        ws_clients.remove(ws)


# ═══════════════════════════════════════════════════════════════
#  LOAD TRADE LOG
# ═══════════════════════════════════════════════════════════════

def _load_trade_log():
    global trade_log, positions, total_pnl
    try:
        with open(LOG_FILE) as f:
            data = json.load(f)
            trade_log = data.get("trades", [])
            positions.update({p["id"]: p for p in data.get("positions", [])})
            total_pnl = data.get("total_pnl", 0.0)
    except FileNotFoundError:
        pass


def _save_trade_log():
    with open(LOG_FILE, "w") as f:
        json.dump({
            "trades":    trade_log,
            "positions": list(positions.values()),
            "total_pnl": total_pnl,
        }, f, indent=2)


# ═══════════════════════════════════════════════════════════════
#  REST API — MODELS
# ═══════════════════════════════════════════════════════════════

class LoginRequest(BaseModel):
    ucc:      Optional[str] = None
    mobile:   Optional[str] = None
    mpin:     Optional[str] = None
    totp_key: Optional[str] = None


class OrderRequest(BaseModel):
    symbol:     str
    token:      str
    strike:     int
    expiry:     str
    underlying: str
    side:       str          # "BUY" | "SELL"
    option_type: str         # "CE" | "PE"
    qty:        int
    price:      float


class CloseRequest(BaseModel):
    position_id: str
    price:       float


# ═══════════════════════════════════════════════════════════════
#  REST ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    return FileResponse("index.html")


# ── Auth ──────────────────────────────────────────────────────

@app.post("/api/login")
async def login(req: LoginRequest):
    global _client, _logged_in, _login_error
    try:
        client = NeoAPI(
            consumer_key=CONSUMER_KEY,
            environment=ENVIRONMENT,
            access_token=None,
            neo_fin_key=None,
        )
        totp = pyotp.TOTP(TOTP_SECRET).now()
        client.totp_login(mobile_number=MOBILE, ucc=UCC, totp=totp)
        client.totp_validate(mpin=MPIN)

        client.on_message = _on_tick
        client.on_error   = _on_error
        client.on_open    = _on_open
        client.on_close   = _on_close

        _client    = client
        _logged_in = True
        _login_error = ""
        print("✅ Logged in")
        return {"status": "ok", "message": "Logged in successfully"}
    except Exception as e:
        _login_error = str(e)
        raise HTTPException(status_code=401, detail=str(e))


@app.get("/api/status")
async def status():
    return {
        "logged_in":  _logged_in,
        "error":      _login_error,
        "total_pnl":  _calc_total_pnl(),
        "time":       datetime.now().strftime("%H:%M:%S"),
    }


# ── Option Chain ──────────────────────────────────────────────

@app.get("/api/expiries")
async def get_expiries(symbol: str = "BANKNIFTY"):
    if not _logged_in:
        raise HTTPException(status_code=403, detail="Not logged in")
    data = load_scrip_master(symbol)
    return {"expiries": list(data.keys())}


@app.get("/api/chain")
async def get_chain(symbol: str = "BANKNIFTY", expiry: str = ""):
    """
    Returns option chain: list of strike rows with CE/PE token, LTP, greeks.
    Also subscribes those tokens to the live feed.
    """
    if not _logged_in:
        raise HTTPException(status_code=403, detail="Not logged in")

    all_expiries = load_scrip_master(symbol)
    if not all_expiries:
        raise HTTPException(status_code=404, detail="No contracts found")

    # Default to nearest expiry
    expiry_label = expiry if expiry in all_expiries else list(all_expiries.keys())[0]
    strike_data  = all_expiries[expiry_label]

    # Estimate spot
    spot = find_spot(symbol, strike_data)
    atm  = round(round(spot / UNDERLYINGS.get(symbol, {}).get("step", 100))
                 * UNDERLYINGS.get(symbol, {}).get("step", 100))

    # Select strikes around ATM
    all_s  = sorted(strike_data.keys())
    center = min(range(len(all_s)), key=lambda i: abs(all_s[i] - atm))
    lo     = max(0, center - CHAIN_STRIKES)
    hi     = min(len(all_s), center + CHAIN_STRIKES + 1)
    subset = all_s[lo:hi]

    # Compute time to expiry
    try:
        expiry_dt = strike_data[all_s[0]].get("CE",
                    strike_data[all_s[0]].get("PE", {})).get("expiry_dt")
        T = max((expiry_dt.date() - date.today()).days / 365, 1 / 365) \
            if expiry_dt and expiry_dt != datetime.max else 30 / 365
    except Exception:
        T = 30 / 365

    rows   = []
    tokens = []

    for s in subset:
        sd   = strike_data.get(s, {})
        ced  = sd.get("CE")
        ped  = sd.get("PE")

        ce_tok = ced["token"] if ced else None
        pe_tok = ped["token"] if ped else None

        ce_ltp = get_price(ce_tok) if ce_tok else None
        pe_ltp = get_price(pe_tok) if pe_tok else None

        if ce_tok: tokens.append(ce_tok)
        if pe_tok: tokens.append(pe_tok)

        # Greeks (use 20% IV if no price yet)
        ce_iv = implied_vol(ce_ltp, spot, s, T, 0.065, "CE") \
                if ce_ltp and ce_ltp > 0.5 else 0.20
        pe_iv = implied_vol(pe_ltp, spot, s, T, 0.065, "PE") \
                if pe_ltp and pe_ltp > 0.5 else 0.20

        ce_g = bs_greeks(spot, s, T, 0.065, ce_iv, "CE") if ce_tok else {}
        pe_g = bs_greeks(spot, s, T, 0.065, pe_iv, "PE") if pe_tok else {}

        itm_ce = s < spot
        itm_pe = s > spot

        rows.append({
            "strike":    s,
            "atm":       s == atm,
            "ce": {
                "token":  ce_tok,
                "symbol": ced["symbol"] if ced else "",
                "ltp":    ce_ltp,
                "iv":     round(ce_iv * 100, 1),
                "delta":  ce_g.get("delta"),
                "gamma":  ce_g.get("gamma"),
                "theta":  ce_g.get("theta"),
                "vega":   ce_g.get("vega"),
                "itm":    itm_ce,
            },
            "pe": {
                "token":  pe_tok,
                "symbol": ped["symbol"] if ped else "",
                "ltp":    pe_ltp,
                "iv":     round(pe_iv * 100, 1),
                "delta":  pe_g.get("delta"),
                "gamma":  pe_g.get("gamma"),
                "theta":  pe_g.get("theta"),
                "vega":   pe_g.get("vega"),
                "itm":    itm_pe,
            },
        })

        # Register in token_registry for tick routing
        if ce_tok:
            token_registry[ce_tok] = {
                "symbol": ced["symbol"], "strike": s,
                "type": "CE", "expiry": expiry_label, "underlying": symbol,
            }
        if pe_tok:
            token_registry[pe_tok] = {
                "symbol": ped["symbol"], "strike": s,
                "type": "PE", "expiry": expiry_label, "underlying": symbol,
            }

    # Subscribe tokens to live feed
    threading.Thread(target=_subscribe_tokens, args=(tokens,), daemon=True).start()

    return {
        "symbol":  symbol,
        "expiry":  expiry_label,
        "spot":    round(spot, 2),
        "atm":     atm,
        "T_days":  round(T * 365),
        "rows":    rows,
    }


# ── Orders ────────────────────────────────────────────────────

@app.post("/api/order")
async def place_order(req: OrderRequest):
    global total_pnl

    if req.side == "BUY":
        pos_id = str(uuid.uuid4())[:8]
        pos = {
            "id":          pos_id,
            "symbol":      req.symbol,
            "token":       req.token,
            "strike":      req.strike,
            "expiry":      req.expiry,
            "underlying":  req.underlying,
            "option_type": req.option_type,
            "side":        "BUY",
            "qty":         req.qty,
            "avg_price":   req.price,
            "ltp":         req.price,
            "status":      "OPEN",
            "entry_time":  datetime.now().strftime("%H:%M:%S"),
            "entry_date":  datetime.now().strftime("%d-%m-%Y"),
            "unrealised":  0.0,
            "realised":    0.0,
        }
        positions[pos_id] = pos
        trade_log.append({
            "id":      pos_id,
            "time":    pos["entry_time"],
            "date":    pos["entry_date"],
            "symbol":  req.symbol,
            "action":  "BUY",
            "price":   req.price,
            "qty":     req.qty,
            "pnl":     0,
            "mode":    "PAPER",
        })
        _save_trade_log()
        await _broadcast(json.dumps({
            "type": "order",
            "data": {"action": "BUY", "pos": pos},
        }))
        return {"status": "ok", "position_id": pos_id, "position": pos}

    else:
        raise HTTPException(status_code=400,
                            detail="Use /api/close to square off a position")


@app.post("/api/close")
async def close_position(req: CloseRequest):
    global total_pnl
    pos = positions.get(req.position_id)
    if not pos:
        raise HTTPException(status_code=404, detail="Position not found")
    if pos["status"] != "OPEN":
        raise HTTPException(status_code=400, detail="Position already closed")

    pnl = round((req.price - pos["avg_price"]) * pos["qty"], 2)
    pos["status"]    = "CLOSED"
    pos["exit_price"] = req.price
    pos["exit_time"]  = datetime.now().strftime("%H:%M:%S")
    pos["realised"]   = pnl
    pos["unrealised"] = 0.0
    total_pnl         = _calc_total_pnl()

    trade_log.append({
        "id":      pos["id"],
        "time":    pos["exit_time"],
        "date":    datetime.now().strftime("%d-%m-%Y"),
        "symbol":  pos["symbol"],
        "action":  "SELL",
        "price":   req.price,
        "qty":     pos["qty"],
        "pnl":     pnl,
        "mode":    "PAPER",
    })
    _save_trade_log()
    await _broadcast(json.dumps({
        "type": "close",
        "data": {"position_id": req.position_id, "pnl": pnl,
                 "total_pnl": total_pnl},
    }))
    return {"status": "ok", "pnl": pnl, "total_pnl": total_pnl}


# ── Positions & Log ───────────────────────────────────────────

@app.get("/api/positions")
async def get_positions():
    open_pos   = [p for p in positions.values() if p["status"] == "OPEN"]
    closed_pos = [p for p in positions.values() if p["status"] == "CLOSED"]
    # Refresh unrealised LTP
    for p in open_pos:
        ltp = latest_ltp.get(p["token"])
        if ltp:
            p["ltp"]        = ltp
            p["unrealised"] = round((ltp - p["avg_price"]) * p["qty"], 2)
    return {
        "open":      open_pos,
        "closed":    closed_pos,
        "total_pnl": _calc_total_pnl(),
    }


@app.get("/api/trades")
async def get_trades():
    return {"trades": trade_log, "total_pnl": _calc_total_pnl()}


# ── WebSocket ─────────────────────────────────────────────────

@app.websocket("/ws/ticks")
async def ws_ticks(ws: WebSocket):
    await ws.accept()
    ws_clients.append(ws)
    try:
        # Send initial state
        await ws.send_text(json.dumps({
            "type": "init",
            "data": {
                "total_pnl": _calc_total_pnl(),
                "positions": [p for p in positions.values()
                              if p["status"] == "OPEN"],
            },
        }))
        while True:
            # Heartbeat — keep connection alive
            await asyncio.sleep(15)
            await ws.send_text(json.dumps({
                "type": "ping",
                "time": datetime.now().strftime("%H:%M:%S"),
                "total_pnl": _calc_total_pnl(),
            }))
    except WebSocketDisconnect:
        pass
    finally:
        if ws in ws_clients:
            ws_clients.remove(ws)


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════╗
║   Options Paper Trader — Backend                     ║
║   Open http://localhost:8000 in your browser         ║
╚══════════════════════════════════════════════════════╝
""")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")