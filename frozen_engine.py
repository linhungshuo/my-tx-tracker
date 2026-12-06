"""Self-contained frozen cross-market strategy & live incremental data engine.

Zero external parent-repo dependencies: designed to run cleanly in GitHub Actions
on unseen future market data with cryptographically verifiable rule locking.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TAIPEI_TZ = timezone(timedelta(hours=8))
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

ASSET_SPECS = {
    "TX": {
        "label": "微台指 (TMF)",
        "cost_per_side": 0.00030,
        "roll_bps_yr": 24.0,
        "margin_norm": 0.065,
        "margin_crisis": 0.090,
        "is_equity": True,
    },
    "QQQ": {
        "label": "微那斯達克 (MNQ)",
        "cost_per_side": 0.00025,
        "roll_bps_yr": 6.0,
        "margin_norm": 0.065,
        "margin_crisis": 0.095,
        "is_equity": True,
    },
    "GLD": {
        "label": "1盎司微金 (1OZ) / 10oz微金",
        "cost_per_side": 0.00025,
        "roll_bps_yr": 6.0,
        "margin_norm": 0.055,
        "margin_crisis": 0.080,
        "is_equity": False,
    },
    "TLT": {
        "label": "美債 (ZB / TLT)",
        "cost_per_side": 0.00025,
        "roll_bps_yr": 6.0,
        "margin_norm": 0.035,
        "margin_crisis": 0.055,
        "is_equity": False,
    },
    "DBC": {
        "label": "微原油 (MCL)",
        "cost_per_side": 0.00030,
        "roll_bps_yr": 0.0,
        "margin_norm": 0.070,
        "margin_crisis": 0.100,
        "is_equity": False,
    },
}


def compute_rule_hash(config: dict) -> str:
    """Return short SHA-256 fingerprint of frozen strategy configuration & rules."""
    payload = {
        "lock_date": config["lock_date"],
        "sigma_target": config["sigma_target"],
        "margin_cap": config["margin_cap"],
        "primary_assets": config["primary_assets"],
        "core_weights": config["core_weights"],
        "frozen_params": config["frozen_params"],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _req_json(
    session: requests.Session,
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    retries: int = 4,
) -> dict:
    delay = 1.5
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, headers=headers, timeout=25)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(delay)
                delay *= 1.8
                continue
            r.raise_for_status()
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay *= 1.8
    raise RuntimeError(f"GET failed: {url}")


def fetch_yahoo_ohlc(session: requests.Session, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    p1 = int(pd.Timestamp(start_date).timestamp())
    p2 = int(pd.Timestamp(end_date).timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    j = _req_json(
        session,
        url,
        params={"period1": p1, "period2": p2, "interval": "1d", "includeAdjustedClose": "true"},
        headers={"User-Agent": "Mozilla/5.0"},
    )["chart"]["result"][0]
    ts = j["timestamp"]
    q = j["indicators"]["quote"][0]
    adj = j["indicators"].get("adjclose", [{}])[0].get("adjclose", q["close"])
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").strftime("%Y-%m-%d"),
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": q["close"],
            "adjclose": adj,
        }
    )
    df = df.dropna(subset=["open", "high", "low", "close", "adjclose"]).drop_duplicates("date", keep="last")
    df = df.sort_values("date").reset_index(drop=True)

    if symbol == "^IRX":
        df["rf_daily"] = np.clip(df["close"].to_numpy(dtype=float), 0.0, None) / 100.0 / 252.0
        return df[["date", "close", "rf_daily"]]

    c = df["close"].to_numpy(dtype=float)
    ac = df["adjclose"].to_numpy(dtype=float)
    fac = ac / c
    df["adj_open"] = df["open"].to_numpy(dtype=float) * fac
    df["adj_high"] = df["high"].to_numpy(dtype=float) * fac
    df["adj_low"] = df["low"].to_numpy(dtype=float) * fac
    df["adj_close"] = ac

    ao = df["adj_open"].to_numpy(dtype=float)
    prev_ac = np.roll(ac, 1)
    prev_ac[0] = np.nan
    ov = ao / prev_ac - 1.0
    intra = ac / ao - 1.0
    c2c = ac / prev_ac - 1.0
    ov[0], intra[0], c2c[0] = 0.0, 0.0, 0.0
    df["overnight_ret"] = ov
    df["intraday_ret"] = intra
    df["c2c_ret"] = c2c
    return df


def fetch_yahoo_spot_quotes(session: requests.Session) -> dict[str, float]:
    """Fetch live futures & FX prices for today's contract sizing (with safe fallbacks)."""
    defaults = {"NQ=F": 26937.75, "GC=F": 3783.30, "ZB=F": 106.125, "CL=F": 83.15, "TWD=X": 32.0}
    out = dict(defaults)
    for sym, dflt in defaults.items():
        try:
            j = _req_json(
                session,
                f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                params={"range": "5d", "interval": "1d"},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            p = float(j["chart"]["result"][0]["meta"]["regularMarketPrice"])
            if sym == "TWD=X" and not (25.0 <= p <= 40.0):
                continue
            if p > 0 and not math.isnan(p):
                out[sym] = p
        except Exception:
            out[sym] = dflt
    return out


def _third_wednesday(yyyymm: str) -> str:
    y, m = int(yyyymm[:4]), int(yyyymm[4:6])
    d1 = pd.Timestamp(year=y, month=m, day=1)
    days_to_wed = (2 - d1.weekday()) % 7
    third_wed = d1 + pd.Timedelta(days=days_to_wed + 14)
    return third_wed.strftime("%Y-%m-%d")


def fetch_finmind_tx_continuous(session: requests.Session, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch TX daily session bars from FinMind and construct zero-lookahead continuous series."""
    payload = _req_json(
        session,
        FINMIND_URL,
        params={"dataset": "TaiwanFuturesDaily", "data_id": "TX", "start_date": start_date, "end_date": end_date},
    )
    if payload.get("status") != 200 or not payload.get("data"):
        raise RuntimeError(f"FinMind TX fetch failed: {payload.get('msg', payload)}")
    df = pd.DataFrame(payload["data"])
    df = df[df["trading_session"] == "position"].copy()
    df["contract_date"] = df["contract_date"].astype(str).str.strip()
    df = df[df["contract_date"].str.match(r"^\d{6}$")].copy()
    for c in ["open", "max", "min", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["open"] > 0) & (df["max"] > 0) & (df["min"] > 0) & (df["close"] > 0) & (df["max"] >= df["min"])].copy()
    df = df.sort_values(["date", "contract_date", "volume"], ascending=[True, True, False])
    df = df.drop_duplicates(subset=["date", "contract_date"], keep="first").reset_index(drop=True)

    dates = sorted(df["date"].unique())
    by_date: dict[str, dict[str, dict]] = {}
    for row in df.itertuples(index=False):
        by_date.setdefault(row.date, {})[row.contract_date] = {
            "open": float(row.open),
            "high": float(row.max),
            "low": float(row.min),
            "close": float(row.close),
            "volume": float(row.volume) if not math.isnan(row.volume) else 0.0,
        }

    # Initial active contract = highest volume on day 0
    first_c = by_date[dates[0]]
    active_contract = sorted(first_c.keys(), key=lambda c: (-first_c[c]["volume"], c))[0]
    records: list[dict] = []

    for idx, dt in enumerate(dates):
        day_c = by_date[dt]
        if active_contract not in day_c:
            fwd = sorted([c for c in day_c if c > active_contract])
            active_contract = fwd[0] if fwd else sorted(day_c.keys(), key=lambda c: (-day_c[c]["volume"], c))[0]

        bar = day_c[active_contract]
        if idx == 0:
            ov = 0.0
            intra = bar["close"] / bar["open"] - 1.0
            c2c = intra
        else:
            prev_c_map = by_date[dates[idx - 1]]
            prev_close = prev_c_map[active_contract]["close"] if active_contract in prev_c_map else records[-1]["raw_close"]
            ov = bar["open"] / prev_close - 1.0
            intra = bar["close"] / bar["open"] - 1.0
            c2c = bar["close"] / prev_close - 1.0

        fwd = sorted([c for c in day_c if c > active_contract])
        rolled = False
        roll_ratio = 1.0
        next_contract = active_contract
        if fwd:
            cand = fwd[0]
            cand_bar = day_c[cand]
            # Live-safe deterministic expiry: 3rd Wednesday of contract YYYYMM
            exp_dt = _third_wednesday(active_contract)
            next_dt = dates[idx + 1] if idx + 1 < len(dates) else None
            near_expiry = (dt >= exp_dt) or (next_dt is not None and next_dt >= exp_dt) or (
                pd.Timestamp(dt) >= pd.Timestamp(exp_dt) - pd.Timedelta(days=1)
            )
            vol_cross = cand_bar["volume"] > bar["volume"]
            if near_expiry or vol_cross:
                rolled = True
                next_contract = cand
                roll_ratio = cand_bar["close"] / bar["close"]

        records.append(
            {
                "date": dt,
                "contract": active_contract,
                "raw_open": bar["open"],
                "raw_high": bar["high"],
                "raw_low": bar["low"],
                "raw_close": bar["close"],
                "overnight_ret": ov,
                "intraday_ret": intra,
                "c2c_ret": c2c,
                "rolled_at_close": rolled,
                "roll_ratio": roll_ratio,
            }
        )
        active_contract = next_contract

    res = pd.DataFrame(records)
    n = len(res)
    adj_f = np.ones(n, dtype=float)
    run_f = 1.0
    for i in range(n - 2, -1, -1):
        if res["rolled_at_close"].iloc[i]:
            run_f *= float(res["roll_ratio"].iloc[i])
        adj_f[i] = run_f

    res["open"] = res["raw_open"] * adj_f
    res["high"] = res["raw_high"] * adj_f
    res["low"] = res["raw_low"] * adj_f
    res["close"] = res["raw_close"] * adj_f
    return res


def fetch_finmind_0050_ret(session: requests.Session, start_date: str, end_date: str) -> dict[str, float]:
    """Fetch 0050 daily split/dividend-adjusted return map from FinMind."""
    p_pay = _req_json(
        session,
        FINMIND_URL,
        params={"dataset": "TaiwanStockPrice", "data_id": "0050", "start_date": start_date, "end_date": end_date},
    )
    d_pay = _req_json(
        session,
        FINMIND_URL,
        params={"dataset": "TaiwanStockDividendResult", "data_id": "0050", "start_date": start_date, "end_date": end_date},
    )
    df_p = pd.DataFrame(p_pay["data"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    div_rows = d_pay.get("data", [])
    div_map = {str(r["date"]): float(r["reference_price"]) for r in div_rows} if div_rows else {}

    closes = df_p["close"].astype(float).to_numpy()
    dates = df_p["date"].astype(str).to_numpy()
    rets = np.zeros(len(df_p), dtype=float)
    for i in range(1, len(df_p)):
        dt = dates[i]
        prev_c = closes[i - 1]
        if dt == "2025-06-18":
            prev_c = prev_c / 4.0
        ref = div_map.get(dt)
        rets[i] = (closes[i] / ref - 1.0) if (ref and ref > 0) else (closes[i] / prev_c - 1.0)
    return dict(zip(dates, rets))


def compute_indicators(df: pd.DataFrame) -> dict[str, np.ndarray]:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_c = close.shift(1)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr10 = tr.rolling(10, min_periods=10).mean()
    atr20 = tr.rolling(20, min_periods=20).mean()
    atr60 = tr.rolling(60, min_periods=60).mean()

    delta = close.diff()
    avg_g = delta.clip(lower=0.0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    avg_l = (-delta).clip(lower=0.0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    rsi2 = 100.0 - (100.0 / (1.0 + rs))
    rsi2 = rsi2.fillna(pd.Series(np.where(avg_g > 0, 100.0, 50.0), index=close.index))

    sma_map = {w: close.rolling(w, min_periods=w).mean().to_numpy(dtype=float) for w in [12, 25, 80, 100, 200]}
    c2c = pd.Series(df["c2c_ret"].astype(float).to_numpy())
    rv20 = (c2c.rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252.0)).to_numpy(dtype=float)

    return {
        "high": high.to_numpy(dtype=float),
        "low": low.to_numpy(dtype=float),
        "close": close.to_numpy(dtype=float),
        "atr20": atr20.to_numpy(dtype=float),
        "vol_ratio": (atr10 / atr60).to_numpy(dtype=float),
        "rsi2": rsi2.to_numpy(dtype=float),
        "sma": sma_map,
        "rv20": rv20,
    }


def _gen_e1(ind: dict[str, np.ndarray], allow_short: bool) -> np.ndarray:
    high, low, close, atr20 = ind["high"], ind["low"], ind["close"], ind["atr20"]
    ma100 = ind["sma"][100]
    n = len(close)
    raw_sq = (ind["vol_ratio"] < 0.85) & (~np.isnan(ind["vol_ratio"]))
    recent_sq = np.zeros(n, dtype=bool)
    for k in range(1, 6):
        recent_sq[k:] |= raw_sq[:-k]

    donch_hi = pd.Series(high).shift(1).rolling(15, min_periods=15).max().to_numpy()
    donch_lo = pd.Series(low).shift(1).rolling(15, min_periods=15).min().to_numpy()

    sig = np.zeros(n, dtype=float)
    pos_state = 0
    peak = 0.0
    trough = 0.0
    for t in range(140, n):
        c, h, l, atr, hi_l, lo_l, m100 = close[t], high[t], low[t], atr20[t], donch_hi[t], donch_lo[t], ma100[t]
        if np.isnan(atr) or np.isnan(hi_l) or np.isnan(lo_l) or np.isnan(m100):
            sig[t] = 0.0
            pos_state = 0
            continue
        sq_ok = bool(recent_sq[t])
        long_brk = sq_ok and (c > hi_l)
        short_brk = allow_short and sq_ok and (c < lo_l) and (c < m100)
        if pos_state == 1:
            peak = max(peak, h)
            if c < peak - 3.0 * atr:
                if short_brk:
                    pos_state, trough = -1, l
                else:
                    pos_state = 0
        elif pos_state == -1:
            trough = min(trough, l)
            if c > trough + 3.0 * atr:
                if long_brk:
                    pos_state, peak = 1, h
                else:
                    pos_state = 0
        else:
            if long_brk:
                pos_state, peak = 1, h
            elif short_brk:
                pos_state, trough = -1, l
        sig[t] = float(pos_state)
    return sig


def _gen_e2(ind: dict[str, np.ndarray]) -> np.ndarray:
    close, rsi2, sma200, sma12 = ind["close"], ind["rsi2"], ind["sma"][200], ind["sma"][12]
    n = len(close)
    sig = np.zeros(n, dtype=float)
    pos, bars = 0, 0
    for t in range(200, n):
        c, r, m200, m12 = close[t], rsi2[t], sma200[t], sma12[t]
        if np.isnan(m200) or np.isnan(m12) or np.isnan(r):
            pos, bars = 0, 0
            continue
        if pos == 1:
            bars += 1
            if (c > m12) or (bars >= 10):
                pos, bars = 0, 0
        elif (c > m200) and (r < 10.0):
            pos, bars = 1, 0
        sig[t] = float(pos)
    return sig


def _gen_e3(ind: dict[str, np.ndarray], def_short_w: float = 0.0) -> np.ndarray:
    close, s25, s80, s200 = ind["close"], ind["sma"][25], ind["sma"][80], ind["sma"][200]
    n = len(close)
    sig = np.zeros(n, dtype=float)
    for t in range(200, n):
        f, s, m200, c = s25[t], s80[t], s200[t], close[t]
        if np.isnan(f) or np.isnan(s) or np.isnan(m200):
            continue
        if f > s:
            sig[t] = 1.0
        elif def_short_w > 0.0 and (f < s) and (c < m200):
            sig[t] = -def_short_w
    return sig


def _norm_sleeve(sig: np.ndarray, rv20: np.ndarray, sigma_base: float = 0.10, l_max: float = 2.0) -> np.ndarray:
    n = len(sig)
    out = np.zeros(n, dtype=float)
    prev_out = 0.0
    for t in range(n):
        sb = float(sig[t])
        sb_prev = float(sig[t - 1]) if t > 0 else 0.0
        if abs(sb) < 1e-9:
            out[t] = 0.0
            prev_out = 0.0
            continue
        rv = float(rv20[t]) if not np.isnan(rv20[t]) else sigma_base
        raw = float(np.clip(sb * (sigma_base / max(0.05, rv)), -l_max, l_max))
        if abs(sb - sb_prev) > 1e-9 or abs(raw - prev_out) >= 0.10:
            out[t] = raw
        else:
            out[t] = prev_out
        prev_out = out[t]
    return out


def _sim_sleeve(u_asset: dict, name: str, w_target: np.ndarray) -> dict:
    is_open = u_asset["is_open"]
    ov, intra, rf, rolled = u_asset["overnight_ret"], u_asset["intraday_ret"], u_asset["rf_daily"], u_asset["rolled"]
    n = len(is_open)
    cost_side = ASSET_SPECS[name]["cost_per_side"]
    roll_daily = (ASSET_SPECS[name]["roll_bps_yr"] / 10000.0) / 252.0

    pos_curr = np.zeros(n, dtype=float)
    net_ret = np.zeros(n, dtype=float)
    held = 0.0
    for t in range(n):
        if not is_open[t]:
            pos_curr[t] = held
            continue
        target = float(w_target[t - 1]) if t > 0 else 0.0
        pos_curr[t] = target
        if name == "TX":
            g = (1.0 + held * ov[t]) * (1.0 + target * intra[t]) - 1.0
            rc = (abs(target) * 0.0002) if rolled[t] else 0.0
        else:
            g = (1.0 + held * (ov[t] - 0.5 * rf[t])) * (1.0 + target * (intra[t] - 0.5 * rf[t])) - 1.0
            rc = abs(target) * roll_daily
        tc = abs(target - held) * cost_side
        net_ret[t] = g - tc - rc
        held = target
    return {"pos_curr": pos_curr, "net_ret": net_ret, "w_target_close": w_target}


def run_live_pipeline(config: dict) -> dict:
    """Fetch live data from warmup start through today and compute frozen OOT portfolios & signals."""
    session = requests.Session()
    now_tw = datetime.now(TAIPEI_TZ)
    end_dt = (now_tw + timedelta(days=1)).strftime("%Y-%m-%d")
    # Start >= 450 calendar days before lock_date (2025-05-01 covers SMA200 + 2025-06-18 0050 split + all future years)
    start_dt = "2025-05-01"

    df_tx = fetch_finmind_tx_continuous(session, start_dt, end_dt)
    ret_0050_map = fetch_finmind_0050_ret(session, start_dt, end_dt)
    irx_df = fetch_yahoo_ohlc(session, "^IRX", start_dt, end_dt)
    irx_map = dict(zip(irx_df["date"], irx_df["rf_daily"]))
    spots = fetch_yahoo_spot_quotes(session)

    us_frames = {}
    for sym in ["QQQ", "GLD", "TLT", "DBC", "SPY", "IEF"]:
        us_frames[sym] = fetch_yahoo_ohlc(session, sym, start_dt, end_dt)

    # Compute frozen signals & unit-vol sleeves
    ind_tx = compute_indicators(df_tx)
    sig_tx = np.clip(0.5 * (_gen_e1(ind_tx, False) + _gen_e2(ind_tx) + _gen_e3(ind_tx, 0.0)), 0.0, 1.0)
    w_unit_tx = _norm_sleeve(sig_tx, ind_tx["rv20"])

    assets = {
        "TX": {
            "dates": df_tx["date"].to_numpy(dtype=str),
            "overnight_ret": df_tx["overnight_ret"].to_numpy(dtype=float),
            "intraday_ret": df_tx["intraday_ret"].to_numpy(dtype=float),
            "rf_daily": np.zeros(len(df_tx), dtype=float),
            "rolled": df_tx["rolled_at_close"].to_numpy(dtype=bool),
            "w_unit": w_unit_tx,
        }
    }
    for sym in ["QQQ", "GLD", "TLT", "DBC"]:
        raw = us_frames[sym]
        ind_df = pd.DataFrame(
            {"open": raw["adj_open"], "high": raw["adj_high"], "low": raw["adj_low"], "close": raw["adj_close"], "c2c_ret": raw["c2c_ret"]}
        )
        ind = compute_indicators(ind_df)
        if sym == "QQQ":
            sig = np.clip(0.5 * (_gen_e1(ind, False) + _gen_e2(ind) + _gen_e3(ind, 0.0)), 0.0, 1.0)
        elif sym == "GLD":
            sig = np.clip(0.5 * (_gen_e1(ind, False) + _gen_e3(ind, 0.0)), 0.0, 1.0)
        else:
            sig = np.clip(0.5 * (_gen_e1(ind, True) + _gen_e3(ind, 0.5)), -1.0, 1.0)
        w_unit = _norm_sleeve(sig, ind["rv20"])
        rf_s = pd.Series([irx_map.get(d, np.nan) for d in raw["date"]]).ffill().fillna(0.0).to_numpy(dtype=float)
        assets[sym] = {
            "dates": raw["date"].to_numpy(dtype=str),
            "overnight_ret": raw["overnight_ret"].to_numpy(dtype=float),
            "intraday_ret": raw["intraday_ret"].to_numpy(dtype=float),
            "rf_daily": rf_s,
            "rolled": np.zeros(len(raw), dtype=bool),
            "w_unit": w_unit,
        }

    # Align to unified TW+US calendar starting 2026-04-01 (after full SMA200 warmup)
    u_start = "2026-04-01"
    all_dates = sorted({d for a in assets.values() for d in a["dates"] if d >= u_start})
    dates_u = np.array(all_dates, dtype=str)
    n_u = len(dates_u)
    d2i = {d: i for i, d in enumerate(all_dates)}

    aligned = {}
    for name, a in assets.items():
        is_open = np.zeros(n_u, dtype=bool)
        ov, intra, rf = np.zeros(n_u), np.zeros(n_u), np.zeros(n_u)
        rolled = np.zeros(n_u, dtype=bool)
        w_u = np.zeros(n_u)
        pre = a["dates"] < u_start
        last_w = float(a["w_unit"][pre][-1]) if np.any(pre) else 0.0
        for k, d in enumerate(a["dates"]):
            idx = d2i.get(d)
            if idx is None:
                continue
            is_open[idx] = True
            ov[idx], intra[idx], rf[idx] = a["overnight_ret"][k], a["intraday_ret"][k], a["rf_daily"][k]
            rolled[idx] = bool(a["rolled"][k])
            w_u[idx] = float(a["w_unit"][k])
        cur = last_w
        for t in range(n_u):
            if is_open[t]:
                cur = w_u[t]
            else:
                w_u[t] = cur
        aligned[name] = {"is_open": is_open, "overnight_ret": ov, "intraday_ret": intra, "rf_daily": rf, "rolled": rolled, "w_unit": w_u}

    # Align benchmark & All-Weather core daily returns
    c2c_maps = {sym: dict(zip(us_frames[sym]["date"], us_frames[sym]["c2c_ret"])) for sym in ["SPY", "IEF", "GLD", "QQQ", "TLT"]}
    r_0050 = np.array([ret_0050_map.get(d, 0.0) for d in dates_u], dtype=float)
    r_spy = np.array([c2c_maps["SPY"].get(d, 0.0) for d in dates_u], dtype=float)
    r_ief = np.array([c2c_maps["IEF"].get(d, 0.0) for d in dates_u], dtype=float)
    r_gld = np.array([c2c_maps["GLD"].get(d, 0.0) for d in dates_u], dtype=float)
    cw = config["core_weights"]
    r_core = cw["SPY"] * r_spy + cw["0050"] * r_0050 + cw["IEF"] * r_ief + cw["GLD"] * r_gld

    def run_port(asset_list: list[str]) -> dict:
        k = len(asset_list)
        r_base = np.zeros(n_u, dtype=float)
        for nm in asset_list:
            r_base += _sim_sleeve(aligned[nm], nm, aligned[nm]["w_unit"] / k)["net_ret"]
        rv20_p = (pd.Series(r_base).rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252.0)).to_numpy(dtype=float)
        sig_t = float(config["sigma_target"])
        m_cap = float(config["margin_cap"])
        m_arr = np.zeros(n_u, dtype=float)
        prev_m = 1.0
        for t in range(n_u):
            rv = float(rv20_p[t]) if not np.isnan(rv20_p[t]) else sig_t
            raw_m = float(np.clip(sig_t / max(0.035, rv), 0.0, 22.0))
            if t < 20:
                m_arr[t] = 1.0
                prev_m = 1.0
            elif abs(raw_m - prev_m) >= 0.10:
                m_arr[t] = raw_m
                prev_m = raw_m
            else:
                m_arr[t] = prev_m

        m_eff = m_arr.copy()
        for t in range(n_u):
            proj_mgn = sum((abs(aligned[nm]["w_unit"][t]) / k) * m_arr[t] * ASSET_SPECS[nm]["margin_norm"] for nm in asset_list)
            if proj_mgn > m_cap and proj_mgn > 1e-12:
                m_eff[t] = m_arr[t] * (m_cap / proj_mgn)

        sleeves = {}
        net_ret = np.zeros(n_u, dtype=float)
        mgn_norm = np.zeros(n_u, dtype=float)
        gross_lev = np.zeros(n_u, dtype=float)
        close_mgn = np.zeros(n_u, dtype=float)
        close_weights = {}
        for nm in asset_list:
            w_t = (aligned[nm]["w_unit"] / k) * m_eff
            s = _sim_sleeve(aligned[nm], nm, w_t)
            sleeves[nm] = s
            net_ret += s["net_ret"]
            mgn_norm += np.abs(s["pos_curr"]) * ASSET_SPECS[nm]["margin_norm"]
            gross_lev += np.abs(s["pos_curr"])
            close_weights[nm] = float(w_t[-1])
            close_mgn += np.abs(w_t) * ASSET_SPECS[nm]["margin_norm"]

        # Combine with 30% All-Weather Core (annual year-end rebalance)
        sw = float(config["sleeve_weight"])
        eq_c, eq_s, prev_tot = 1.0 - sw, sw, 1.0
        tot_ret = np.zeros(n_u, dtype=float)
        yrs = [d[:4] for d in dates_u]
        for t in range(n_u):
            eq_c *= 1.0 + r_core[t]
            eq_s = max(0.0, eq_s * (1.0 + net_ret[t]))
            tot_c = eq_c + eq_s
            tot_ret[t] = tot_c / prev_tot - 1.0
            prev_tot = tot_c
            if t < n_u - 1 and yrs[t] != yrs[t + 1]:
                eq_c = tot_c * (1.0 - sw)
                eq_s = tot_c * sw

        return {
            "net_ret": net_ret,
            "total_ret": tot_ret,
            "mgn_norm": mgn_norm,
            "gross_lev": gross_lev,
            "close_weights": close_weights,
            "prev_close_weights": {nm: float(((aligned[nm]["w_unit"] / k) * m_eff)[-2]) for nm in asset_list},
            "close_margin_pct": float(close_mgn[-1] * 100.0),
            "sleeves": sleeves,
        }

    p_4m = run_port(config["primary_assets"])
    p_5m = run_port(config["benchmark_5mkt_assets"])

    # Live contract notionals in TWD
    usd_twd = spots["TWD=X"]
    tx_raw = float(df_tx["raw_close"].iloc[-1])
    contract_twd = {
        "TX": {"name": "微台指 (TMF)", "notional_twd": tx_raw * 10.0, "mgn_rate": 0.065},
        "QQQ": {"name": "微那指 (MNQ)", "notional_twd": spots["NQ=F"] * 2.0 * usd_twd, "mgn_rate": 0.065},
        "GLD": {"name": "1盎司微金 (1OZ)", "notional_twd": spots["GC=F"] * 1.0 * usd_twd, "mgn_rate": 0.055},
        "TLT": {"name": "美債 (ZB)", "notional_twd": spots["ZB=F"] * 1000.0 * usd_twd, "mgn_rate": 0.035},
        "DBC": {"name": "微原油 (MCL)", "notional_twd": spots["CL=F"] * 100.0 * usd_twd, "mgn_rate": 0.070},
    }

    return {
        "dates": dates_u,
        "df_tx": df_tx,
        "r_0050": r_0050,
        "r_core": r_core,
        "p_4m": p_4m,
        "p_5m": p_5m,
        "spots": spots,
        "tx_raw_close": tx_raw,
        "tx_contract": str(df_tx["contract"].iloc[-1]),
        "contract_twd": contract_twd,
        "rule_hash": compute_rule_hash(config),
    }
