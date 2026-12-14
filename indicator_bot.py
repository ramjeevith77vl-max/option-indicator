import json
import time
from datetime import datetime, timedelta, time as dt_time
import numpy as np
import pandas as pd
from scipy.stats import norm
from kiteconnect import KiteConnect
import streamlit as st


def load_config():
    try:
        with open("config.json", "r") as f:
            return json.load(f)
    except Exception:
        return {}


cfg = load_config()
st.set_page_config(
    page_title="All-In-One Indicator",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title("📊 Custom Option Indicator (BB + Price Action + Change OI + Volume + Greeks)")

NIFTY_TOKEN = 256265
STOCK_LIST = [
    "HDFCBANK", "ICICIBANK", "RELIANCE", "BHARTIARTL", "LT",
    "INFY", "SBIN", "AXISBANK", "KOTAKBANK", "M&M",
    "BAJFINANCE", "ITC", "ETERNAL", "TCS", "SUNPHARMA",
    "TITAN", "HINDUNILVR", "MARUTI", "BSE", "NTPC",
    "ULTRACEMCO", "HCLTECH", "BEL", "ADANIPORTS", "TATASTEEL",
    "HINDALCO", "SHRIRAMFIN", "JSWSTEEL", "INDIGO", "POWERGRID",
    "GRASIM", "TECHM", "BAJAJ-AUTO", "ASIANPAINT", "EICHERMOT",
    "TRENT", "ADANIENT", "BAJAJFINSV", "ONGC", "NESTLEIND",
    "CIPLA", "COALINDIA", "SBILIFE", "JIOFIN", "TATACONSUM",
    "TMPV", "WIPRO", "DRREDDY", "APOLLOHOSP", "HDFCLIFE",
]

api_key = st.secrets.get("API_KEY", cfg.get("API_KEY", ""))
api_secret = st.secrets.get("API_SECRET", cfg.get("API_SECRET", ""))
kite = KiteConnect(api_key=api_key) if api_key else None

if "access_token" not in st.session_state:
    st.session_state.access_token = None

if kite and "request_token" in st.query_params and st.session_state.access_token is None:
    try:
        session = kite.generate_session(
            st.query_params["request_token"],
            api_secret=api_secret,
        )
        st.session_state.access_token = session["access_token"]
        st.query_params.clear()
    except Exception as e:
        st.error(f"Login Error: {e}")

if not api_key:
    st.warning("API_KEY கிடைக்கவில்லை. Streamlit Secrets அல்லது config.json-இல் சேர்க்கவும்.")
    st.stop()
elif not st.session_state.access_token:
    st.link_button("🔐 Login with Zerodha Kite", kite.login_url())
    st.stop()
else:
    kite.set_access_token(st.session_state.access_token)


@st.cache_data(ttl=3600)
def get_nfo(_kite):
    inst = pd.DataFrame(_kite.instruments("NFO"))
    opts = inst[(inst["name"] == "NIFTY") & (inst["instrument_type"].isin(["CE", "PE"]))].copy()
    opts["exp_d"] = pd.to_datetime(opts["expiry"]).dt.date
    today = datetime.now().date()
    valid = sorted(opts[opts["exp_d"] >= today]["exp_d"].unique())
    exp = valid[0] if valid else sorted(opts["exp_d"].unique())[-1]
    return opts[opts["exp_d"] == exp], exp


@st.cache_data(ttl=3600)
def get_stock_instruments(_kite):
    nse = pd.DataFrame(_kite.instruments("NSE"))
    nse_eq = nse[(nse["segment"] == "NSE") & (nse["tradingsymbol"].isin(STOCK_LIST))]
    eq_tokens = dict(zip(nse_eq["tradingsymbol"], nse_eq["instrument_token"]))
    nfo = pd.DataFrame(_kite.instruments("NFO"))
    s_opts = nfo[(nfo["name"].isin(STOCK_LIST)) & (nfo["instrument_type"].isin(["CE", "PE"]))].copy()
    s_opts["exp_d"] = pd.to_datetime(s_opts["expiry"]).dt.date
    return eq_tokens, s_opts


def calc_greeks(S, K, T, rp, ot="CE", r=0.10):
    if T <= 0 or rp <= 0:
        return 0.0, 0.0, 0.0
    lo, hi = 0.01, 3.0
    for _ in range(25):
        m = (lo + hi) / 2
        d1 = (np.log(S / K) + (r + 0.5 * m**2) * T) / (m * np.sqrt(T))
        if ot == "CE":
            pr = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - m * np.sqrt(T))
        else:
            pr = K * np.exp(-r * T) * norm.cdf(-(d1 - m * np.sqrt(T))) - S * norm.cdf(-d1)
        lo, hi = (m, hi) if pr < rp else (lo, m)
    iv = (lo + hi) / 2
    d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    delta = norm.cdf(d1) if ot == "CE" else (norm.cdf(d1) - 1)
    theta = (
        (-(S * norm.pdf(d1) * iv) / (2 * np.sqrt(T)))
        - r * K * np.exp(-r * T) * norm.cdf(d2 if ot == "CE" else -d2)
    ) / 365
    return round(iv * 100, 2), round(abs(delta), 3), round(abs(theta), 2)


def fmt_num(val):
    if abs(val) >= 100000:
        return f"{val / 100000:+.2f}L"
    if abs(val) >= 1000:
        return f"{val / 1000:+.1f}K"
    return f"{int(val):+d}"


def check_oi_common(df, idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache, is_nifty=True):
    c_dt = df.iloc[idx]["dt_naive"]
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    max_days = 7 if is_nifty else cfg.get("STOCK_MAX_DTE", 35)
    if c_dt > e_dt or (e_dt - c_dt).days > max_days:
        return None

    if is_nifty:
        atm = round(spot / 50) * 50
        near_strikes = [atm, atm - 50, atm + 50]
    else:
        strikes = sorted(opts["strike"].unique().tolist())
        if not strikes:
            return None
        atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
        atm = strikes[atm_idx]
        near_strikes = [strikes[i] for i in [atm_idx, atm_idx - 1, atm_idx + 1] if 0 <= i < len(strikes)]

    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)
    oi_status, oi_ok = "N/A", True
    ce_row = opts[(opts["instrument_type"] == "CE") & (opts["strike"] == atm)]
    pe_row = opts[(opts["instrument_type"] == "PE") & (opts["strike"] == atm)]

    if not ce_row.empty and not pe_row.empty:
        ctk = int(ce_row.iloc[0]["instrument_token"])
        ptk = int(pe_row.iloc[0]["instrument_token"])
        for tk in [ctk, ptk]:
            if tk not in cache:
                if not is_nifty:
                    time.sleep(0.35)
                tmp = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
                if not tmp.empty:
                    tmp["dt_naive"] = pd.to_datetime(tmp["date"]).dt.tz_localize(None)
                cache[tk] = tmp
        cdf, pdf = cache[ctk], cache[ptk]
        if not cdf.empty and not pdf.empty:
            cmr = cdf.index[cdf["dt_naive"] == c_dt].tolist()
            pmr = pdf.index[pdf["dt_naive"] == c_dt].tolist()
            if cmr and pmr and cmr[0] >= 1 and pmr[0] >= 1:
                ce_chg = cdf.iloc[cmr[0]].get("oi", 0) - cdf.iloc[cmr[0] - 1].get("oi", 0)
                pe_chg = pdf.iloc[pmr[0]].get("oi", 0) - pdf.iloc[pmr[0] - 1].get("oi", 0)
                ce_a = "↑" if ce_chg > 0 else "↓"
                pe_a = "↑" if pe_chg > 0 else "↓"
                if sd == "CE":
                    oi_ok = (pe_chg > 0) and (ce_chg < 0)
                    oi_status = f"PE{pe_a}({fmt_num(pe_chg)}) CE{ce_a}({fmt_num(ce_chg)})"
                else:
                    oi_ok = (ce_chg > 0) and (pe_chg < 0)
                    oi_status = f"CE{ce_a}({fmt_num(ce_chg)}) PE{pe_a}({fmt_num(pe_chg)})"

    sel = opts[(opts["instrument_type"] == sd) & (opts["strike"].isin(near_strikes))]
    for _, r in sel.iterrows():
        tk = int(r["instrument_token"])
        if tk not in cache:
            if not is_nifty:
                time.sleep(0.35)
            tmp_o = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
            if not tmp_o.empty:
                tmp_o["dt_naive"] = pd.to_datetime(tmp_o["date"]).dt.tz_localize(None)
            cache[tk] = tmp_o
        odf = cache[tk]
        if odf.empty:
            continue
        mr = odf.index[odf["dt_naive"] == c_dt].tolist()
        if not mr or mr[0] < 2:
            continue
        oi = mr[0]

        opt_p = odf.iloc[oi]["close"]
        prev_opt_p = odf.iloc[oi - 1]["close"]
        opt_vol = odf.iloc[oi].get("volume", 0)
        prev_opt_vol = odf.iloc[oi - 1].get("volume", 0)

        vol_price_ok = (opt_p > prev_opt_p) and (opt_vol > prev_opt_vol) if cfg.get("USE_VOL_FILTER", True) else True
        ivs = [
            calc_greeks(df.iloc[idx - o]["close"], r["strike"], T, odf.iloc[oi - o]["close"], sd)
            for o in range(3)
        ]

        iv_ok = (ivs[0][0] > ivs[1][0] > ivs[2][0]) if cfg.get("USE_IV_FILTER", True) else True
        d_ok = (cfg.get("MIN_DELTA", 0.35) <= ivs[0][1] <= cfg.get("MAX_DELTA", 0.65)) if cfg.get("USE_DELTA_FILTER", True) else True
        theta_pct = (ivs[0][2] / opt_p * 100) if opt_p > 0 else 100
        t_ok = (theta_pct <= cfg.get("MAX_THETA_PCT", 14.5)) if cfg.get("USE_THETA_FILTER", True) else True
        final_oi_ok = oi_ok if cfg.get("USE_OI_FILTER", True) else True

        iv_tag = "↑↑" if ivs[0][0] > ivs[1][0] > ivs[2][0] else ("↑" if ivs[0][0] > ivs[1][0] else "")
        iv_str = f"{ivs[0][0]}% {iv_tag}"
        vol_a = "↑" if opt_vol > prev_opt_vol else "↓"
        vol_str = f"{fmt_num(opt_vol)} ({vol_a})"
        strike_lbl = str(int(r["strike"])) if float(r["strike"]).is_integer() else f"{r['strike']:g}"

        if iv_ok and d_ok and t_ok and final_oi_ok and vol_price_ok:
            return f"{strike_lbl} {sd} (₹{opt_p})", oi_status, vol_str, iv_str, ivs[0][1], f"{theta_pct:.1f}%"
    return None


def eval_candle_signal(df, i, st_time, end_time, max_bw, cfg):
    c, p = df.iloc[i], df.iloc[i - 1]
    c_time = c["dt_naive"].time()
    if not (st_time <= c_time <= end_time):
        return None
    if pd.isna(p["BW"]) or p["BW"] <= 0 or pd.isna(c["BW"]):
        return None
    sqz = p["BW"] <= max_bw
    bw_exp = ((c["BW"] - p["BW"]) / p["BW"]) * 100
    if not (sqz and bw_exp >= cfg["MIN_EXPANSION_PCT"]):
        return None
    ce_pa = (c["close"] > c["open"] and c["close"] > p["high"] and c["close"] > c["EMA_50"]) if cfg.get("USE_PA_FILTER", True) else True
    pe_pa = (c["close"] < c["open"] and c["close"] < p["low"] and c["close"] < c["EMA_50"]) if cfg.get("USE_PA_FILTER", True) else True
    if c["close"] > c["BB_U"] and ce_pa:
        return "CE"
    if c["close"] < c["BB_L"] and pe_pa:
        return "PE"
    return None


st.sidebar.header("⚙️ Settings")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 30))
