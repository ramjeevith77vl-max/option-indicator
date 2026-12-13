import json
import time
from datetime import datetime, timedelta, time as dt_time
import numpy as np, pandas as pd
from scipy.stats import norm
from kiteconnect import KiteConnect
import streamlit as st

def load_config():
    try:
        with open("config.json", "r") as f: return json.load(f)
    except Exception: return {}

cfg = load_config()
st.set_page_config(page_title="All-In-One Indicator", layout="wide")
st.title("📊 Custom Option Indicator (Auto-Refresh + 100% Filtered)")

kite = KiteConnect(api_key=st.secrets.get("API_KEY", cfg.get("API_KEY")))
if "access_token" not in st.session_state: st.session_state.access_token = None
if "request_token" in st.query_params and st.session_state.access_token is None:
    try:
        st.session_state.access_token = kite.generate_session(st.query_params["request_token"], api_secret=st.secrets.get("API_SECRET", cfg.get("API_SECRET")))["access_token"]
        st.query_params.clear()
    except Exception as e: st.error(f"Login Error: {e}")

if not st.session_state.access_token:
    st.link_button("🔐 Login with Zerodha Kite", kite.login_url())
    st.stop()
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

def calc_greeks(S, K, T, rp, ot="CE", r=0.10):
    if T <= 0 or rp <= 0: return 0.0, 0.0, 0.0
    lo, hi = 0.01, 3.0
    for _ in range(25):
        m = (lo + hi) / 2
        d1 = (np.log(S / K) + (r + 0.5 * m**2) * T) / (m * np.sqrt(T))
        pr = (S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - m * np.sqrt(T))) if ot == "CE" else (K * np.exp(-r * T) * norm.cdf(-(d1 - m * np.sqrt(T))) - S * norm.cdf(-d1))
        lo, hi = (m, hi) if pr < rp else (lo, m)
    iv = (lo + hi) / 2
    d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    delta = norm.cdf(d1) if ot == "CE" else (norm.cdf(d1) - 1)
    theta = ((-(S * norm.pdf(d1) * iv) / (2 * np.sqrt(T))) - r * K * np.exp(-r * T) * norm.cdf(d2 if ot == "CE" else -d2)) / 365
    return round(iv * 100, 2), round(abs(delta), 3), round(abs(theta), 2)

def fmt_num(val):
    if abs(val) >= 100000: return f"{val/100000:+.2f}L"
    elif abs(val) >= 1000: return f"{val/1000:+.1f}K"
    return f"{int(val):+d}"

def check_all_filters(df, idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache):
    c_dt = df.iloc[idx]["dt_naive"]
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    atm = round(spot / 50) * 50
    if c_dt > e_dt or (e_dt - c_dt).days > 7:
        return None

    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)
    oi_status, oi_ok = "N/A", True
    ce_row = opts[(opts["instrument_type"] == "CE") & (opts["strike"] == atm)]
    pe_row = opts[(opts["instrument_type"] == "PE") & (opts["strike"] == atm)]
    
    # 1. Change in OI Check (ATM Strike)
    if not ce_row.empty and not pe_row.empty:
        ctk, ptk = int(ce_row.iloc[0]["instrument_token"]), int(pe_row.iloc[0]["instrument_token"])
        for tk in [ctk, ptk]:
            if tk not in cache:
                tmp = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
                if not tmp.empty: tmp["dt_naive"] = pd.to_datetime(tmp["date"]).dt.tz_localize(None)
                cache[tk] = tmp
        cdf, pdf = cache[ctk], cache[ptk]
        if not cdf.empty and not pdf.empty:
            cmr, pmr = cdf.index[cdf["dt_naive"] == c_dt].tolist(), pdf.index[pdf["dt_naive"] == c_dt].tolist()
            if cmr and pmr and cmr[0] >= 1 and pmr[0] >= 1:
                ce_chg = cdf.iloc[cmr[0]].get("oi", 0) - cdf.iloc[cmr[0]-1].get("oi", 0)
                pe_chg = pdf.iloc[pmr[0]].get("oi", 0) - pdf.iloc[pmr[0]-1].get("oi", 0)
                if sd == "CE":
                    oi_ok = (pe_chg > 0) and (ce_chg < 0)
                    oi_status = f"PE{'↑' if pe_chg>0 else '↓'}({fmt_num(pe_chg)}) CE{'↑' if ce_chg>0 else '↓'}({fmt_num(ce_chg)})"
                else:
                    oi_ok = (ce_chg > 0) and (pe_chg < 0)
                    oi_status = f"CE{'↑' if ce_chg>0 else '↓'}({fmt_num(ce_chg)}) PE{'↑' if pe_chg>0 else '↓'}({fmt_num(pe_chg)})"

    if cfg.get("USE_OI_FILTER", True) and not oi_ok:
        return None

    # 2. Option Volume, 3-Candle IV, Delta & Theta Check
    sel = opts[(opts["instrument_type"] == sd) & (opts["strike"].isin([atm, atm-50, atm+50]))]
    for _, r in sel.iterrows():
        tk = int(r["instrument_token"])
        if tk not in cache:
            tmp_o = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
            if not tmp_o.empty: tmp_o["dt_naive"] = pd.to_datetime(tmp_o["date"]).dt.tz_localize(None)
            cache[tk] = tmp_o
        odf = cache[tk]
        if odf.empty: continue
        mr = odf.index[odf["dt_naive"] == c_dt].tolist()
        if not mr or mr[0] < 2: continue
        oi = mr[0]
        
        opt_p = odf.iloc[oi]["close"]
        prev_opt_p = odf.iloc[oi - 1]["close"]
        opt_vol = odf.iloc[oi].get("volume", 0)
        prev_opt_vol = odf.iloc[oi - 1].get("volume", 0)

        vol_ok = (opt_p > prev_opt_p and opt_vol > prev_opt_vol) if cfg.get("USE_VOL_FILTER", True) else True
        if not vol_ok: continue

        ivs = [calc_greeks(df.iloc[idx - o]["close"], r["strike"], T, odf.iloc[oi - o]["close"], sd) for o in range(3)]
        iv_ok = (ivs[0][0] > ivs[1][0] > ivs[2][0]) if cfg.get("USE_IV_FILTER", True) else True
        d_ok = (cfg.get("MIN_DELTA", 0.45) <= ivs[0][1] <= cfg.get("MAX_DELTA", 0.65)) if cfg.get("USE_DELTA_FILTER", True) else True
        theta_pct = (ivs[0][2] / opt_p * 100) if opt_p > 0 else 100
        t_ok = (theta_pct <= cfg.get("MAX_THETA_PCT", 6.0)) if cfg.get("USE_THETA_FILTER", True) else True
        
        iv_str = f"{ivs[0][0]}% {'↑' if ivs[0][0] > ivs[1][0] else ''}"
        if iv_ok and d_ok and t_ok:
            return f"{int(r['strike'])} {sd} (₹{opt_p})", oi_status, iv_str, f"{ivs[0][1]}", f"{theta_pct:.1f}%"
    return None

# --- Sidebar Settings ---
st.sidebar.header("⚙️ Settings")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 30))
end_time = st.sidebar.time_input("End Time", dt_time(15, 00))
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min BW Expansion %", 1.0, 20.0, 5.0, 0.5)
max_prev_bw = st.sidebar.slider("Max Squeeze BandWidth", 0.001, 0.015, 0.0035, 0.0005, format="%.4f")

cfg["USE_OI_FILTER"] = st.sidebar.checkbox("OI Confirmation Filter", True)
cfg["USE_VOL_FILTER"] = st.sidebar.checkbox("Strong Bullish Filter (Price↑ Vol↑)", True)
cfg["USE_PA_FILTER"] = st.sidebar.checkbox("Price Action Filter (Strong Candle)", True)
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("3-Candle IV", True)

cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", True)
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, 0.45, 0.05)
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, 0.65, 0.05)

cfg["USE_THETA_FILTER"] = st.sidebar.checkbox("Theta Filter", True)
cfg["MAX_THETA_PCT"] = st.sidebar.slider("Max Theta %", 1.0, 20.0, 6.0, 0.5)

# --- நீங்களும் கேட்ட இடத்தில் (Max Theta %-க்கு கீழே) Auto-Refresh பட்டன் ---
auto_refresh = st.sidebar.checkbox("Auto-Refresh", True)
refresh_sec = st.sidebar.slider("Refresh Interval (Sec)", 15, 300, 60, 15)

# --- Main Scanner Execution ---
manual_scan = st.button("🔍 Scan 100% Accurate Signals", type="primary")

if auto_refresh or manual_scan:
    with st.spinner("சிக்னல்கள் சரிபார்க்கப்படுகின்றன..."):
        t_dt = datetime.now()
        f_dt = t_dt - timedelta(days=10)
        df = pd.DataFrame(kite.historical_data(256265, f_dt, t_dt, cfg["TIMEFRAME"]))
        if df.empty:
            st.error("Nifty 50 தரவுகள் கிடைக்கவில்லை.")
            st.stop()
            
        df["dt_naive"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df["BB_M"] = df["close"].rolling(20).mean()
        std = df["close"].rolling(20).std()
        df["BB_U"], df["BB_L"] = df["BB_M"] + 2 * std, df["BB_M"] - 2 * std
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        df["EMA_50"] = df["close"].ewm(span=50, adjust=False).mean()

        prev_c = df.iloc[-2]
        col1, col2 = st.columns(2)
        col1.metric("Nifty 50 Last Closed Price", f"₹{prev_c['close']:.2f}", f"Current BW: {prev_c['BW']:.4f}")
        col2.info(f"🕒 கடைசியாக அப்டேட் ஆன நேரம்: **{t_dt.strftime('%H:%M:%S')}**")

        raw_signals = []
        last_i = -999
        for i in range(50, len(df) - 1):
            if (i - last_i) < 6: continue
            c_time = df.iloc[i]["dt_naive"].time()
            if not (st_time <= c_time <= end_time): continue

            c, p = df.iloc[i], df.iloc[i - 1]
            if p["BW"] <= 0: continue
            sqz = p["BW"] <= max_prev_bw
            exp = ((c["BW"] - p["BW"]) / p["BW"]) * 100

            c_range = c["high"] - c["low"]
            body = abs(c["close"] - c["open"])
            strong_candle = (body >= 0.55 * c_range) if (c_range > 0 and cfg["USE_PA_FILTER"]) else True

            ce_cond = (c["close"] > c["BB_U"]) and (c["close"] > c["open"]) and (c["close"] > c["EMA_50"]) and sqz and (exp >= cfg["MIN_EXPANSION_PCT"]) and strong_candle
            pe_cond = (c["close"] < c["BB_L"]) and (c["close"] < c["open"]) and (c["close"] < c["EMA_50"]) and sqz and (exp >= cfg["MIN_EXPANSION_PCT"]) and strong_candle

            if ce_cond or pe_cond:
                raw_signals.append((i, "CE" if ce_cond else "PE"))
                last_i = i

        opts, exp_d = get_nfo(kite)
