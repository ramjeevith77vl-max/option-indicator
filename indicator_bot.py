import json
from datetime import datetime, timedelta, time as dt_time
import numpy as np
import pandas as pd
from scipy.stats import norm
from kiteconnect import KiteConnect
import streamlit as st

def load_config():
    with open("config.json", "r") as f: return json.load(f)

def save_config(new_cfg):
    with open("config.json", "w") as f: json.dump(new_cfg, f, indent=2)

cfg = load_config()
st.set_page_config(page_title="All-In-One Indicator", layout="wide")
st.title("📊 Custom Option Indicator (CPR + RSI + BB + OI + Greeks)")

kite = KiteConnect(api_key=st.secrets.get("API_KEY", cfg.get("API_KEY")))
if "access_token" not in st.session_state: st.session_state.access_token = None
if "request_token" in st.query_params and st.session_state.access_token is None:
    try:
        st.session_state.access_token = kite.generate_session(st.query_params["request_token"], api_secret=st.secrets.get("API_SECRET", cfg.get("API_SECRET")))["access_token"]
        st.query_params.clear()
    except Exception as e:
        st.error(f"லாகின் பிழை: {e}")

if not st.session_state.access_token:
    st.link_button("🔐 Login with Zerodha Kite", kite.login_url())
    st.stop()
kite.set_access_token(st.session_state.access_token)

@st.cache_data(ttl=3600)
def get_nfo(_kite):
    inst = pd.DataFrame(_kite.instruments("NFO"))
    opts = inst[inst["name"] == "NIFTY"].copy()
    exp = sorted(opts["expiry"].unique())[0]
    return opts[opts["expiry"] == exp], exp

def add_cpr_and_rsi(df):
    # RSI (14) கணக்கீடு
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))
    
    # தினசரி CPR (TC, Pivot, BC) கணக்கீடு
    df["dt_date"] = pd.to_datetime(df["date"]).dt.date
    daily = df.groupby("dt_date").agg({"high": "max", "low": "min", "close": "last"}).shift(1)
    daily["P"] = (daily["high"] + daily["low"] + daily["close"]) / 3
    daily["BC"] = (daily["high"] + daily["low"]) / 2
    daily["TC"] = (daily["P"] - daily["BC"]) + daily["P"]
    daily["CPR_TOP"] = daily[["TC", "BC"]].max(axis=1)
    daily["CPR_BOT"] = daily[["TC", "BC"]].min(axis=1)
    return df.merge(daily[["CPR_TOP", "CPR_BOT"]], on="dt_date", how="left")

def calc_greeks(S, K, T, mp, ot="CE", r=0.10):
    if T <= 0 or mp <= 0: return 0.0, 0.0, 0.0
    lo, hi = 0.01, 3.0
    for _ in range(25):
        m = (lo + hi) / 2
        d1 = (np.log(S / K) + (r + 0.5 * m**2) * T) / (m * np.sqrt(T))
        pr = (S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - m * np.sqrt(T))) if ot == "CE" else (K * np.exp(-r * T) * norm.cdf(-(d1 - m * np.sqrt(T))) - S * norm.cdf(-d1))
        lo, hi = (m, hi) if pr < mp else (lo, m)
    iv = (lo + hi) / 2
    d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    delta = norm.cdf(d1) if ot == "CE" else (norm.cdf(d1) - 1)
    theta = ((-(S * norm.pdf(d1) * iv) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) if ot == "CE" else (-(S * norm.pdf(d1) * iv) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2))) / 365.0
    return round(iv * 100, 2), round(abs(delta), 3), round(abs(theta), 2)

def check_oi_and_greeks(df, idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache, use_oi):
    c_dt = pd.to_datetime(df.iloc[idx]["date"]).tz_localize(None)
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    if c_dt > e_dt or (e_dt - c_dt).days > 7: return "Expired", "-", "-", "-", "-", "-"
    atm = round(spot / 50) * 50
    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)
    oi_status, oi_ok = "N/A", True
    ce_row = opts[(opts["instrument_type"] == "CE") & (opts["strike"] == atm)]
    pe_row = opts[(opts["instrument_type"] == "PE") & (opts["strike"] == atm)]
    if not ce_row.empty and not pe_row.empty:
        ctk, ptk = ce_row.iloc[0]["instrument_token"], pe_row.iloc[0]["instrument_token"]
        if ctk not in cache: cache[ctk] = pd.DataFrame(kite.historical_data(ctk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
        if ptk not in cache: cache[ptk] = pd.DataFrame(kite.historical_data(ptk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
        cdf, pdf = cache[ctk], cache[ptk]
        if not cdf.empty and not pdf.empty:
            cmr = cdf.index[cdf["date"] == df.iloc[idx]["date"]].tolist()
            pmr = pdf.index[pdf["date"] == df.iloc[idx]["date"]].tolist()
            if cmr and pmr and cmr[0] >= 1 and pmr[0] >= 1:
                ce_chg = cdf.iloc[cmr[0]].get("oi", 0) - cdf.iloc[cmr[0]-1].get("oi", 0)
                pe_chg = pdf.iloc[pmr[0]].get("oi", 0) - pdf.iloc[pmr[0]-1].get("oi", 0)
                oi_ok = ((pe_chg > 0) and (ce_chg < 0)) if sd == "CE" else ((ce_chg > 0) and (pe_chg < 0))
                oi_status = f"PE{'↑' if pe_chg>0 else '↓'} CE{'↓' if ce_chg<0 else '↑'}"
    sel = opts[(opts["instrument_type"] == sd) & (opts["strike"].isin([atm, atm - 50, atm + 50]))]
    fb = None
    for _, r in sel.iterrows():
        tk = r["instrument_token"]
        if tk not in cache: cache[tk] = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
        odf = cache[tk]
        if odf.empty: continue
        mr = odf.index[odf["date"] == df.iloc[idx]["date"]].tolist()
        if not mr or mr[0] < 2: continue
        oi = mr[0]
        ivs = [calc_greeks(df.iloc[idx + o]["close"], r["strike"], T, odf.iloc[oi + o]["close"], sd) + (odf.iloc[oi + o]["close"],) for o in [-2, -1, 0]]
        iv_ok = (ivs[2][0] > ivs[1][0] > ivs[0][0]) if cfg["USE_IV_FILTER"] else True
        d_ok = (cfg["MIN_DELTA"] <= ivs[2][1] <= cfg["MAX_DELTA"]) if cfg["USE_DELTA_FILTER"] else True
        tp = (ivs[2][2] / ivs[2][3]) * 100 if ivs[2][3] > 0 else 100
        t_ok = (tp <= cfg["MAX_THETA_PCT"]) if cfg["USE_THETA_FILTER"] else True
        if r["strike"] == atm: fb = (f"{int(atm)} {sd} (₹{ivs[2][3]})", oi_status, f"{ivs[2][0]}%", f"{ivs[2][1]}", f"{tp:.1f}%", "⚠️ Partial")
        if iv_ok and d_ok and t_ok and (oi_ok if use_oi else True): return f"{int(r['strike'])} {sd} (₹{ivs[2][3]})", oi_status, f"{ivs[2][0]}% ↑", f"{ivs[2][1]}", f"{tp:.1f}%", "✅ Match"
    return fb if fb else ("No Data", oi_status, "-", "-", "-", "-")

st.sidebar.header("⚙️ Settings (CPR + RSI + BB)")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 50))
end_time = st.sidebar.time_input("End Time", dt_time(14, 45))
use_cpr = st.sidebar.checkbox("CPR Breakout Filter", True)
use_rsi = st.sidebar.checkbox("RSI Momentum Filter", True)
rsi_buy = st.sidebar.slider("RSI Call Min (>)", 50, 70, 58)
rsi_sell = st.sidebar.slider("RSI Put Max (<)", 30, 50, 42)
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min BW Expansion %", 2.0, 20.0, 4.0, 0.5)
max_prev_bw = st.sidebar.slider("Max Squeeze BandWidth", 0.001, 0.008, 0.004, 0.0005, format="%.4f")
use_oi_filter = st.sidebar.checkbox("OI Confirmation Filter", False)
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("3-Candle IV", cfg["USE_IV_FILTER"])
cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", cfg["USE_DELTA_FILTER"])
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, float(cfg["MIN_DELTA"]), 0.05)
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, float(cfg["MAX_DELTA"]), 0.05)
cfg["USE_THETA_FILTER"] = st.sidebar.checkbox("Theta Filter", cfg["USE_THETA_FILTER"])
cfg["MAX_THETA_PCT"] = st.sidebar.slider("Max Theta %", 1.0, 15.0, 10.0, 0.5)

if st.button("🔍 Scan CPR + RSI Signals", type="primary"):
    with st.spinner("CPR, RSI மற்றும் Bollinger Squeeze ஆய்வு செய்யப்படுகிறது..."):
        t_dt = datetime.now()
        f_dt = t_dt - timedelta(days=11)
        df = pd.DataFrame(kite.historical_data(256265, f_dt, t_dt, cfg["TIMEFRAME"]))
        df = add_cpr_and_rsi(df)
        df["BB_M"] = df["close"].rolling(20).mean()
        std = df["close"].rolling(20).std()
        df["BB_U"], df["BB_L"] = df["BB_M"] + 2 * std, df["BB_M"] - 2 * std
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        raw, last_i = [], -999
        for i in range(80, len(df) - 1):
            c_t = pd.to_datetime(df.iloc[i]["date"]).time()
            if (i - last_i) < 8 or c_t < st_time or c_t > end_time: continue
            c, p = df.iloc[i], df.iloc[i - 1]
            if pd.isna(c["CPR_TOP"]): continue
            sqz = p["BW"] <= max_prev_bw
            exp = ((c["BW"] - p["BW"]) / p["BW"]) * 100
            cpr_ce = (c["close"] > c["CPR_TOP"]) if use_cpr else True
            cpr_pe = (c["close"] < c["CPR_BOT"]) if use_cpr else True
            rsi_ce = (c["RSI"] >= rsi_buy) if use_rsi else True
            rsi_pe = (c["RSI"] <= rsi_sell) if use_rsi else True
            ce = (c["close"] > c["BB_U"]) and cpr_ce and rsi_ce and sqz and (exp >= cfg["MIN_EXPANSION_PCT"])
            pe = (c["close"] < c["BB_L"]) and cpr_pe and rsi_pe and sqz and (exp >= cfg["MIN_EXPANSION_PCT"])
            if ce or pe:
                raw.append((i, "CE" if ce else "PE"))
                last_i = i
        opts, exp_d = get_nfo(kite)
        cache, hist = {}, []
        for idx_p, (i, sd) in enumerate(raw):
            c = df.iloc[i]
            si, ois, ivs, ds, ts, sts = check_oi_and_greeks(df, i, c["close"], sd, opts, exp_d, f_dt, t_dt, cfg, cache, use_oi_filter) if idx_p >= len(raw) - 10 else ("Older", "-", "-", "-", "-", "Chart Only")
            hist.append({"Time": pd.to_datetime(c["date"]).strftime("%d-%b %H:%M"), "Signal": f"BUY {sd}", "Nifty": f"₹{c['close']:.2f}", "RSI": f"{c['RSI']:.1f}", "Strike": si, "OI": ois, "IV": ivs, "Delta": ds, "Theta": ts, "Status": sts})
        st.metric("Nifty 50 Last Closed Price", f"₹{df.iloc[-2]['close']:.2f}", f"RSI: {df.iloc[-2]['RSI']:.1f}")
        if hist:
            st.dataframe(pd.DataFrame(hist).iloc[::-1], use_container_width=True)
        else:
