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
st.title("📊 Custom Option Indicator (ADX + Greeks)")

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

def calc_adx(df, p=14):
    h, l, c = df["high"], df["low"], df["close"]
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).ewm(alpha=1/p, adjust=False).mean()
    pdi, mdi = 100 * (pdm.ewm(alpha=1/p, adjust=False).mean() / atr), 100 * (mdm.ewm(alpha=1/p, adjust=False).mean() / atr)
    return (100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, 1)).ewm(alpha=1/p, adjust=False).mean()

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

def check_greeks(df, idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache):
    c_dt = pd.to_datetime(df.iloc[idx]["date"]).tz_localize(None)
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    if c_dt > e_dt or (e_dt - c_dt).days > 7: return "Expired", "-", "-", "-", "-"
    atm = round(spot / 50) * 50
    sel = opts[(opts["instrument_type"] == sd) & (opts["strike"].isin([atm, atm - 50, atm + 50]))]
    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)
    fb = None
    for _, r in sel.iterrows():
        tk = r["instrument_token"]
        if tk not in cache: cache[tk] = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"]))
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
        if r["strike"] == atm: fb = (f"{int(atm)} {sd} (₹{ivs[2][3]})", f"{ivs[2][0]}%", f"{ivs[2][1]}", f"{tp:.1f}%", "⚠️ Partial")
        if iv_ok and d_ok and t_ok: return f"{int(r['strike'])} {sd} (₹{ivs[2][3]})", f"{ivs[2][0]}% ↑", f"{ivs[2][1]}", f"{tp:.1f}%", "✅ Match"
    return fb if fb else ("No Data", "-", "-", "-", "-")

st.sidebar.header("⚙️ Settings")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 50))
sqz_lb = st.sidebar.slider("Squeeze Lookback", 6, 20, 10)
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min Expansion %", 1.5, 15.0, 3.5, 0.5)
use_adx = st.sidebar.checkbox("ADX Rising Filter", True)
min_adx = st.sidebar.slider("Min ADX", 10, 30, 15)
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("3-Candle IV", cfg["USE_IV_FILTER"])
cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", cfg["USE_DELTA_FILTER"])
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, float(cfg["MIN_DELTA"]), 0.05)
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, float(cfg["MAX_DELTA"]), 0.05)
cfg["USE_THETA_FILTER"] = st.sidebar.checkbox("Theta Filter", cfg["USE_THETA_FILTER"])
cfg["MAX_THETA_PCT"] = st.sidebar.slider("Max Theta %", 1.0, 15.0, 10.0, 0.5)

if st.button("🔍 Scan Clean Signals", type="primary"):
    with st.spinner("ஆய்வு செய்யப்படுகிறது..."):
        t_dt = datetime.now()
        f_dt = t_dt - timedelta(days=10)
        df = pd.DataFrame(kite.historical_data(256265, f_dt, t_dt, cfg["TIMEFRAME"]))
        df["BB_M"] = df["close"].rolling(20).mean()
        std = df["close"].rolling(20).std()
        df["BB_U"], df["BB_L"] = df["BB_M"] + 2 * std, df["BB_M"] - 2 * std
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        df["MACD"] = df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()
        df["SIG"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["HIST"] = df["MACD"] - df["SIG"]
        df["ADX"] = calc_adx(df)
        raw, last_i = [], -999
        for i in range(sqz_lb + 3, len(df) - 1):
            if (i - last_i) < 5 or pd.to_datetime(df.iloc[i]["date"]).time() < st_time: continue
            c, p = df.iloc[i], df.iloc[i - 1]
            sqz = p["BW"] <= df["BW"].iloc[i - sqz_lb - 1 : i - 1].min() * 1.08
            exp = ((c["BW"] - p["BW"]) / p["BW"]) * 100
            adx_ok = (c["ADX"] >= min_adx and c["ADX"] > p["ADX"]) if use_adx else True
            ce = c["close"] > c["BB_U"] and sqz and exp >= cfg["MIN_EXPANSION_PCT"] and adx_ok and c["MACD"] > c["SIG"] and c["HIST"] > p["HIST"]
            pe = c["close"] < c["BB_L"] and sqz and exp >= cfg["MIN_EXPANSION_PCT"] and adx_ok and c["MACD"] < c["SIG"] and c["HIST"] < p["HIST"]
            if ce or pe:
                raw.append((i, "CE" if ce else "PE"))
                last_i = i
        opts, exp_d = get_nfo(kite)
        cache, hist = {}, []
        for idx_p, (i, sd) in enumerate(raw):
            c = df.iloc[i]
            si, ivs, ds, ts, sts = check_greeks(df, i, c["close"], sd, opts, exp_d, f_dt, t_dt, cfg, cache) if idx_p >= len(raw) - 10 else ("Older", "-", "-", "-", "Chart Only")
            hist.append({"Time": pd.to_datetime(c["date"]).strftime("%d-%b %H:%M"), "Signal": f"BUY {sd}", "Nifty": f"₹{c['close']:.2f}", "ADX": f"{c['ADX']:.1f}", "Strike": si, "IV": ivs, "Delta": ds, "Theta": ts, "Status": sts})
        st.metric("Nifty 50 Last Closed Price", f"₹{df.iloc[-2]['close']:.2f}", f"ADX: {df.iloc[-2]['ADX']:.1f}")
        st.dataframe(pd.DataFrame(hist).iloc[::-1], use_container_width=True) if hist else st.info("சிக்னல்கள் இல்லை.")
