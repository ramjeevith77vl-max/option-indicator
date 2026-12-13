import json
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
st.set_page_config(page_title="All-In-One Indicator", layout="wide")
st.title("📊 Custom Option Indicator (BB Squeeze + OI + Price-Volume + Greeks)")

kite = KiteConnect(api_key=st.secrets.get("API_KEY", cfg.get("API_KEY")))
if "access_token" not in st.session_state:
    st.session_state.access_token = None
if "request_token" in st.query_params and st.session_state.access_token is None:
    try:
        st.session_state.access_token = kite.generate_session(
            st.query_params["request_token"],
            api_secret=st.secrets.get("API_SECRET", cfg.get("API_SECRET"))
        )["access_token"]
        st.query_params.clear()
    except Exception as e:
        st.error(f"உள்நுழைவு பிழை: {e}")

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

def calc_greeks(S, K, T, rp, ot="CE", r=0.10):
    if T <= 0 or rp <= 0:
        return 0.0, 0.0, 0.0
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
    if abs(val) >= 100000:
        return f"{val/100000:+.2f}L"
    elif abs(val) >= 1000:
        return f"{val/1000:+.1f}K"
    return f"{int(val):+d}"

def check_oi_vol_greeks(df, idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache):
    c_dt = pd.to_datetime(df.iloc[idx]["date"]).tz_localize(None)
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    if c_dt > e_dt or (e_dt - c_dt).days > 7:
        return "Expired", "-", "-", "-", "-", "-"
    atm = round(spot / 50) * 50
    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)

    oi_status, oi_ok = "N/A", True
    ce_row = opts[(opts["instrument_type"] == "CE") & (opts["strike"] == atm)]
    pe_row = opts[(opts["instrument_type"] == "PE") & (opts["strike"] == atm)]
    if not ce_row.empty and not pe_row.empty:
        ctk, ptk = ce_row.iloc[0]["instrument_token"], pe_row.iloc[0]["instrument_token"]
        if ctk not in cache:
            cache[ctk] = pd.DataFrame(kite.historical_data(ctk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
        if ptk not in cache:
            cache[ptk] = pd.DataFrame(kite.historical_data(ptk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
        cdf, pdf = cache[ctk], cache[ptk]
        if not cdf.empty and not pdf.empty:
            cmr = cdf.index[cdf["date"] == df.iloc[idx]["date"]].tolist()
            pmr = pdf.index[pdf["date"] == df.iloc[idx]["date"]].tolist()
            if cmr and pmr and cmr[0] >= 1 and pmr[0] >= 1:
                ce_chg = cdf.iloc[cmr[0]].get("oi", 0) - cdf.iloc[cmr[0]-1].get("oi", 0)
                pe_chg = pdf.iloc[pmr[0]].get("oi", 0) - pdf.iloc[pmr[0]-1].get("oi", 0)
                if sd == "CE":
                    oi_ok = (pe_chg > 0) and (ce_chg < 0)
                    oi_status = f"PE{'↑' if pe_chg>0 else '↓'}({fmt_num(pe_chg)}) CE{'↑' if ce_chg>0 else '↓'}({fmt_num(ce_chg)})"
                else:
                    oi_ok = (ce_chg > 0) and (pe_chg < 0)
                    oi_status = f"CE{'↑' if ce_chg>0 else '↓'}({fmt_num(ce_chg)}) PE{'↑' if pe_chg>0 else '↓'}({fmt_num(pe_chg)})"

    sel = opts[(opts["instrument_type"] == sd) & (opts["strike"].isin([atm, atm-50, atm+50]))]
    fb = None
    for _, r in sel.iterrows():
        tk = r["instrument_token"]
        if tk not in cache:
            cache[tk] = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
        odf = cache[tk]
        if odf.empty:
            continue
        mr = odf.index[odf["date"] == df.iloc[idx]["date"]].tolist()
        if not mr or mr[0] < 5:
            continue
        oi = mr[0]
        opt_p = odf.iloc[oi]["close"]
        prev_opt_p = odf.iloc[oi - 1]["close"]
        
        # உங்கள் படத்தின்படி Price + Volume நிலை கணக்கீடு
        cur_vol = odf.iloc[oi].get("volume", 0)
        avg_vol = odf.iloc[oi-5:oi]["volume"].mean() if "volume" in odf.columns else 0
        vol_ratio = round(cur_vol / avg_vol, 1) if avg_vol > 0 else 1.0
        vol_str = f"{fmt_num(cur_vol).replace('+', '')} ({vol_ratio}x)"
        
        price_up = opt_p > prev_opt_p
        vol_high = cur_vol > avg_vol
        if price_up and vol_high:
            pv_signal = "🟢 Strong Bullish (Price↑ Vol↑)"
        elif price_up and not vol_high:
            pv_signal = "⚠️ Weak Bullish (Price↑ Vol↓)"
        elif not price_up and vol_high:
            pv_signal = "🔴 Strong Bearish (Price↓ Vol↑)"
        else:
            pv_signal = "⚪ Weak Bearish (Price↓ Vol↓)"

        pv_ok = (price_up and vol_high) if cfg.get("USE_VOL_FILTER", True) else True

        ivs = [calc_greeks(df.iloc[idx - o]["close"], r["strike"], T, odf.iloc[oi - o]["close"], sd) for o in range(3)]
        iv_ok = (ivs[2][0] > ivs[1][0] > ivs[0][0]) if cfg.get("USE_IV_FILTER", True) else True
        d_ok = (cfg.get("MIN_DELTA", 0.45) <= ivs[2][1] <= cfg.get("MAX_DELTA", 0.65)) if cfg.get("USE_DELTA_FILTER", True) else True
        theta_pct = (ivs[2][2] / opt_p * 100) if opt_p > 0 else 100
        t_ok = (theta_pct <= cfg.get("MAX_THETA_PCT", 14.5)) if cfg.get("USE_THETA_FILTER", True) else True
        final_oi_ok = oi_ok if cfg.get("USE_OI_FILTER", True) else True
        iv_str = f"{ivs[2][0]}% {'↑' if ivs[2][0] > ivs[1][0] else ''}"
        
        if r["strike"] == atm:
            fb = (f"{int(atm)} {sd} (₹{opt_p})", oi_status, vol_str, pv_signal, iv_str, ivs[2][1])
        if iv_ok and d_ok and t_ok and final_oi_ok and pv_ok:
            return f"{int(r['strike'])} {sd} (₹{opt_p})", oi_status, vol_str, pv_signal, iv_str, ivs[2][1]
    return fb if fb else ("No Data", oi_status, "-", "-", "-", "-")

st.sidebar.header("⚙️ Settings (BB + OI + Price-Vol + Greeks)")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 50))
end_time = st.sidebar.time_input("End Time", dt_time(14, 45))
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min BW Expansion %", 2.0, 50.0, float(cfg.get("MIN_EXPANSION_PCT", 5.0)))
max_prev_bw = st.sidebar.slider("Max Squeeze BandWidth", 0.001, 0.008, float(cfg.get("MAX_PREV_BW", 0.0035)), format="%.4f")
cfg["USE_OI_FILTER"] = st.sidebar.checkbox("OI Confirmation Filter", cfg.get("USE_OI_FILTER", True))
cfg["USE_VOL_FILTER"] = st.sidebar.checkbox("Strong Bullish Filter (Price↑ Vol↑)", cfg.get("USE_VOL_FILTER", True))
cfg["USE_PA_FILTER"] = st.sidebar.checkbox("Price Action Filter (Strong Candle)", cfg.get("USE_PA_FILTER", True))
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("3-Candle IV", cfg.get("USE_IV_FILTER", True))
cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", cfg.get("USE_DELTA_FILTER", True))
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, float(cfg.get("MIN_DELTA", 0.45)))
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, float(cfg.get("MAX_DELTA", 0.65)))
cfg["USE_THETA_FILTER"] = st.sidebar.checkbox("Theta Filter", cfg.get("USE_THETA_FILTER", True))
cfg["MAX_THETA_PCT"] = st.sidebar.slider("Max Theta %", 1.0, 30.0, float(cfg.get("MAX_THETA_PCT", 14.5)))

if st.button("🔍 Scan Signals (BB + OI + Price-Volume + Greeks)", type="primary"):
    with st.spinner("BB Squeeze, Change OI, Price-Volume மற்றும் Price Action ஆய்வு செய்யப்படுகிறது..."):
        t_dt = datetime.now()
        f_dt = t_dt - timedelta(days=10)
        df = pd.DataFrame(kite.historical_data(256265, f_dt, t_dt, cfg["TIMEFRAME"]))
        df["BB_M"] = df["close"].rolling(20).mean()
        std = df["close"].rolling(20).std()
        df["BB_U"], df["BB_L"] = df["BB_M"] + 2 * std, df["BB_M"] - 2 * std
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        df["EMA_50"] = df["close"].ewm(span=50, adjust=False).mean()

        last_c, prev_c = df.iloc[-1], df.iloc[-2]
        st.metric("Nifty 50 Last Closed Price", f"₹{prev_c['close']}", f"Current BW: {round(last_c['BW'], 4)}")

        raw, last_i = [], -999
        for i in range(55, len(df) - 1):
            c_t = pd.to_datetime(df.iloc[i]["date"]).time()
            if (i - last_i) < 10 or c_t < st_time or c_t > end_time:
                continue
            c, p = df.iloc[i], df.iloc[i - 1]
            sqz = p["BW"] <= max_prev_bw
            exp = ((c["BW"] - p["BW"]) / p["BW"]) * 100
            
            rng = max(c["high"] - c["low"], 0.01)
            body_pct = abs(c["close"] - c["open"]) / rng
            prev_5_high = df.iloc[i-5:i]["high"].max()
            prev_5_low = df.iloc[i-5:i]["low"].min()
            pa_ce = (c["close"] > c["open"]) and (body_pct >= 0.55) and (c["close"] > prev_5_high) if cfg["USE_PA_FILTER"] else True
