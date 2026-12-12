import json
from datetime import datetime, timedelta, time as dt_time
import numpy as np
import pandas as pd
from scipy.stats import norm
from kiteconnect import KiteConnect
import streamlit as st

def load_config():
    with open("config.json", "r") as f:
        return json.load(f)

def save_config(new_cfg):
    with open("config.json", "w") as f:
        json.dump(new_cfg, f, indent=2)

cfg = load_config()
st.set_page_config(page_title="All-In-One Indicator", layout="wide")
st.title("📊 Custom Option Indicator (BB Squeeze + OI + Greeks)")

kite = KiteConnect(api_key=st.secrets.get("API_KEY", cfg.get("API_KEY")))
if "access_token" not in st.session_state:
    st.session_state.access_token = None
if "request_token" in st.query_params and st.session_state.access_token is None:
    try:
        st.session_state.access_token = kite.generate_session(st.query_params["request_token"], api_secret=st.secrets.get("API_SECRET", cfg.get("API_SECRET")))["access_token"]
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

def check_oi_and_greeks(df, idx, exit_idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache):
    c_dt = pd.to_datetime(df.iloc[idx]["date"]).tz_localize(None)
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    if c_dt > e_dt or (e_dt - c_dt).days > 7:
        return "Expired", "-", "-", "-", "Expired"
    atm = round(spot / 50) * 50
    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)

    oi_status = "N/A"
    oi_ok = True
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
                    oi_status = f"PE{'↑' if pe_chg>0 else '↓'} CE{'↑' if ce_chg>0 else '↓'}"
                else:
                    oi_ok = (ce_chg > 0) and (pe_chg < 0)
                    oi_status = f"CE{'↑' if ce_chg>0 else '↓'} PE{'↑' if pe_chg>0 else '↓'}"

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
        if not mr or mr[0] < 2:
            continue
        oi = mr[0]
        entry_opt_price = odf.iloc[oi]["close"]

        # Historical Option Exit Price கணக்கிடுதல்
        opt_exit_str = "Holding..."
        if exit_idx is not None:
            ex_dt_val = df.iloc[exit_idx]["date"]
            ex_t_str = pd.to_datetime(ex_dt_val).strftime("%H:%M")
            ex_nifty = round(df.iloc[exit_idx]["close"], 1)
            ex_mr = odf.index[odf["date"] == ex_dt_val].tolist()
            if ex_mr:
                ex_opt_price = odf.iloc[ex_mr[0]]["close"]
                pnl = round(ex_opt_price - entry_opt_price, 1)
                sign = "+" if pnl >= 0 else ""
                opt_exit_str = f"₹{ex_opt_price} ({sign}{pnl}) @ {ex_t_str} [Nifty: {ex_nifty}]"
            else:
                opt_exit_str = f"Nifty ₹{ex_nifty} @ {ex_t_str}"

        ivs = [calc_greeks(df.iloc[idx - o]["close"], r["strike"], T, odf.iloc[oi - o]["close"], sd) for o in range(3)]
        iv_ok = (ivs[2][0] > ivs[1][0] > ivs[0][0]) if cfg.get("USE_IV_FILTER", True) else True
        d_ok = (cfg.get("MIN_DELTA", 0.1) <= ivs[2][1] <= cfg.get("MAX_DELTA", 0.9)) if cfg.get("USE_DELTA_FILTER", True) else True
        final_oi_ok = oi_ok if cfg.get("USE_OI_FILTER", True) else True
        if r["strike"] == atm:
            fb = (f"{int(atm)} {sd} (₹{entry_opt_price})", oi_status, f"{ivs[2][0]}%", ivs[2][1], opt_exit_str)
        if iv_ok and d_ok and final_oi_ok:
            return f"{int(r['strike'])} {sd} (₹{entry_opt_price})", oi_status, f"{ivs[2][0]}%", ivs[2][1], opt_exit_str
    return fb if fb else ("No Data", oi_status, "-", "-", "-")

st.sidebar.header("⚙️ Settings (BB + OI + Greeks)")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 30))
end_time = st.sidebar.time_input("End Time", dt_time(14, 45))
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min BW Expansion %", 2.0, 50.0, float(cfg.get("MIN_EXPANSION_PCT", 5.0)))
max_prev_bw = st.sidebar.slider("Max Squeeze Bandwidth", 0.001, 0.008, float(cfg.get("MAX_PREV_BW", 0.0035)), format="%.4f")
cfg["USE_OI_FILTER"] = st.sidebar.checkbox("OI Confirmation Filter", cfg.get("USE_OI_FILTER", True))
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("3-Candle IV", cfg.get("USE_IV_FILTER", True))
cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", cfg.get("USE_DELTA_FILTER", True))
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, float(cfg.get("MIN_DELTA", 0.3)))
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, float(cfg.get("MAX_DELTA", 0.7)))

if st.button("🔍 Scan Signals (BB + OI + Greeks)", type="primary"):
    with st.spinner("Bollinger Squeeze, Open Interest மற்றும் Historical Exit ஆய்வு செய்யப்படுகிறது..."):
        t_dt = datetime.now()
        f_dt = t_dt - timedelta(days=10)
        df = pd.DataFrame(kite.historical_data(256265, f_dt, t_dt, cfg["TIMEFRAME"]))
        
        df["BB_M"] = df["close"].rolling(20).mean()
        std = df["close"].rolling(20).std()
        df["BB_U"], df["BB_L"] = df["BB_M"] + 2 * std, df["BB_M"] - 2 * std
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        df["EMA_50"] = df["close"].ewm(span=50, adjust=False).mean()

        last_c = df.iloc[-1]
        prev_c = df.iloc[-2]
        
        st.subheader("🔄 தற்போதைய சந்தை நிலை & திரும்பும் இடம் (Live Exit / Reversal Alert)")
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Nifty 50 Last Closed Price", f"₹{prev_c['close']}", f"Current BW: {round(last_c['BW'], 4)}")
        col_m2.metric("20 SMA (Exit Line)", f"₹{round(last_c['BB_M'], 2)}")
        col_m3.metric("50 EMA (Major Trend)", f"₹{round(last_c['EMA_50'], 2)}")

        if last_c["close"] < last_c["BB_M"] and prev_c["close"] >= prev_c["BB_M"]:
            st.error(f"🛑 **CE EXIT / SELL REVERSAL:** விலை 20 SMA (₹{round(last_c['BB_M'], 2)}) கோட்டிற்கு கீழே உடைத்துவிட்டது. Call Buy செய்திருந்தால் உடனே வெளியேறவும்!")
        elif last_c["close"] > last_c["BB_M"] and prev_c["close"] <= prev_c["BB_M"]:
            st.error(f"🛑 **PE EXIT / BUY REVERSAL:** விலை 20 SMA (₹{round(last_c['BB_M'], 2)}) கோட்டிற்கு மேலே உடைத்துவிட்டது. Put Buy செய்திருந்தால் உடனே வெளியேறவும்!")
        elif last_c["close"] >= last_c["BB_U"]:
            st.warning(f"⚠️ **CE PROFIT BOOKING:** விலை மேல் எல்லையை (Upper BB: ₹{round(last_c['BB_U'], 2)}) தொட்டுள்ளது. Call லாபத்தை புக் செய்ய ஏற்ற இடம்.")
        elif last_c["close"] <= last_c["BB_L"]:
            st.warning(f"⚠️ **PE PROFIT BOOKING:** விலை கீழ் எல்லையை (Lower BB: ₹{round(last_c['BB_L'], 2)}) தொட்டுள்ளது. Put லாபத்தை புக் செய்ய ஏற்ற இடம்.")
        elif last_c["BW"] < prev_c["BW"]:
            st.info("ℹ️ **Momentum Slowing:** Bollinger Band சுருங்கத் தொடங்கியுள்ளது. சந்தை திரும்ப வாய்ப்புள்ளது, Stop Loss-ஐ அருகில் நகர்த்தவும்.")
        else:
            st.success("✅ **Trend Intact:** சந்தை திரும்புவதற்கான அறிகுறி இல்லை; தற்போதைய போக்கு தொடர்கிறது.")

        raw, last_i = [], -999
        for i in range(55, len(df) - 1):
            c_t = pd.to_datetime(df.iloc[i]["date"]).time()
            if (i - last_i) < 10 or c_t < st_time or c_t > end_time:
                continue
            c, p = df.iloc[i], df.iloc[i - 1]
