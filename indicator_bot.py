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
st.set_page_config(page_title="All-In-One Option Buyer Indicator", layout="wide")
st.title("📊 Custom Option Buying Indicator (Entry + Exit)")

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
        return 0.0, 0.0
    lo, hi = 0.01, 3.0
    for _ in range(25):
        m = (lo + hi) / 2
        d1 = (np.log(S / K) + (r + 0.5 * m**2) * T) / (m * np.sqrt(T))
        pr = (S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - m * np.sqrt(T))) if ot == "CE" else (K * np.exp(-r * T) * norm.cdf(-(d1 - m * np.sqrt(T))) - S * norm.cdf(-d1))
        lo, hi = (m, hi) if pr < rp else (lo, m)
    iv = (lo + hi) / 2
    d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    delta = norm.cdf(d1) if ot == "CE" else (norm.cdf(d1) - 1)
    return round(iv * 100, 2), round(abs(delta), 3)

def get_signal_details(df, idx, exit_idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache):
    c_dt = pd.to_datetime(df.iloc[idx]["date"]).tz_localize(None)
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    atm = round(spot / 50) * 50
    
    nifty_entry = round(spot, 1)
    if exit_idx is not None:
        ex_dt_val = df.iloc[exit_idx]["date"]
        ex_t_str = pd.to_datetime(ex_dt_val).strftime("%H:%M")
        ex_nifty = round(df.iloc[exit_idx]["close"], 1)
        nifty_pts = round(ex_nifty - nifty_entry, 1) if sd == "CE" else round(nifty_entry - ex_nifty, 1)
        sign = "+" if nifty_pts >= 0 else ""
        nifty_exit_str = f"Exit {sd} @ Nifty ₹{ex_nifty} ({sign}{nifty_pts} pts) [{ex_t_str}]"
    else:
        nifty_exit_str = f"Hold {sd} (தொடர்கிறது)"

    if c_dt > e_dt or (e_dt - c_dt).days > 7:
        return f"BUY {int(atm)} {sd} (Nifty: ₹{nifty_entry})", "Past Expiry", "-", "-", nifty_exit_str

    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)
    oi_status = "N/A"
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
                oi_status = f"PE{'↑' if pe_chg>0 else '↓'} CE{'↑' if ce_chg>0 else '↓'}" if sd == "CE" else f"CE{'↑' if ce_chg>0 else '↓'} PE{'↑' if pe_chg>0 else '↓'}"

    sel = opts[(opts["instrument_type"] == sd) & (opts["strike"] == atm)]
    if not sel.empty:
        tk = sel.iloc[0]["instrument_token"]
        if tk not in cache:
            cache[tk] = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
        odf = cache[tk]
        if not odf.empty:
            mr = odf.index[odf["date"] == df.iloc[idx]["date"]].tolist()
            if mr:
                oi = mr[0]
                opt_p = odf.iloc[oi]["close"]
                iv_v, d_v = calc_greeks(spot, atm, T, opt_p, sd)
                if exit_idx is not None:
                    ex_mr = odf.index[odf["date"] == df.iloc[exit_idx]["date"]].tolist()
                    if ex_mr:
                        ex_opt_p = odf.iloc[ex_mr[0]]["close"]
                        opt_pnl = round(ex_opt_p - opt_p, 1)
                        o_sign = "+" if opt_pnl >= 0 else ""
                        nifty_exit_str = f"Exit {sd} @ ₹{ex_opt_p} ({o_sign}{opt_pnl}) | Nifty: ₹{round(df.iloc[exit_idx]['close'], 1)} [{pd.to_datetime(df.iloc[exit_idx]['date']).strftime('%H:%M')}]"
                return f"BUY {int(atm)} {sd} @ ₹{opt_p}", oi_status, f"{iv_v}%", d_v, nifty_exit_str

    return f"BUY {int(atm)} {sd} (Nifty: ₹{nifty_entry})", oi_status, "-", "-", nifty_exit_str

st.sidebar.header("⚙️ Option Buying Settings")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
lookback_days = st.sidebar.slider("Scan Past Days (கடந்த நாட்கள்)", 5, 30, 15)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 20))
end_time = st.sidebar.time_input("End Time", dt_time(15, 10))
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min BW Expansion %", 1.0, 50.0, 3.0)
max_prev_bw = st.sidebar.slider("Max Squeeze Bandwidth", 0.001, 0.015, 0.0065, format="%.4f")

if st.button("🔍 Scan Option Buying Entry & Exit", type="primary"):
    with st.spinner("Option Buying Entry மற்றும் Exit சிக்னல்கள் கணக்கிடப்படுகின்றன..."):
        t_dt = datetime.now()
        f_dt = t_dt - timedelta(days=lookback_days)
        df = pd.DataFrame(kite.historical_data(256265, f_dt, t_dt, cfg["TIMEFRAME"]))
        
        if df.empty:
            st.error("தரவுகள் கிடைக்கவில்லை. API Token-ஐ சரிபார்க்கவும்.")
            st.stop()

        df["BB_M"] = df["close"].rolling(20).mean()
        std = df["close"].rolling(20).std()
        df["BB_U"], df["BB_L"] = df["BB_M"] + 2 * std, df["BB_M"] - 2 * std
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        df["EMA_50"] = df["close"].ewm(span=50, adjust=False).mean()

        last_c = df.iloc[-1]
        prev_c = df.iloc[-2]
        st.subheader("🔄 வாங்கிய Option-ஐ எப்போது வெளியேற்றுவது? (Live Exit Status)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Nifty 50 Last Price", f"₹{last_c['close']}", f"Current BW: {round(last_c['BW'], 4)}")
        c2.metric("20 SMA (Exit Trigger Line)", f"₹{round(last_c['BB_M'], 2)}")
        c3.metric("50 EMA (Trend Support)", f"₹{round(last_c['EMA_50'], 2)}")

        if last_c["close"] < last_c["BB_M"] and prev_c["close"] >= prev_c["BB_M"]:
            st.error(f"🛑 **EXIT CE OPTION (வெளியேறவும்):** Nifty 20 SMA (₹{round(last_c['BB_M'], 2)}) கீழே உடைத்துவிட்டது. நீங்கள் Call (CE) வாங்கியிருந்தால் உடனே Exit செய்யவும்!")
        elif last_c["close"] > last_c["BB_M"] and prev_c["close"] <= prev_c["BB_M"]:
            st.error(f"🛑 **EXIT PE OPTION (வெளியேறவும்):** Nifty 20 SMA (₹{round(last_c['BB_M'], 2)}) மேலே உடைத்துவிட்டது. நீங்கள் Put (PE) வாங்கியிருந்தால் உடனே Exit செய்யவும்!")
        elif last_c["close"] >= last_c["BB_U"]:
            st.warning(f"⚠️ **CE PROFIT BOOKING:** Nifty மேல் எல்லையை (₹{round(last_c['BB_U'], 2)}) தொட்டுள்ளது. Call (CE) வாங்கியிருந்தால் லாபத்தை புக் செய்யலாம்.")
        elif last_c["close"] <= last_c["BB_L"]:
            st.warning(f"⚠️ **PE PROFIT BOOKING:** Nifty கீழ் எல்லையை (₹{round(last_c['BB_L'], 2)}) தொட்டுள்ளது. Put (PE) வாங்கியிருந்தால் லாபத்தை புக் செய்யலாம்.")
        else:
            st.success("✅ **HOLD POSITION:** சந்தை போக்கு தொடர்கிறது. 20 SMA கோட்டை உடைக்கும் வரை காத்திருக்கலாம்.")

        raw, last_i = [], -999
        for i in range(52, len(df) - 1):
            c_t = pd.to_datetime(df.iloc[i]["date"]).time()
            if (i - last_i) < 6 or c_t < st_time or c_t > end_time:
                continue
            c, p = df.iloc[i], df.iloc[i - 1]
            sqz = p["BW"] <= max_prev_bw
            exp = ((c["BW"] - p["BW"]) / p["BW"]) * 100
            ce = (c["close"] > c["BB_U"]) and (c["close"] > c["EMA_50"]) and sqz and (exp >= cfg["MIN_EXPANSION_PCT"])
            pe = (c["close"] < c["BB_L"]) and (c["close"] < c["EMA_50"]) and sqz and (exp >= cfg["MIN_EXPANSION_PCT"])
            if ce or pe:
                raw.append((i, "CE" if ce else "PE"))
                last_i = i

        opts, exp_d = get_nfo(kite)
        cache, hist = {}, []
        for i, sd in raw:
            c = df.iloc[i]
            exit_idx = None
            for j in range(i + 1, len(df)):
                fut_c = df.iloc[j]
                if sd == "CE" and fut_c["close"] < fut_c["BB_M"]:
                    exit_idx = j
                    break
                elif sd == "PE" and fut_c["close"] > fut_c["BB_M"]:
                    exit_idx = j
                    break

            si, ois, ivs, ds, hist_exit = get_signal_details(df, i, exit_idx, c["close"], sd, opts, exp_d, f_dt, t_dt, cfg, cache)
            hist.append({
                "Entry Time": pd.to_datetime(c["date"]).strftime("%d-%b %H:%M"),
