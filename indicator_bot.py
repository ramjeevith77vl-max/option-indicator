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

def save_config(new_cfg):
    try:
        with open("config.json", "w") as f:
            json.dump(new_cfg, f, indent=2)
    except Exception:
        pass

cfg = load_config()
st.set_page_config(page_title="Live Option Buying Scanner", layout="wide")
st.title("📊 Live Option Buying Indicator (BB Squeeze + OI + Greeks)")

api_key = st.secrets.get("API_KEY", cfg.get("API_KEY"))
api_secret = st.secrets.get("API_SECRET", cfg.get("API_SECRET"))

if not api_key or not api_secret:
    st.error("⚠️ API_KEY மற்றும் API_SECRET விவரங்களை Streamlit Secrets-ல் சேர்க்கவும்.")
    st.stop()

kite = KiteConnect(api_key=api_key)

if "request_token" in st.query_params:
    try:
        data = kite.generate_session(st.query_params["request_token"], api_secret=api_secret)
        cfg["ACCESS_TOKEN"] = data["access_token"]
        cfg["TOKEN_DATE"] = datetime.now().strftime("%Y-%m-%d")
        save_config(cfg)
        st.session_state.access_token = data["access_token"]
        st.query_params.clear()
        st.rerun()
    except Exception as e:
        st.error(f"உள்நுழைவு பிழை (Login Error): {e}")

if "access_token" not in st.session_state or not st.session_state.access_token:
    if cfg.get("ACCESS_TOKEN") and cfg.get("TOKEN_DATE") == datetime.now().strftime("%Y-%m-%d"):
        st.session_state.access_token = cfg["ACCESS_TOKEN"]
    else:
        st.session_state.access_token = None

if not st.session_state.access_token:
    st.link_button("🔐 Login with Zerodha Kite", kite.login_url())
    st.stop()

kite.set_access_token(st.session_state.access_token)

@st.cache_data(ttl=1800)
def get_nfo_and_nifty(_kite):
    inst = pd.DataFrame(_kite.instruments("NFO"))
    opts = inst[(inst["name"] == "NIFTY") & (inst["instrument_type"].isin(["CE", "PE"]))].copy()
    opts["expiry_date"] = pd.to_datetime(opts["expiry"]).dt.date
    today = datetime.now().date()
    valid_expiries = sorted(opts[opts["expiry_date"] >= today]["expiry_date"].unique())
    nearest_exp = valid_expiries[0] if valid_expiries else sorted(opts["expiry_date"].unique())[-1]
    
    nifty_quote = _kite.quote("NSE:NIFTY 50")
    nifty_token = nifty_quote["NSE:NIFTY 50"]["instrument_token"]
    return opts[opts["expiry_date"] == nearest_exp], nearest_exp, nifty_token

def calc_greeks(S, K, T, rp, ot="CE", r=0.10):
    try:
        if T <= 0 or rp <= 0 or S <= 0 or K <= 0:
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
    except Exception:
        return 0.0, 0.0

def fetch_hist_safe(token, f_dt, t_dt, tf, oi=False):
    for attempt in range(2):
        try:
            time.sleep(0.12)
            raw_data = kite.historical_data(token, f_dt, t_dt, tf, oi=oi)
            df_out = pd.DataFrame(raw_data)
            if not df_out.empty:
                df_out["dt_naive"] = pd.to_datetime(df_out["date"]).dt.tz_localize(None)
            return df_out
        except Exception as e:
            if "TokenException" in str(e) or "Incorrect `api_key` or `access_token`" in str(e):
                raise e
            time.sleep(0.5)
    return pd.DataFrame()

def get_signal_details(df, idx, spot, sd, opts, exp, f_dt, t_dt, tf, cache):
    c_dt = df.iloc[idx]["dt_naive"]
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    atm = round(spot / 50) * 50
    nifty_entry = round(spot, 1)

    if c_dt > e_dt or (e_dt - c_dt).days > 7:
        return f"BUY {int(atm)} {sd} (Nifty: ₹{nifty_entry})", "Past Expiry", "-", "-"

    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)
    oi_status = "N/A"
    ce_row = opts[(opts["instrument_type"] == "CE") & (opts["strike"] == atm)]
    pe_row = opts[(opts["instrument_type"] == "PE") & (opts["strike"] == atm)]
    
    if not ce_row.empty and not pe_row.empty:
        ctk, ptk = int(ce_row.iloc[0]["instrument_token"]), int(pe_row.iloc[0]["instrument_token"])
        if ctk not in cache:
            cache[ctk] = fetch_hist_safe(ctk, f_dt, t_dt, tf, oi=True)
        if ptk not in cache:
            cache[ptk] = fetch_hist_safe(ptk, f_dt, t_dt, tf, oi=True)
            
        cdf, pdf = cache[ctk], cache[ptk]
        if not cdf.empty and not pdf.empty:
            cmr = cdf.index[cdf["dt_naive"] == c_dt].tolist()
            pmr = pdf.index[pdf["dt_naive"] == c_dt].tolist()
            if cmr and pmr and cmr[0] >= 1 and pmr[0] >= 1:
                ce_chg = cdf.iloc[cmr[0]].get("oi", 0) - cdf.iloc[cmr[0]-1].get("oi", 0)
                pe_chg = pdf.iloc[pmr[0]].get("oi", 0) - pdf.iloc[pmr[0]-1].get("oi", 0)
                oi_status = f"PE{'↑' if pe_chg>0 else '↓'} CE{'↑' if ce_chg>0 else '↓'}" if sd == "CE" else f"CE{'↑' if ce_chg>0 else '↓'} PE{'↑' if pe_chg>0 else '↓'}"

    sel = opts[(opts["instrument_type"] == sd) & (opts["strike"] == atm)]
    if not sel.empty:
        tk = int(sel.iloc[0]["instrument_token"])
        if tk not in cache:
            cache[tk] = fetch_hist_safe(tk, f_dt, t_dt, tf, oi=True)
        odf = cache[tk]
        if not odf.empty:
            mr = odf.index[odf["dt_naive"] == c_dt].tolist()
            if mr:
                opt_p = odf.iloc[mr[0]]["close"]
                iv_v, d_v = calc_greeks(spot, atm, T, opt_p, sd)
                return f"BUY {int(atm)} {sd} @ ₹{opt_p}", oi_status, f"{iv_v}%", d_v

    return f"BUY {int(atm)} {sd} (Nifty: ₹{nifty_entry})", oi_status, "-", "-"

# --- SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ Live Market Settings")
tf = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
lookback_days = st.sidebar.slider("Scan Past Days", 5, 30, 15)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 30))
end_time = st.sidebar.time_input("End Time", dt_time(15, 00))
min_exp_pct = st.sidebar.slider("Min BW Expansion %", 1.0, 50.0, 3.0)
max_prev_bw = st.sidebar.slider("Max Squeeze Bandwidth", 0.001, 0.015, 0.0065, format="%.4f")
auto_refresh = st.sidebar.checkbox("🔄 Live Auto-Refresh (60 Sec)", value=False)

if st.sidebar.button("🚪 Force Logout"):
    cfg["ACCESS_TOKEN"] = ""
    save_config(cfg)
    st.session_state.access_token = None
    st.rerun()

def run_scanner():
    try:
        opts, exp_d, nifty_token = get_nfo_and_nifty(kite)
        live_q = kite.quote("NSE:NIFTY 50")
        live_spot = live_q["NSE:NIFTY 50"]["last_price"]
        
        t_dt = datetime.now()
        f_dt = t_dt - timedelta(days=lookback_days)
        df = fetch_hist_safe(nifty_token, f_dt, t_dt, tf, oi=False)
    except Exception as e:
        if "TokenException" in str(e) or "access_token" in str(e):
            st.error("⚠️ Session காலாவதியாகிவிட்டது. மீண்டும் Login செய்யவும்.")
            cfg["ACCESS_TOKEN"] = ""
            save_config(cfg)
            st.session_state.access_token = None
            st.rerun()
        else:
            st.warning(f"தற்காலிக நெட்வொர்க் தாமதம். மீண்டும் முயற்சிக்கவும். ({e})")
            return

    if df.empty or len(df) < 55:
        st.warning("போதுமான கேண்டில் தரவுகள் இன்னும் தயாராகவில்லை.")
        return

    df["BB_M"] = df["close"].rolling(20).mean()
    std = df["close"].rolling(20).std()
    df["BB_U"], df["BB_L"] = df["BB_M"] + 2 * std, df["BB_M"] - 2 * std
    df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
    df["EMA_50"] = df["close"].ewm(span=50, adjust=False).mean()

    # நேரடி சந்தை நேரமா எனச் சரிபார்த்தல்
    now_t = datetime.now().time()
    is_market_open = (datetime.now().weekday() < 5) and (dt_time(9, 15) <= now_t <= dt_time(15, 30))
    
    # சந்தை நடந்துகொண்டிருந்தால், கடைசி முழுமையடையாத கேண்டிலைத் தவிர்த்து முந்தைய கேண்டிலை எடுத்தல்
    last_closed_idx = len(df) - 2 if is_market_open else len(df) - 1
    last_c = df.iloc[last_closed_idx]

    c1, c2, c3 = st.columns(3)
    c1.metric("Nifty 50 Live Price", f"₹{live_spot}", f"Last Closed: ₹{last_c['close']}")
    c2.metric("Current BW (Closed Candle)", f"{round(last_c['BW'], 4)}", f"Threshold: {max_prev_bw}")
    c3.metric("Last Checked Time", datetime.now().strftime("%H:%M:%S"), "Market Open 🟢" if is_market_open else "Market Closed 🔴")

    raw, last_i = [], -999
    for i in range(52, last_closed_idx + 1):
        c_t = df.iloc[i]["dt_naive"].time()
        if (i - last_i) < 6 or c_t < st_time or c_t > end_time:
            continue
        c, p = df.iloc[i], df.iloc[i - 1]
        if pd.isna(p["BW"]) or p["BW"] == 0 or pd.isna(c["EMA_50"]):
            continue
        sqz = p["BW"] <= max_prev_bw
        exp = ((c["BW"] - p["BW"]) / p["BW"]) * 100
        is_green = c["close"] > c["open"]
        is_red = c["close"] < c["open"]
        ce = (c["close"] > c["BB_U"]) and (c["close"] > c["EMA_50"]) and is_green and sqz and (exp >= min_exp_pct)
        pe = (c["close"] < c["BB_L"]) and (c["close"] < c["EMA_50"]) and is_red and sqz and (exp >= min_exp_pct)
        if ce or pe:
            raw.append((i, "CE" if ce else "PE"))
            last_i = i

    cache, hist = {}, []
    # API வேகத்திற்காகக் கடைசி 25 சிக்னல்களை மட்டும் Option தரவுகளுடன் இணைத்தல்
    for i, sd in raw[-25:]:
