import json, time
from datetime import datetime, timedelta, time as dt_time
import numpy as np, pandas as pd
from scipy.stats import norm
from kiteconnect import KiteConnect
import streamlit as st

def load_config():
    try:
        with open("config.json", "r") as f: return json.load(f)
    except Exception: return {}

def save_config(new_cfg):
    try:
        with open("config.json", "w") as f: json.dump(new_cfg, f, indent=2)
    except Exception: pass

cfg = load_config()
st.set_page_config(page_title="Live Option Buying Scanner", layout="wide")
st.title("📊 Custom Option Buying Indicator (BB Squeeze + OI + Greeks)")

api_key = st.secrets.get("API_KEY", cfg.get("API_KEY"))
api_secret = st.secrets.get("API_SECRET", cfg.get("API_SECRET"))
if not api_key or not api_secret:
    st.error("⚠️ API_KEY மற்றும் API_SECRET விவரங்களை Streamlit Secrets-ல் சேர்க்கவும்.")
    st.stop()

kite = KiteConnect(api_key=api_key)
if "request_token" in st.query_params:
    try:
        data = kite.generate_session(st.query_params["request_token"], api_secret=api_secret)
        cfg["ACCESS_TOKEN"], cfg["TOKEN_DATE"] = data["access_token"], datetime.now().strftime("%Y-%m-%d")
        save_config(cfg)
        st.session_state.access_token = data["access_token"]
        st.query_params.clear()
        st.rerun()
    except Exception as e:
        st.error(f"உள்நுழைவு பிழை: {e}")

if not st.session_state.get("access_token"):
    if cfg.get("ACCESS_TOKEN") and cfg.get("TOKEN_DATE") == datetime.now().strftime("%Y-%m-%d"):
        st.session_state.access_token = cfg["ACCESS_TOKEN"]
    else:
        st.link_button("🔐 Login with Zerodha Kite", kite.login_url())
        st.stop()

kite.set_access_token(st.session_state.access_token)

@st.cache_data(ttl=1800)
def get_nfo_and_nifty(_kite):
    inst = pd.DataFrame(_kite.instruments("NFO"))
    opts = inst[(inst["name"] == "NIFTY") & (inst["instrument_type"].isin(["CE", "PE"]))].copy()
    opts["expiry_date"] = pd.to_datetime(opts["expiry"]).dt.date
    today = datetime.now().date()
    valid = sorted(opts[opts["expiry_date"] >= today]["expiry_date"].unique())
    exp = valid[0] if valid else sorted(opts["expiry_date"].unique())[-1]
    nq = _kite.quote("NSE:NIFTY 50")
    return opts[opts["expiry_date"] == exp], exp, nq["NSE:NIFTY 50"]["instrument_token"]

def calc_greeks(S, K, T, rp, ot="CE", r=0.10):
    try:
        if T <= 0 or rp <= 0 or S <= 0 or K <= 0: return 0.0, 0.0, 0.0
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
    except Exception: return 0.0, 0.0, 0.0

def fetch_hist_safe(token, f_dt, t_dt, tf, oi=False):
    for _ in range(2):
        try:
            time.sleep(0.12)
            df_out = pd.DataFrame(kite.historical_data(token, f_dt, t_dt, tf, oi=oi))
            if not df_out.empty: df_out["dt_naive"] = pd.to_datetime(df_out["date"]).dt.tz_localize(None)
            return df_out
        except Exception as e:
            if "TokenException" in str(e) or "access_token" in str(e): raise e
            time.sleep(0.5)
    return pd.DataFrame()

def get_signal_details(df, idx, spot, sd, opts, exp, f_dt, t_dt, tf, flt, cache):
    c_dt = df.iloc[idx]["dt_naive"]
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    atm, nifty_entry = round(spot / 50) * 50, round(spot, 1)
    if c_dt > e_dt or (e_dt - c_dt).days > 7:
        return f"BUY {int(atm)} {sd} (Nifty: ₹{nifty_entry})", "Past Expiry", "-", "-"

    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)
    oi_status, oi_ok = "N/A", True
    ce_row = opts[(opts["instrument_type"] == "CE") & (opts["strike"] == atm)]
    pe_row = opts[(opts["instrument_type"] == "PE") & (opts["strike"] == atm)]
    if not ce_row.empty and not pe_row.empty:
        ctk, ptk = int(ce_row.iloc[0]["instrument_token"]), int(pe_row.iloc[0]["instrument_token"])
        if ctk not in cache: cache[ctk] = fetch_hist_safe(ctk, f_dt, t_dt, tf, oi=True)
        if ptk not in cache: cache[ptk] = fetch_hist_safe(ptk, f_dt, t_dt, tf, oi=True)
        cdf, pdf = cache[ctk], cache[ptk]
        if not cdf.empty and not pdf.empty:
            cmr, pmr = cdf.index[cdf["dt_naive"] == c_dt].tolist(), pdf.index[pdf["dt_naive"] == c_dt].tolist()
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
        tk = int(r["instrument_token"])
        if tk not in cache: cache[tk] = fetch_hist_safe(tk, f_dt, t_dt, tf, oi=True)
        odf = cache[tk]
        if odf.empty: continue
        mr = odf.index[odf["dt_naive"] == c_dt].tolist()
        if not mr or mr[0] < 2: continue
        oi = mr[0]
        opt_p = odf.iloc[oi]["close"]
        ivs = [calc_greeks(df.iloc[idx - o]["close"], r["strike"], T, odf.iloc[oi - o]["close"], sd) for o in range(3)]
        iv_ok = (ivs[2][0] > ivs[1][0] > ivs[0][0]) if flt["use_iv"] else True
        d_ok = (flt["min_d"] <= ivs[2][1] <= flt["max_d"]) if flt["use_d"] else True
        theta_pct = (ivs[2][2] / opt_p * 100) if opt_p > 0 else 100
        t_ok = (theta_pct <= flt["max_t"]) if flt["use_t"] else True
        f_oi_ok = oi_ok if flt["use_oi"] else True
        iv_str = f"{ivs[2][0]}% {'↑' if ivs[2][0] > ivs[1][0] else ''}"
        if r["strike"] == atm:
            fb = (f"BUY {int(atm)} {sd} @ ₹{opt_p}", oi_status, iv_str, ivs[2][1])
        if iv_ok and d_ok and t_ok and f_oi_ok:
            return f"BUY {int(r['strike'])} {sd} @ ₹{opt_p}", oi_status, iv_str, ivs[2][1]
    return fb if fb else (f"BUY {int(atm)} {sd} (Nifty: ₹{nifty_entry})", oi_status, "-", "-")

# --- SIDEBAR SETTINGS (படத்தில் உள்ளது போல அனைத்து வசதிகளும்) ---
st.sidebar.header("⚙️ Settings (BB + OI + Greeks)")
tf = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 50))
end_time = st.sidebar.time_input("End Time", dt_time(14, 45))
min_exp_pct = st.sidebar.slider("Min BW Expansion %", 1.0, 50.0, 5.0)
max_prev_bw = st.sidebar.slider("Max Squeeze BandWidth", 0.001, 0.015, 0.0035, format="%.4f")

flt = {
    "use_oi": st.sidebar.checkbox("OI Confirmation Filter", value=True),
    "use_iv": st.sidebar.checkbox("3-Candle IV", value=True),
    "use_d": st.sidebar.checkbox("Delta Filter", value=True),
    "min_d": st.sidebar.slider("Min Delta", 0.10, 0.90, 0.45),
    "max_d": st.sidebar.slider("Max Delta", 0.10, 0.90, 0.65),
    "use_t": st.sidebar.checkbox("Theta Filter", value=True),
    "max_t": st.sidebar.slider("Max Theta %", 1.0, 30.0, 14.50)
}
lookback_days = st.sidebar.slider("Scan Past Days", 5, 30, 15)
auto_refresh = st.sidebar.checkbox("🔄 Live Auto-Refresh (60 Sec)", value=False)

if st.sidebar.button("🚪 Force Logout"):
    cfg["ACCESS_TOKEN"] = ""
    save_config(cfg)
    st.session_state.access_token = None
    st.rerun()

def run_scanner():
    try:
        opts, exp_d, nifty_token = get_nfo_and_nifty(kite)
        live_spot = kite.quote("NSE:NIFTY 50")["NSE:NIFTY 50"]["last_price"]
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
        st.warning(f"தற்காலிக நெட்வொர்க் தாமதம்: {e}")
        return

    if df.empty or len(df) < 55:
        st.warning("போதுமான கேண்டில் தரவுகள் இல்லை.")
        return

    df["BB_M"] = df["close"].rolling(20).mean()
    std = df["close"].rolling(20).std()
    df["BB_U"], df["BB_L"] = df["BB_M"] + 2 * std, df["BB_M"] - 2 * std
    df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
    df["EMA_50"] = df["close"].ewm(span=50, adjust=False).mean()

    now_t = datetime.now().time()
    is_open = (datetime.now().weekday() < 5) and (dt_time(9, 15) <= now_t <= dt_time(15, 30))
    last_idx = len(df) - 2 if is_open else len(df) - 1
    last_c = df.iloc[last_idx]

    c1, c2, c3 = st.columns(3)
    c1.metric("Nifty 50 Last Closed Price", f"₹{last_c['close']}", f"Live: ₹{live_spot}")
    c2.metric("Current BW", f"{round(last_c['BW'], 4)}", f"Threshold: {max_prev_bw}")
    c3.metric("Checked Time", datetime.now().strftime("%H:%M:%S"), "Market Open 🟢" if is_open else "Market Closed 🔴")

    raw, last_i = [], -999
    for i in range(52, last_idx + 1):
        c_t = df.iloc[i]["dt_naive"].time()
