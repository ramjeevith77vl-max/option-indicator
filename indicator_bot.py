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
st.set_page_config(page_title="All-In-One Indicator", layout="wide")
st.title("📊 Custom Option Indicator (BB Squeeze + Change OI + Greeks)")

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

def check_oi_greeks(df, idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache):
    c_dt = df.iloc[idx]["dt_naive"]
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    atm = round(spot / 50) * 50
    if c_dt > e_dt or (e_dt - c_dt).days > 7: return None
    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)
    oi_status, oi_ok = "N/A", True
    ce_r = opts[(opts["instrument_type"] == "CE") & (opts["strike"] == atm)]
    pe_r = opts[(opts["instrument_type"] == "PE") & (opts["strike"] == atm)]
    if not ce_r.empty and not pe_r.empty:
        ctk, ptk = int(ce_r.iloc[0]["instrument_token"]), int(pe_r.iloc[0]["instrument_token"])
        for tk in (ctk, ptk):
            if tk not in cache:
                tmp = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
                if not tmp.empty: tmp["dt_naive"] = pd.to_datetime(tmp["date"]).dt.tz_localize(None)
                cache[tk] = tmp
        cdf, pdf = cache[ctk], cache[ptk]
        if not cdf.empty and not pdf.empty:
            cmr, pmr = cdf.index[cdf["dt_naive"] == c_dt].tolist(), pdf.index[pdf["dt_naive"] == c_dt].tolist()
            if cmr and pmr and cmr[0] >= 1 and pmr[0] >= 1:
                ce_c = cdf.iloc[cmr[0]].get("oi", 0) - cdf.iloc[cmr[0]-1].get("oi", 0)
                pe_c = pdf.iloc[pmr[0]].get("oi", 0) - pdf.iloc[pmr[0]-1].get("oi", 0)
                if sd == "CE":
                    oi_ok = (pe_c > 0) and (ce_c < 0)
                    oi_status = f"PE{'↑' if pe_c>0 else '↓'}({fmt_num(pe_c)}) CE{'↑' if ce_c>0 else '↓'}({fmt_num(ce_c)})"
                else:
                    oi_ok = (ce_c > 0) and (pe_c < 0)
                    oi_status = f"CE{'↑' if ce_c>0 else '↓'}({fmt_num(ce_c)}) PE{'↑' if pe_c>0 else '↓'}({fmt_num(pe_c)})"

    sel = opts[(opts["instrument_type"] == sd) & (opts["strike"].isin([atm, atm-50, atm+50]))]
    for _, r in sel.iterrows():
        tk = int(r["instrument_token"])
        if tk not in cache:
            to = pd.DataFrame(kite.historical_data(tk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
            if not to.empty: to["dt_naive"] = pd.to_datetime(to["date"]).dt.tz_localize(None)
            cache[tk] = to
        odf = cache[tk]
        if odf.empty: continue
        mr = odf.index[odf["dt_naive"] == c_dt].tolist()
        if not mr or mr[0] < 2: continue
        oi = mr[0]
        opt_p = odf.iloc[oi]["close"]
        ivs = [calc_greeks(df.iloc[idx - o]["close"], r["strike"], T, odf.iloc[oi - o]["close"], sd) for o in range(3)]
        iv_ok = (ivs[0][0] > ivs[1][0]) if cfg.get("USE_IV_FILTER", True) else True
        d_ok = (cfg.get("MIN_DELTA", 0.35) <= ivs[0][1] <= cfg.get("MAX_DELTA", 0.65)) if cfg.get("USE_DELTA_FILTER", True) else True
        t_ok = ((ivs[0][2] / opt_p * 100) <= cfg.get("MAX_THETA_PCT", 14.5)) if (cfg.get("USE_THETA_FILTER", True) and opt_p > 0) else True
        f_oi = oi_ok if cfg.get("USE_OI_FILTER", True) else True
        iv_str = f"{ivs[0][0]}% {'↑' if ivs[0][0] > ivs[1][0] else ''}"
        if iv_ok and d_ok and t_ok and f_oi:
            return f"{int(r['strike'])} {sd} (₹{opt_p})", oi_status, iv_str, ivs[0][1]
    return None

st.sidebar.header("⚙️ Settings (BB + Change OI + Greeks)")
tf_l = ["3minute", "5minute", "15minute"]
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", tf_l, index=tf_l.index(cfg.get("TIMEFRAME", "5minute")) if cfg.get("TIMEFRAME", "5minute") in tf_l else 1)
st_t = st.sidebar.time_input("Start Time", dt_time.fromisoformat(cfg.get("START_TIME", "09:30:00")))
en_t = st.sidebar.time_input("End Time", dt_time.fromisoformat(cfg.get("END_TIME", "15:00:00")))
cfg["START_TIME"], cfg["END_TIME"] = st_t.strftime("%H:%M:%S"), en_t.strftime("%H:%M:%S")
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min BW Expansion %", 1.0, 50.0, float(cfg.get("MIN_EXPANSION_PCT", 2.0)))
cfg["MAX_PREV_BW"] = st.sidebar.slider("Max Squeeze BandWidth", 0.001, 0.020, float(cfg.get("MAX_PREV_BW", 0.0120)), format="%.4f")
cfg["USE_OI_FILTER"] = st.sidebar.checkbox("OI Confirmation Filter", cfg.get("USE_OI_FILTER", True))
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("IV Rising Filter", cfg.get("USE_IV_FILTER", True))
cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", cfg.get("USE_DELTA_FILTER", True))
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, float(cfg.get("MIN_DELTA", 0.35)))
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, float(cfg.get("MAX_DELTA", 0.65)))
cfg["USE_THETA_FILTER"] = st.sidebar.checkbox("Theta Filter", cfg.get("USE_THETA_FILTER", True))
cfg["MAX_THETA_PCT"] = st.sidebar.slider("Max Theta %", 1.0, 30.0, float(cfg.get("MAX_THETA_PCT", 14.5)))

if st.sidebar.button("💾 Save Settings", use_container_width=True):
    save_config(cfg)
    st.sidebar.success("✅ Settings சேமிக்கப்பட்டது!")

st.sidebar.divider()
auto_ref = st.sidebar.checkbox("🔄 Auto-Refresh", value=cfg.get("AUTO_REFRESH", False))
ref_sec = st.sidebar.number_input("Refresh Interval (Seconds)", 15, 300, int(cfg.get("REFRESH_SEC", 60)), 15)
cfg["AUTO_REFRESH"], cfg["REFRESH_SEC"] = auto_ref, ref_sec

if st.button("🔍 Scan 100% Accurate Signals", type="primary") or auto_ref:
    with st.spinner("சிக்னல்கள் ஆய்வு செய்யப்படுகின்றன..."):
        t_dt = datetime.now()
        f_dt = t_dt - timedelta(days=10)
        df = pd.DataFrame(kite.historical_data(256265, f_dt, t_dt, cfg["TIMEFRAME"]))
        if df.empty: st.error("Nifty 50 தரவுகள் கிடைக்கவில்லை."); st.stop()
        df["dt_naive"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df["BB_M"] = df["close"].rolling(20).mean()
        std = df["close"].rolling(20).std()
        df["BB_U"], df["BB_L"] = df["BB_M"] + 2 * std, df["BB_M"] - 2 * std
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        df["EMA_50"] = df["close"].ewm(span=50, adjust=False).mean()

        last_c, prev_c = df.iloc[-1], df.iloc[-2]
        c1, c2 = st.columns(2)
        c1.metric("Nifty 50 Last Closed Price", f"₹{prev_c['close']}", f"Current BW: {round(last_c['BW'], 4)}")
        c2.metric("Last Updated Time", datetime.now().strftime("%H:%M:%S"), "Auto-Refresh ON 🟢" if auto_ref else "Manual Mode")

        raw, last_i = [], -999
        for i in range(55, len(df)):
            c_t = df.iloc[i]["dt_naive"].time()
            if (i - last_i) < 6 or c_t < st_t or c_t > en_t: continue
            c, p = df.iloc[i], df.iloc[i - 1]
            if pd.isna(p["BW"]) or p["BW"] == 0: continue
            sqz = p["BW"] <= cfg["MAX_PREV_BW"]
            exp = ((c["BW"] - p["BW"]) / p["BW"]) * 100
            ce = (c["close"] > c["BB_U"]) and (c["close"] > c["EMA_50"]) and sqz and (exp >= cfg["MIN_EXPANSION_PCT"])
            pe = (c["close"] < c["BB_L"]) and (c["close"] < c["EMA_50"]) and sqz and (exp >= cfg["MIN_EXPANSION_PCT"])
            if ce or pe: raw.append((i, "CE" if ce else "PE")); last_i = i

        opts, exp_d = get_nfo(kite)
        cache, hist = {}, []
        for i, sd in raw:
            c = df.iloc[i]
            res = check_oi_greeks(df, i, c["close"], sd, opts, exp_d, f_dt, t_dt, cfg, cache)
            if res is not None:
                si, ois, ivs, ds = res
