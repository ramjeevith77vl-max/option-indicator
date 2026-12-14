import json
from datetime import datetime, timedelta, time as dt_time
import numpy as np, pandas as pd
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
st.title("📊 Custom Option Indicator (BB + Price Action + Change OI + Greeks)")
kite = KiteConnect(api_key=st.secrets.get("API_KEY", cfg.get("API_KEY")))
if "access_token" not in st.session_state:
    st.session_state.access_token = None
if "request_token" in st.query_params and st.session_state.access_token is None:
    try:
        st.session_state.access_token = kite.generate_session(
            st.query_params["request_token"],
            api_secret=st.secrets.get("API_SECRET", cfg.get("API_SECRET")),
        )["access_token"]
        st.query_params.clear()
    except Exception as e:
        st.error(f"Login Error: {e}")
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
    if abs(val) >= 1000:
        return f"{val/1000:+.1f}K"
    return f"{int(val):+d}"

def check_oi_and_greeks(df, idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache):
    c_dt = df.iloc[idx]["dt_naive"]
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    atm = round(spot / 50) * 50
    if c_dt > e_dt:
        return None
    oi_status, oi_ok = "N/A", True
    ce_row = opts[(opts["instrument_type"] == "CE") & (opts["strike"] == atm)]
    pe_row = opts[(opts["instrument_type"] == "PE") & (opts["strike"] == atm)]
    if not ce_row.empty and not pe_row.empty:
        ctk, ptk = int(ce_row.iloc[0]["instrument_token"]), int(pe_row.iloc[0]["instrument_token"])
        for tk in [ctk, ptk]:
            if tk not in cache:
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
                if sd == "CE":
                    oi_ok = (pe_chg > 0) and (ce_chg < 0)
                    oi_status = f"PE{'↑' if pe_chg > 0 else '↓'}({fmt_num(pe_chg)}) CE{'↑' if ce_chg > 0 else '↓'}({fmt_num(ce_chg)})"
                else:
                    oi_ok = (ce_chg > 0) and (pe_chg < 0)
                    oi_status = f"CE{'↑' if ce_chg > 0 else '↓'}({fmt_num(ce_chg)}) PE{'↑' if pe_chg > 0 else '↓'}({fmt_num(pe_chg)})"
    sel = opts[(opts["instrument_type"] == sd) & (opts["strike"].isin([atm, atm - 50, atm + 50]))]
    for _, r in sel.iterrows():
        tk = int(r["instrument_token"])
        if tk not in cache:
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
        ivs = [calc_greeks(df.iloc[idx - o]["close"], r["strike"], max((e_dt - df.iloc[idx - o]["dt_naive"]).total_seconds() / (365 * 86400), 0.001), odf.iloc[oi - o]["close"], sd) for o in range(3)]
        iv_ok = (ivs[0][0] > ivs[1][0] > ivs[2][0]) if cfg.get("USE_IV_FILTER", True) else True
        d_ok = (cfg.get("MIN_DELTA", 0.35) <= ivs[0][1] <= cfg.get("MAX_DELTA", 0.65)) if cfg.get("USE_DELTA_FILTER", True) else True
        theta_pct = (ivs[0][2] / opt_p * 100) if opt_p > 0 else 100
        t_ok = (theta_pct <= cfg.get("MAX_THETA_PCT", 14.5)) if cfg.get("USE_THETA_FILTER", True) else True
        final_oi_ok = oi_ok if cfg.get("USE_OI_FILTER", True) else True
        iv_str = f"{ivs[0][0]}% {'↑↑' if ivs[0][0] > ivs[1][0] > ivs[2][0] else ('↑' if ivs[0][0] > ivs[1][0] else '')}"
        if iv_ok and d_ok and t_ok and final_oi_ok:
            return f"{int(r['strike'])} {sd} (₹{opt_p})", oi_status, iv_str, ivs[0][1], f"{theta_pct:.1f}%"
    return None

st.sidebar.header("⚙️ Settings")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
lookback_days = st.sidebar.slider("Lookback Days", 1, 15, 10)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 30))
end_time = st.sidebar.time_input("End Time", dt_time(15, 0))
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min BW Expansion %", 1.0, 50.0, 2.0)
max_prev_bw = st.sidebar.slider("Max Squeeze BandWidth", 0.001, 0.020, 0.0120, format="%.4f")
st.sidebar.subheader("🔍 Filters")
cfg["USE_PA_FILTER"] = st.sidebar.checkbox("Price Action & EMA 50 Filter", True)
cfg["USE_OI_FILTER"] = st.sidebar.checkbox("Change in OI Filter", True)
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("3-Candle IV Rising Filter", True)
cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", True)
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, 0.35)
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, 0.65)
cfg["USE_THETA_FILTER"] = st.sidebar.checkbox("Theta Filter", True)
cfg["MAX_THETA_PCT"] = st.sidebar.slider("Max Theta %", 1.0, 30.0, 14.5)

if st.button("🔍 Scan Signals", type="primary"):
    with st.spinner("சிக்னல்கள் ஆய்வு செய்யப்படுகின்றன..."):
        t_dt = datetime.now()
        f_dt = t_dt - timedelta(days=lookback_days)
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
        if len(df) < 55:
            st.warning("EMA 50 மற்றும் BB கணக்கிட போதுமான கேண்டில்கள் இல்லை. Lookback Days-ஐ அதிகரிக்கவும்.")
            st.stop()
        st.metric("Nifty 50 Last Closed Price", f"₹{df.iloc[-2]['close']:.2f}", f"Current BW: {df.iloc[-2]['BW']:.4f}")
        opts, exp_d = get_nfo(kite)
        cache, signals, bb_hits, last_sig_idx = {}, [], 0, -999
        for i in range(50, len(df) - 1):
            c, p = df.iloc[i], df.iloc[i - 1]
            c_time = c["dt_naive"].time()
            if (i - last_sig_idx) < 6 or c_time < st_time or c_time > end_time or pd.isna(p["BW"]) or p["BW"] <= 0:
                continue
            exp_pct = ((c["BW"] - p["BW"]) / p["BW"]) * 100
            if not (p["BW"] <= max_prev_bw and exp_pct >= cfg["MIN_EXPANSION_PCT"]):
                continue
            ce_bb, pe_bb = c["close"] > c["BB_U"], c["close"] < c["BB_L"]
            if not (ce_bb or pe_bb):
                continue
            sd = "CE" if ce_bb else "PE"
            if cfg["USE_PA_FILTER"] and not ((c["close"] > c["open"] and c["close"] > c["EMA_50"]) if sd == "CE" else (c["close"] < c["open"] and c["close"] < c["EMA_50"])):
                continue
            bb_hits += 1
            res = check_oi_and_greeks(df, i, c["close"], sd, opts, exp_d, f_dt, t_dt, cfg, cache)
            if res:
                strike_info, oi_status, iv_str, delta_val, theta_str = res
                signals.append({"Time": c["dt_naive"].strftime("%d-%b %H:%M"), "Signal": f"BUY {sd}", "Nifty Spot": f"₹{c['close']:.2f}", "BW Exp %": f"{exp_pct:.1f}%", "Strike": strike_info, "Change in OI": oi_status, "IV": iv_str, "Delta": delta_val, "Theta %": theta_str})
                last_sig_idx = i
        st.caption(f"Debug: BB + PA hits = {bb_hits} | Final filtered signals = {len(signals)} | Expiry = {exp_d}")
        if signals:
            st.dataframe(pd.DataFrame(signals).iloc[::-1], use_container_width=True)
