import json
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
st.title("📊 Custom Option Indicator (BB + Price Action + Change OI + Volume + Greeks)")

kite = KiteConnect(api_key=st.secrets.get("API_KEY", cfg.get("API_KEY")))
if "access_token" not in st.session_state: st.session_state.access_token = None
if "request_token" in st.query_params and st.session_state.access_token is None:
    try:
        st.session_state.access_token = kite.generate_session(
            st.query_params["request_token"], 
            api_secret=st.secrets.get("API_SECRET", cfg.get("API_SECRET"))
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

def check_oi_and_greeks(df, idx, spot, sd, opts, exp, f_dt, t_dt, cfg, cache):
    c_dt = df.iloc[idx]["dt_naive"]
    e_dt = datetime.combine(exp, datetime.strptime("15:30", "%H:%M").time())
    atm = round(spot / 50) * 50
    if c_dt > e_dt or (e_dt - c_dt).days > 7:
        return None

    T = max((e_dt - c_dt).total_seconds() / (365 * 86400), 0.001)
    oi_status, oi_ok = "N/A", True
    ce_row = opts[(opts["instrument_type"] == "CE") & (opts["strike"] == atm)]
    pe_row = opts[(opts["instrument_type"] == "PE") & (opts["strike"] == atm)]
    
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
        
        vol_price_ok = (opt_p > prev_opt_p) and (opt_vol > prev_opt_vol) if cfg.get("USE_VOL_FILTER", True) else True
        
        ivs = [calc_greeks(df.iloc[idx - o]["close"], r["strike"], T, odf.iloc[oi - o]["close"], sd) for o in range(3)]
        
        iv_ok = (ivs[0][0] > ivs[1][0] > ivs[2][0]) if cfg.get("USE_IV_FILTER", True) else True
        d_ok = (cfg.get("MIN_DELTA", 0.35) <= ivs[0][1] <= cfg.get("MAX_DELTA", 0.65)) if cfg.get("USE_DELTA_FILTER", True) else True
        theta_pct = (ivs[0][2] / opt_p * 100) if opt_p > 0 else 100
        t_ok = (theta_pct <= cfg.get("MAX_THETA_PCT", 14.5)) if cfg.get("USE_THETA_FILTER", True) else True
        final_oi_ok = oi_ok if cfg.get("USE_OI_FILTER", True) else True
        
        iv_str = f"{ivs[0][0]}% {'↑↑' if ivs[0][0] > ivs[1][0] > ivs[2][0] else ('↑' if ivs[0][0] > ivs[1][0] else '')}"
        vol_str = f"{fmt_num(opt_vol)} ({'↑' if opt_vol > prev_opt_vol else '↓'})"
        
        if iv_ok and d_ok and t_ok and final_oi_ok and vol_price_ok:
            return f"{int(r['strike'])} {sd} (₹{opt_p})", oi_status, vol_str, iv_str, ivs[0][1], f"{theta_pct:.1f}%"
    return None

# Sidebar Settings
st.sidebar.header("⚙️ Settings")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["3minute", "5minute", "15minute"], index=1)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 30))
end_time = st.sidebar.time_input("End Time", dt_time(15, 00))
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min BW Expansion %", 1.0, 50.0, 2.0)
max_prev_bw = st.sidebar.slider("Max Squeeze BandWidth", 0.001, 0.020, 0.0120, format="%.4f")

st.sidebar.subheader("🔍 Filters")
cfg["USE_PA_FILTER"] = st.sidebar.checkbox("Price Action & EMA 50 Filter", True)
cfg["USE_OI_FILTER"] = st.sidebar.checkbox("Change in OI Filter", True)
cfg["USE_VOL_FILTER"] = st.sidebar.checkbox("Option Volume & Price Rising", True)
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("3-Candle IV Rising Filter", True)
cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", True)
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, 0.35)
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, 0.65)
cfg["USE_THETA_FILTER"] = st.sidebar.checkbox("Theta Filter", True)
cfg["MAX_THETA_PCT"] = st.sidebar.slider("Max Theta %", 1.0, 30.0, 14.5)

if st.button("🔍 Scan Signals", type="primary"):
    with st.spinner("சிக்னல்கள் ஆய்வு செய்யப்படுகின்றன..."):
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
        st.metric("Nifty 50 Last Closed Price", f"₹{prev_c['close']:.2f}", f"Current BW: {prev_c['BW']:.4f}")

        raw_signals = []
        last_sig_idx = -999
        
        for i in range(50, len(df) - 1):
            if (i - last_sig_idx) < 5: continue
            c_time = df.iloc[i]["dt_naive"].time()
            if not (st_time <= c_time <= end_time): continue
            
            c, p = df.iloc[i], df.iloc[i - 1]
            sqz = p["BW"] <= max_prev_bw
            exp_pct = ((c["BW"] - p["BW"]) / p["BW"]) * 100 if p["BW"] > 0 else 0
            
            c_range = c["high"] - c["low"]
            body = abs(c["close"] - c["open"])
            strong_candle = (body / c_range) >= 0.5 if c_range > 0 else False
            
            pa_ce = (c["close"] > c["open"]) and strong_candle and (c["close"] > p["high"]) and (c["close"] > c["EMA_50"]) if cfg["USE_PA_FILTER"] else True
            pa_pe = (c["close"] < c["open"]) and strong_candle and (c["close"] < p["low"]) and (c["close"] < c["EMA_50"]) if cfg["USE_PA_FILTER"] else True
            
            ce_cond = (c["close"] > c["BB_U"]) and sqz and (exp_pct >= cfg["MIN_EXPANSION_PCT"]) and pa_ce
            pe_cond = (c["close"] < c["BB_L"]) and sqz and (exp_pct >= cfg["MIN_EXPANSION_PCT"]) and pa_pe
            
            if ce_cond or pe_cond:
                raw_signals.append((i, "CE" if ce_cond else "PE"))
                last_sig_idx = i

        opts, exp_d = get_nfo(kite)
        cache, results = {}, []
        
        for idx, sd in raw_signals[-15:]:
            res = check_oi_and_greeks(df, idx, df.iloc[idx]["close"], sd, opts, exp_d, f_dt, t_dt, cfg, cache)
            if res:
                strike_info, oi_st, vol_st, iv_st, delta_v, theta_st = res
                results.append({
                    "Time": df.iloc[idx]["dt_naive"].strftime("%d-%b %H:%M"),
                    "Signal": f"BUY {sd}",
                    "Nifty Spot": f"₹{df.iloc[idx]['close']:.2f}",
                    "Strike & Price": strike_info,
                    "Change in OI": oi_st,
                    "Opt Volume": vol_st,
                    "IV (3-Candle)": iv_st,
                    "Delta": delta_v,
                    "Theta %": theta_st
                })

        if results:
            st.success(f"✅ {len(results)} துல்லியமான சிக்னல்கள் கண்டறியப்பட்டுள்ளன!")
            st.dataframe(pd.DataFrame(results).iloc[::-1], use_container_width=True)
        else:
            st.warning("⚠️ தற்போதைய நிபந்தனைகளுக்கு உட்பட்ட சிக்னல்கள் எதுவும் இல்லை. தேவைப்பட்டால் Sidebar-ல் சில ஃபில்டர்களைத் தளர்த்தி (Uncheck) மீண்டும் முயற்சிக்கவும்.")
