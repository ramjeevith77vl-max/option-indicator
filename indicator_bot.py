import json
import requests
from streamlit_autorefresh import st_autorefresh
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
st.title("📊 Custom Option Indicator (100% Filtered: BB + Change OI + Greeks)")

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
        if "live_oi" not in st.session_state: st.session_state.live_oi = {}
        try:
            q = kite.quote([f"NFO:{ce_row.iloc[0]['tradingsymbol']}", f"NFO:{pe_row.iloc[0]['tradingsymbol']}"])
            cn = q.get(f"NFO:{ce_row.iloc[0]['tradingsymbol']}", {}).get("oi", 0)
            pn = q.get(f"NFO:{pe_row.iloc[0]['tradingsymbol']}", {}).get("oi", 0)
            pc, pp = st.session_state.live_oi.get(ctk), st.session_state.live_oi.get(ptk)
            if cn > 0: st.session_state.live_oi[ctk] = cn
            if pn > 0: st.session_state.live_oi[ptk] = pn
            if (t_dt - c_dt).total_seconds() <= 600 and pc and pp and (cn != pc or pn != pp):
                ce_chg, pe_chg = cn - pc, pn - pp
                oi_ok = (pe_chg > 0 and ce_chg < 0) if sd == "CE" else (ce_chg > 0 and pe_chg < 0)
                oi_status = f"PE{'↑' if pe_chg>0 else '↓'}({fmt_num(pe_chg)}) CE{'↑' if ce_chg>0 else '↓'}({fmt_num(ce_chg)})" if sd == "CE" else f"CE{'↑' if ce_chg>0 else '↓'}({fmt_num(ce_chg)}) PE{'↑' if pe_chg>0 else '↓'}({fmt_num(pe_chg)})"
            else:
                raise ValueError("Use historical")
        except Exception:
            if ctk not in cache:
                tmp_c = pd.DataFrame(kite.historical_data(ctk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
                if not tmp_c.empty: tmp_c["dt_naive"] = pd.to_datetime(tmp_c["date"]).dt.tz_localize(None)
                cache[ctk] = tmp_c
            if ptk not in cache:
                tmp_p = pd.DataFrame(kite.historical_data(ptk, f_dt, t_dt, cfg["TIMEFRAME"], oi=True))
                if not tmp_p.empty: tmp_p["dt_naive"] = pd.to_datetime(tmp_p["date"]).dt.tz_localize(None)
                cache[ptk] = tmp_p
            cdf, pdf = cache[ctk], cache[ptk]
            if not cdf.empty and not pdf.empty:
                cmr, pmr = cdf.index[cdf["dt_naive"] == c_dt].tolist(), pdf.index[pdf["dt_naive"] == c_dt].tolist()
                if cmr and pmr and cmr[0] >= 1 and pmr[0] >= 1:
                    ce_chg = cdf.iloc[cmr[0]].get("oi", 0) - cdf.iloc[cmr[0]-1].get("oi", 0)
                    pe_chg = pdf.iloc[pmr[0]].get("oi", 0) - pdf.iloc[pmr[0]-1].get("oi", 0)
                    oi_ok = (pe_chg > 0 and ce_chg < 0) if sd == "CE" else (ce_chg > 0 and pe_chg < 0)
                    oi_status = f"PE{'↑' if pe_chg>0 else '↓'}({fmt_num(pe_chg)}) CE{'↑' if ce_chg>0 else '↓'}({fmt_num(ce_chg)})" if sd == "CE" else f"CE{'↑' if ce_chg>0 else '↓'}({fmt_num(ce_chg)}) PE{'↑' if pe_chg>0 else '↓'}({fmt_num(pe_chg)})"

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
        # o=0 என்பது தற்போதைய கேண்டில், o=1 என்பது முந்தைய கேண்டில்
        ivs = [calc_greeks(df.iloc[idx - o]["close"], r["strike"], T, odf.iloc[oi - o]["close"], sd) for o in range(3)]
        
        # IV பிழை திருத்தப்பட்டது: தற்போதைய IV (ivs[0]) > முந்தைய IV (ivs[1])
        iv_ok = (ivs[0][0] > ivs[1][0]) if cfg.get("USE_IV_FILTER", True) else True
        d_ok = (cfg.get("MIN_DELTA", 0.35) <= ivs[0][1] <= cfg.get("MAX_DELTA", 0.65)) if cfg.get("USE_DELTA_FILTER", True) else True
        theta_pct = (ivs[0][2] / opt_p * 100) if opt_p > 0 else 100
        t_ok = (theta_pct <= cfg.get("MAX_THETA_PCT", 14.5)) if cfg.get("USE_THETA_FILTER", True) else True
        final_oi_ok = oi_ok if cfg.get("USE_OI_FILTER", True) else True
        iv_str = f"{ivs[0][0]}% {'↑' if ivs[0][0] > ivs[1][0] else ''}"
        
        if iv_ok and d_ok and t_ok and final_oi_ok:
            return f"{int(r['strike'])} {sd} (₹{opt_p})", oi_status, iv_str, ivs[0][1]
    return None

st.sidebar.header("⚙️ Settings (BB + Change OI + Greeks)")
cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", ["1minute", "5minute", "15minute"], index=1)
st_time = st.sidebar.time_input("Start Time", dt_time(9, 30))
end_time = st.sidebar.time_input("End Time", dt_time(15, 00))
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min BW Expansion %", 1.0, 50.0, 2.0)
max_prev_bw = st.sidebar.slider("Max Squeeze BandWidth", 0.001, 0.020, 0.0120, format="%.4f")
cfg["USE_OI_FILTER"] = st.sidebar.checkbox("OI Confirmation Filter", True)
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("IV Rising Filter", True)
cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", True)
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, 0.35)
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, 0.65)
cfg["USE_THETA_FILTER"] = st.sidebar.checkbox("Theta Filter", True)
cfg["MAX_THETA_PCT"] = st.sidebar.slider("Max Theta %", 1.0, 30.0, 14.5)
auto_scan = st.sidebar.checkbox("🔄 Auto-Scan (Every 5 Mins)", value=True)
if auto_scan:
    st_autorefresh(interval=300000, key="nifty_auto_scan")
if st.button("🔍 Scan 100% Accurate Signals", type="primary") or auto_scan:
    with st.spinner("100% நிபந்தனைகளுக்கு உட்பட்ட சிக்னல்கள் வடிகட்டப்படுகின்றன..."):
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

        last_c, prev_c = df.iloc[-1], df.iloc[-2]
        st.metric("Nifty 50 Last Closed Price", f"₹{prev_c['close']}", f"Current BW: {round(last_c['BW'], 4)}")

        raw, last_i = [], -999
        for i in range(55, len(df)):
            c_t = df.iloc[i]["dt_naive"].time()
            if (i - last_i) < 6 or c_t < st_time or c_t > end_time: continue
            c, p = df.iloc[i], df.iloc[i - 1]
            if pd.isna(p["BW"]) or p["BW"] == 0: continue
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
            res = check_oi_and_greeks(df, i, c["close"], sd, opts, exp_d, f_dt, t_dt, cfg, cache)
            if res is not None:
                si, ois, ivs, ds = res
                hist.append({"Time": c["dt_naive"].strftime("%d-%b %H:%M"), "Strike": si, "Change OI": ois, "IV": ivs, "Delta": ds})

        if hist:
            st.subheader(f"✅ 100% நிபந்தனை பொருந்தும் சிக்னல்கள் (மொத்தம்: {len(hist)})")
            st.dataframe(pd.DataFrame(hist).iloc[::-1], use_container_width=True)
            if "sent_sigs" not in st.session_state: st.session_state.sent_sigs = set()
            tg_tk, tg_id = st.secrets.get("TG_TOKEN", cfg.get("TG_TOKEN")), st.secrets.get("TG_CHAT_ID", cfg.get("TG_CHAT_ID"))
            for row in hist:
                sig_key = f"{row['Time']}_{row['Strike']}"
                if sig_key not in st.session_state.sent_sigs and row['Time'].startswith(t_dt.strftime("%d-%b")) and tg_tk and tg_id:
                    msg = f"🚨 NIFTY Option Alert!\n⏰ Time: {row['Time']}\n🎯 Strike: {row['Strike']}\n📊 OI: {row['Change OI']}\n📈 IV: {row['IV']} | Delta: {row['Delta']}"
                    requests.post("https://" + f"api.telegram.org/bot{tg_tk}/sendMessage", json={"chat_id": tg_id, "text": msg})
                    st.session_state.sent_sigs.add(sig_key)
        else:
            st.info("தற்போது அனைத்து நிபந்தனைகளையும் பூர்த்தி செய்யும் சிக்னல்கள் எதுவும் இல்லை.")
