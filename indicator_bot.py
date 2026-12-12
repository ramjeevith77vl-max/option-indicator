import json
from datetime import datetime, timedelta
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
st.title("📊 Custom Option Indicator (7-Day History + Greeks)")

api_key = st.secrets.get("API_KEY", cfg.get("API_KEY"))
api_secret = st.secrets.get("API_SECRET", cfg.get("API_SECRET"))

kite = KiteConnect(api_key=api_key)

if "access_token" not in st.session_state:
    st.session_state.access_token = None

query_params = st.query_params
if "request_token" in query_params and st.session_state.access_token is None:
    try:
        data = kite.generate_session(query_params["request_token"], api_secret=api_secret)
        st.session_state.access_token = data["access_token"]
        st.query_params.clear()
        st.success("✅ Zerodha லாகின் வெற்றிகரமாக முடிந்தது!")
    except Exception as e:
        st.error(f"லாகின் பிழை: {e}")

if not st.session_state.access_token:
    login_url = kite.login_url()
    st.warning("⚠️ தினமும் மார்க்கெட் தொடங்கும் முன் கீழே உள்ள பட்டனை அழுத்தி Zerodha-வில் லாகின் செய்யவும்.")
    st.link_button("🔐 Login with Zerodha Kite", login_url)
    st.stop()

kite.set_access_token(st.session_state.access_token)

@st.cache_data(ttl=3600)
def get_nfo_instruments(_kite):
    inst = pd.DataFrame(_kite.instruments("NFO"))
    nifty_opts = inst[inst["name"] == "NIFTY"].copy()
    nearest_exp = sorted(nifty_opts["expiry"].unique())[0]
    return nifty_opts[nifty_opts["expiry"] == nearest_exp], nearest_exp

def calc_greeks(S, K, T, market_price, opt_type="CE", r=0.10):
    if T <= 0 or market_price <= 0:
        return 0.0, 0.0, 0.0
    low, high = 0.01, 3.0
    for _ in range(40):
        mid = (low + high) / 2
        d1 = (np.log(S / K) + (r + 0.5 * mid**2) * T) / (mid * np.sqrt(T))
        d2 = d1 - mid * np.sqrt(T)
        if opt_type == "CE":
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        if price < market_price:
            low = mid
        else:
            high = mid
    iv = (low + high) / 2
    d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    if opt_type == "CE":
        delta = norm.cdf(d1)
        theta = (-(S * norm.pdf(d1) * iv) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365.0
    else:
        delta = norm.cdf(d1) - 1
        theta = (-(S * norm.pdf(d1) * iv) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365.0
    return round(iv * 100, 2), round(abs(delta), 3), round(abs(theta), 2)

def check_greeks_fast(df, candle_idx, spot, sig_dir, nifty_opts, nearest_exp, from_dt, to_dt, cfg, opt_cache):
    candle_dt = pd.to_datetime(df.iloc[candle_idx]["date"]).tz_localize(None)
    exp_dt = datetime.combine(nearest_exp, datetime.strptime("15:30", "%H:%M").time())
    
    if candle_dt > exp_dt or (exp_dt - candle_dt).days > 7:
        return "Expired Week", "-", "-", "-", "-"

    atm = round(spot / 50) * 50
    strikes = [atm, atm - 50, atm + 50]
    selected_opts = nifty_opts[(nifty_opts["instrument_type"] == sig_dir) & (nifty_opts["strike"].isin(strikes))]
    T = max((exp_dt - candle_dt).total_seconds() / (365 * 86400), 0.001)
    
    fallback_info = None
    for _, row in selected_opts.iterrows():
        token = row["instrument_token"]
        if token not in opt_cache:
            opt_cache[token] = pd.DataFrame(kite.historical_data(token, from_dt, to_dt, cfg["TIMEFRAME"]))
        opt_df = opt_cache[token]
        if opt_df.empty:
            continue
            
        target_date = df.iloc[candle_idx]["date"]
        match_rows = opt_df.index[opt_df["date"] == target_date].tolist()
        if not match_rows or match_rows[0] < 2:
            continue
            
        o_idx = match_rows[0]
        ivs = []
        for offset in [-2, -1, 0]:
            s_price = df.iloc[candle_idx + offset]["close"]
            o_price = opt_df.iloc[o_idx + offset]["close"]
            iv_val, d_val, t_val = calc_greeks(s_price, row["strike"], T, o_price, sig_dir)
            ivs.append((iv_val, d_val, t_val, o_price))
            
        iv_ok = (ivs[2][0] > ivs[1][0] > ivs[0][0]) and (ivs[2][0] >= ivs[1][0] * (1 + cfg["MIN_IV_GROWTH_PCT"]/100)) if cfg["USE_IV_FILTER"] else True
        delta_ok = (cfg["MIN_DELTA"] <= ivs[2][1] <= cfg["MAX_DELTA"]) if cfg["USE_DELTA_FILTER"] else True
        theta_pct = (ivs[2][2] / ivs[2][3]) * 100 if ivs[2][3] > 0 else 100
        theta_ok = (theta_pct <= cfg["MAX_THETA_PCT"]) if cfg["USE_THETA_FILTER"] else True
        
        if row["strike"] == atm:
            iv_trend = "↑" if ivs[2][0] > ivs[1][0] else "↓"
            fallback_info = (f"{int(atm)} {sig_dir} (₹{ivs[2][3]})", f"{ivs[2][0]}% {iv_trend}", f"{ivs[2][1]}", f"{theta_pct:.1f}%", "⚠️ Filter Partial")
            
        if iv_ok and delta_ok and theta_ok:
            return f"{int(row['strike'])} {sig_dir} (₹{ivs[2][3]})", f"{ivs[2][0]}% ↑", f"{ivs[2][1]}", f"{theta_pct:.1f}%", "✅ 100% Match"
            
    if fallback_info:
        return fallback_info
    return "No Option Data", "-", "-", "-", "-"

st.sidebar.header("⚙️ Live Settings")
tf_list = ["3minute", "5minute", "15minute"]
curr_tf = cfg.get("TIMEFRAME", "5minute")
tf_idx = tf_list.index(curr_tf) if curr_tf in tf_list else 1

cfg["TIMEFRAME"] = st.sidebar.selectbox("Timeframe", tf_list, index=tf_idx)
cfg["USE_BOLLINGER_SQUEEZE"] = st.sidebar.checkbox("Bollinger Squeeze", cfg["USE_BOLLINGER_SQUEEZE"])
cfg["BB_LENGTH"] = st.sidebar.number_input("BB Length", 5, 50, cfg["BB_LENGTH"])
cfg["BB_STD_DEV"] = st.sidebar.slider("BB Std Dev", 1.0, 3.0, float(cfg["BB_STD_DEV"]), 0.1)
cfg["MIN_EXPANSION_PCT"] = st.sidebar.slider("Min Expansion %", 1.0, 20.0, float(cfg["MIN_EXPANSION_PCT"]), 0.5)

cfg["USE_MACD"] = st.sidebar.checkbox("MACD Filter", cfg["USE_MACD"])
cfg["USE_IV_FILTER"] = st.sidebar.checkbox("3-Candle IV Filter", cfg["USE_IV_FILTER"])
cfg["USE_DELTA_FILTER"] = st.sidebar.checkbox("Delta Filter", cfg["USE_DELTA_FILTER"])
cfg["MIN_DELTA"] = st.sidebar.slider("Min Delta", 0.1, 0.9, float(cfg["MIN_DELTA"]), 0.05)
cfg["MAX_DELTA"] = st.sidebar.slider("Max Delta", 0.1, 0.9, float(cfg["MAX_DELTA"]), 0.05)
cfg["USE_THETA_FILTER"] = st.sidebar.checkbox("Theta Filter", cfg["USE_THETA_FILTER"])
cfg["MAX_THETA_PCT"] = st.sidebar.slider("Max Theta %", 1.0, 15.0, float(cfg["MAX_THETA_PCT"]), 0.5)

if st.sidebar.button("💾 Save Settings"):
    save_config(cfg)
    st.sidebar.success("சேமிக்கப்பட்டது!")

if st.button("🔍 Scan 7-Day Signals & Option Greeks", type="primary"):
    with st.spinner("கடந்த 7 நாட்களின் சிக்னல்கள் மற்றும் Greeks கணக்கிடப்படுகிறது..."):
        to_dt = datetime.now()
        from_dt = to_dt - timedelta(days=7)
        df = pd.DataFrame(kite.historical_data(256265, from_dt, to_dt, cfg["TIMEFRAME"]))
        
        df["BB_M"] = df["close"].rolling(window=cfg["BB_LENGTH"]).mean()
        std = df["close"].rolling(window=cfg["BB_LENGTH"]).std()
        df["BB_U"] = df["BB_M"] + (std * cfg["BB_STD_DEV"])
        df["BB_L"] = df["BB_M"] - (std * cfg["BB_STD_DEV"])
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        
        ema_fast = df["close"].ewm(span=cfg["MACD_FAST"], adjust=False).mean()
        ema_slow = df["close"].ewm(span=cfg["MACD_SLOW"], adjust=False).mean()
        df["MACD"] = ema_fast - ema_slow
        df["SIG"] = df["MACD"].ewm(span=cfg["MACD_SIGNAL"], adjust=False).mean()
        df["HIST"] = df["MACD"] - df["SIG"]
        
        lookback = cfg["SQUEEZE_LOOKBACK"]
        raw_signals = []
        
        for i in range(lookback + 3, len(df) - 1):
            c_row = df.iloc[i]
            p_row = df.iloc[i - 1]
            min_bw = df["BW"].iloc[i - lookback - 1 : i - 1].min()
            is_sqz = p_row["BW"] <= min_bw * 1.05
            exp_pct = ((c_row["BW"] - p_row["BW"]) / p_row["BW"]) * 100
            
            bb_ce = (c_row["close"] > c_row["BB_U"] and is_sqz and exp_pct >= cfg["MIN_EXPANSION_PCT"]) if cfg["USE_BOLLINGER_SQUEEZE"] else True
            bb_pe = (c_row["close"] < c_row["BB_L"] and is_sqz and exp_pct >= cfg["MIN_EXPANSION_PCT"]) if cfg["USE_BOLLINGER_SQUEEZE"] else True
            macd_ce = (c_row["MACD"] > c_row["SIG"] and c_row["HIST"] > p_row["HIST"]) if cfg["USE_MACD"] else True
            macd_pe = (c_row["MACD"] < c_row["SIG"] and c_row["HIST"] < p_row["HIST"]) if cfg["USE_MACD"] else True
            
            sig_code = "CE" if (bb_ce and macd_ce) else ("PE" if (bb_pe and macd_pe) else None)
            if sig_code:
                raw_signals.append((i, sig_code))

        nifty_opts, nearest_exp = get_nfo_instruments(kite)
        opt_cache = {}
        history_signals = []
        
        total_sigs = len(raw_signals)
        for idx_pos, (i, sig_code) in enumerate(raw_signals):
            c_row = df.iloc[i]
            if idx_pos >= total_sigs - 8:
                strike_info, iv_str, delta_str, theta_str, status_str = check_greeks_fast(
                    df, i, c_row["close"], sig_code, nifty_opts, nearest_exp, from_dt, to_dt, cfg, opt_cache
                )
            else:
                strike_info, iv_str, delta_str, theta_str, status_str = "Older", "-", "-", "-", "Chart Only"
                
            history_signals.append({
                "Date & Time": pd.to_datetime(c_row["date"]).strftime("%d-%b %H:%M"),
                "Signal": f"BUY {sig_code}",
                "Nifty": f"₹{c_row['close']:.2f}",
                "Strike & Price": strike_info,
                "IV": iv_str,
                "Delta": delta_str,
                "Theta": theta_str,
