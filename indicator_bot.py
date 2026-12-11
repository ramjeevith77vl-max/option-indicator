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
st.title("📊 Custom 5-Min Option Indicator (Live + History)")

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

def calc_greeks(S, K, T, market_price, opt_type="CE", r=0.10):
    if T <= 0 or market_price <= 0:
        return 0.0, 0.0, 0.0
    low, high = 0.01, 3.0
    for _ in range(50):
        mid = (low + high) / 2
        d1 = (np.log(S / K) + (r + 0.5 * mid**2) * T) / (mid * np.sqrt(T))
        d2 = d1 - mid * np.sqrt(T)
        price = (S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)) if opt_type == "CE" else (K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))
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

if st.button("🔍 Scan Live Signal & Past History", type="primary"):
    with st.spinner("மார்க்கெட் டேட்டா மற்றும் வரலாறு ஆய்வு செய்யப்படுகிறது..."):
        to_dt = datetime.now()
        from_dt = to_dt - timedelta(days=5)
        df = pd.DataFrame(kite.historical_data(256265, from_dt, to_dt, cfg["TIMEFRAME"]))
        
        # Bollinger Bands & BandWidth நேரடிக் கணக்கீடு
        df["BB_M"] = df["close"].rolling(window=cfg["BB_LENGTH"]).mean()
        std = df["close"].rolling(window=cfg["BB_LENGTH"]).std()
        df["BB_U"] = df["BB_M"] + (std * cfg["BB_STD_DEV"])
        df["BB_L"] = df["BB_M"] - (std * cfg["BB_STD_DEV"])
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        
        # MACD நேரடிக் கணக்கீடு
        ema_fast = df["close"].ewm(span=cfg["MACD_FAST"], adjust=False).mean()
        ema_slow = df["close"].ewm(span=cfg["MACD_SLOW"], adjust=False).mean()
        df["MACD"] = ema_fast - ema_slow
        df["SIG"] = df["MACD"].ewm(span=cfg["MACD_SIGNAL"], adjust=False).mean()
        df["HIST"] = df["MACD"] - df["SIG"]
        
        lookback = cfg["SQUEEZE_LOOKBACK"]
        history_signals = []
        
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
            
            sig_dir = "BUY CALL (CE)" if (bb_ce and macd_ce) else ("BUY PUT (PE)" if (bb_pe and macd_pe) else None)
            if sig_dir:
                history_signals.append({
                    "Date & Time": pd.to_datetime(c_row["date"]).strftime("%d-%b %H:%M"),
                    "Signal": sig_dir,
                    "Nifty Price": f"₹{c_row['close']:.2f}",
                    "BW Expansion": f"{exp_pct:.1f}%"
                })

        curr, prev = df.iloc[-2], df.iloc[-3]
        curr_exp = ((curr["BW"] - prev["BW"]) / prev["BW"]) * 100
        spot = curr["close"]
        st.metric("Nifty 50 Last Closed Price", f"₹{spot:.2f}", f"BandWidth Expansion: {curr_exp:.2f}%")
        
        last_candle_time = pd.to_datetime(curr["date"]).strftime("%d-%b %H:%M")
        live_sig = None
        if history_signals and history_signals[-1]["Date & Time"] == last_candle_time:
            live_sig = "CE" if "CE" in history_signals[-1]["Signal"] else "PE"

        if not live_sig:
            st.warning("⏳ தற்போதைய கேண்டிலில் புதிய சிக்னல் இல்லை. கீழே பழைய சிக்னல்களைப் பார்க்கவும்.")
        else:
            st.info(f"📈 LIVE SIGNAL: **BUY {live_sig}**! சரியான Strike-ஐத் தேடுகிறது...")
            inst = pd.DataFrame(kite.instruments("NFO"))
            nifty_opts = inst[(inst["name"] == "NIFTY") & (inst["instrument_type"] == live_sig)].copy()
            nearest_exp = sorted(nifty_opts["expiry"].unique())[0]
            nifty_opts = nifty_opts[nifty_opts["expiry"] == nearest_exp]
            
            atm = round(spot / 50) * 50
            strikes = [atm + i*50 for i in range(-2, 3)]
            selected_opts = nifty_opts[nifty_opts["strike"].isin(strikes)]
            T = max((datetime.combine(nearest_exp, datetime.min.time()) - datetime.now()).total_seconds() / (365 * 86400), 0.001)
            
            matched = []
            for _, row in selected_opts.iterrows():
                opt_df = pd.DataFrame(kite.historical_data(row["instrument_token"], from_dt, to_dt, cfg["TIMEFRAME"]))
                if len(opt_df) < 4:
                    continue
                ivs = []
                for idx in [-4, -3, -2]:
                    iv_val, d_val, t_val = calc_greeks(df.iloc[idx]["close"], row["strike"], T, opt_df.iloc[idx]["close"], live_sig)
                    ivs.append((iv_val, d_val, t_val, opt_df.iloc[idx]["close"]))
                
                iv_ok = (ivs[2][0] > ivs[1][0] > ivs[0][0]) and (ivs[2][0] >= ivs[1][0] * (1 + cfg["MIN_IV_GROWTH_PCT"]/100)) if cfg["USE_IV_FILTER"] else True
                delta_ok = (cfg["MIN_DELTA"] <= ivs[2][1] <= cfg["MAX_DELTA"]) if cfg["USE_DELTA_FILTER"] else True
                theta_pct = (ivs[2][2] / ivs[2][3]) * 100 if ivs[2][3] > 0 else 100
                theta_ok = (theta_pct <= cfg["MAX_THETA_PCT"]) if cfg["USE_THETA_FILTER"] else True
                
                if iv_ok and delta_ok and theta_ok:
                    matched.append({
                        "Strike": f"{int(row['strike'])} {live_sig}",
                        "Price": f"₹{ivs[2][3]}",
                        "IV (%)": f"{ivs[2][0]}% (Rising)",
                        "Delta": ivs[2][1],
                        "Theta Decay": f"{theta_pct:.1f}%"
                    })
            
            if matched:
                st.success("🎯 அனைத்து 5 நிபந்தனைகளும் பொருந்திய சிறந்த Strike-கள்:")
                st.table(pd.DataFrame(matched))
            else:
                st.warning("⚠️ Chart சிக்னல் வந்தது, ஆனால் IV / Delta / Theta நிபந்தனைகள் பொருந்தவில்லை.")

        st.markdown("---")
        st.subheader("📜 கடந்த 5 நாட்களில் வந்த சிக்னல்கள் (Historical Signals)")
        if history_signals:
            hist_df = pd.DataFrame(history_signals).iloc[::-1]
            st.dataframe(hist_df, use_container_width=True)
        else:
            st.info("கடந்த 5 நாட்களில் இந்த நிபந்தனைகளுக்கு உட்பட்ட சிக்னல்கள் எதுவும் உருவாகவில்லை.")
