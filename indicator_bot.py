import json
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pandas_ta as ta
from scipy.stats import norm
from kiteconnect import KiteConnect
import streamlit as st

# Settings படித்தல் & சேமித்தல்
def load_config():
    with open("config.json", "r") as f:
        return json.load(f)

def save_config(new_cfg):
    with open("config.json", "w") as f:
        json.dump(new_cfg, f, indent=2)

cfg = load_config()
st.set_page_config(page_title="All-In-One Indicator", layout="wide")
st.title("📊 Custom 5-Min Option Indicator")

kite = KiteConnect(api_key=cfg["API_KEY"])

# --- 1-கிளிக் Zerodha லாகின் வசதி ---
if "access_token" not in st.session_state:
    st.session_state.access_token = None

query_params = st.query_params
if "request_token" in query_params and st.session_state.access_token is None:
    try:
        data = kite.generate_session(query_params["request_token"], api_secret=cfg["API_SECRET"])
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

# --- Black-Scholes கணிதம் (IV, Delta, Theta) ---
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

# --- இடதுபுறம் Settings மாற்றும் Sliders (Live Edit) ---
st.sidebar.header("⚙️ Live Settings")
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

# --- சிக்னல் பரிசோதனை ---
if st.button("🔍 Scan 5-Min Signal & Option Greeks", type="primary"):
    with st.spinner("மார்க்கெட் டேட்டா ஆய்வு செய்யப்படுகிறது..."):
        # 1. Nifty 50 5-min கேண்டில் எடுத்தல்
        to_dt = datetime.now()
        from_dt = to_dt - timedelta(days=3)
        df = pd.DataFrame(kite.historical_data(256265, from_dt, to_dt, cfg["TIMEFRAME"]))
        
        bb = ta.bbands(df["close"], length=cfg["BB_LENGTH"], std=cfg["BB_STD_DEV"])
        df["BB_L"], df["BB_M"], df["BB_U"] = bb.iloc[:, 0], bb.iloc[:, 1], bb.iloc[:, 2]
        df["BW"] = (df["BB_U"] - df["BB_L"]) / df["BB_M"]
        
        macd = ta.macd(df["close"], fast=cfg["MACD_FAST"], slow=cfg["MACD_SLOW"], signal=cfg["MACD_SIGNAL"])
        df["MACD"], df["HIST"], df["SIG"] = macd.iloc[:, 0], macd.iloc[:, 1], macd.iloc[:, 2]
        
        curr, prev = df.iloc[-2], df.iloc[-3]
        min_bw = df["BW"].iloc[-(cfg["SQUEEZE_LOOKBACK"]+3):-3].min()
        is_sqz = prev["BW"] <= min_bw * 1.05
        exp_pct = ((curr["BW"] - prev["BW"]) / prev["BW"]) * 100
        
        bb_ce = (curr["close"] > curr["BB_U"] and is_sqz and exp_pct >= cfg["MIN_EXPANSION_PCT"]) if cfg["USE_BOLLINGER_SQUEEZE"] else True
        bb_pe = (curr["close"] < curr["BB_L"] and is_sqz and exp_pct >= cfg["MIN_EXPANSION_PCT"]) if cfg["USE_BOLLINGER_SQUEEZE"] else True
        macd_ce = (curr["MACD"] > curr["SIG"] and curr["HIST"] > prev["HIST"]) if cfg["USE_MACD"] else True
        macd_pe = (curr["MACD"] < curr["SIG"] and curr["HIST"] < prev["HIST"]) if cfg["USE_MACD"] else True
        
        spot = curr["close"]
        st.metric("Nifty 50 Spot Price", f"₹{spot:.2f}", f"BandWidth Expansion: {exp_pct:.2f}%")
        
        direction = "CE" if (bb_ce and macd_ce) else ("PE" if (bb_pe and macd_pe) else None)
        
        if not direction:
            st.warning("⏳ சார்ட் நிபந்தனைகள் (Bollinger Squeeze + MACD) இன்னும் பொருந்தவில்லை.")
        else:
            st.info(f"📈 Chart Signal: **BUY {direction}**! இப்போது சரியான Strike-ஐத் தேடுகிறது...")
            # 2. அருகிலுள்ள NFO Option Strike-களை ஆய்வு செய்தல்
            inst = pd.DataFrame(kite.instruments("NFO"))
            nifty_opts = inst[(inst["name"] == "NIFTY") & (inst["instrument_type"] == direction)].copy()
            nearest_exp = sorted(nifty_opts["expiry"].unique())[0]
            nifty_opts = nifty_opts[nifty_opts["expiry"] == nearest_exp]
            
            # ATM அருகிலுள்ள 5 ஸ்ட்ரைக்குகள்
            atm = round(spot / 50) * 50
            strikes = [atm + i*50 for i in range(-2, 3)]
            selected_opts = nifty_opts[nifty_opts["strike"].isin(strikes)]
            
            T = max((datetime.combine(nearest_exp, datetime.min.time()) - datetime.now()).total_seconds() / (365 * 86400), 0.001)
            
            matched = []
            for _, row in selected_opts.iterrows():
                opt_df = pd.DataFrame(kite.historical_data(row["instrument_token"], from_dt, to_dt, cfg["TIMEFRAME"]))
                if len(opt_df) < 4:
                    continue
                # கடைசி 3 கேண்டில்களின் IV கணக்கிடுதல்
                ivs = []
                for idx in [-4, -3, -2]:
                    iv_val, d_val, t_val = calc_greeks(df.iloc[idx]["close"], row["strike"], T, opt_df.iloc[idx]["close"], direction)
                    ivs.append((iv_val, d_val, t_val, opt_df.iloc[idx]["close"]))
                
                iv_ok = (ivs[2][0] > ivs[1][0] > ivs[0][0]) and (ivs[2][0] >= ivs[1][0] * (1 + cfg["MIN_IV_GROWTH_PCT"]/100)) if cfg["USE_IV_FILTER"] else True
                delta_ok = (cfg["MIN_DELTA"] <= ivs[2][1] <= cfg["MAX_DELTA"]) if cfg["USE_DELTA_FILTER"] else True
                theta_pct = (ivs[2][2] / ivs[2][3]) * 100 if ivs[2][3] > 0 else 100
                theta_ok = (theta_pct <= cfg["MAX_THETA_PCT"]) if cfg["USE_THETA_FILTER"] else True
                
                if iv_ok and delta_ok and theta_ok:
                    matched.append({
                        "Strike": f"{int(row['strike'])} {direction}",
                        "Price": f"₹{ivs[2][3]}",
                        "IV (%)": f"{ivs[2][0]}% (Rising)",
                        "Delta": ivs[2][1],
                        "Theta Decay": f"{theta_pct:.1f}%"
                    })
            
            if matched:
                st.success("🎯 அனைத்து 5 நிபந்தனைகளும் பொருந்திய சிறந்த Strike-கள்:")
                st.table(pd.DataFrame(matched))
            else:
                st.warning("⚠️ Chart சிக்னல் வந்தது, ஆனால் IV (3-Candle) / Delta / Theta நிபந்தனைகள் எந்த Strike-லும் பொருந்தவில்லை.")
