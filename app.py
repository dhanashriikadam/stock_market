import streamlit as st
import pandas as pd
import numpy as np

from src.stock_forecasting import (
    predict_future_prices, load_stock_data,
    get_model_metrics, add_technical_indicators
)
from src.customer_segmentation import predict_customer_segment
from src.integration import generate_recommendations

# ================== VISUALIZATION IMPORTS ==================
from src.visualization import (
    plot_stock_forecast,
    plot_candlestick,
    plot_macd,
    plot_customer_segments,
    plot_segment_radar,
    plot_segment_distribution
)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock ML Platform",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.card {
    background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
    border: 1px solid #3a3a5c;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.metric-box {
    background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
    border: 1px solid #3a3a5c;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
    margin-bottom: 8px;
    min-height: 138px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.metric-label { color: #888; font-size: 0.75rem; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 6px; }
.metric-value { color: #FFD700; font-size: 1.6rem; font-weight: bold; }
.metric-sub { color: #aaa; font-size: 0.8rem; margin-top: 4px; }
.result-card {
    background: linear-gradient(135deg, #0a2a0a, #0d3d0d);
    border: 2px solid #00FF88;
    border-radius: 14px;
    padding: 24px 28px;
    text-align: center;
    margin: 16px 0;
}
.result-segment { font-size: 2rem; font-weight: bold; color: #00FF88; margin: 8px 0; }
.result-rec { font-size: 1rem; color: #ccc; margin-top: 12px; line-height: 1.6; }
.section-header {
    font-size: 1.4rem; font-weight: bold; color: #FFD700;
    border-left: 4px solid #FFD700;
    padding-left: 12px; margin: 20px 0 12px 0;
}
.shape { font-size: 3rem; line-height: 1; margin: 10px 0; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d0d1a, #111128) !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💹 FinTech ML Platform")
    st.markdown("---")
    st.markdown("### ⚙️ Stock Controls")
    ticker = st.text_input("📌 Stock Ticker", "AAPL")
    days_forecast = st.slider("📅 Forecast Days", 7, 90, 30)
    st.markdown("---")
    st.markdown("### 📊 About")
    st.info("This platform combines **Stock Forecasting** and **Customer Segmentation** to deliver personalized investment recommendations.")
    st.markdown("---")
    st.markdown("<small style='color:#555'>Data: Yahoo Finance<br>Model: Linear Regression + K-Means</small>", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 10px 0 20px 0;'>
    <h1 style='color:#FFD700; font-size:2.2rem; margin-bottom:4px;'>
        💹 Stock Market Forecasting & Customer Segmentation
    </h1>
    <p style='color:#888; font-size:0.9rem; letter-spacing:2px;'>
        INTEGRATED FINANCIAL INTELLIGENCE PLATFORM &nbsp;·&nbsp; ML-POWERED ANALYTICS
    </p>
</div>
""", unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
with st.spinner("⏳ Loading market data and models..."):
    df_stock = load_stock_data(ticker)
    df_ind = add_technical_indicators(df_stock)
    future_prices, future_dates = predict_future_prices(days_forecast)
    df_cust = pd.read_csv("data/customer_data.csv")
    metrics = get_model_metrics()

# ── Metric Cards ──────────────────────────────────────────────────────────────
current_price = float(df_stock['Close'].iloc[-1])
predicted_price = float(future_prices[-1])
price_change = ((predicted_price - current_price) / current_price) * 100
rsi_val = round(float(df_ind['RSI'].iloc[-1]), 1) if 'RSI' in df_ind.columns else "N/A"
macd_val = round(float(df_ind['MACD'].iloc[-1]), 2) if 'MACD' in df_ind.columns else "N/A"
delta_color = "#ff4d4d" if price_change < 0 else "#00ff9d"

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="metric-box">
        <p class="metric-label">Current Price</p>
        <p class="metric-value">${current_price:,.2f}</p>
        <p class="metric-sub">Live</p>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""<div class="metric-box">
        <p class="metric-label">Predicted Price</p>
        <p class="metric-value">${predicted_price:,.2f}</p>
    </div>""", unsafe_allow_html=True)
    st.markdown(f"""
        <p style="text-align: center; margin-top: -10px; margin-bottom: 15px;
                   font-size: 1.1rem; font-weight: bold; color: {delta_color};">
            {'▲' if price_change >= 0 else '▼'} {price_change:+.2f}%
        </p>
    """, unsafe_allow_html=True)

with c3:
    rsi_color = "#ff4d4d" if isinstance(rsi_val, float) and rsi_val > 70 else ("#00ff9d" if isinstance(rsi_val, float) and rsi_val < 30 else "#FFD700")
    rsi_label = "Overbought" if isinstance(rsi_val, float) and rsi_val > 70 else ("Oversold" if isinstance(rsi_val, float) and rsi_val < 30 else "Neutral")
    st.markdown(f"""<div class="metric-box">
        <p class="metric-label">RSI (14)</p>
        <p class="metric-value" style="color:{rsi_color}">{rsi_val}</p>
        <p class="metric-sub">{rsi_label}</p>
    </div>""", unsafe_allow_html=True)

with c4:
    macd_color = "#00ff9d" if isinstance(macd_val, float) and macd_val > 0 else "#ff4d4d"
    macd_label = "Bullish" if isinstance(macd_val, float) and macd_val > 0 else "Bearish"
    st.markdown(f"""<div class="metric-box">
        <p class="metric-label">MACD</p>
        <p class="metric-value" style="color:{macd_color}">{macd_val}</p>
        <p class="metric-sub">{macd_label}</p>
    </div>""", unsafe_allow_html=True)

with c5:
    st.markdown(f"""<div class="metric-box">
        <p class="metric-label">Model RMSE</p>
        <p class="metric-value">${metrics.get('RMSE','N/A')}</p>
        <p class="metric-sub">MAE: ${metrics.get('MAE','N/A')}</p>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Stock Forecasting",
    "🕯️ EDA & Indicators",
    "👥 Customer Segmentation",
    "🎯 Segment Profiles",
    "💡 Investment Predictor"
])

# TAB 1: Stock Forecasting
with tab1:
    st.markdown('<div class="section-header">📈 Stock Price Forecast</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_stock_forecast(df_stock, future_prices, future_dates), use_container_width=True)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.success(f"🎯 Predicted price in **{days_forecast} days**: **${predicted_price:,.2f}**")
    with col_b:
        if price_change > 0:
            st.success(f"📈 Trend: **BULLISH** ({price_change:+.2f}%)")
        else:
            st.error(f"📉 Trend: **BEARISH** ({price_change:+.2f}%)")
    with col_c:
        st.info(f"📊 RMSE: **${metrics.get('RMSE','N/A')}** | MAE: **${metrics.get('MAE','N/A')}**")

    st.markdown("---")
    st.markdown('<div class="section-header">📋 How It Works</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class="card">
            <h4 style="color:#FFD700">📥 Data Collection</h4>
            <p style="color:#ccc">Downloads 5 years of historical OHLCV data from Yahoo Finance using yfinance.</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class="card">
            <h4 style="color:#FFD700">🧠 Model Training</h4>
            <p style="color:#ccc">Linear Regression trained on chronological 80/20 split to capture long-term price trends.</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class="card">
            <h4 style="color:#FFD700">🔮 Prediction</h4>
            <p style="color:#ccc">Forecasts future prices with ±3% confidence bands and buy/sell signal detection.</p>
        </div>""", unsafe_allow_html=True)

# TAB 2: EDA & Indicators (MACD FIXED with Debug)
with tab2:
    st.markdown('<div class="section-header">🕯️ Candlestick Chart with Technical Indicators</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_candlestick(df_ind), use_container_width=True)

    st.markdown('<div class="section-header">📉 MACD Indicator</div>', unsafe_allow_html=True)
    
    # === MACD DEBUG INFO ===
    st.caption("**Debug: Available Columns in df_ind**")
    st.write(df_ind.columns.tolist())
    
    st.plotly_chart(plot_macd(df_ind), use_container_width=True)

    st.markdown('<div class="section-header">📊 Technical Analysis Summary</div>', unsafe_allow_html=True)
    ma20 = round(float(df_ind['MA20'].iloc[-1]), 2) if 'MA20' in df_ind.columns else "N/A"
    ma50 = round(float(df_ind['MA50'].iloc[-1]), 2) if 'MA50' in df_ind.columns else "N/A"
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("RSI (14)", str(rsi_val), rsi_label)
    with col2:
        st.metric("MACD", str(macd_val), macd_label)
    with col3:
        st.metric("MA20", f"${ma20}")
    with col4:
        st.metric("MA50", f"${ma50}")

    st.markdown("---")
    st.info("**Professional Insight**: Candlestick shows price action, MACD identifies momentum, and RSI indicates overbought/oversold conditions.")

# TAB 3: Customer Segmentation
with tab3:
    st.markdown('<div class="section-header">👥 Customer Segments — Income vs Investment</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_customer_segments(df_cust), use_container_width=True)

    col_l, col_r = st.columns([2, 1])
    with col_l:
        st.markdown('<div class="section-header">📋 Customer Data Sample</div>', unsafe_allow_html=True)
        cols_show = [c for c in ['customer_id','segment','age','income','investment_amount','past_returns'] if c in df_cust.columns]
        st.dataframe(df_cust[cols_show].head(10), use_container_width=True)
    with col_r:
        st.markdown('<div class="section-header">📊 Segment Stats</div>', unsafe_allow_html=True)
        if 'segment' in df_cust.columns:
            seg_counts = df_cust['segment'].value_counts()
            for seg, count in seg_counts.items():
                color = "#00FF88" if seg == "Conservative" else ("#FFD700" if seg == "Moderate" else "#FF4444")
                pct = count / len(df_cust) * 100
                st.markdown(f"""<div class="metric-box">
                    <p class="metric-label">{seg}</p>
                    <p class="metric-value" style="color:{color}">{count}</p>
                    <p class="metric-sub">{pct:.1f}% of customers</p>
                </div>""", unsafe_allow_html=True)

# TAB 4: Segment Profiles with Shapes
with tab4:
    st.markdown('<div class="section-header">🎯 Segment Profiles — Radar & Distribution</div>', unsafe_allow_html=True)
    col_l, col_r = st.columns([3, 2])
    with col_l:
        radar = plot_segment_radar(df_cust)
        if radar: st.plotly_chart(radar, use_container_width=True)
    with col_r:
        donut = plot_segment_distribution(df_cust)
        if donut: st.plotly_chart(donut, use_container_width=True)

    st.markdown('<div class="section-header">🃏 Investor Profile Cards</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown("""<div class="card" style="border-color:#00FF88; border-width:2px; text-align:center;">
            <p class="shape">▲</p>
            <h3 style="color:#00FF88">Conservative</h3>
            <p style="color:#ccc"><b>Risk Level:</b> Low</p>
            <p style="color:#ccc"><b>Strategy:</b> Long-term, stable assets</p>
            <p style="color:#ccc"><b>Preferred:</b> Bonds, ETFs, Blue-chip stocks</p>
            <p style="color:#ccc"><b>Trade Frequency:</b> Low</p>
            <p style="color:#ccc"><b>Goal:</b> Capital preservation</p>
        </div>""", unsafe_allow_html=True)
    with p2:
        st.markdown("""<div class="card" style="border-color:#FFD700; border-width:2px; text-align:center;">
            <p class="shape">■</p>
            <h3 style="color:#FFD700">Moderate</h3>
            <p style="color:#ccc"><b>Risk Level:</b> Medium</p>
            <p style="color:#ccc"><b>Strategy:</b> Balanced portfolio</p>
            <p style="color:#ccc"><b>Preferred:</b> Growth + value stocks</p>
            <p style="color:#ccc"><b>Trade Frequency:</b> Regular</p>
            <p style="color:#ccc"><b>Goal:</b> Steady growth</p>
        </div>""", unsafe_allow_html=True)
    with p3:
        st.markdown("""<div class="card" style="border-color:#FF4444; border-width:2px; text-align:center;">
            <p class="shape">●</p>
            <h3 style="color:#FF4444">Aggressive</h3>
            <p style="color:#ccc"><b>Risk Level:</b> High</p>
            <p style="color:#ccc"><b>Strategy:</b> High-risk, high-reward</p>
            <p style="color:#ccc"><b>Preferred:</b> Growth stocks, crypto</p>
            <p style="color:#ccc"><b>Trade Frequency:</b> Very High</p>
            <p style="color:#ccc"><b>Goal:</b> Maximum returns</p>
        </div>""", unsafe_allow_html=True)

# TAB 5: Investment Predictor (unchanged)
with tab5:
    st.markdown('<div class="section-header">💡 Investment Predictor</div>', unsafe_allow_html=True)
    st.markdown("Fill in the customer details below to get an instant **segment classification** and **personalized investment recommendation**.")

    with st.form("predictor_form"):
        st.markdown("#### 👤 Customer Profile")
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("🎂 Age", min_value=18, max_value=80, value=35)
            income = st.number_input("💰 Annual Income ($)", min_value=10000, max_value=500000, value=75000, step=5000)
        with col2:
            risk = st.selectbox("⚖️ Risk Tolerance", ["Low", "Medium", "High"])
            inv_amount = st.number_input("💵 Investment Amount ($)", min_value=500, max_value=100000, value=8000, step=500)
        with col3:
            tx_freq = st.slider("🔄 Trade Frequency (per year)", 1, 50, 12)
            past_return = st.slider("📈 Expected Return (%)", -10, 30, 10)

        st.markdown("---")
        submitted = st.form_submit_button("🚀 Analyze & Get Recommendation", use_container_width=True)

    if submitted:
        risk_score = {"Low": 0, "Medium": 1, "High": 2}[risk]
        new_cust = {
            'age': age, 'income': income, 'risk_score': risk_score,
            'investment_amount': inv_amount,
            'transaction_frequency': tx_freq,
            'past_returns': past_return
        }
        segment = predict_customer_segment(new_cust)

        icons = {'Conservative': '🟢', 'Moderate': '🟡', 'Aggressive': '🔴'}
        seg_icon = icons.get(segment, '⚪')

        from src.integration import get_market_context, _REC_MATRIX
        ctx = get_market_context()
        key = (segment, ctx['trend'], ctx['rsi_signal'])
        action, reason = _REC_MATRIX.get(key, ("MONITOR", "Monitor market closely."))

        action_color = {
            "STRONG BUY": "#00FF88", "BUY": "#00cc66", "BUY DIP": "#00aa44",
            "HOLD/ADD": "#FFD700", "HOLD": "#FFD700", "HOLD/TRIM": "#FFA500",
            "WATCH": "#FFA500", "REDUCE": "#FF8800", "SELL": "#FF4444", "MONITOR": "#888"
        }.get(action, "#FFD700")

        st.markdown(f"""
        <div class="result-card">
            <p style="color:#aaa; font-size:0.85rem; letter-spacing:2px;">CUSTOMER SEGMENT</p>
            <p class="result-segment">{seg_icon} {segment}</p>
            <hr style="border-color:#1a3a1a; margin:12px 0;">
            <p style="color:#aaa; font-size:0.85rem; letter-spacing:2px;">RECOMMENDED ACTION</p>
            <p style="font-size:1.8rem; font-weight:bold; color:{action_color}; margin:8px 0;">{action}</p>
            <p class="result-rec">{reason}</p>
            <hr style="border-color:#1a3a1a; margin:12px 0;">
            <p style="color:#aaa; font-size:0.8rem;">
                Market Trend: <b style="color:#fff">{ctx['trend']}</b> &nbsp;|&nbsp;
                RSI: <b style="color:#fff">{ctx['rsi']} ({ctx['rsi_signal']})</b> &nbsp;|&nbsp;
                MACD: <b style="color:#fff">{ctx['macd_signal']}</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.balloons()

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Age", f"{age} yrs")
        s2.metric("Annual Income", f"${income:,}")
        s3.metric("Investment", f"${inv_amount:,}")
        s4.metric("Risk Tolerance", risk)

        st.markdown("---")
        st.markdown('<div class="section-header">📋 All Customer Recommendations</div>', unsafe_allow_html=True)
        with st.spinner("Generating full recommendations table..."):
            recs = generate_recommendations()
        st.dataframe(recs, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; padding:12px 0 20px 0;'>
    <p style='color:#FFD700; font-weight:bold;'>✦ Built by Dhanashri Kadam ✦</p>
</div>
""", unsafe_allow_html=True)