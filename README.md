# 💹 Stock Market Forecasting with Customer Segmentation and Behavior Prediction

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Streamlit-1.54-FF4B4B?style=for-the-badge&logo=streamlit" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikit-learn" />
  <img src="https://img.shields.io/badge/Plotly-Interactive-3F4F75?style=for-the-badge&logo=plotly" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

<p align="center">
  <b>An end-to-end Machine Learning platform that combines stock market forecasting with customer segmentation to deliver personalized investment recommendations.</b>
</p>

---

## 📌 Overview

This project is a full-stack Machine Learning system built for fintech analytics. It integrates two powerful modules:

- **Stock Market Forecasting** — Predicts future stock prices using historical data, technical indicators (RSI, MACD, Bollinger Bands, Moving Averages), and a Linear Regression trend model.
- **Customer Segmentation** — Groups investors into behavioral clusters (Conservative, Moderate, Aggressive) using K-Means clustering.
- **Personalized Recommendations** — Combines both modules to generate tailored investment strategies for each customer segment based on current market conditions.

The entire system is deployed as an interactive **Streamlit dashboard** with real-time controls, Plotly visualizations, and live customer profiling.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📈 Stock Price Forecasting | Predicts future prices using Linear Regression with chronological train/test split |
| 🕯️ Technical Analysis | Candlestick charts with RSI, MACD, Bollinger Bands, MA20, MA50 |
| 📊 Buy/Sell Signals | Automatically detects buy and sell signals from MA crossovers |
| 👥 Customer Segmentation | K-Means clustering (k=3) with StandardScaler normalization |
| 🎯 Segment Profiles | Radar charts and donut charts showing segment characteristics |
| 💡 Smart Recommendations | Rule-based recommendation matrix (segment × trend × RSI signal) |
| 🔍 Live Customer Tester | Input any customer profile and get instant segment + recommendation |
| 📉 Model Evaluation | MAE, RMSE, MAPE metrics displayed on dashboard |
| 🌐 Interactive Dashboard | 5-tab Streamlit app with sidebar controls and Plotly charts |

---

## 🖥️ Dashboard Preview

```
┌─────────────────────────────────────────────────────────────────┐
│  💹 Stock Market Forecasting & Customer Segmentation            │
│  Integrated Financial Intelligence Platform                      │
├──────────┬──────────────────────────────────────────────────────┤
│ Sidebar  │  [Current Price] [Predicted Price] [RSI] [MACD] [RMSE]│
│          ├──────────────────────────────────────────────────────┤
│ Ticker:  │  📈 Stock Forecast | 🕯️ EDA | 👥 Segments |          │
│ AAPL     │  🎯 Profiles | 💡 Recommendations                    │
│          │                                                       │
│ Forecast │  ┌─────────────────────────────────────────────┐    │
│ Days: 30 │  │   Candlestick Chart + Forecast Line         │    │
│          │  │   Buy/Sell Signals + Confidence Bands       │    │
│          │  └─────────────────────────────────────────────┘    │
└──────────┴──────────────────────────────────────────────────────┘
```

**Tab 1 — 📈 Stock Forecast:** Historical price chart with forecast line, buy/sell signals, and confidence intervals.

**Tab 2 — 🕯️ EDA & Indicators:** Full candlestick chart with volume, RSI panel, MACD histogram, Bollinger Bands, MA20/MA50.

**Tab 3 — 👥 Customer Segments:** Scatter plot of 1000 customers colored by segment (Conservative / Moderate / Aggressive).

**Tab 4 — 🎯 Segment Profiles:** Radar chart comparing segment characteristics + donut distribution chart + profile cards.

**Tab 5 — 💡 Recommendations:** Full recommendation table for all customers + interactive new customer tester.

---

## 🏗️ Project Architecture

```
stock_market_customer_ml/
│
├── app.py                          # Main Streamlit dashboard
├── train_models.py                 # Model training script
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── src/
│   ├── __init__.py
│   ├── stock_forecasting.py        # Forecasting model + technical indicators
│   ├── customer_segmentation.py    # K-Means clustering model
│   ├── integration.py              # Recommendation engine
│   ├── data_preprocessing.py       # Data loading and preprocessing
│   └── visualization.py           # All Plotly chart functions
│
├── data/
│   ├── stock_data.csv              # Downloaded OHLCV stock data
│   └── customer_data.csv          # Generated customer dataset
│
├── models/
│   ├── stock_forecast_model.pkl    # Trained forecasting model + metrics
│   ├── kmeans_segmentation.pkl     # Trained K-Means model
│   └── scaler.pkl                  # StandardScaler for customer features
│
└── .streamlit/
    └── config.toml                 # Streamlit dark theme configuration
```

---

## 🧠 ML Models

### Stock Forecasting
- **Model:** Linear Regression (trend-based)
- **Features:** Day index (chronological)
- **Split:** 80% train / 20% test (chronological, no data leakage)
- **Metrics:** MAE, RMSE, MAPE
- **Technical Indicators:** RSI(14), MACD(12,26,9), Bollinger Bands(20), MA20, MA50, MA200

### Customer Segmentation
- **Model:** K-Means Clustering (k=3)
- **Features:** Age, Income, Risk Score, Investment Amount, Transaction Frequency, Past Returns
- **Preprocessing:** StandardScaler normalization
- **Segments:**
  - 🟢 **Conservative** — Low risk, long-term, stable assets
  - 🟡 **Moderate** — Balanced portfolio, regular trading
  - 🔴 **Aggressive** — High risk, active trading, high investment

### Recommendation Engine
- **Method:** Rule-based matrix (Segment × Market Trend × RSI Signal)
- **Inputs:** Customer segment + forecast trend (UP/DOWN) + RSI signal (Overbought/Neutral/Oversold)
- **Output:** Action (STRONG BUY / BUY / HOLD / REDUCE / SELL) + reasoning

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.10 or higher
- Internet connection (for downloading stock data via yfinance)

### Step 1 — Clone the Repository
```bash
git clone https://github.com/yourusername/stock_market_customer_ml.git
cd stock_market_customer_ml
```

### Step 2 — Create Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Train the Models
```bash
python train_models.py
```
Expected output:
```
Starting training...
[100%] Downloading AAPL data...
Forecasting model trained | MAE=22.04 | RMSE=24.91 | MAPE=8.81%
✅ K-Means model and Scaler trained and saved successfully!
🎉 Training completed! Now run: streamlit run app.py
```

### Step 5 — Launch the Dashboard
```bash
streamlit run app.py
# or if streamlit is not on PATH:
python -m streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
yfinance
plotly
joblib
matplotlib
seaborn
streamlit
prophet
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| MAE (Mean Absolute Error) | ~$22 |
| RMSE (Root Mean Squared Error) | ~$25 |
| MAPE (Mean Absolute % Error) | ~8.8% |
| Customer Segments | 3 (Conservative, Moderate, Aggressive) |
| Training Data | 5 years AAPL historical data |
| Customer Dataset | 1,000 synthetic customers |

> **Note:** Linear Regression captures the long-term trend. For short-term precision, LSTM or Prophet models can be integrated (see Future Improvements).

---

## 🔮 Future Improvements

- [ ] **LSTM/GRU Model** — Replace Linear Regression with deep learning for better short-term accuracy
- [ ] **Prophet Integration** — Add Facebook Prophet for seasonality-aware forecasting
- [ ] **Multi-Stock Support** — Allow comparison of multiple tickers simultaneously
- [ ] **Real Customer Data** — Connect to brokerage APIs for live customer data
- [ ] **SHAP Explainability** — Add model explainability for recommendations
- [ ] **Backtesting Engine** — Simulate trading strategies and measure P&L
- [ ] **Portfolio Optimizer** — Suggest optimal asset allocation per segment
- [ ] **Docker Deployment** — Containerize for cloud deployment (AWS/GCP/Heroku)
- [ ] **Authentication** — Add user login for personalized dashboards
- [ ] **Email Alerts** — Notify customers when buy/sell signals trigger

---

## 📁 Data Sources

| Data | Source | Description |
|------|--------|-------------|
| Stock Prices | [Yahoo Finance](https://finance.yahoo.com) via `yfinance` | 5 years OHLCV data |
| Customer Data | Synthetically generated | 1000 customers with realistic distributions |

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 👩‍💻 Author

**Dhanashri Badam**

> *"Combining financial intelligence with machine learning to make smarter investment decisions."*

---

## ⭐ Acknowledgements

- [yfinance](https://github.com/ranaroussi/yfinance) — Stock data API
- [Streamlit](https://streamlit.io) — Dashboard framework
- [Plotly](https://plotly.com) — Interactive visualizations
- [Scikit-learn](https://scikit-learn.org) — Machine learning library

---

<p align="center">
  If you found this project useful, please ⭐ star the repository!
</p>
#   s t o c k _ m a r k e t  
 #   s t o c k _ m a r k e t  
 #   s t o c k _ m a r k e t  
 #   s t o c k _ m a r k e t  
 #   s t o c k _ m a r k e t  
 #   f r a u d _ d e t e c t i o n  
 #   f r a u d _ d e t e c t i o n  
 