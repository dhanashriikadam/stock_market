import pandas as pd
import numpy as np
import yfinance as yf
import os
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_PATH  = "data/stock_data.csv"
MODEL_PATH = "models/stock_forecast_model.pkl"


def load_stock_data(ticker="AAPL", period="5y"):
    if not os.path.exists("data"):
        os.makedirs("data")
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH, parse_dates=['Date'])
        if 'Close' in df.columns:
            return df

    print(f"Downloading {ticker} data...")
    df = yf.download(ticker, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    # Keep OHLCV columns
    cols = [c for c in ['Date', 'Open', 'High', 'Low', 'Close', 'Volume'] if c in df.columns]
    df = df[cols]
    df.columns = [str(c) for c in df.columns]
    df.to_csv(DATA_PATH, index=False)
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add MA, RSI, MACD, Bollinger Bands to a stock dataframe."""
    df = df.copy()
    close = df['Close']

    # Moving Averages
    df['MA20']  = close.rolling(20).mean()
    df['MA50']  = close.rolling(50).mean()
    df['MA200'] = close.rolling(200).mean()

    # RSI (14-period)
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / (loss + 1e-9)
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    ema12       = close.ewm(span=12, adjust=False).mean()
    ema26       = close.ewm(span=26, adjust=False).mean()
    df['MACD']        = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist']   = df['MACD'] - df['MACD_Signal']

    # Bollinger Bands (20-period)
    std20          = close.rolling(20).std()
    df['BB_Upper'] = df['MA20'] + 2 * std20
    df['BB_Lower'] = df['MA20'] - 2 * std20
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['MA20']

    return df


def train_forecast_model():
    df = load_stock_data()
    df = add_technical_indicators(df)
    df['day'] = np.arange(len(df))

    X = df[['day']]
    y = df['Close']

    # Chronological train/test split (80/20)
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test.values - y_pred) / (y_test.values + 1e-9))) * 100

    metrics = {'MAE': round(float(mae), 2), 'RMSE': round(float(rmse), 2), 'MAPE': round(float(mape), 2)}

    if not os.path.exists("models"):
        os.makedirs("models")
    joblib.dump((model, len(df), metrics), MODEL_PATH)

    print(f"Forecasting model trained | MAE={mae:.2f} | RMSE={rmse:.2f} | MAPE={mape:.2f}%")
    return model, df, metrics


def predict_future_prices(days=30):
    if not os.path.exists(MODEL_PATH):
        train_forecast_model()

    saved = joblib.load(MODEL_PATH)
    # Support old 2-tuple and new 3-tuple
    if len(saved) == 3:
        model, n_days, _ = saved
    else:
        model, n_days = saved

    future_days  = pd.DataFrame(np.arange(n_days, n_days + days).reshape(-1, 1), columns=['day'])
    predictions  = model.predict(future_days)

    df        = load_stock_data()
    last_date = pd.to_datetime(df['Date'].iloc[-1])
    future_dates = pd.date_range(last_date, periods=days + 1, freq='B')[1:]

    return predictions, future_dates.values


def get_model_metrics():
    """Return saved evaluation metrics dict."""
    if not os.path.exists(MODEL_PATH):
        return {'MAE': 'N/A', 'RMSE': 'N/A', 'MAPE': 'N/A'}
    saved = joblib.load(MODEL_PATH)
    if len(saved) == 3:
        m = saved[2]
        return {k: round(float(v), 2) if v != 'N/A' else v for k, v in m.items()}
    return {'MAE': 'N/A', 'RMSE': 'N/A', 'MAPE': 'N/A'}
