import pandas as pd
import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

def load_stock_data(ticker="AAPL", period="5y"):
    file_path = "data/stock_data.csv"
    if not os.path.exists("data"):
        os.makedirs("data")
    if os.path.exists(file_path):
        return pd.read_csv(file_path, parse_dates=['Date'])
    
    df = yf.download(ticker, period=period)
    # Flatten multi-level columns produced by newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[['Close']].reset_index()
    df.columns = ['Date', 'Close']
    df.to_csv(file_path, index=False)
    return df

def generate_customer_data():
    file_path = "data/customer_data.csv"
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    
    np.random.seed(42)
    n = 1000
    data = {
        'customer_id': range(1, n+1),
        'age': np.random.randint(20, 70, n),
        'income': np.random.normal(60000, 20000, n).astype(int),
        'risk_tolerance': np.random.choice(['Low', 'Medium', 'High'], n, p=[0.4, 0.35, 0.25]),
        'investment_amount': np.random.normal(5000, 3000, n).astype(int).clip(1000, 20000),
        'transaction_frequency': np.random.randint(1, 20, n),
        'past_returns': np.random.normal(8, 5, n).clip(-10, 25),
    }
    df = pd.DataFrame(data)
    # Encode risk tolerance
    df['risk_score'] = df['risk_tolerance'].map({'Low': 0, 'Medium': 1, 'High': 2})
    df.to_csv(file_path, index=False)
    return df

def preprocess_stock_for_lstm(df, seq_length=60):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[['Close']])
    
    X, y = [], []
    for i in range(seq_length, len(scaled_data)):
        X.append(scaled_data[i-seq_length:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y, scaler