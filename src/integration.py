import pandas as pd
import numpy as np
from src.stock_forecasting import predict_future_prices, add_technical_indicators, load_stock_data


def get_market_context():
    """Derive market context from latest stock data and forecast."""
    future_prices, _ = predict_future_prices(days=30)
    df = load_stock_data()
    df = add_technical_indicators(df)

    current_price   = float(df['Close'].iloc[-1])
    forecast_price  = float(future_prices[-1])
    pct_change      = ((forecast_price - current_price) / current_price) * 100
    trend           = "UP" if pct_change > 0 else "DOWN"

    rsi  = float(df['RSI'].iloc[-1])  if 'RSI'  in df.columns else 50.0
    macd = float(df['MACD'].iloc[-1]) if 'MACD' in df.columns else 0.0

    rsi_signal  = "Overbought" if rsi > 70 else ("Oversold" if rsi < 30 else "Neutral")
    macd_signal = "Bullish" if macd > 0 else "Bearish"

    return {
        'trend':          trend,
        'pct_change':     round(pct_change, 2),
        'current_price':  round(current_price, 2),
        'forecast_price': round(forecast_price, 2),
        'rsi':            round(rsi, 1),
        'rsi_signal':     rsi_signal,
        'macd_signal':    macd_signal,
    }


# Recommendation matrix: segment × (trend, rsi_signal) → action
_REC_MATRIX = {
    ('Aggressive', 'UP',   'Oversold'):   ("STRONG BUY",  "Market is oversold and trending up — ideal entry point for aggressive investors."),
    ('Aggressive', 'UP',   'Neutral'):    ("BUY",         "Upward trend with neutral RSI — good opportunity to increase position."),
    ('Aggressive', 'UP',   'Overbought'): ("HOLD/TRIM",   "Market trending up but overbought — consider partial profit-taking."),
    ('Aggressive', 'DOWN', 'Oversold'):   ("BUY DIP",     "Price dipping into oversold territory — potential reversal opportunity."),
    ('Aggressive', 'DOWN', 'Neutral'):    ("REDUCE",      "Downtrend with neutral RSI — reduce exposure and wait for confirmation."),
    ('Aggressive', 'DOWN', 'Overbought'): ("SELL",        "Overbought in a downtrend — high risk, consider exiting positions."),

    ('Moderate', 'UP',   'Oversold'):   ("BUY",         "Gradual accumulation recommended — oversold in uptrend."),
    ('Moderate', 'UP',   'Neutral'):    ("HOLD/ADD",    "Steady uptrend — hold current positions and consider small additions."),
    ('Moderate', 'UP',   'Overbought'): ("HOLD",        "Uptrend but overbought — hold and monitor for pullback."),
    ('Moderate', 'DOWN', 'Oversold'):   ("WATCH",       "Oversold in downtrend — wait for reversal signal before buying."),
    ('Moderate', 'DOWN', 'Neutral'):    ("HOLD",        "Downtrend — hold defensive positions, avoid new entries."),
    ('Moderate', 'DOWN', 'Overbought'): ("REDUCE",      "Overbought in downtrend — reduce risk exposure."),

    ('Conservative', 'UP',   'Oversold'):   ("HOLD",    "Stable uptrend — maintain current safe allocations."),
    ('Conservative', 'UP',   'Neutral'):    ("HOLD",    "Positive trend — stay invested in low-risk assets."),
    ('Conservative', 'UP',   'Overbought'): ("HOLD",    "Market extended — no action needed, maintain safe portfolio."),
    ('Conservative', 'DOWN', 'Oversold'):   ("HOLD",    "Defensive posture — hold bonds/ETFs, avoid equities."),
    ('Conservative', 'DOWN', 'Neutral'):    ("HOLD",    "Downtrend — stay in safe assets, preserve capital."),
    ('Conservative', 'DOWN', 'Overbought'): ("REDUCE",  "Overbought in downtrend — shift to cash or bonds."),
}


def generate_recommendations():
    """Generate personalised recommendations for all customers."""
    customers = pd.read_csv("data/customer_data.csv")
    ctx       = get_market_context()

    rows = []
    for _, row in customers.iterrows():
        segment     = row.get('segment', 'Moderate')
        key         = (segment, ctx['trend'], ctx['rsi_signal'])
        action, reason = _REC_MATRIX.get(key, ("MONITOR", "Insufficient signal — monitor market closely."))

        rows.append({
            'customer_id':      row['customer_id'],
            'segment':          segment,
            'forecast_trend':   ctx['trend'],
            'forecast_return':  f"{ctx['pct_change']:+.1f}%",
            'rsi':              ctx['rsi'],
            'rsi_signal':       ctx['rsi_signal'],
            'macd_signal':      ctx['macd_signal'],
            'recommended_action': action,
            'reason':           reason,
        })

    return pd.DataFrame(rows)
