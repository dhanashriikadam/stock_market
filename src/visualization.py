import plotly.graph_objects as go
import plotly.express as px
import pandas as pd


def standardize_ohlc(df):
    """Standardize OHLC column names for plotting functions"""
    df = df.copy()
    col_map = {}
    
    for col in df.columns:
        lower_col = str(col).lower().replace(" ", "_").replace("-", "_")
        if lower_col in ['open', 'o']:
            col_map[col] = 'Open'
        elif lower_col in ['high', 'h']:
            col_map[col] = 'High'
        elif lower_col in ['low', 'l']:
            col_map[col] = 'Low'
        elif lower_col in ['close', 'c', 'adj_close', 'adj close']:
            col_map[col] = 'Close'
        elif lower_col in ['volume', 'vol']:
            col_map[col] = 'Volume'
        elif lower_col in ['date', 'datetime']:
            col_map[col] = 'Date'
    
    if col_map:
        df = df.rename(columns=col_map)
    
    return df


def plot_stock_forecast(df_hist, future_prices, future_dates):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_hist.index, 
        y=df_hist['Close'], 
        name='Historical', 
        line=dict(color='#00BFFF')
    ))
    fig.add_trace(go.Scatter(
        x=future_dates, 
        y=future_prices, 
        name='Forecast', 
        line=dict(color='#FF4444', dash='dash')
    ))
    
    fig.update_layout(
        title="Stock Price Forecast",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        template="plotly_dark",
        height=600,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_candlestick(df):
    """Improved Candlestick Plot with robust column handling"""
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No Data Available", showarrow=False, font=dict(size=20))
        return fig

    df = standardize_ohlc(df)

    # Check if we have required columns
    required = ['Open', 'High', 'Low', 'Close']
    missing = [col for col in required if col not in df.columns]

    if missing:
        # Try to use first 4 numeric columns as fallback
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        if len(numeric_cols) >= 4:
            rename_dict = dict(zip(numeric_cols[:4], required))
            df = df.rename(columns=rename_dict)
        else:
            fig = go.Figure()
            fig.add_annotation(
                text=f"Missing OHLC columns: {missing}<br>Available: {list(df.columns)}",
                showarrow=False, font=dict(size=16, color="red")
            )
            return fig

    # Ensure index is datetime for proper x-axis
    x_data = df.index if df.index.name in ['Date', 'date'] or isinstance(df.index, pd.DatetimeIndex) else df.get('Date', df.index)

    fig = go.Figure(data=[go.Candlestick(
        x=x_data,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        increasing_line_color='#00FF88',
        decreasing_line_color='#FF4444',
        increasing_fillcolor='#00FF88',
        decreasing_fillcolor='#FF4444'
    )])
    
    fig.update_layout(
        title="Candlestick Chart with Technical Indicators",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        height=650,
        template="plotly_dark",
        xaxis_rangeslider_visible=True,
        hovermode="x unified"
    )
    return fig


def plot_macd(df):
    if df.empty or 'MACD' not in df.columns or 'Signal_Line' not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="MACD data not available", showarrow=False, font=dict(size=18))
        return fig
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['MACD'], 
                           name='MACD', line=dict(color='#00BFFF')))
    fig.add_trace(go.Scatter(x=df.index, y=df['Signal_Line'], 
                           name='Signal Line', line=dict(color='#FFAA00')))
    
    # Add histogram if available
    if 'MACD_Hist' in df.columns:
        fig.add_trace(go.Bar(x=df.index, y=df['MACD_Hist'], 
                           name='Histogram', marker_color='#888888', opacity=0.6))
    
    fig.update_layout(
        title="MACD Indicator",
        xaxis_title="Date",
        yaxis_title="MACD",
        height=450,
        template="plotly_dark",
        legend=dict(orientation="h", y=1.1)
    )
    return fig


def plot_customer_segments(df):
    if df.empty or 'income' not in df.columns or 'investment_amount' not in df.columns:
        return px.scatter(title="Customer Segments: Income vs Investment")
    
    fig = px.scatter(
        df, 
        x='income', 
        y='investment_amount', 
        color='segment',
        hover_data=['age', 'past_returns'],
        title="Customer Segments: Income vs Investment Amount",
        template="plotly_dark", 
        height=600,
        color_discrete_sequence=['#00FF88', '#FFD700', '#FF4444']
    )
    fig.update_traces(marker=dict(size=12, opacity=0.8))
    return fig


def plot_segment_radar(df):
    if 'segment' not in df.columns:
        return None
    
    fig = go.Figure()
    
    for seg in df['segment'].unique():
        seg_data = df[df['segment'] == seg].mean(numeric_only=True)
        
        # Normalize values for radar chart
        r_values = [
            seg_data.get('age', 35) / 80 * 100,                    # Age (normalized)
            min(seg_data.get('income', 50000) / 1000, 200),       # Income in k (capped)
            min(seg_data.get('investment_amount', 10000) / 100, 100),  # Investment
            seg_data.get('past_returns', 8) + 10                   # Returns offset
        ]
        
        fig.add_trace(go.Scatterpolar(
            r=r_values,
            theta=['Age', 'Income (k)', 'Investment', 'Returns'],
            name=seg,
            fill='toself',
            opacity=0.7
        ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="Segment Radar Chart - Average Profile",
        template="plotly_dark",
        height=600,
        showlegend=True
    )
    return fig


def plot_segment_distribution(df):
    if 'segment' not in df.columns:
        return None
    
    counts = df['segment'].value_counts()
    
    fig = px.pie(
        names=counts.index, 
        values=counts.values, 
        hole=0.65,
        title="Customer Segment Distribution",
        template="plotly_dark",
        color_discrete_sequence=['#00FF88', '#FFD700', '#FF4444']
    )
    
    fig.update_traces(textinfo='percent+label', hoverinfo='label+value+percent')
    return fig