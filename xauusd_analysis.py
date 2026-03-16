import warnings
warnings.filterwarnings('ignore')

from openbb import obb
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from scipy.signal import find_peaks

# ─────────────────────────────────────────
# FETCH XAUUSD DATA (1 Year)
# ─────────────────────────────────────────
print("Fetching XAUUSD data...")

xau = obb.equity.price.historical(
    symbol="GC=F",
    provider="yfinance",
    start_date=(datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
).to_df()

print(f"Fetched {len(xau)} candles")

# ─────────────────────────────────────────
# INDICATORS
# ─────────────────────────────────────────

# Moving Averages
xau['SMA_20']  = xau['close'].rolling(20).mean()
xau['SMA_50']  = xau['close'].rolling(50).mean()
xau['SMA_200'] = xau['close'].rolling(200).mean()

# Bollinger Bands
xau['BB_mid']   = xau['close'].rolling(20).mean()
xau['BB_std']   = xau['close'].rolling(20).std()
xau['BB_upper'] = xau['BB_mid'] + (xau['BB_std'] * 2)
xau['BB_lower'] = xau['BB_mid'] - (xau['BB_std'] * 2)
xau['BB_width'] = (xau['BB_upper'] - xau['BB_lower']) / xau['BB_mid']

# RSI (14)
delta = xau['close'].diff()
gain  = delta.where(delta > 0, 0).rolling(14).mean()
loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs    = gain / loss
xau['RSI'] = 100 - (100 / (1 + rs))

# MACD (12/26/9)
exp1          = xau['close'].ewm(span=12).mean()
exp2          = xau['close'].ewm(span=26).mean()
xau['MACD']        = exp1 - exp2
xau['MACD_signal'] = xau['MACD'].ewm(span=9).mean()
xau['MACD_hist']   = xau['MACD'] - xau['MACD_signal']

# ATR (14)
xau['TR'] = np.maximum(
    xau['high'] - xau['low'],
    np.maximum(
        abs(xau['high'] - xau['close'].shift()),
        abs(xau['low']  - xau['close'].shift())
    )
)
xau['ATR'] = xau['TR'].rolling(14).mean()

# ─────────────────────────────────────────
# SUPPORT & RESISTANCE
# ─────────────────────────────────────────
peaks_high, _ = find_peaks(xau['high'],  distance=20, prominence=xau['high'].std())
peaks_low,  _ = find_peaks(-xau['low'],  distance=20, prominence=xau['low'].std())

resistance_levels = xau['high'].iloc[peaks_high].nlargest(3).values
support_levels    = xau['low'].iloc[peaks_low].nsmallest(3).values

# ─────────────────────────────────────────
# TERMINAL OUTPUT
# ─────────────────────────────────────────
current_price = xau['close'].iloc[-1]
rsi_val       = xau['RSI'].iloc[-1]
macd_val      = xau['MACD'].iloc[-1]
signal_val    = xau['MACD_signal'].iloc[-1]
atr_val       = xau['ATR'].iloc[-1]
bb_width      = xau['BB_width'].iloc[-1]

print("\n" + "="*50)
print("         XAUUSD TECHNICAL ANALYSIS")
print("="*50)
print(f"Current Price  : ${current_price:,.2f}")
print(f"RSI (14)       : {rsi_val:.2f}  {'⚠ OVERBOUGHT' if rsi_val > 70 else '⚠ OVERSOLD' if rsi_val < 30 else '✓ NEUTRAL'}")
print(f"MACD           : {'BULLISH' if macd_val > signal_val else 'BEARISH'} ({macd_val:.4f})")
print(f"ATR (14)       : ${atr_val:.2f}  (daily range expectation)")
print(f"BB Width       : {bb_width:.4f}  {'(High volatility)' if bb_width > 0.03 else '(Low volatility - squeeze)'}")
print(f"\nResistance     : {', '.join([f'${x:,.2f}' for x in resistance_levels])}")
print(f"Support        : {', '.join([f'${x:,.2f}' for x in support_levels])}")
print("="*50)

# ─────────────────────────────────────────
# CHART
# ─────────────────────────────────────────
fig = make_subplots(
    rows=5, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    row_heights=[0.4, 0.15, 0.15, 0.15, 0.15],
    subplot_titles=(
        'XAUUSD Price Action + Bollinger Bands',
        'Volume',
        'RSI (14)',
        'MACD (12/26/9)',
        'ATR - Volatility'
    )
)

# Candlesticks
fig.add_trace(go.Candlestick(
    x=xau.index,
    open=xau['open'], high=xau['high'],
    low=xau['low'],   close=xau['close'],
    name='XAUUSD',
    increasing_line_color='#00ff41',
    decreasing_line_color='#ff4444'
), row=1, col=1)

# MAs
fig.add_trace(go.Scatter(x=xau.index, y=xau['SMA_20'],  name='SMA 20',  line=dict(color='cyan',   width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=xau.index, y=xau['SMA_50'],  name='SMA 50',  line=dict(color='yellow', width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=xau.index, y=xau['SMA_200'], name='SMA 200', line=dict(color='red',    width=2)), row=1, col=1)

# Bollinger Bands
fig.add_trace(go.Scatter(x=xau.index, y=xau['BB_upper'], name='BB Upper', line=dict(color='gray', dash='dash', width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=xau.index, y=xau['BB_lower'], name='BB Lower', line=dict(color='gray', dash='dash', width=1), fill='tonexty', fillcolor='rgba(128,128,128,0.1)'), row=1, col=1)

# Support & Resistance
for level in resistance_levels:
    fig.add_hline(y=level, line_dash="dot", line_color="red",   opacity=0.6, row=1, col=1)
for level in support_levels:
    fig.add_hline(y=level, line_dash="dot", line_color="green", opacity=0.6, row=1, col=1)

# Volume
fig.add_trace(go.Bar(x=xau.index, y=xau['volume'], name='Volume', marker_color='rgba(255,165,0,0.4)'), row=2, col=1)

# RSI
fig.add_trace(go.Scatter(x=xau.index, y=xau['RSI'], name='RSI', line=dict(color='orange', width=2)), row=3, col=1)
fig.add_hline(y=70, line_dash="dash", line_color="red",   opacity=0.5, row=3, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=3, col=1)
fig.add_hline(y=50, line_dash="dot",  line_color="gray",  opacity=0.3, row=3, col=1)

# MACD
fig.add_trace(go.Scatter(x=xau.index, y=xau['MACD'],        name='MACD',      line=dict(color='#00bfff', width=1.5)), row=4, col=1)
fig.add_trace(go.Scatter(x=xau.index, y=xau['MACD_signal'], name='Signal',    line=dict(color='red',     width=1.5)), row=4, col=1)
fig.add_trace(go.Bar(    x=xau.index, y=xau['MACD_hist'],   name='Histogram', marker_color='gray'),                  row=4, col=1)

# ATR
fig.add_trace(go.Scatter(x=xau.index, y=xau['ATR'], name='ATR', line=dict(color='purple', width=2), fill='tozeroy'), row=5, col=1)

fig.update_layout(
    title='XAUUSD Complete Technical Analysis Dashboard',
    template='plotly_dark',
    height=1400,
    showlegend=True,
    xaxis_rangeslider_visible=False
)

fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
fig.update_yaxes(title_text="Volume",      row=2, col=1)
fig.update_yaxes(title_text="RSI",         row=3, col=1)
fig.update_yaxes(title_text="MACD",        row=4, col=1)
fig.update_yaxes(title_text="ATR",         row=5, col=1)

fig.show()
print("\nChart opened in browser!")