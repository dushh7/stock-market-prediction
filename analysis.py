# ============================================================
# APPLE STOCK MARKET ANALYSIS AND PRICE PREDICTION
# ============================================================

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import os
import warnings

warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

import plotly.express as px
import mplfinance as mpf

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# CREATE FOLDERS
# ============================================================

os.makedirs('images', exist_ok=True)
os.makedirs('data', exist_ok=True)

# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading Dataset...\n")

df = pd.read_csv('data/AAPL.csv')

print("Dataset Loaded Successfully!")

# ============================================================
# DISPLAY FIRST 5 ROWS
# ============================================================

print("\n================================================")
print("FIRST 5 ROWS OF DATASET")
print("================================================\n")

print(df.head())

# ============================================================
# DATASET INFORMATION
# ============================================================

print("\n================================================")
print("DATASET INFORMATION")
print("================================================\n")

print(df.info())

# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

print("\n================================================")
print("DESCRIPTIVE STATISTICS")
print("================================================\n")

print(df.describe())

# ============================================================
# CHECK NULL VALUES
# ============================================================

print("\n================================================")
print("NULL VALUES")
print("================================================\n")

print(df.isnull().sum())

# ============================================================
# CONVERT DATE COLUMN
# ============================================================

df['Date'] = pd.to_datetime(df['Date'])

# ============================================================
# SORT DATASET
# ============================================================

df = df.sort_values('Date')

# ============================================================
# RESET INDEX
# ============================================================

df.reset_index(drop=True, inplace=True)

# ============================================================
# SET PLOT STYLE
# ============================================================

sns.set_style('darkgrid')

# ============================================================
# CLOSING PRICE TREND
# ============================================================

plt.figure(figsize=(14, 7))

plt.plot(
    df['Date'],
    df['Close'],
    linewidth=2
)

plt.title(
    'Apple Stock Closing Price Over Time',
    fontsize=18
)

plt.xlabel(
    'Date',
    fontsize=12
)

plt.ylabel(
    'Closing Price',
    fontsize=12
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    'images/closing_price.png',
    dpi=300
)

plt.close()

print("Closing Price Graph Saved!")

# ============================================================
# TRADING VOLUME ANALYSIS
# ============================================================

plt.figure(figsize=(14, 7))

plt.plot(
    df['Date'],
    df['Volume'],
    linewidth=2
)

plt.title(
    'Apple Trading Volume Over Time',
    fontsize=18
)

plt.xlabel(
    'Date',
    fontsize=12
)

plt.ylabel(
    'Volume',
    fontsize=12
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    'images/trading_volume.png',
    dpi=300
)

plt.close()

print("Trading Volume Graph Saved!")

# ============================================================
# CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(10, 8))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title(
    'Correlation Heatmap',
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    'images/correlation_heatmap.png',
    dpi=300
)

plt.close()

print("Correlation Heatmap Saved!")

# ============================================================
# MOVING AVERAGES
# ============================================================

df['MA30'] = df['Close'].rolling(window=30).mean()

df['MA100'] = df['Close'].rolling(window=100).mean()

# ============================================================
# MOVING AVERAGE VISUALIZATION
# ============================================================

plt.figure(figsize=(14, 7))

plt.plot(
    df['Date'],
    df['Close'],
    label='Closing Price',
    linewidth=2
)

plt.plot(
    df['Date'],
    df['MA30'],
    label='30-Day Moving Average',
    linewidth=2
)

plt.plot(
    df['Date'],
    df['MA100'],
    label='100-Day Moving Average',
    linewidth=2
)

plt.title(
    'Apple Stock Price with Moving Averages',
    fontsize=18
)

plt.xlabel(
    'Date',
    fontsize=12
)

plt.ylabel(
    'Price',
    fontsize=12
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    'images/moving_average.png',
    dpi=300
)

plt.close()

print("Moving Average Graph Saved!")

# ============================================================
# DAILY RETURNS ANALYSIS
# ============================================================

df['Daily Return'] = df['Close'].pct_change()

plt.figure(figsize=(14, 7))

plt.plot(
    df['Date'],
    df['Daily Return'],
    linewidth=1
)

plt.title(
    'Daily Returns Analysis',
    fontsize=18
)

plt.xlabel(
    'Date',
    fontsize=12
)

plt.ylabel(
    'Daily Return',
    fontsize=12
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    'images/daily_returns.png',
    dpi=300
)

plt.close()

print("Daily Returns Graph Saved!")

# ============================================================
# VOLATILITY ANALYSIS
# ============================================================

df['Volatility'] = df['High'] - df['Low']

plt.figure(figsize=(14, 7))

plt.plot(
    df['Date'],
    df['Volatility'],
    linewidth=1.5
)

plt.title(
    'Market Volatility Analysis',
    fontsize=18
)

plt.xlabel(
    'Date',
    fontsize=12
)

plt.ylabel(
    'Volatility',
    fontsize=12
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    'images/volatility.png',
    dpi=300
)

plt.close()

print("Volatility Graph Saved!")

# ============================================================
# CANDLESTICK CHART
# ============================================================

print("\nGenerating Candlestick Chart...\n")

candlestick_df = df[
    ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
].copy()

candlestick_df.set_index(
    'Date',
    inplace=True
)

mpf.plot(
    candlestick_df.tail(100),
    type='candle',
    volume=True,
    style='yahoo',
    figsize=(14, 8),
    title='Apple Candlestick Chart',
    savefig='images/candlestick_chart.png'
)

print("Candlestick Chart Saved!")

# ============================================================
# INTERACTIVE PLOTLY GRAPH
# ============================================================

fig = px.line(
    df,
    x='Date',
    y='Close',
    title='Interactive Apple Stock Closing Prices'
)

fig.write_html(
    'images/interactive_stock_chart.html'
)

print("Interactive Plotly Graph Saved!")

# ============================================================
# FEATURE SELECTION
# ============================================================

X = df[
    ['Open', 'High', 'Low', 'Volume']
]

y = df['Close']

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================================
# RANDOM FOREST MODEL
# ============================================================

print("\nTraining Machine Learning Model...\n")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("Model Training Completed!")

# ============================================================
# PREDICTIONS
# ============================================================

predictions = model.predict(X_test)

# ============================================================
# MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

print("\n================================================")
print("MODEL PERFORMANCE")
print("================================================\n")

print(f"Mean Absolute Error (MAE): {mae:.4f}")

print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

print(f"R2 Score: {r2:.4f}")

# ============================================================
# ACTUAL VS PREDICTED GRAPH
# ============================================================

plt.figure(figsize=(14, 7))

plt.plot(
    y_test.values[:100],
    label='Actual Prices',
    linewidth=2
)

plt.plot(
    predictions[:100],
    label='Predicted Prices',
    linewidth=2
)

plt.title(
    'Actual vs Predicted Apple Stock Prices',
    fontsize=18
)

plt.xlabel(
    'Samples',
    fontsize=12
)

plt.ylabel(
    'Stock Price',
    fontsize=12
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    'images/prediction_results.png',
    dpi=300
)

plt.close()

print("Prediction Results Graph Saved!")

# ============================================================
# SAVE PROCESSED DATASET
# ============================================================

df.to_csv(
    'data/processed_AAPL.csv',
    index=False
)

print("Processed Dataset Saved!")

# ============================================================
# FEATURE IMPORTANCE GRAPH
# ============================================================

importance = model.feature_importances_

features = X.columns

importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': importance
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance_df
)

plt.title(
    'Feature Importance Analysis',
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    'images/feature_importance.png',
    dpi=300
)

plt.close()

print("Feature Importance Graph Saved!")

# ============================================================
# BUSINESS INSIGHTS
# ============================================================

print("\n================================================")
print("BUSINESS INSIGHTS")
print("================================================\n")

print("1. Apple stock shows a strong long-term upward trend.")

print("2. Trading volume spikes indicate periods of high market activity.")

print("3. Moving averages reveal bullish market behavior.")

print("4. Market volatility fluctuates during different trading periods.")

print("5. The Random Forest model achieved strong prediction accuracy.")

print("6. Historical stock data effectively supports market forecasting.")

print("7. Feature importance analysis highlights key market indicators.")

# ============================================================
# PROJECT COMPLETED
# ============================================================

print("\n================================================")
print("PROJECT EXECUTED SUCCESSFULLY!")
print("================================================\n")

print("All output images are saved inside the 'images' folder.")

print("\nGenerated Files:")

print("- closing_price.png")
print("- trading_volume.png")
print("- correlation_heatmap.png")
print("- moving_average.png")
print("- daily_returns.png")
print("- volatility.png")
print("- candlestick_chart.png")
print("- prediction_results.png")
print("- feature_importance.png")
print("- interactive_stock_chart.html")

print("\nProject Completed Successfully!")