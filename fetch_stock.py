import yfinance as yf
import pandas as pd
import os

def fetch_stock_data(ticker_symbol, start="2022-01-01", end="2024-12-31"):
    """
    Downloads historical stock data from Yahoo Finance.
    Uses Adj Close for ML accuracy (accounts for splits & dividends).
    """
    print(f"Fetching stock data for {ticker_symbol}...")
    df = yf.download(ticker_symbol, start=start, end=end, auto_adjust=True)

    if df.empty:
        print(f"No data found for {ticker_symbol}")
        return None

    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.dropna(inplace=True)
    df.index = pd.to_datetime(df.index)

    os.makedirs("data/raw", exist_ok=True)
    path = f"data/raw/{ticker_symbol}_prices.csv"
    df.to_csv(path)
    print(f"Saved {len(df)} rows to {path}")
    return df


if __name__ == "__main__":
    for ticker in ["AAPL", "TSLA", "GOOGL"]:
        fetch_stock_data(ticker)
