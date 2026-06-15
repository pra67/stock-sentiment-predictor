import pandas as pd
import numpy as np
import os


def compute_rsi(series, period=14):
    """
    Computes Relative Strength Index (RSI).
    RSI > 70 = overbought, RSI < 30 = oversold.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))


def build_features(ticker_symbol, sentiment_df):
    """
    Loads raw stock prices, computes technical indicators,
    merges with sentiment scores, and creates the ML target label.

    Target: 1 if next day's Close > today's Close, else 0
    """
    price_path = f"data/raw/{ticker_symbol}_prices.csv"
    if not os.path.exists(price_path):
        print(f"Price file not found: {price_path}. Run fetch_stock.py first.")
        return None

    df = pd.read_csv(price_path, parse_dates=["Date"], index_col="Date")

    # Technical indicators
    df["ma_7"]  = df["Close"].rolling(window=7).mean()
    df["ma_21"] = df["Close"].rolling(window=21).mean()
    df["ma_cross"] = (df["ma_7"] > df["ma_21"]).astype(int)  # golden cross signal
    df["rsi"] = compute_rsi(df["Close"])
    df["daily_return"] = df["Close"].pct_change()
    df["volatility"]   = df["daily_return"].rolling(window=7).std()
    df["volume_change"] = df["Volume"].pct_change()

    # Merge sentiment
    if sentiment_df is not None:
        df = df.join(sentiment_df, how="left")
        df["sentiment_score"] = df["sentiment_score"].fillna(0.0)
    else:
        df["sentiment_score"] = 0.0

    # Target label: will price go UP tomorrow?
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    # Drop rows with NaN from rolling windows
    df.dropna(inplace=True)

    feature_cols = [
        "Open", "High", "Low", "Close", "Volume",
        "ma_7", "ma_21", "ma_cross", "rsi",
        "daily_return", "volatility", "volume_change",
        "sentiment_score"
    ]

    os.makedirs("data/processed", exist_ok=True)
    out_path = f"data/processed/{ticker_symbol}_features.csv"
    df[feature_cols + ["target"]].to_csv(out_path)
    print(f"Saved feature set ({len(df)} rows) to {out_path}")

    return df[feature_cols], df["target"]


if __name__ == "__main__":
    from sentiment import get_daily_sentiment
    for ticker in ["AAPL", "TSLA", "GOOGL"]:
        sentiment = get_daily_sentiment(ticker)
        build_features(ticker, sentiment)
