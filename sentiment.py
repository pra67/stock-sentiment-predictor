import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import os

analyzer = SentimentIntensityAnalyzer()

def score_headline(text):
    """
    Returns a compound sentiment score between -1 (negative) and +1 (positive).
    Score > 0.05  → Positive
    Score < -0.05 → Negative
    Between       → Neutral
    """
    if not isinstance(text, str) or text.strip() == "":
        return 0.0
    return analyzer.polarity_scores(text)["compound"]


def get_daily_sentiment(ticker_symbol):
    """
    Loads news CSV, scores each headline, aggregates to a daily mean score.
    Returns a DataFrame indexed by date with column 'sentiment_score'.
    """
    path = f"data/raw/{ticker_symbol}_news.csv"
    if not os.path.exists(path):
        print(f"News file not found: {path}. Run fetch_news.py first.")
        return None

    df = pd.read_csv(path, parse_dates=["date"])

    # Combine title + description for richer signal
    df["text"] = df["title"].fillna("") + " " + df["description"].fillna("")
    df["score"] = df["text"].apply(score_headline)

    daily = df.groupby("date")["score"].mean().reset_index()
    daily.columns = ["date", "sentiment_score"]
    daily["date"] = pd.to_datetime(daily["date"])
    daily.set_index("date", inplace=True)

    print(f"Computed daily sentiment for {len(daily)} days")
    return daily


if __name__ == "__main__":
    for ticker in ["AAPL", "TSLA", "GOOGL"]:
        result = get_daily_sentiment(ticker)
        if result is not None:
            print(result.tail())
