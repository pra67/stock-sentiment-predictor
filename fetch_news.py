import requests
import pandas as pd
import os
from datetime import datetime, timedelta

NEWS_API_KEY = "f1b8b026e46723849030edb9c899e7ab"
BASE_URL = "https://newsapi.org/v2/everything"

def fetch_news(ticker_symbol, company_name, days_back=30):
    """
    Fetches recent news headlines for a stock from NewsAPI.
    Free tier allows last 30 days of articles.
    """
    print(f"Fetching news for {company_name} ({ticker_symbol})...")

    end_date = datetime.today()
    start_date = end_date - timedelta(days=days_back)

    params = {
        "q": f"{company_name} OR {ticker_symbol} stock",
        "from": start_date.strftime("%Y-%m-%d"),
        "to": end_date.strftime("%Y-%m-%d"),
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 100,
        "apiKey": NEWS_API_KEY,
    }

    response = requests.get(BASE_URL, params=params)
    data = response.json()

    if data.get("status") != "ok":
        print(f"API error: {data.get('message')}")
        return None

    articles = data.get("articles", [])
    if not articles:
        print("No articles found.")
        return None

    rows = []
    for article in articles:
        rows.append({
            "date": article["publishedAt"][:10],
            "title": article.get("title", ""),
            "description": article.get("description", ""),
        })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df.dropna(subset=["title"], inplace=True)

    os.makedirs("data/raw", exist_ok=True)
    path = f"data/raw/{ticker_symbol}_news.csv"
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} articles to {path}")
    return df


TICKER_COMPANY_MAP = {
    "AAPL": "Apple",
    "TSLA": "Tesla",
    "GOOGL": "Google",
}

if __name__ == "__main__":
    for ticker, company in TICKER_COMPANY_MAP.items():
        fetch_news(ticker, company)
