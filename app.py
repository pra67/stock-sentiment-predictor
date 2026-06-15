import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import os
import requests
from datetime import datetime, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Sentiment Predictor",
    page_icon="📈",
    layout="wide"
)

NEWS_API_KEY = "f1b8b026e46723849030edb9c899e7ab"
TICKERS = {
    "Apple (AAPL)":  "AAPL",
    "Tesla (TSLA)":  "TSLA",
    "Google (GOOGL)": "GOOGL",
}
analyzer = SentimentIntensityAnalyzer()

# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_stock(ticker, period="6mo"):
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    df.index = pd.to_datetime(df.index)
    return df

@st.cache_data(ttl=3600)
def load_news(ticker, company):
    end   = datetime.today()
    start = end - timedelta(days=28)
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": f"{company} OR {ticker} stock",
        "from": start.strftime("%Y-%m-%d"),
        "to":   end.strftime("%Y-%m-%d"),
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 50,
        "apiKey": NEWS_API_KEY,
    }
    resp = requests.get(url, params=params)
    data = resp.json()
    articles = data.get("articles", [])
    rows = []
    for a in articles:
        text  = (a.get("title") or "") + " " + (a.get("description") or "")
        score = analyzer.polarity_scores(text)["compound"]
        rows.append({
            "date":  a["publishedAt"][:10],
            "title": a.get("title", ""),
            "score": score,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df

def compute_rsi(series, period=14):
    delta    = series.diff()
    gain     = delta.clip(lower=0).rolling(period).mean()
    loss     = (-delta.clip(upper=0)).rolling(period).mean()
    rs       = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))

def make_prediction(ticker, price_df, sentiment_score):
    model_path  = f"models/{ticker}_model.pkl"
    scaler_path = f"models/{ticker}_scaler.pkl"
    if not os.path.exists(model_path):
        return None, None

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    df = price_df.copy()
    df["ma_7"]         = df["Close"].rolling(7).mean()
    df["ma_21"]        = df["Close"].rolling(21).mean()
    df["ma_cross"]     = (df["ma_7"] > df["ma_21"]).astype(int)
    df["rsi"]          = compute_rsi(df["Close"])
    df["daily_return"] = df["Close"].pct_change()
    df["volatility"]   = df["daily_return"].rolling(7).std()
    df["volume_change"]= df["Volume"].pct_change()
    df["sentiment_score"] = sentiment_score
    df.dropna(inplace=True)

    feature_cols = [
        "Open","High","Low","Close","Volume",
        "ma_7","ma_21","ma_cross","rsi",
        "daily_return","volatility","volume_change","sentiment_score"
    ]
    latest = df[feature_cols].iloc[[-1]]
    scaled = scaler.transform(latest)
    pred   = model.predict(scaled)[0]
    proba  = model.predict_proba(scaled)[0][pred]
    return pred, proba


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Settings")
selected_name   = st.sidebar.selectbox("Select stock", list(TICKERS.keys()))
selected_ticker = TICKERS[selected_name]
selected_company = selected_name.split(" (")[0]
period = st.sidebar.selectbox("Price history", ["1mo","3mo","6mo","1y"], index=2)

st.sidebar.markdown("---")
st.sidebar.markdown("**About**")
st.sidebar.markdown(
    "Predicts next-day stock direction by combining "
    "technical indicators with NLP sentiment analysis on recent news."
)

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("📈 Stock Price Predictor with Sentiment Analysis")
st.caption(f"Last updated: {datetime.now().strftime('%d %b %Y, %H:%M')}")

with st.spinner("Loading data..."):
    price_df = load_stock(selected_ticker, period)
    news_df  = load_news(selected_ticker, selected_company)

if price_df.empty:
    st.error("Could not load price data. Try a different ticker.")
    st.stop()

# ── KPI row ───────────────────────────────────────────────────────────────────
latest_close = float(price_df["Close"].iloc[-1])
prev_close   = float(price_df["Close"].iloc[-2])
change_pct   = (latest_close - prev_close) / prev_close * 100
avg_sentiment = float(news_df["score"].mean()) if not news_df.empty else 0.0
sentiment_label = "Positive 😊" if avg_sentiment > 0.05 else ("Negative 😟" if avg_sentiment < -0.05 else "Neutral 😐")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Current Price", f"${latest_close:.2f}", f"{change_pct:+.2f}%")
col2.metric("52-week High", f"${float(price_df['High'].max()):.2f}")
col3.metric("52-week Low",  f"${float(price_df['Low'].min()):.2f}")
col4.metric("News Sentiment", sentiment_label, f"{avg_sentiment:+.3f}")

st.divider()

# ── Price chart ───────────────────────────────────────────────────────────────
col_chart, col_pred = st.columns([2, 1])

with col_chart:
    st.subheader(f"{selected_name} — Closing Price")
    chart_data = price_df[["Close"]].copy()
    chart_data["MA 7d"]  = chart_data["Close"].rolling(7).mean()
    chart_data["MA 21d"] = chart_data["Close"].rolling(21).mean()
    st.line_chart(chart_data)

with col_pred:
    st.subheader("Tomorrow's Prediction")
    pred, proba = make_prediction(selected_ticker, price_df, avg_sentiment)

    if pred is None:
        st.info(
            "No trained model found for this ticker.\n\n"
            "Run `python src/model.py` to train models first, "
            "then restart the app."
        )
    else:
        direction = "UP ▲" if pred == 1 else "DOWN ▼"
        color     = "green" if pred == 1 else "red"
        st.markdown(
            f"<h1 style='color:{color}; font-size:48px; text-align:center'>{direction}</h1>",
            unsafe_allow_html=True
        )
        st.metric("Confidence", f"{proba:.0%}")
        st.progress(float(proba))
        st.caption(
            "Based on technical indicators (RSI, MA, volatility) "
            "combined with 28-day news sentiment."
        )

st.divider()

# ── RSI chart ─────────────────────────────────────────────────────────────────
st.subheader("RSI — Relative Strength Index")
rsi_series = compute_rsi(price_df["Close"]).dropna()
rsi_df = pd.DataFrame({"RSI": rsi_series})
st.line_chart(rsi_df)
st.caption("RSI > 70 = potentially overbought | RSI < 30 = potentially oversold")

st.divider()

# ── Sentiment timeline ────────────────────────────────────────────────────────
st.subheader("📰 Daily News Sentiment (last 28 days)")
if news_df.empty:
    st.warning("No news articles found. Check your API key or try another ticker.")
else:
    daily_sent = news_df.groupby("date")["score"].mean().reset_index()
    daily_sent.set_index("date", inplace=True)
    st.bar_chart(daily_sent)

    st.subheader("Latest Headlines")
    for _, row in news_df.head(8).iterrows():
        label = "🟢" if row["score"] > 0.05 else ("🔴" if row["score"] < -0.05 else "⚪")
        st.markdown(f"{label} **{row['title']}** &nbsp; `{row['score']:+.2f}`")

st.divider()
st.caption(
    "Built with Python · Scikit-learn · yfinance · VADER NLP · Streamlit | "
    "Pranav Rathore — github.com/pranavr"
)
