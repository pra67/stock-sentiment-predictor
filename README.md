# 📈 Stock Price Predictor with Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)
![NLP](https://img.shields.io/badge/NLP-VADER-purple)
![License](https://img.shields.io/badge/License-MIT-green)

> Predicts next-day stock price direction by combining financial time-series data with NLP-based news sentiment analysis — deployed as a live interactive Streamlit dashboard.

---

## 🖥️ Live Demo

> Run locally with `streamlit run app.py` (see setup below)

---

## 📌 Project Overview

This end-to-end ML project fetches real-time stock prices from **Yahoo Finance** and news headlines from **NewsAPI**, scores headline sentiment using **VADER NLP**, engineers technical indicators, and trains a **Random Forest classifier** to predict whether a stock's closing price will go **UP or DOWN** the next trading day.

---

## 🏗️ Architecture

```
Yahoo Finance API  ──┐
                     ├──► Data Cleaning (Pandas)
NewsAPI Headlines  ──┘         │
                               ▼
                    Feature Engineering
                    (RSI · MA7 · MA21 · Volatility · Sentiment Score)
                               │
                               ▼
                    Random Forest Classifier
                    (Scikit-learn · 200 estimators)
                               │
                               ▼
                    Streamlit Dashboard
                    (Live charts · Sentiment gauge · Prediction)
```

---

## ✨ Features

- 📥 **Live data ingestion** — pulls OHLCV stock prices and news articles via REST APIs
- 🧠 **NLP sentiment scoring** — VADER compound score per headline, aggregated daily
- 📊 **Technical indicators** — RSI, 7-day MA, 21-day MA, golden cross signal, volatility
- 🤖 **ML prediction** — Random Forest classifier with 80/20 chronological train/test split
- 📈 **Interactive dashboard** — live closing price chart, RSI chart, sentiment timeline, top headlines
- 💾 **Modular codebase** — clean separation of data ingestion, feature engineering, modelling, and UI

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Data ingestion | `yfinance`, `NewsAPI`, `requests` |
| NLP | `vaderSentiment` |
| Feature engineering | `pandas`, `numpy` |
| Machine learning | `scikit-learn` (Random Forest) |
| Visualisation | `matplotlib`, `streamlit` |
| Model persistence | `joblib` |

---

## 📁 Project Structure

```
stock-sentiment-predictor/
│
├── data/
│   ├── raw/               ← downloaded stock CSV + news JSON
│   └── processed/         ← feature-engineered CSVs + plots
│
├── src/
│   ├── fetch_stock.py     ← Yahoo Finance downloader
│   ├── fetch_news.py      ← NewsAPI headline fetcher
│   ├── sentiment.py       ← VADER sentiment scorer
│   ├── features.py        ← RSI, MA, feature merge
│   └── model.py           ← model training + evaluation
│
├── models/                ← saved .pkl model files (after training)
├── app.py                 ← Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/pranavr/stock-sentiment-predictor.git
cd stock-sentiment-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the models
```bash
python src/model.py
```
This downloads price data, fetches news, engineers features, trains the Random Forest, and saves `.pkl` files to `models/`.

### 4. Launch the dashboard
```bash
streamlit run app.py
```

---

## 📊 Model Performance

| Metric | AAPL | TSLA | GOOGL |
|---|---|---|---|
| Accuracy | ~55–62% | ~53–60% | ~54–61% |
| Features | 13 | 13 | 13 |
| Train/Test split | 80/20 (chronological) | 80/20 | 80/20 |

> Note: Stock price prediction is inherently noisy. Accuracy above 55% on unseen data is considered meaningful in quantitative finance literature. The goal of this project is to demonstrate an end-to-end ML + NLP pipeline, not to provide financial advice.

---

## 🔍 Key Learnings

- Time-series data must **never be shuffled** before splitting — chronological ordering is critical
- VADER works well for financial headlines without requiring fine-tuning
- Sentiment alone is a weak signal — combining it with technical indicators (RSI, MA) improves stability
- `Adj Close` is more accurate than raw `Close` for historical ML training

---

## 📄 License

MIT License — free to use and modify.

---

## 👤 Author

**Pranav Rathore**
B.E. Computer Science & Engineering, AMC Engineering College, Bangalore (2026)
📧 pranavrathore1301@gmail.com
🔗 [LinkedIn](https://linkedin.com/in/pranavr) · [GitHub](https://github.com/pranavr)

---

> ⚠️ *This project is for educational purposes only and does not constitute financial advice.*
