import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def train_model(ticker_symbol):
    """
    Loads processed feature CSV, trains a Random Forest classifier,
    evaluates on a held-out test set, and saves the model + scaler.
    """
    path = f"data/processed/{ticker_symbol}_features.csv"
    if not os.path.exists(path):
        print(f"Feature file not found: {path}. Run features.py first.")
        return None

    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    X = df.drop(columns=["target"])
    y = df["target"]

    # Chronological split — never shuffle time-series data
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # Scale features
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # Train
    print(f"\nTraining Random Forest for {ticker_symbol}...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_sc, y_train)

    # Evaluate
    y_pred = model.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.2%}")
    print(classification_report(y_test, y_pred, target_names=["DOWN", "UP"]))

    # Confusion matrix plot
    os.makedirs("data/processed", exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["DOWN", "UP"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(f"{ticker_symbol} — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"data/processed/{ticker_symbol}_confusion_matrix.png", dpi=120)
    plt.close()

    # Feature importance plot
    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    importances.plot(kind="barh", ax=ax, color="#378ADD")
    ax.set_title(f"{ticker_symbol} — Feature Importances")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"data/processed/{ticker_symbol}_feature_importance.png", dpi=120)
    plt.close()

    # Save model + scaler
    os.makedirs("models", exist_ok=True)
    joblib.dump(model,  f"models/{ticker_symbol}_model.pkl")
    joblib.dump(scaler, f"models/{ticker_symbol}_scaler.pkl")
    print(f"Model saved to models/{ticker_symbol}_model.pkl")

    return model, scaler, acc


if __name__ == "__main__":
    from sentiment import get_daily_sentiment
    from features import build_features

    for ticker in ["AAPL", "TSLA", "GOOGL"]:
        sentiment = get_daily_sentiment(ticker)
        build_features(ticker, sentiment)
        train_model(ticker)
