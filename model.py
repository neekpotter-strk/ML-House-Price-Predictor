"""
House Price Predictor - ML Backend
Uses Linear Regression with feature engineering + SQLite database
"""

import sqlite3
import json
import pickle
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "house_prices.db")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

# ──────────────────────────────────────────────
# LOCATION TIERS (price multipliers)
# ──────────────────────────────────────────────
LOCATION_MULTIPLIERS = {
    "Downtown":     1.45,
    "Midtown":      1.30,
    "Uptown":       1.20,
    "Suburbs":      1.00,
    "Outskirts":    0.80,
    "Rural":        0.60,
}

# ──────────────────────────────────────────────
# DATABASE SETUP
# ──────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            area_sqft   REAL    NOT NULL,
            bedrooms    INTEGER NOT NULL,
            bathrooms   INTEGER NOT NULL,
            location    TEXT    NOT NULL,
            age_years   INTEGER NOT NULL,
            garage      INTEGER NOT NULL,
            pool        INTEGER NOT NULL,
            predicted   REAL    NOT NULL,
            actual      REAL,
            timestamp   TEXT    NOT NULL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS training_data (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            area_sqft   REAL,
            bedrooms    INTEGER,
            bathrooms   INTEGER,
            location    TEXT,
            age_years   INTEGER,
            garage      INTEGER,
            pool        INTEGER,
            price       REAL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS model_metrics (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            mae         REAL,
            rmse        REAL,
            r2          REAL,
            trained_on  TEXT,
            samples     INTEGER
        )
    """)

    conn.commit()
    conn.close()

# ──────────────────────────────────────────────
# SYNTHETIC TRAINING DATA GENERATOR
# ──────────────────────────────────────────────
def generate_training_data(n=500):
    np.random.seed(42)
    locations = list(LOCATION_MULTIPLIERS.keys())
    rows = []
    for _ in range(n):
        area     = np.random.randint(500, 5000)
        beds     = np.random.randint(1, 7)
        baths    = np.random.randint(1, min(beds + 1, 5))
        loc      = np.random.choice(locations)
        age      = np.random.randint(0, 50)
        garage   = np.random.randint(0, 2)
        pool     = np.random.randint(0, 2)
        mult     = LOCATION_MULTIPLIERS[loc]

        base     = 50_000
        price    = (
            base
            + area       * 120   * mult
            + beds       * 15_000
            + baths      * 10_000
            + garage     * 20_000
            + pool       * 30_000
            - age        * 1_200
            + np.random.normal(0, 15_000)
        )
        price = max(price, 30_000)
        rows.append([area, beds, baths, loc, age, garage, pool, round(price, 2)])

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM training_data")
    c.executemany("""
        INSERT INTO training_data
        (area_sqft, bedrooms, bathrooms, location, age_years, garage, pool, price)
        VALUES (?,?,?,?,?,?,?,?)
    """, rows)
    conn.commit()
    conn.close()
    return rows

# ──────────────────────────────────────────────
# FEATURE ENGINEERING
# ──────────────────────────────────────────────
def encode_features(df):
    loc_enc = pd.get_dummies(df["location"], prefix="loc")
    for col in [f"loc_{l}" for l in LOCATION_MULTIPLIERS]:
        if col not in loc_enc.columns:
            loc_enc[col] = 0

    df2 = df.drop(columns=["location"]).copy()
    df2["rooms_total"]   = df2["bedrooms"] + df2["bathrooms"]
    df2["area_per_room"] = df2["area_sqft"] / (df2["rooms_total"] + 1)
    df2["age_sq"]        = df2["age_years"] ** 2

    return pd.concat([df2, loc_enc], axis=1)

# ──────────────────────────────────────────────
# TRAIN MODEL
# ──────────────────────────────────────────────
def train_model():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM training_data", conn)
    conn.close()

    feature_cols = ["area_sqft","bedrooms","bathrooms","location","age_years","garage","pool"]
    X_raw = df[feature_cols]
    y     = df["price"].values

    X = encode_features(X_raw)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    mae    = mean_absolute_error(y_test, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    r2     = r2_score(y_test, y_pred)

    bundle = {
        "model":         model,
        "scaler":        scaler,
        "feature_names": feature_names,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO model_metrics (mae, rmse, r2, trained_on, samples)
        VALUES (?,?,?,?,?)
    """, (round(mae,2), round(rmse,2), round(r2,4),
          datetime.now().isoformat(), len(df)))
    conn.commit()
    conn.close()

    return {"mae": round(mae,2), "rmse": round(rmse,2), "r2": round(r2,4), "samples": len(df)}

# ──────────────────────────────────────────────
# PREDICT
# ──────────────────────────────────────────────
def predict_price(area_sqft, bedrooms, bathrooms, location, age_years, garage, pool):
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    model         = bundle["model"]
    scaler        = bundle["scaler"]
    feature_names = bundle["feature_names"]

    raw = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms":  bedrooms,
        "bathrooms": bathrooms,
        "location":  location,
        "age_years": age_years,
        "garage":    garage,
        "pool":      pool,
    }])
    X = encode_features(raw)
    for col in feature_names:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_names]

    X_s   = scaler.transform(X)
    price = model.predict(X_s)[0]
    price = max(price, 30_000)

    # confidence range ±8%
    low  = round(price * 0.92, 2)
    high = round(price * 1.08, 2)

    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO predictions
        (area_sqft, bedrooms, bathrooms, location, age_years, garage, pool, predicted, timestamp)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (area_sqft, bedrooms, bathrooms, location, age_years,
          garage, pool, round(price,2), datetime.now().isoformat()))
    conn.commit()
    conn.close()

    return {
        "predicted": round(price, 2),
        "low":       low,
        "high":      high,
    }

# ──────────────────────────────────────────────
# HISTORY + STATS
# ──────────────────────────────────────────────
def get_history(limit=20):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(f"""
        SELECT id, area_sqft, bedrooms, bathrooms, location,
               age_years, garage, pool, predicted, timestamp
        FROM predictions ORDER BY id DESC LIMIT {limit}
    """).fetchall()
    conn.close()
    cols = ["id","area_sqft","bedrooms","bathrooms","location",
            "age_years","garage","pool","predicted","timestamp"]
    return [dict(zip(cols, r)) for r in rows]

def get_metrics():
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT mae, rmse, r2, trained_on, samples FROM model_metrics ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    if row:
        return dict(zip(["mae","rmse","r2","trained_on","samples"], row))
    return {}

def get_stats():
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("""
        SELECT COUNT(*), AVG(predicted), MIN(predicted), MAX(predicted)
        FROM predictions
    """).fetchone()
    conn.close()
    return {
        "count": row[0] or 0,
        "avg":   round(row[1] or 0, 2),
        "min":   round(row[2] or 0, 2),
        "max":   round(row[3] or 0, 2),
    }

# ──────────────────────────────────────────────
# INIT ON IMPORT
# ──────────────────────────────────────────────
if __name__ == "__main__" or not os.path.exists(MODEL_PATH):
    init_db()
    generate_training_data(500)
    metrics = train_model()
    print("Model trained:", metrics)
