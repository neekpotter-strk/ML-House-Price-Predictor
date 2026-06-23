# 🏠 HomeLens — House Price Predictor

A full-stack ML project that predicts house prices using **Linear Regression**.

## Features
- ✅ Linear Regression with feature engineering (polynomial age, room ratio)
- ✅ One-hot encoding for location categories
- ✅ StandardScaler normalization
- ✅ SQLite database with 3 tables: predictions, training_data, model_metrics
- ✅ 500 synthetic training samples
- ✅ R² = 0.945 accuracy
- ✅ Confidence range (±8%) for every prediction
- ✅ Beautiful dark-mode HTML dashboard UI

## Project Structure
```
house_price_predictor/
├── model.py          # ML backend (train, predict, database)
├── app.html          # Full UI (open in browser)
├── house_prices.db   # SQLite database (auto-created)
├── model.pkl         # Trained model bundle (auto-created)
└── README.md
```

## Quick Start
```bash
# 1. Install dependencies
pip install scikit-learn pandas numpy

# 2. Train the model (auto-runs on first import)
python3 model.py

# 3. Open UI in browser
open app.html
```

## Model Details
| Metric | Value |
|--------|-------|
| Algorithm | Linear Regression |
| R² Score | 0.945 |
| MAE | $37,590 |
| RMSE | $47,890 |
| Training Samples | 500 |

## Input Features
| Feature | Type | Description |
|---------|------|-------------|
| area_sqft | float | Property area in sq ft |
| bedrooms | int | Number of bedrooms |
| bathrooms | int | Number of bathrooms |
| location | category | Downtown/Midtown/Uptown/Suburbs/Outskirts/Rural |
| age_years | int | Property age in years |
| garage | binary | 0 or 1 |
| pool | binary | 0 or 1 |

## Database Schema
- **training_data**: 500 rows used to train the model
- **predictions**: every prediction logged with all inputs + timestamp
- **model_metrics**: MAE, RMSE, R² logged on each training run
