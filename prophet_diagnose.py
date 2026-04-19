"""Диагностика Prophet — ловим реальную ошибку на одном магазине."""
import logging
logging.basicConfig(level=logging.INFO)

import pandas as pd
import traceback

from src.models.prophet_model import ProphetModel, german_holidays_frame

feat = pd.read_parquet("data/processed/features_top10.parquet")
feat["Date"] = pd.to_datetime(feat["Date"])

EXOG_COLS = ["Promo", "SchoolHoliday", "IsWeekend",
             "is_month_start", "is_month_end", "is_promo_weekend"]

store = sorted(feat["Store"].unique().tolist())[0]
print(f"Диагностика на магазине {store}")

s = feat.loc[feat["Store"] == store].sort_values("Date").reset_index(drop=True)
print(f"Строк: {len(s)}, колонок: {len(s.columns)}")
print(f"EXOG_COLS присутствуют: {[c for c in EXOG_COLS if c in s.columns]}")
print(f"Отсутствуют: {[c for c in EXOG_COLS if c not in s.columns]}")

# Пробуем самый маленький фит
train = s.iloc[:600]
test = s.iloc[600:614]

years = sorted({d.year for d in train['Date']})
holidays = german_holidays_frame(years)

try:
    print("\n=== Пробуем Prophet с регрессорами ===")
    m = ProphetModel(holidays=holidays, regressor_cols=EXOG_COLS)
    m.fit(y=train['Sales'], dates=train['Date'], exog=train[EXOG_COLS])
    yhat = m.predict(horizon=14, future_dates=test['Date'], exog_future=test[EXOG_COLS])
    print(f"УСПЕХ: первые 3 прогноза = {yhat[:3]}")
except Exception as e:
    print(f"ОШИБКА: {type(e).__name__}: {e}")
    print("\nПолный traceback:")
    traceback.print_exc()

try:
    print("\n=== Пробуем Prophet БЕЗ регрессоров ===")
    m = ProphetModel(holidays=holidays, regressor_cols=[])
    m.fit(y=train['Sales'], dates=train['Date'])
    yhat = m.predict(horizon=14, future_dates=test['Date'])
    print(f"УСПЕХ: первые 3 прогноза = {yhat[:3]}")
except Exception as e:
    print(f"ОШИБКА: {type(e).__name__}: {e}")
    print("\nПолный traceback:")
    traceback.print_exc()
