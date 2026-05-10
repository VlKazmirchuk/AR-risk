"""
config.py
---------
Shared configuration and utilities for debtor_cashflow_forecast.py
and calibrate.py. Edit this file to match your SAP export layout.
"""

# ---------------------------------------------------------------------------
# SAP column mapping
# ---------------------------------------------------------------------------

COLUMN_MAP = {
    "customer":      "KUNNR",
    "doc_type":      "BLART",
    "due_date":      "FAEDT",
    "clearing_date": "AUGDT",
    "amount":        "WRBTR",
    "currency":      "WAERS",
    "name":          "NAME1",
}

INVOICE_DOC_TYPES = ["RV", "DR", "RF"]

# ---------------------------------------------------------------------------
# History window
# ---------------------------------------------------------------------------

HISTORY_MONTHS = 24

# Calibration: size of the observation window in calibrate.py.
# Everything older than this is used for training; the most recent
# CALIBRATION_OBS_MONTHS are used to measure actual behaviour.
CALIBRATION_OBS_MONTHS = 12

# ---------------------------------------------------------------------------
# Risk buckets
# ---------------------------------------------------------------------------
# Calibrate these values annually using calibrate.py.
# (max_score, label, avg_delay_days, p10_delay_days, p90_delay_days)
#
# avg_delay -> Base scenario  (most likely payment date)
# p10_delay -> Upside         (fast payers, 10th percentile of days_late)
# p90_delay -> Downside       (slow payers, 90th percentile of days_late)
#
# All scenarios use the FULL invoice amount. Only timing differs.

RISK_BUCKETS = [
    (20,  "Low Risk",    3,  -5,  10),
    (40,  "Moderate",   12,  -3,  28),
    (60,  "Elevated",   25,   0,  55),
    (80,  "High Risk",  45,   5,  95),
    (101, "Critical",   75,  10, 150),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

import pandas as pd


def parse_dates(series: pd.Series) -> pd.Series:
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            return pd.to_datetime(series, format=fmt, errors="raise")
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(series, infer_datetime_format=True, errors="coerce")


def parse_amounts(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    if s.str.contains(r"\d\.\d{3},").any():
        s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        s = s.str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce").fillna(0.0)


def col(name: str) -> str:
    return COLUMN_MAP.get(name, name)


def assign_bucket(score: float) -> tuple:
    for max_s, label, avg_d, p10_d, p90_d in RISK_BUCKETS:
        if score < max_s:
            return label, avg_d, p10_d, p90_d
    return RISK_BUCKETS[-1][1:]
