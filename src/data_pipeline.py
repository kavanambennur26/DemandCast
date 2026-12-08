
import os
import pandas as pd
import numpy as np
import holidays

from src.config import (
    DATA_PATH,
    PROCESSED_PATH,
    GROUP_COLS,
    DATE_COL,
    TARGET,
)

# Features that describe the store and product.
CATEGORICAL = [
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Seasonality",
]

# Historical features that must not be used as future inputs.
FUTURE_UNKNOWN_COLUMNS = [
    "Inventory Level",
    "Units Sold",
    "Weather Condition",
    "Epidemic",
    "Competitor Pricing",
]


def load_and_prepare(path=DATA_PATH, save=True):
    """Load, validate and engineer leakage-aware demand features."""

    df = pd.read_csv(path)

    required = [
        DATE_COL,
        *GROUP_COLS,
        TARGET,
        "Inventory Level",
        "Units Sold",
        "Units Ordered",
        "Price",
        "Discount",
        "Promotion",
        "Competitor Pricing",
        "Category",
        "Region",
        "Weather Condition",
        "Seasonality",
        "Epidemic",
    ]

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}"
        )

    # Clean and validate records.
    df[DATE_COL] = pd.to_datetime(
        df[DATE_COL],
        errors="coerce"
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(
        subset=[DATE_COL, *GROUP_COLS, TARGET]
    ).copy()

    numeric_columns = [
        "Inventory Level",
        "Units Sold",
        "Units Ordered",
        "Price",
        "Discount",
        "Promotion",
        "Competitor Pricing",
        "Epidemic",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.drop_duplicates(
        subset=[*GROUP_COLS, DATE_COL]
    )

    df = df.sort_values(
        [*GROUP_COLS, DATE_COL]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid records remain after cleaning.")

    # Calendar features.
    dt = df[DATE_COL]

    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["dayofweek"] = dt.dt.dayofweek
    df["dayofyear"] = dt.dt.dayofyear
    df["weekofyear"] = dt.dt.isocalendar().week.astype(int)

    df["is_weekend"] = (
        dt.dt.dayofweek >= 5
    ).astype(int)

    # Cyclical calendar features.
    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    df["weekday_sin"] = np.sin(
        2 * np.pi * df["dayofweek"] / 7
    )

    df["weekday_cos"] = np.cos(
        2 * np.pi * df["dayofweek"] / 7
    )

    # Configurable holiday calendar.
    # Default is India; change DEMANDCAST_HOLIDAY_COUNTRY
    # if the dataset represents another market.
    country = os.getenv(
        "DEMANDCAST_HOLIDAY_COUNTRY",
        "IN"
    )

    try:
        years = range(
            int(dt.dt.year.min()),
            int(dt.dt.year.max()) + 2
        )

        calendar = holidays.country_holidays(
            country,
            years=years
        )

        df["is_holiday"] = dt.dt.date.map(
            lambda day: int(day in calendar)
        )

        holiday_status = country

    except Exception as exc:
        df["is_holiday"] = 0
        holiday_status = f"Unavailable: {exc}"

    # Grouped historical demand features.
    grouped = df.groupby(
        GROUP_COLS,
        sort=False
    )[TARGET]

    for lag in (1, 7, 14, 28):
        df[f"demand_lag_{lag}"] = grouped.transform(
            lambda series, n=lag: series.shift(n)
        )

    for window in (7, 14, 28):
        df[f"demand_roll_mean_{window}"] = grouped.transform(
            lambda series, w=window:
                series.shift(1).rolling(
                    w,
                    min_periods=w
                ).mean()
        )

        df[f"demand_roll_std_{window}"] = grouped.transform(
            lambda series, w=window:
                series.shift(1).rolling(
                    w,
                    min_periods=w
                ).std()
        )

    # Historical demand trend.
    df["demand_change_7d"] = (
        df["demand_lag_7"]
        - df["demand_lag_14"]
    )

    df["demand_ratio_7_28"] = (
        df["demand_roll_mean_7"]
        / df["demand_roll_mean_28"].replace(0, np.nan)
    )

    # External data availability indicators.
    # These are flags, not fabricated external measurements.
    df["web_search_trend_available"] = 0
    df["macroeconomic_data_available"] = 0

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove initial observations without sufficient lag history.
    df = df.dropna().reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No rows remain after feature engineering."
        )

    if save:
        PROCESSED_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df.to_csv(
            PROCESSED_PATH,
            index=False
        )

    df.attrs["holiday_calendar"] = holiday_status

    return df


def feature_columns(df):
    """Return model inputs without direct target leakage."""

    excluded = {
        DATE_COL,
        TARGET,
        "Units Sold",
        "Inventory Level",
        "Units Ordered",
        "Weather Condition",
        "Epidemic",
        "Competitor Pricing",
    }

    return [
        col
        for col in df.columns
        if col not in excluded
    ]
