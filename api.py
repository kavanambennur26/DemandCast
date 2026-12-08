
from pathlib import Path
from functools import lru_cache
from typing import Any
import os

import joblib
import numpy as np
import pandas as pd
import torch
import holidays

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pytorch_forecasting import (
    TimeSeriesDataSet,
    TemporalFusionTransformer,
)

from src.config import DATA_PATH
from src.data_pipeline import load_and_prepare


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

XGBOOST_PATH = ROOT / "models" / "xgboost_pipeline.joblib"
TFT_PATH = ROOT / "models" / "tft_model.ckpt"
OUTPUT_PATH = ROOT / "outputs" / "live_tft_forecasts.csv"

FORECAST_HORIZON = 14
DEVICE = "cpu"

HOLIDAY_COUNTRY = os.getenv(
    "DEMANDCAST_HOLIDAY_COUNTRY",
    "IN",
)

app = FastAPI(
    title="DemandCast Forecast Intelligence API",
    description=(
        "Multi-model retail demand forecasting, "
        "probabilistic forecasting and inventory intelligence."
    ),
    version="2.0.0",
)


# ============================================================
# REQUEST SCHEMAS
# ============================================================

class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1)


class ForecastRequest(BaseModel):
    store_ids: list[str] | None = None
    product_ids: list[str] | None = None

    future_promotions: list[dict[str, Any]] = Field(
        default_factory=list
    )


# ============================================================
# MODEL LOADING
# ============================================================

@lru_cache(maxsize=1)
def load_xgboost_bundle():

    if not XGBOOST_PATH.exists():
        raise FileNotFoundError(
            f"XGBoost model not found: {XGBOOST_PATH}"
        )

    bundle = joblib.load(XGBOOST_PATH)

    required = {
        "preprocessor",
        "model",
        "features",
    }

    if not required.issubset(bundle):
        raise ValueError(
            "Invalid XGBoost model bundle."
        )

    return bundle


@lru_cache(maxsize=1)
def load_tft_model():

    if not TFT_PATH.exists():
        raise FileNotFoundError(
            f"TFT checkpoint not found: {TFT_PATH}"
        )

    checkpoint = torch.load(
        TFT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    parameters = checkpoint.get("dataset_parameters")

    if not parameters:
        parameters = checkpoint.get(
            "hyper_parameters", {}
        ).get("dataset_parameters")

    if not parameters:
        raise ValueError(
            "TFT checkpoint does not contain dataset parameters."
        )

    model = TemporalFusionTransformer.load_from_checkpoint(
        str(TFT_PATH),
        map_location="cpu",
    )

    model.eval()

    return model, parameters


# ============================================================
# DATA PREPARATION FOR TFT
# ============================================================

def prepare_tft_history():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = load_and_prepare(save=False).copy()

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(
        ["Store ID", "Product ID", "Date"]
    ).reset_index(drop=True)

    df["series_id"] = (
        df["Store ID"].astype(str)
        + "_"
        + df["Product ID"].astype(str)
    )

    first_dates = (
        df.groupby("series_id")["Date"]
        .transform("min")
    )

    df["time_idx"] = (
        (df["Date"] - first_dates).dt.days
    ).astype(int)

    df["month"] = df["Date"].dt.month.astype(str)

    df["dayofweek"] = (
        df["Date"].dt.dayofweek.astype(str)
    )

    df["Promotion"] = (
        df["Promotion"].fillna(0).astype(str)
    )

    df["is_holiday"] = (
        df["is_holiday"].fillna(0).astype(str)
    )

    return df


# ============================================================
# FUTURE PROMOTION PREPARATION
# ============================================================

def prepare_promotion_schedule(request):

    schedule = {}

    for item in request.future_promotions:

        required = [
            "Store ID",
            "Product ID",
            "Forecast Date",
            "Promotion",
        ]

        missing = [
            column
            for column in required
            if column not in item
        ]

        if missing:
            raise ValueError(
                "Future promotion record is missing: "
                + ", ".join(missing)
            )

        store_id = str(item["Store ID"])
        product_id = str(item["Product ID"])

        forecast_date = pd.to_datetime(
            item["Forecast Date"],
            errors="coerce",
        )

        if pd.isna(forecast_date):
            raise ValueError(
                f"Invalid promotion date: {item['Forecast Date']}"
            )

        promotion = pd.to_numeric(
            item["Promotion"],
            errors="coerce",
        )

        if pd.isna(promotion) or promotion not in (0, 1):
            raise ValueError(
                "Promotion must be either 0 or 1."
            )

        key = (
            store_id,
            product_id,
            forecast_date.normalize(),
        )

        if key in schedule:
            raise ValueError(
                f"Duplicate promotion entry: {key}"
            )

        schedule[key] = int(promotion)

    return schedule


# ============================================================
# CREATE FUTURE ROWS FOR TFT
# ============================================================

def create_future_rows(history, request):

    if history.empty:
        raise ValueError(
            "Historical dataset is empty."
        )

    selected = history.copy()

    if request.store_ids:
        selected = selected[
            selected["Store ID"].astype(str).isin(
                [str(value) for value in request.store_ids]
            )
        ]

    if request.product_ids:
        selected = selected[
            selected["Product ID"].astype(str).isin(
                [str(value) for value in request.product_ids]
            )
        ]

    if selected.empty:
        raise ValueError(
            "No matching store-product combinations were found."
        )

    promotion_schedule = prepare_promotion_schedule(request)

    holiday_calendar = holidays.country_holidays(
        HOLIDAY_COUNTRY
    )

    unknown_columns = [
        "Inventory Level",
        "Price",
        "Discount",
        "Competitor Pricing",
        "Epidemic",
    ]

    future_rows = []

    grouped = selected.groupby(
        ["Store ID", "Product ID"],
        sort=True,
    )

    for (store_id, product_id), group in grouped:

        group = group.sort_values(
            ["Date", "time_idx"]
        ).reset_index(drop=True)

        latest = group.iloc[-1]

        series_id = str(latest["series_id"])

        last_date = pd.Timestamp(
            latest["Date"]
        ).normalize()

        last_time_idx = int(
            latest["time_idx"]
        )

        # ----------------------------------------------------
        # Validate and carry forward unknown future variables
        # ----------------------------------------------------

        carried_values = {}

        for column in unknown_columns:

            if column not in latest.index:
                raise ValueError(
                    f"Required TFT variable is missing: {column}"
                )

            value = pd.to_numeric(
                pd.Series([latest[column]]),
                errors="coerce",
            ).iloc[0]

            if not np.isfinite(value):
                raise ValueError(
                    f"Cannot forecast {series_id}: "
                    f"latest value for {column} is unavailable."
                )

            carried_values[column] = float(value)

        # ----------------------------------------------------
        # Generate 14 future daily records
        # ----------------------------------------------------

        for day in range(1, FORECAST_HORIZON + 1):

            forecast_date = (
                last_date + pd.Timedelta(days=day)
            )

            future = latest.to_dict()

            future["Date"] = forecast_date

            future["time_idx"] = (
                last_time_idx + day
            )

            future["series_id"] = series_id

            # Required target placeholder.
            # This is NOT an actual observation or forecast.
            future["Demand"] = 0.0

            # Explicit persistence assumption for unknown
            # future numerical variables.
            for column, value in carried_values.items():
                future[column] = value

            # Known future calendar variables.
            future["month"] = str(
                forecast_date.month
            )

            future["dayofweek"] = str(
                forecast_date.dayofweek
            )

            future["is_holiday"] = str(
                int(forecast_date.date() in holiday_calendar)
            )

            # Default promotion is zero unless supplied.
            promotion_key = (
                str(store_id),
                str(product_id),
                forecast_date.normalize(),
            )

            promotion_value = promotion_schedule.get(
                promotion_key,
                0,
            )

            future["Promotion"] = str(
                promotion_value
            )

            future_rows.append(future)

    future_df = pd.DataFrame(future_rows)

    if future_df.empty:
        raise ValueError(
            "Future forecast rows could not be generated."
        )

    future_df = future_df.sort_values(
        ["series_id", "time_idx"]
    ).reset_index(drop=True)

    expected_rows = (
        future_df["series_id"].nunique()
        * FORECAST_HORIZON
    )

    if len(future_df) != expected_rows:
        raise ValueError(
            "Future dataset does not contain exactly "
            "14 rows for every selected series."
        )

    return future_df


# ============================================================
# TFT FUTURE FORECAST
# ============================================================

def generate_tft_forecast(request):

    model, parameters = load_tft_model()

    history = prepare_tft_history()

    future = create_future_rows(
        history,
        request,
    )

    combined = pd.concat(
        [history, future],
        ignore_index=True,
        sort=False,
    )

    combined = combined.sort_values(
        ["series_id", "time_idx"]
    ).reset_index(drop=True)

    prediction_dataset = TimeSeriesDataSet.from_parameters(
        parameters,
        combined,
        predict=True,
        stop_randomization=True,
    )

    loader = prediction_dataset.to_dataloader(
        train=False,
        batch_size=128,
        num_workers=0,
    )

    with torch.no_grad():

        prediction = model.predict(
            loader,
            mode="quantiles",
            trainer_kwargs={
                "accelerator": DEVICE,
                "devices": 1,
            },
        )

    values = prediction.detach().cpu().numpy()

    if values.ndim != 3:
        raise ValueError(
            f"Unexpected TFT output dimensions: {values.shape}"
        )

    if values.shape[1] != FORECAST_HORIZON:
        raise ValueError(
            f"Expected {FORECAST_HORIZON} forecast days, "
            f"received {values.shape[1]}."
        )

    if values.shape[2] != 3:
        raise ValueError(
            "TFT did not return exactly three quantiles."
        )

    series_ids = sorted(
        future["series_id"].unique()
    )

    if len(series_ids) != values.shape[0]:
        raise ValueError(
            "Forecast count does not match selected time series."
        )

    results = []

    for index, series_id in enumerate(series_ids):

        group = future[
            future["series_id"] == series_id
        ].sort_values("time_idx")

        for horizon in range(FORECAST_HORIZON):

            p10, p50, p90 = values[index, horizon, :]

            if not np.all(
                np.isfinite([p10, p50, p90])
            ):
                raise ValueError(
                    f"TFT produced non-finite forecasts for {series_id}."
                )

            results.append({
                "Store ID": str(
                    group.iloc[horizon]["Store ID"]
                ),
                "Product ID": str(
                    group.iloc[horizon]["Product ID"]
                ),
                "Forecast Date": (
                    group.iloc[horizon]["Date"]
                    .date()
                    .isoformat()
                ),
                "Horizon Day": horizon + 1,
                "P10": max(0.0, float(p10)),
                "P50": max(0.0, float(p50)),
                "P90": max(0.0, float(p90)),
            })

    return pd.DataFrame(results)


# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/")
def root():

    return {
        "service": "DemandCast",
        "status": "running",
        "version": "2.0.0",
        "models": [
            "XGBoost",
            "Temporal Fusion Transformer",
        ],
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "xgboost_available": XGBOOST_PATH.exists(),
        "tft_available": TFT_PATH.exists(),
        "dataset_available": DATA_PATH.exists(),
    }


@app.get("/model/info")
def model_info():

    try:

        bundle = load_xgboost_bundle()

        _, parameters = load_tft_model()

        return {
            "xgboost": {
                "available": True,
                "feature_count": len(
                    bundle["features"]
                ),
                "best_parameters": bundle.get(
                    "best_parameters",
                    {},
                ),
            },
            "tft": {
                "available": True,
                "architecture": "Temporal Fusion Transformer",
                "encoder_length": parameters.get(
                    "max_encoder_length"
                ),
                "forecast_horizon": parameters.get(
                    "max_prediction_length"
                ),
                "known_categoricals": parameters.get(
                    "time_varying_known_categoricals"
                ),
                "known_reals": parameters.get(
                    "time_varying_known_reals"
                ),
                "unknown_reals": parameters.get(
                    "time_varying_unknown_reals"
                ),
                "output_quantiles": [
                    0.1,
                    0.5,
                    0.9,
                ],
            },
        }

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )


@app.post("/predict")
def predict(request: PredictionRequest):

    try:

        bundle = load_xgboost_bundle()

        frame = pd.DataFrame(
            request.records
        )

        features = bundle["features"]

        missing = [
            column
            for column in features
            if column not in frame.columns
        ]

        if missing:

            raise HTTPException(
                status_code=422,
                detail={
                    "message": (
                        "Missing required model features."
                    ),
                    "missing_features": missing,
                },
            )

        X = frame[features]

        transformed = (
            bundle["preprocessor"].transform(X)
        )

        predictions = bundle["model"].predict(
            transformed
        )

        return {
            "model": "XGBoost",
            "predictions": [
                max(0.0, float(value))
                for value in predictions
            ],
        }

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


@app.post("/forecast/14-day")
def forecast_14_day(request: ForecastRequest):

    try:

        forecasts = generate_tft_forecast(
            request
        )

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        forecasts.to_csv(
            OUTPUT_PATH,
            index=False,
        )

        series_count = int(
            forecasts[
                ["Store ID", "Product ID"]
            ]
            .drop_duplicates()
            .shape[0]
        )

        return {
            "model": "Temporal Fusion Transformer",
            "forecast_horizon_days": FORECAST_HORIZON,
            "quantiles": [
                0.1,
                0.5,
                0.9,
            ],
            "series_count": series_count,
            "forecast_count": int(
                len(forecasts)
            ),
            "assumptions": {
                "future_promotion": (
                    "Zero unless explicitly supplied."
                ),
                "future_holidays": (
                    f"Calculated using holiday calendar: "
                    f"{HOLIDAY_COUNTRY}."
                ),
                "unknown_future_variables": (
                    "Latest observed values carried forward "
                    "as a persistence assumption."
                ),
                "future_demand_placeholder": (
                    "Zero is used only to construct the prediction "
                    "dataset; it is not a forecast."
                ),
            },
            "forecasts": forecasts.to_dict(
                orient="records"
            ),
            "saved_to": str(
                OUTPUT_PATH
            ),
        }

    except Exception as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )
