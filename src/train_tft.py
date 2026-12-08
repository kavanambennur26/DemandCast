
"""DemandCast: CPU-friendly Temporal Fusion Transformer training and evaluation."""

import json
import shutil
import warnings

import numpy as np
import pandas as pd
import torch

from src.config import (
    MODEL_DIR,
    OUTPUT_DIR,
    DATE_COL,
    TARGET,
    GROUP_COLS,
)

warnings.filterwarnings("ignore")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

ENCODER_LENGTH = 28
FORECAST_HORIZON = 14


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)

    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))

    denominator = np.sum(np.abs(actual))
    wmape = (
        float(np.sum(np.abs(actual - predicted)) / denominator * 100)
        if denominator > 0 else 0.0
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WMAPE": wmape,
    }


def train_tft(df):
    try:
        from lightning.pytorch import Trainer
        from lightning.pytorch.callbacks import (
            EarlyStopping,
            ModelCheckpoint,
        )

        from pytorch_forecasting import (
            TimeSeriesDataSet,
            TemporalFusionTransformer,
        )

        from pytorch_forecasting.data import GroupNormalizer
        from pytorch_forecasting.metrics import QuantileLoss

    except Exception as exc:
        raise RuntimeError(
            f"TFT dependencies could not be imported: {exc}"
        ) from exc

    print("\nPreparing TFT dataset...")

    data = df.copy()
    data[DATE_COL] = pd.to_datetime(data[DATE_COL])

    data = data.sort_values(
        [*GROUP_COLS, DATE_COL]
    ).reset_index(drop=True)

    required = [
        DATE_COL,
        TARGET,
        *GROUP_COLS,
        "Category",
        "Region",
        "Promotion",
        "is_holiday",
        "Price",
        "Discount",
        "Inventory Level",
        "Competitor Pricing",
        "Epidemic",
    ]

    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(
            f"TFT dataset is missing required columns: {missing}"
        )

    data = data.dropna(subset=required).copy()

    data["series_id"] = (
        data["Store ID"].astype(str)
        + "_"
        + data["Product ID"].astype(str)
    )

    first_date = data[DATE_COL].min()

    data["time_idx"] = (
        data[DATE_COL] - first_date
    ).dt.days.astype(int)

    data["month"] = data[DATE_COL].dt.month.astype(str)
    data["dayofweek"] = data[DATE_COL].dt.dayofweek.astype(str)

    categorical_columns = [
        "series_id",
        "Category",
        "Region",
        "month",
        "dayofweek",
        "Promotion",
        "is_holiday",
    ]

    for col in categorical_columns:
        data[col] = data[col].astype(str)

    numeric_columns = [
        TARGET,
        "time_idx",
        "Price",
        "Discount",
        "Inventory Level",
        "Competitor Pricing",
        "Epidemic",
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=numeric_columns).copy()

    unique_times = np.sort(data["time_idx"].unique())

    if len(unique_times) < 150:
        raise ValueError(
            "Insufficient history for TFT training and evaluation."
        )

    train_cutoff = int(unique_times[int(len(unique_times) * 0.70) - 1])
    validation_cutoff = int(unique_times[int(len(unique_times) * 0.85) - 1])

    training_data = data[
        data["time_idx"] <= train_cutoff
    ].copy()

    validation_data = data[
        data["time_idx"] <= validation_cutoff
    ].copy()

    print(f"Training cutoff: {train_cutoff}")
    print(f"Validation cutoff: {validation_cutoff}")
    print(f"Forecast horizon: {FORECAST_HORIZON} days")

    training = TimeSeriesDataSet(
        training_data,
        time_idx="time_idx",
        target=TARGET,
        group_ids=["series_id"],

        min_encoder_length=ENCODER_LENGTH,
        max_encoder_length=ENCODER_LENGTH,

        min_prediction_length=FORECAST_HORIZON,
        max_prediction_length=FORECAST_HORIZON,

        static_categoricals=[
            "series_id",
            "Category",
            "Region",
        ],

        time_varying_known_categoricals=[
            "month",
            "dayofweek",
            "Promotion",
            "is_holiday",
        ],

        time_varying_known_reals=[
            "time_idx",
        ],

        time_varying_unknown_reals=[
            TARGET,
            "Inventory Level",
            "Price",
            "Discount",
            "Competitor Pricing",
            "Epidemic",
        ],

        target_normalizer=GroupNormalizer(
            groups=["series_id"]
        ),

        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        validation_data,
        min_prediction_idx=train_cutoff + 1,
        stop_randomization=True,
    )

    test = TimeSeriesDataSet.from_dataset(
        training,
        data,
        min_prediction_idx=validation_cutoff + 1,
        stop_randomization=True,
    )

    if len(training) == 0 or len(validation) == 0 or len(test) == 0:
        raise ValueError(
            "TFT training, validation or test dataset is empty. "
            "Check the available date range."
        )

    print(f"Training sequences: {len(training)}")
    print(f"Validation sequences: {len(validation)}")
    print(f"Test sequences: {len(test)}")

    train_loader = training.to_dataloader(
        train=True,
        batch_size=64,
        num_workers=0,
    )

    val_loader = validation.to_dataloader(
        train=False,
        batch_size=64,
        num_workers=0,
    )

    test_loader = test.to_dataloader(
        train=False,
        batch_size=64,
        num_workers=0,
    )

    print("\nBuilding Temporal Fusion Transformer...")

    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.003,
        hidden_size=8,
        attention_head_size=2,
        dropout=0.1,
        hidden_continuous_size=4,
        loss=QuantileLoss(
            quantiles=[0.1, 0.5, 0.9]
        ),
        optimizer="adam",
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(MODEL_DIR),
        filename="tft-best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=2,
        mode="min",
    )

    trainer = Trainer(
        max_epochs=8,
        accelerator="cpu",
        devices=1,
        gradient_clip_val=0.1,
        callbacks=[
            early_stop,
            checkpoint_callback,
        ],
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=True,
        deterministic=True,
    )

    print("\nTraining TFT on CPU...")

    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )

    best_checkpoint = checkpoint_callback.best_model_path

    if not best_checkpoint:
        raise RuntimeError(
            "TFT training did not produce a valid model checkpoint."
        )

    final_checkpoint = MODEL_DIR / "tft_model.ckpt"

    shutil.copy2(
        best_checkpoint,
        final_checkpoint,
    )

    print("\nBest TFT checkpoint saved.")

    best_model = TemporalFusionTransformer.load_from_checkpoint(
        str(final_checkpoint),
        map_location="cpu",
        weights_only=False,
    )

    print("\nGenerating 14-day test forecasts...")

    prediction_result = best_model.predict(
        test_loader,
        mode="quantiles",
        return_y=True,
        trainer_kwargs={
            "accelerator": "cpu",
            "devices": 1,
            "logger": False,
            "enable_progress_bar": True,
        },
    )

    quantile_predictions = (
        prediction_result.output.detach().cpu().numpy()
        if torch.is_tensor(prediction_result.output)
        else np.asarray(prediction_result.output)
    )

    actual_values = prediction_result.y

    if isinstance(actual_values, tuple):
        actual_values = actual_values[0]

    if torch.is_tensor(actual_values):
        actual_values = actual_values.detach().cpu().numpy()
    else:
        actual_values = np.asarray(actual_values)

    if actual_values.ndim == 3:
        actual_values = actual_values[:, :, 0]

    if (
        quantile_predictions.ndim != 3
        or quantile_predictions.shape[-1] != 3
    ):
        raise RuntimeError(
            "Unexpected TFT quantile output shape: "
            f"{quantile_predictions.shape}"
        )

    if actual_values.shape != quantile_predictions.shape[:2]:
        raise RuntimeError(
            "TFT predictions and actual values have incompatible shapes: "
            f"{quantile_predictions.shape} vs {actual_values.shape}"
        )

   
    # Quantile order: 10th, 50th and 90th percentile.
    lower = np.maximum(0, quantile_predictions[:, :, 0])
    median = np.maximum(0, quantile_predictions[:, :, 1])
    upper = np.maximum(0, quantile_predictions[:, :, 2])
    actual_values = np.maximum(0, actual_values)

    prediction_index = getattr(
        prediction_result,
        "index",
        None,
    )

    if prediction_index is None:
        prediction_index = test.decoded_index

    if len(prediction_index) != len(median):
        raise RuntimeError(
            "TFT prediction index does not match prediction count."
        )

    series_lookup = (
        data[["series_id", *GROUP_COLS]]
        .drop_duplicates("series_id")
        .set_index("series_id")
    )

    # Build historical demand lookup for a comparable
    # 14-day seasonal-naive baseline.
    history_lookup = {
        str(series_id): group.set_index("time_idx")[TARGET]
        for series_id, group in data.groupby("series_id")
    }

    baseline_predictions = np.zeros_like(actual_values)

    for sample_idx in range(len(median)):
        index_row = prediction_index.iloc[sample_idx]
        series_id = str(index_row["series_id"])
        decoder_start = int(
            index_row["time_idx_first_prediction"]
        )

        history = history_lookup[series_id]

        for horizon in range(FORECAST_HORIZON):
            # Repeat the corresponding weekday from the
            # last fully observed 7-day period.
            reference_idx = (
                decoder_start - 7 + (horizon % 7)
            )

            if reference_idx not in history.index:
                raise RuntimeError(
                    f"Missing baseline history for {series_id}, "
                    f"time index {reference_idx}"
                )

            baseline_predictions[sample_idx, horizon] = max(
                0.0,
                float(history.loc[reference_idx]),
            )

    # Evaluate TFT and baseline on identical test windows.
    metrics = calculate_metrics(
        actual_values,
        median,
    )

    baseline_metrics = calculate_metrics(
        actual_values,
        baseline_predictions,
    )

    relative_wmape_improvement = (
        (
            baseline_metrics["WMAPE"] - metrics["WMAPE"]
        )
        / baseline_metrics["WMAPE"]
        * 100
        if baseline_metrics["WMAPE"] > 0
        else 0.0
    )

    target_verified = relative_wmape_improvement >= 15.0

    # Evaluate each forecast horizon separately.
    horizon_metrics = {}
    baseline_horizon_metrics = {}

    for horizon in range(FORECAST_HORIZON):
        horizon_name = f"day_{horizon + 1}"

        horizon_metrics[horizon_name] = calculate_metrics(
            actual_values[:, horizon],
            median[:, horizon],
        )

        baseline_horizon_metrics[horizon_name] = calculate_metrics(
            actual_values[:, horizon],
            baseline_predictions[:, horizon],
        )

    print("\nComparable 14-day baseline:")
    print(f"Seasonal Naive WMAPE: {baseline_metrics['WMAPE']:.2f}%")
    print(f"TFT WMAPE: {metrics['WMAPE']:.2f}%")
    print(
        "Relative WMAPE improvement: "
        f"{relative_wmape_improvement:.2f}%"
    )
    print(f"15% target verified: {target_verified}")

    # Build forecast records for every test window and horizon.
    records = []

    for sample_idx in range(len(median)):
        index_row = prediction_index.iloc[sample_idx]

        series_id = str(index_row["series_id"])
        decoder_start = int(
            index_row["time_idx_first_prediction"]
        )

        store_id = series_lookup.loc[
            series_id, GROUP_COLS[0]
        ]
        product_id = series_lookup.loc[
            series_id, GROUP_COLS[1]
        ]

        for horizon in range(FORECAST_HORIZON):
            forecast_time_idx = decoder_start + horizon

            forecast_date = first_date + pd.Timedelta(
                days=forecast_time_idx
            )

            records.append({
                "Store ID": store_id,
                "Product ID": product_id,
                "Forecast Date": forecast_date,
                "Horizon Day": horizon + 1,
                "Actual Demand": float(
                    actual_values[sample_idx, horizon]
                ),
                "P10": float(lower[sample_idx, horizon]),
                "P50": float(median[sample_idx, horizon]),
                "P90": float(upper[sample_idx, horizon]),
                "Baseline": float(
                    baseline_predictions[sample_idx, horizon]
                ),
            })

    forecast_df = pd.DataFrame(records)

    forecast_path = OUTPUT_DIR / "tft_forecasts.csv"
    forecast_df.to_csv(forecast_path, index=False)

    report = {
        "model": "Temporal Fusion Transformer",
        "status": "trained_and_evaluated",
        "encoder_days": ENCODER_LENGTH,
        "forecast_horizon_days": FORECAST_HORIZON,
        "quantiles": [0.1, 0.5, 0.9],
        "training_cutoff_time_idx": int(train_cutoff),
        "validation_cutoff_time_idx": int(validation_cutoff),
        "test_forecast_windows": int(len(median)),
        "overall_test_metrics": metrics,
        "baseline_model": "7-day Seasonal Naive",
        "baseline_test_metrics": baseline_metrics,
        "relative_wmape_improvement_percent": float(
            relative_wmape_improvement
        ),
        "target_required_minimum_percent": 15.0,
        "target_verified": bool(target_verified),
        "horizon_metrics": horizon_metrics,
        "baseline_horizon_metrics": baseline_horizon_metrics,
        "checkpoint": str(final_checkpoint),
        "forecast_file": str(forecast_path),
        "note": (
            "TFT and seasonal-naive baseline are evaluated on "
            "identical rolling 14-day test forecast windows. "
            "The baseline repeats the corresponding weekday "
            "from the last observed 7-day period. Overlapping "
            "forecast windows are evaluated separately."
        ),
    }

    report_path = OUTPUT_DIR / "tft_metrics.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n========== TFT TEST RESULTS ==========")
    print(f"MAE: {metrics['MAE']:.3f}")
    print(f"RMSE: {metrics['RMSE']:.3f}")
    print(f"WMAPE: {metrics['WMAPE']:.2f}%")
    print(
        f"Baseline WMAPE: {baseline_metrics['WMAPE']:.2f}%"
    )
    print(
        f"Relative improvement: "
        f"{relative_wmape_improvement:.2f}%"
    )
    print(f"Target verified: {target_verified}")

    print(f"\nCheckpoint: {final_checkpoint}")
    print(f"Forecasts: {forecast_path}")
    print(f"Metrics: {report_path}")

    return report


if __name__ == "__main__":
    from src.data_pipeline import load_and_prepare

    prepared_data = load_and_prepare()
    train_tft(prepared_data)

