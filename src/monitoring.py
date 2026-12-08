
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.config import (
    DATA_PATH,
    OUTPUT_DIR,
    MONITORING_PATH,
    PREDICTIONS_PATH,
    DATE_COL,
    TARGET,
    GROUP_COLS,
)
from src.data_pipeline import load_and_prepare


# ============================================================
# CONFIGURATION
# ============================================================

REFERENCE_FRACTION = 0.70

KS_P_VALUE_THRESHOLD = 0.05
PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.20

MAX_MISSING_RATE = 0.05
MAX_WMAPE_THRESHOLD = 0.25

MIN_DRIFT_FEATURES_FOR_RETRAINING = 3

MONITORING_CSV_PATH = OUTPUT_DIR / "drift_details.csv"
RETRAINING_TRIGGER_PATH = OUTPUT_DIR / "retraining_trigger.json"

MIN_REFERENCE_ROWS = 20
MIN_CURRENT_ROWS = 20


# ============================================================
# SAFE JSON UTILITIES
# ============================================================

def safe_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(value):
        return None

    return round(value, 6)


def write_json_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(path)


# ============================================================
# POPULATION STABILITY INDEX
# ============================================================

def calculate_psi(reference, current, bins=10):
    reference = pd.to_numeric(
        pd.Series(reference),
        errors="coerce",
    ).dropna()

    current = pd.to_numeric(
        pd.Series(current),
        errors="coerce",
    ).dropna()

    if reference.empty or current.empty:
        return None

    if reference.nunique() < 2:
        return (
            0.0
            if current.nunique() <= 1
            else 1.0
        )

    quantiles = np.linspace(0, 1, bins + 1)

    edges = np.unique(
        reference.quantile(quantiles).to_numpy()
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_bins = pd.cut(
        reference,
        bins=edges,
        include_lowest=True,
    )

    current_bins = pd.cut(
        current,
        bins=edges,
        include_lowest=True,
    )

    categories = reference_bins.cat.categories

    ref_counts = (
        reference_bins.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    cur_counts = (
        current_bins.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    epsilon = 0.0001

    ref_pct = ref_counts.clip(lower=epsilon)
    cur_pct = cur_counts.clip(lower=epsilon)

    psi = np.sum(
        (cur_pct - ref_pct)
        * np.log(cur_pct / ref_pct)
    )

    return safe_float(psi)


def calculate_categorical_psi(reference, current):
    reference = (
        pd.Series(reference)
        .fillna("__MISSING__")
        .astype(str)
    )

    current = (
        pd.Series(current)
        .fillna("__MISSING__")
        .astype(str)
    )

    categories = sorted(
        set(reference.unique())
        | set(current.unique())
    )

    ref_pct = reference.value_counts(normalize=True)
    cur_pct = current.value_counts(normalize=True)

    epsilon = 0.0001
    psi = 0.0

    for category in categories:
        ref_value = max(
            float(ref_pct.get(category, 0)),
            epsilon,
        )

        cur_value = max(
            float(cur_pct.get(category, 0)),
            epsilon,
        )

        psi += (
            (cur_value - ref_value)
            * np.log(cur_value / ref_value)
        )

    return safe_float(psi)


# ============================================================
# DRIFT CLASSIFICATION
# ============================================================

def classify_drift(psi, p_value=None):
    if psi is None:
        return "Not Available"

    if psi >= PSI_CRITICAL_THRESHOLD:
        return "High"

    if (
        psi >= PSI_WARNING_THRESHOLD
        or (
            p_value is not None
            and p_value < KS_P_VALUE_THRESHOLD
        )
    ):
        return "Moderate"

    return "Low"


# ============================================================
# RAW DATA QUALITY
# ============================================================

def monitor_data_quality(df):
    """
    Inspect the original dataset before preprocessing.

    This avoids hiding invalid values and duplicate records
    that may have been removed by the data pipeline.
    """

    if df.empty:
        raise ValueError("Raw dataset is empty.")

    missing_counts = df.isna().sum()

    missing_rates = missing_counts / max(len(df), 1)

    missing_columns = {
        column: {
            "missing_count": int(missing_counts[column]),
            "missing_rate": safe_float(
                missing_rates[column]
            ),
        }
        for column in df.columns
        if missing_counts[column] > 0
    }

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    infinite_values = {}

    for column in numeric_columns:
        values = pd.to_numeric(
            df[column],
            errors="coerce",
        ).to_numpy(dtype=float)

        count = int(np.isinf(values).sum())

        if count:
            infinite_values[column] = count

    invalid_dates = 0

    if DATE_COL in df.columns:
        parsed_dates = pd.to_datetime(
            df[DATE_COL],
            errors="coerce",
        )

        invalid_dates = int(parsed_dates.isna().sum())

    duplicate_rows = int(df.duplicated().sum())

    duplicate_series_dates = 0

    if all(column in df.columns for column in GROUP_COLS) and DATE_COL in df.columns:
        duplicate_series_dates = int(
            df.duplicated(
                subset=[*GROUP_COLS, DATE_COL]
            ).sum()
        )

    maximum_missing_rate = (
        float(missing_rates.max())
        if len(missing_rates)
        else 0.0
    )

    warnings_list = []

    if maximum_missing_rate > MAX_MISSING_RATE:
        warnings_list.append(
            "Missing-value rate exceeds the configured threshold."
        )

    if duplicate_rows:
        warnings_list.append(
            "Duplicate complete records were detected."
        )

    if duplicate_series_dates:
        warnings_list.append(
            "Duplicate store-product-date records were detected."
        )

    if infinite_values:
        warnings_list.append(
            "Infinite numerical values were detected."
        )

    if invalid_dates:
        warnings_list.append(
            "Invalid date values were detected."
        )

    status = (
        "Warning"
        if warnings_list
        else "Healthy"
    )

    return {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "duplicate_rows": duplicate_rows,
        "duplicate_series_dates": duplicate_series_dates,
        "invalid_dates": invalid_dates,
        "missing_values_total": int(missing_counts.sum()),
        "missing_columns": missing_columns,
        "infinite_values": infinite_values,
        "maximum_missing_rate": safe_float(
            maximum_missing_rate
        ),
        "data_quality_status": status,
        "warnings": warnings_list,
        "inspection_stage": "Original CSV before preprocessing",
    }


# ============================================================
# REGRESSION METRICS
# ============================================================

def calculate_regression_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = (
        np.isfinite(actual)
        & np.isfinite(predicted)
    )

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return None

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    denominator = np.sum(np.abs(actual))

    wmape = (
        np.sum(np.abs(errors)) / denominator
        if denominator > 0
        else None
    )

    return {
        "observations": int(len(actual)),
        "MAE": safe_float(mae),
        "RMSE": safe_float(rmse),
        "WMAPE": safe_float(wmape),
        "WMAPE_percentage": (
            safe_float(wmape * 100)
            if wmape is not None
            else None
        ),
    }


# ============================================================
# NUMERICAL FEATURE DRIFT
# ============================================================

def monitor_numerical_feature(reference, current, column):
    ref = pd.to_numeric(
        reference[column],
        errors="coerce",
    ).dropna()

    cur = pd.to_numeric(
        current[column],
        errors="coerce",
    ).dropna()

    if len(ref) < 2 or len(cur) < 2:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        statistic, p_value = ks_2samp(
            ref,
            cur,
            alternative="two-sided",
            method="auto",
        )

    psi = calculate_psi(ref, cur)

    detected = bool(
        (
            p_value < KS_P_VALUE_THRESHOLD
        )
        or (
            psi is not None
            and psi >= PSI_WARNING_THRESHOLD
        )
    )

    return {
        "feature": column,
        "type": "numerical",
        "reference_count": int(len(ref)),
        "current_count": int(len(cur)),
        "reference_mean": safe_float(ref.mean()),
        "current_mean": safe_float(cur.mean()),
        "reference_std": safe_float(ref.std()),
        "current_std": safe_float(cur.std()),
        "ks_statistic": safe_float(statistic),
        "p_value": safe_float(p_value),
        "psi": psi,
        "drift_detected": detected,
        "severity": classify_drift(psi, p_value),
    }


# ============================================================
# CATEGORICAL FEATURE DRIFT
# ============================================================

def monitor_categorical_feature(reference, current, column):
    ref = (
        reference[column]
        .fillna("__MISSING__")
        .astype(str)
    )

    cur = (
        current[column]
        .fillna("__MISSING__")
        .astype(str)
    )

    if len(ref) == 0 or len(cur) == 0:
        return None

    categories = sorted(
        set(ref.unique()) | set(cur.unique())
    )

    ref_counts = ref.value_counts().reindex(
        categories,
        fill_value=0,
    )

    cur_counts = cur.value_counts().reindex(
        categories,
        fill_value=0,
    )

    p_value = None

    if len(categories) > 1:
        contingency = np.array([
            ref_counts.to_numpy(),
            cur_counts.to_numpy(),
        ])

        try:
            _, p_value, _, _ = chi2_contingency(
                contingency
            )
        except (ValueError, FloatingPointError):
            p_value = None

    psi = calculate_categorical_psi(ref, cur)

    detected = bool(
        (
            p_value is not None
            and p_value < KS_P_VALUE_THRESHOLD
        )
        or (
            psi is not None
            and psi >= PSI_WARNING_THRESHOLD
        )
    )

    return {
        "feature": column,
        "type": "categorical",
        "reference_count": int(len(ref)),
        "current_count": int(len(cur)),
        "reference_unique_values": int(ref.nunique()),
        "current_unique_values": int(cur.nunique()),
        "chi_square_p_value": safe_float(p_value),
        "psi": psi,
        "drift_detected": detected,
        "severity": classify_drift(psi, p_value),
    }


# ============================================================
# TARGET DRIFT
# ============================================================

def monitor_target(reference, current):
    if TARGET not in reference.columns:
        return None

    result = monitor_numerical_feature(
        reference,
        current,
        TARGET,
    )

    if result is not None:
        result["feature"] = TARGET
        result["type"] = "target"

    return result


# ============================================================
# CHRONOLOGICAL MONITORING SPLIT
# ============================================================

def create_monitoring_windows(df):
    """
    Split reference and current data by unique chronological dates.

    All store-product records belonging to a date remain in
    the same monitoring window.
    """

    if DATE_COL not in df.columns:
        raise ValueError(
            f"Missing date column: {DATE_COL}"
        )

    unique_dates = np.sort(
        df[DATE_COL].dropna().unique()
    )

    if len(unique_dates) < 2:
        raise ValueError(
            "Not enough unique dates for monitoring."
        )

    split_position = int(
        len(unique_dates) * REFERENCE_FRACTION
    )

    split_position = min(
        max(split_position, 1),
        len(unique_dates) - 1,
    )

    reference_end = pd.Timestamp(
        unique_dates[split_position - 1]
    )

    reference = df[
        df[DATE_COL] <= reference_end
    ].copy()

    current = df[
        df[DATE_COL] > reference_end
    ].copy()

    if (
        len(reference) < MIN_REFERENCE_ROWS
        or len(current) < MIN_CURRENT_ROWS
    ):
        raise ValueError(
            "Insufficient observations in reference/current windows."
        )

    return reference, current, reference_end


# ============================================================
# FORECAST PERFORMANCE MONITORING
# ============================================================

def monitor_forecast_accuracy():
    """
    Evaluate saved holdout/backtest predictions.

    This is not a claim of live production accuracy.
    """

    if not PREDICTIONS_PATH.exists():
        return {
            "available": False,
            "message": "Forecast predictions file not found.",
        }

    try:
        predictions = pd.read_csv(PREDICTIONS_PATH)
    except Exception as exc:
        return {
            "available": False,
            "message": f"Could not read prediction file: {exc}",
        }

    if predictions.empty:
        return {
            "available": False,
            "message": "Forecast predictions file is empty.",
        }

    actual_candidates = [
        "Actual Demand",
        "Actual",
        "actual",
        "y_true",
        TARGET,
    ]

    actual_column = next(
        (
            col
            for col in actual_candidates
            if col in predictions.columns
        ),
        None,
    )

    if actual_column is None:
        return {
            "available": False,
            "message": "Could not identify actual demand column.",
            "available_columns": list(predictions.columns),
        }

    excluded = {
        actual_column,
        DATE_COL,
        "Store ID",
        "Product ID",
        "Horizon Day",
        "Forecast Date",
    }

    prediction_columns = [
        column
        for column in predictions.columns
        if (
            column not in excluded
            and pd.api.types.is_numeric_dtype(
                predictions[column]
            )
            and any(
                token in column.lower()
                for token in (
                    "prediction",
                    "predicted",
                    "forecast",
                    "xgboost",
                    "lstm",
                    "sarima",
                )
            )
        )
    ]

    if not prediction_columns:
        return {
            "available": False,
            "message": "No recognized prediction columns found.",
            "available_columns": list(predictions.columns),
        }

    actual = pd.to_numeric(
        predictions[actual_column],
        errors="coerce",
    )

    results = {}

    for column in prediction_columns:
        predicted = pd.to_numeric(
            predictions[column],
            errors="coerce",
        )

        metrics = calculate_regression_metrics(
            actual,
            predicted,
        )

        if metrics is not None:
            results[column] = metrics

    if not results:
        return {
            "available": False,
            "message": "No valid forecast metrics could be calculated.",
        }

    return {
        "available": True,
        "source_file": str(PREDICTIONS_PATH),
        "actual_column": actual_column,
        "models": results,
        "note": (
            "Metrics describe saved backtest predictions, "
            "not live production performance."
        ),
    }


# ============================================================
# RETRAINING RECOMMENDATION
# ============================================================

def generate_retraining_recommendation(
    drifted_features,
    high_drift_features,
    target_drift,
    performance_alerts,
    data_quality,
):
    reasons = []

    if (
        len(drifted_features)
        >= MIN_DRIFT_FEATURES_FOR_RETRAINING
    ):
        reasons.append(
            "Multiple input features show potential drift."
        )

    if high_drift_features:
        reasons.append(
            "One or more features show high PSI drift."
        )

    if (
        target_drift is not None
        and target_drift.get("drift_detected")
    ):
        reasons.append(
            "Demand target distribution has changed."
        )

    if performance_alerts:
        reasons.append(
            "One or more saved models exceed the WMAPE threshold."
        )

    if data_quality["data_quality_status"] != "Healthy":
        reasons.append(
            "Data quality issues require investigation before retraining."
        )

    return reasons


# ============================================================
# CONTROLLED AUTOMATIC RETRAINING
# ============================================================

def execute_automatic_retraining():
    """
    Invoke the existing validated XGBoost/LSTM workflow.

    The retraining module must enforce its own safety checks.
    """

    print("\nStarting controlled automatic retraining...")

    try:
        from src.retrain import run_retraining

        result = run_retraining(force=False)

        return {
            "requested": True,
            "attempted": True,
            "status": result.get("status", "Unknown"),
            "production_model_changed": result.get(
                "production_model_changed",
                False,
            ),
            "error": result.get("error"),
            "validation": result.get("validation"),
            "version_path": result.get("version_path"),
            "note": (
                "The existing workflow retrains XGBoost and LSTM. "
                "TFT is not automatically retrained."
            ),
        }

    except Exception as exc:
        return {
            "requested": True,
            "attempted": True,
            "status": "Failed",
            "production_model_changed": False,
            "error": str(exc),
            "note": "Automatic retraining encountered an exception.",
        }


# ============================================================
# MAIN MONITORING PIPELINE
# ============================================================

def run_monitoring(auto_retrain=False):

    print("\n========== DEMANDCAST MODEL MONITORING ==========")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. INSPECT ORIGINAL DATA
    # --------------------------------------------------------

    print("\nInspecting original dataset quality...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    raw_df = pd.read_csv(DATA_PATH)

    if raw_df.empty:
        raise ValueError(
            "Original dataset is empty."
        )

    data_quality = monitor_data_quality(raw_df)

    # --------------------------------------------------------
    # 2. LOAD PREPARED DATA
    # --------------------------------------------------------

    print("Loading prepared demand data...")

    df = load_and_prepare()

    if df.empty:
        raise ValueError(
            "Monitoring cannot run because prepared data is empty."
        )

    if DATE_COL not in df.columns:
        raise ValueError(
            f"Date column '{DATE_COL}' is missing."
        )

    df[DATE_COL] = pd.to_datetime(
        df[DATE_COL],
        errors="coerce",
    )

    df = (
        df.dropna(subset=[DATE_COL])
        .sort_values(DATE_COL)
        .reset_index(drop=True)
    )

    if len(df) < MIN_REFERENCE_ROWS + MIN_CURRENT_ROWS:
        raise ValueError(
            "Insufficient prepared observations for monitoring."
        )

    # --------------------------------------------------------
    # 3. CHRONOLOGICAL REFERENCE/CURRENT WINDOWS
    # --------------------------------------------------------

    reference, current, reference_end = (
        create_monitoring_windows(df)
    )

    print(
        f"Reference observations: {len(reference)}"
    )

    print(
        f"Current observations: {len(current)}"
    )

    print(
        f"Reference period ends: {reference_end.date()}"
    )

    # --------------------------------------------------------
    # 4. FEATURE DRIFT
    # --------------------------------------------------------

    print("\nChecking numerical and categorical feature drift...")

    excluded_columns = {
        DATE_COL,
        TARGET,
    }

    feature_columns = [
        column
        for column in df.columns
        if column not in excluded_columns
    ]

    feature_results = {}

    for column in feature_columns:

        if pd.api.types.is_numeric_dtype(df[column]):
            result = monitor_numerical_feature(
                reference,
                current,
                column,
            )
        else:
            result = monitor_categorical_feature(
                reference,
                current,
                column,
            )

        if result is not None:
            feature_results[column] = result

    drifted_features = [
        column
        for column, result in feature_results.items()
        if result["drift_detected"]
    ]

    high_drift_features = [
        column
        for column, result in feature_results.items()
        if result["severity"] == "High"
    ]

    # --------------------------------------------------------
    # 5. TARGET DRIFT
    # --------------------------------------------------------

    print("Checking demand distribution changes...")

    target_drift = monitor_target(
        reference,
        current,
    )

    # --------------------------------------------------------
    # 6. FORECAST PERFORMANCE
    # --------------------------------------------------------

    print("Checking forecast performance...")

    forecast_performance = monitor_forecast_accuracy()

    performance_alerts = []

    if forecast_performance.get("available"):

        for model_name, metrics in forecast_performance["models"].items():

            wmape = metrics.get("WMAPE")

            if (
                wmape is not None
                and wmape > MAX_WMAPE_THRESHOLD
            ):
                performance_alerts.append({
                    "model": model_name,
                    "WMAPE": wmape,
                    "threshold": MAX_WMAPE_THRESHOLD,
                })

    # --------------------------------------------------------
    # 7. RETRAINING RECOMMENDATION
    # --------------------------------------------------------

    retraining_reasons = generate_retraining_recommendation(
        drifted_features,
        high_drift_features,
        target_drift,
        performance_alerts,
        data_quality,
    )

    retraining_recommended = bool(
        retraining_reasons
    )

    generated_at = pd.Timestamp.now().isoformat()

    # --------------------------------------------------------
    # 8. BUILD MONITORING REPORT
    # --------------------------------------------------------

    report = {
        "project": "DemandCast",
        "module": "Data Drift and Model Monitoring",
        "monitoring_status": (
            "Alert"
            if retraining_recommended
            else "Healthy"
        ),
        "generated_at": generated_at,

        "dataset": {
            "rows_monitored": int(len(df)),
            "reference_rows": int(len(reference)),
            "current_rows": int(len(current)),
            "reference_start": str(
                reference[DATE_COL].min().date()
            ),
            "reference_end": str(
                reference[DATE_COL].max().date()
            ),
            "current_start": str(
                current[DATE_COL].min().date()
            ),
            "current_end": str(
                current[DATE_COL].max().date()
            ),
            "split_method": "Chronological unique-date split",
            "reference_fraction": REFERENCE_FRACTION,
        },

        "data_quality": data_quality,

        "feature_drift": {
            "features_monitored": int(len(feature_results)),
            "drifted_features": drifted_features,
            "drifted_feature_count": int(len(drifted_features)),
            "high_drift_features": high_drift_features,
            "feature_details": feature_results,
        },

        "target_drift": target_drift,

        "forecast_performance": forecast_performance,

        "performance_alerts": performance_alerts,

        "retraining": {
            "recommended": retraining_recommended,
            "reasons": retraining_reasons,
            "automatic_retraining_requested": bool(auto_retrain),
            "automatic_retraining_executed": False,
            "execution": {
                "requested": bool(auto_retrain),
                "attempted": False,
                "status": "Not requested",
                "production_model_changed": False,
            },
            "note": (
                "Retraining requires an explicit --auto-retrain "
                "argument and healthy original data quality. "
                "Candidate models must pass validation before promotion."
            ),
        },

        "thresholds": {
            "reference_fraction": REFERENCE_FRACTION,
            "ks_p_value": KS_P_VALUE_THRESHOLD,
            "psi_warning": PSI_WARNING_THRESHOLD,
            "psi_critical": PSI_CRITICAL_THRESHOLD,
            "maximum_missing_rate": MAX_MISSING_RATE,
            "maximum_wmape": MAX_WMAPE_THRESHOLD,
            "minimum_drift_features_for_retraining":
                MIN_DRIFT_FEATURES_FOR_RETRAINING,
        },

        "limitations": [
            "Drift detection identifies statistical changes, not their causes.",
            "KS and chi-square tests can be sensitive to large sample sizes.",
            "PSI thresholds are configurable screening thresholds.",
            "Forecast accuracy uses saved backtest predictions when available.",
            "Backtest performance is not live production performance.",
            "The monitoring windows use historical data, not a live production stream.",
            "Automatic retraining is opt-in and requires healthy original data quality.",
            "The current retraining workflow handles XGBoost and LSTM, not TFT.",
            "The current dataset does not provide live external market data.",
            "Target drift is a warning signal and does not prove model degradation.",
        ],
    }

    # --------------------------------------------------------
    # 9. SAVE INITIAL REPORTS
    # --------------------------------------------------------

    write_json_atomic(
        MONITORING_PATH,
        report,
    )

    drift_table = pd.DataFrame(
        feature_results.values()
    )

    if not drift_table.empty:
        drift_table.to_csv(
            MONITORING_CSV_PATH,
            index=False,
        )

    trigger_report = {
        "project": "DemandCast",
        "retraining_recommended": retraining_recommended,
        "reasons": retraining_reasons,
        "generated_at": generated_at,
        "automatic_retraining_requested": bool(auto_retrain),
        "automatic_retraining_executed": False,
    }

    write_json_atomic(
        RETRAINING_TRIGGER_PATH,
        trigger_report,
    )

    # --------------------------------------------------------
    # 10. CONTROLLED AUTOMATIC RETRAINING
    # --------------------------------------------------------

    execution = {
        "requested": bool(auto_retrain),
        "attempted": False,
        "status": "Not requested",
        "production_model_changed": False,
    }

    if auto_retrain:

        if not retraining_recommended:
            execution["status"] = (
                "Skipped: no retraining recommendation."
            )

        elif data_quality["data_quality_status"] != "Healthy":
            execution["status"] = (
                "Skipped: original data quality requires investigation."
            )

            print(
                "\nAutomatic retraining skipped: original data quality "
                "is not healthy."
            )

        else:
            print(
                "\nRetraining recommendation confirmed."
            )

            execution = execute_automatic_retraining()

    report["retraining"]["execution"] = execution

    report["retraining"]["automatic_retraining_executed"] = (
        execution["attempted"]
    )

    trigger_report["automatic_retraining_executed"] = (
        execution["attempted"]
    )

    trigger_report["retraining_execution"] = execution

    # --------------------------------------------------------
    # 11. SAVE FINAL REPORTS
    # --------------------------------------------------------

    write_json_atomic(
        MONITORING_PATH,
        report,
    )

    write_json_atomic(
        RETRAINING_TRIGGER_PATH,
        trigger_report,
    )

    # --------------------------------------------------------
    # 12. CONSOLE SUMMARY
    # --------------------------------------------------------

    print("\n========== MONITORING SUMMARY ==========")

    print(
        f"Features monitored: {len(feature_results)}"
    )

    print(
        f"Potential drift features: {len(drifted_features)}"
    )

    print(
        f"High drift features: {len(high_drift_features)}"
    )

    print(
        f"Target drift detected: "
        f"{bool(target_drift and target_drift['drift_detected'])}"
    )

    print(
        f"Original data quality: "
        f"{data_quality['data_quality_status']}"
    )

    print(
        f"Forecast performance available: "
        f"{forecast_performance.get('available', False)}"
    )

    print(
        f"Performance alerts: {len(performance_alerts)}"
    )

    print(
        f"Retraining recommended: {retraining_recommended}"
    )

    if retraining_reasons:
        print("\nRetraining reasons:")

        for reason in retraining_reasons:
            print(f"- {reason}")

    print(
        "\nAutomatic retraining:",
        execution["status"],
    )

    print("\nGenerated reports:")
    print(MONITORING_PATH)
    print(MONITORING_CSV_PATH)
    print(RETRAINING_TRIGGER_PATH)

    print("\nDemandCast monitoring completed successfully.")

    return report


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="DemandCast drift monitoring.",
    )

    parser.add_argument(
        "--auto-retrain",
        action="store_true",
        help=(
            "Attempt validated retraining when monitoring "
            "recommends it and original data quality is healthy."
        ),
    )

    args = parser.parse_args()

    result = run_monitoring(
        auto_retrain=args.auto_retrain,
    )

    print(
        "\nMonitoring status:",
        result["monitoring_status"],
    )

    print(
        "Automatic retraining:",
        result["retraining"]["execution"]["status"],
    )
