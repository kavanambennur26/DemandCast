
import argparse
import json
import shutil
import traceback

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    MODEL_DIR,
    OUTPUT_DIR,
    DATA_PATH,
    METRICS_PATH,
    MONITORING_PATH,
    GROUP_COLS,
    DATE_COL,
    TARGET,
)

from src.modeling import (
    train_all,
    evaluate_existing_model,
    evaluation_data_signature,
)


# ============================================================
# CONFIGURATION
# ============================================================

VERSION_DIR = MODEL_DIR / "versions"
STAGING_DIR = MODEL_DIR / "staging"

REGISTRY_PATH = MODEL_DIR / "model_registry.json"
LOCK_PATH = MODEL_DIR / "retraining.lock"

LOG_PATH = OUTPUT_DIR / "retraining_log.json"
RESULT_PATH = OUTPUT_DIR / "last_retraining_result.json"

# Candidate must improve test WMAPE by at least 0.5%.
MIN_RELATIVE_WMAPE_IMPROVEMENT = 0.005

MAX_MISSING_RATE = 0.05
REQUIRE_BASELINE = True

PRODUCTION_FILES = {
    "xgboost_pipeline.joblib": (
        MODEL_DIR / "xgboost_pipeline.joblib"
    ),
    "lstm_model.pt": (
        MODEL_DIR / "lstm_model.pt"
    ),
    "model_metrics.json": METRICS_PATH,
    "forecast_predictions.csv": (
        OUTPUT_DIR / "forecast_predictions.csv"
    ),
    "sarima_benchmark.csv": (
        OUTPUT_DIR / "sarima_benchmark.csv"
    ),
    "model_registry.json": REGISTRY_PATH,
}


# ============================================================
# JSON AND FILE UTILITIES
# ============================================================

def read_json(path):
    path = Path(path)

    if not path.exists():
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(
            f"Could not read JSON file {path}: {exc}"
        ) from exc


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(path)


def atomic_copy(source, destination):
    source = Path(source)
    destination = Path(destination)

    if not source.is_file():
        raise FileNotFoundError(
            f"Source artifact does not exist: {source}"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    shutil.copy2(source, temporary)
    temporary.replace(destination)


def append_training_log(entry):
    existing = read_json(LOG_PATH)

    if existing is None:
        existing = []

    if not isinstance(existing, list):
        raise ValueError(
            "Retraining log must contain a JSON list."
        )

    existing.append(entry)

    write_json(
        LOG_PATH,
        existing,
    )


# ============================================================
# DATA QUALITY GATE
# ============================================================

def validate_training_data():
    """
    Validate original training data before retraining.

    Manual --force does not bypass this quality gate.
    """

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError(
            "Training dataset is empty."
        )

    required_columns = [
        DATE_COL,
        *GROUP_COLS,
        TARGET,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    missing_rates = df.isna().mean()

    maximum_missing_rate = float(
        missing_rates.max()
    )

    if maximum_missing_rate > MAX_MISSING_RATE:
        raise ValueError(
            f"Data quality gate failed. "
            f"Maximum missing rate is "
            f"{maximum_missing_rate:.2%}; "
            f"allowed maximum is {MAX_MISSING_RATE:.2%}."
        )

    parsed_dates = pd.to_datetime(
        df[DATE_COL],
        errors="coerce",
    )

    if parsed_dates.isna().any():
        raise ValueError(
            "Invalid dates found in training data."
        )

    if df[GROUP_COLS].isna().any().any():
        raise ValueError(
            "Missing store or product identifiers found."
        )

    numeric_target = pd.to_numeric(
        df[TARGET],
        errors="coerce",
    )

    if numeric_target.isna().any():
        raise ValueError(
            "Invalid demand values found in training data."
        )

    target_values = numeric_target.to_numpy(
        dtype=float
    )

    if not np.isfinite(target_values).all():
        raise ValueError(
            "Infinite demand values found in training data."
        )

    if (target_values < 0).any():
        raise ValueError(
            "Negative demand values found in training data."
        )

    duplicate_frame = df[
        [*GROUP_COLS]
    ].copy()

    duplicate_frame[DATE_COL] = parsed_dates

    duplicate_count = int(
        duplicate_frame.duplicated(
            subset=[*GROUP_COLS, DATE_COL]
        ).sum()
    )

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate "
            "store-product-date records."
        )

    if len(df) < 100:
        raise ValueError(
            "Insufficient observations for retraining."
        )

    return {
        "status": "Healthy",
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "maximum_missing_rate": maximum_missing_rate,
        "duplicate_series_dates": duplicate_count,
    }


# ============================================================
# RETRAINING TRIGGER
# ============================================================

def check_retraining_trigger(force=False):
    monitoring = read_json(MONITORING_PATH)

    if force:
        return {
            "should_retrain": True,
            "trigger": "Manual or forced request",
            "reasons": [
                "Retraining explicitly requested."
            ],
        }

    if monitoring is None:
        return {
            "should_retrain": False,
            "trigger": "Monitoring unavailable",
            "reasons": [
                "Run model monitoring before retraining."
            ],
        }

    retraining = monitoring.get(
        "retraining",
        {},
    )

    recommended = bool(
        retraining.get("recommended", False)
    )

    return {
        "should_retrain": recommended,
        "trigger": "Monitoring-based",
        "reasons": retraining.get(
            "reasons",
            [],
        ),
    }


# ============================================================
# MODEL ARTIFACT VERIFICATION
# ============================================================

def verify_xgboost_artifact(directory):
    directory = Path(directory)

    model_path = (
        directory / "xgboost_pipeline.joblib"
    )

    if not model_path.is_file():
        raise RuntimeError(
            f"XGBoost artifact missing: {model_path}"
        )

    if model_path.stat().st_size == 0:
        raise RuntimeError(
            "XGBoost artifact is empty."
        )

    bundle = joblib.load(model_path)

    required_keys = {
        "preprocessor",
        "model",
        "features",
    }

    if (
        not isinstance(bundle, dict)
        or not required_keys.issubset(bundle)
    ):
        raise RuntimeError(
            "XGBoost model bundle is invalid."
        )

    if not isinstance(bundle["features"], list) or not bundle["features"]:
        raise RuntimeError(
            "XGBoost model has no valid input feature list."
        )

    if not hasattr(bundle["model"], "predict"):
        raise RuntimeError(
            "XGBoost model does not provide predict()."
        )

    if not hasattr(bundle["preprocessor"], "transform"):
        raise RuntimeError(
            "XGBoost preprocessor does not provide transform()."
        )

    return True


def verify_candidate_artifacts(candidate_dir):
    """
    Verify candidate artifacts and the complete test prediction file.

    The test predictions must contain valid actual values and
    finite XGBoost predictions. The test-data signature in the
    candidate report must match the prediction records.
    """

    candidate_dir = Path(candidate_dir)

    verify_xgboost_artifact(candidate_dir)

    metrics_path = (
        candidate_dir / "model_metrics.json"
    )

    predictions_path = (
        candidate_dir / "forecast_predictions.csv"
    )

    sarima_path = (
        candidate_dir / "sarima_benchmark.csv"
    )

    for path in [
        metrics_path,
        predictions_path,
        sarima_path,
    ]:
        if not path.is_file():
            raise RuntimeError(
                f"Candidate artifact is missing: {path}"
            )

        if path.stat().st_size == 0:
            raise RuntimeError(
                f"Candidate artifact is empty: {path}"
            )

    metrics = read_json(metrics_path)

    if not isinstance(metrics, dict):
        raise RuntimeError(
            "Candidate metrics report is invalid."
        )

    required_report_keys = {
        "split",
        "metrics",
        "test_data_signature",
    }

    if not required_report_keys.issubset(metrics):
        raise RuntimeError(
            "Candidate report is missing required evaluation fields."
        )

    xgb_metrics = metrics.get(
        "metrics",
        {},
    ).get("XGBoost")

    if not isinstance(xgb_metrics, dict):
        raise RuntimeError(
            "Candidate XGBoost test metrics are missing."
        )

    for metric_name in [
        "MAE",
        "RMSE",
        "WMAPE",
        "observations",
    ]:
        if metric_name not in xgb_metrics:
            raise RuntimeError(
                f"Candidate XGBoost metric missing: {metric_name}"
            )

    metric_values = [
        xgb_metrics["MAE"],
        xgb_metrics["RMSE"],
        xgb_metrics["WMAPE"],
    ]

    if not np.isfinite(
        np.asarray(metric_values, dtype=float)
    ).all():
        raise RuntimeError(
            "Candidate test metrics contain non-finite values."
        )

    if (
        xgb_metrics["MAE"] < 0
        or xgb_metrics["RMSE"] < 0
        or xgb_metrics["WMAPE"] < 0
    ):
        raise RuntimeError(
            "Candidate test metrics contain negative values."
        )

    predictions = pd.read_csv(
        predictions_path
    )

    required_prediction_columns = {
        DATE_COL,
        *GROUP_COLS,
        TARGET,
        "XGBoost_Prediction",
    }

    missing = (
        required_prediction_columns
        - set(predictions.columns)
    )

    if missing:
        raise RuntimeError(
            f"Candidate prediction columns missing: {sorted(missing)}"
        )

    if predictions.empty:
        raise RuntimeError(
            "Candidate prediction file contains no observations."
        )

    if predictions[
        [DATE_COL, *GROUP_COLS, TARGET, "XGBoost_Prediction"]
    ].isna().any().any():
        raise RuntimeError(
            "Candidate predictions contain missing required values."
        )

    predictions[DATE_COL] = pd.to_datetime(
        predictions[DATE_COL],
        errors="coerce",
    )

    if predictions[DATE_COL].isna().any():
        raise RuntimeError(
            "Candidate predictions contain invalid dates."
        )

    for column in [
        TARGET,
        "XGBoost_Prediction",
    ]:
        predictions[column] = pd.to_numeric(
            predictions[column],
            errors="coerce",
        )

        values = predictions[column].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():
            raise RuntimeError(
                f"Candidate prediction column contains invalid values: {column}"
            )

    if (
        predictions["XGBoost_Prediction"] < 0
    ).any():
        raise RuntimeError(
            "Candidate XGBoost predictions contain negative values."
        )

    duplicate_count = predictions.duplicated(
        subset=[DATE_COL, *GROUP_COLS]
    ).sum()

    if duplicate_count:
        raise RuntimeError(
            "Candidate predictions contain duplicate "
            "store-product-date records."
        )

    expected_observations = int(
        xgb_metrics["observations"]
    )

    if len(predictions) != expected_observations:
        raise RuntimeError(
            "Candidate prediction row count does not match "
            "the XGBoost test observation count."
        )

    split = metrics["split"]

    if len(predictions) != int(split["test_rows"]):
        raise RuntimeError(
            "Candidate prediction row count does not match "
            "the reported test partition size."
        )

    candidate_signature = metrics.get(
        "test_data_signature"
    )

    if not isinstance(candidate_signature, str) or not candidate_signature:
        raise RuntimeError(
            "Candidate test-data signature is missing."
        )

    prediction_signature = evaluation_data_signature(
        predictions
    )

    if prediction_signature != candidate_signature:
        raise RuntimeError(
            "Candidate prediction records do not match "
            "the test-data signature in the model report."
        )

    if (
        str(predictions[DATE_COL].min().date())
        != split["test_start"]
        or str(predictions[DATE_COL].max().date())
        != split["test_end"]
    ):
        raise RuntimeError(
            "Candidate prediction dates do not match "
            "the reported test period."
        )

    return {
        "xgboost": True,
        "lstm": (
            candidate_dir / "lstm_model.pt"
        ).is_file(),
        "metrics": True,
        "predictions": True,
        "sarima": True,
        "test_data_signature": True,
        "test_observations": len(predictions),
    }


# ============================================================
# PRODUCTION BACKUP
# ============================================================

def backup_production(timestamp):
    """
    Back up every artifact changed by promotion.

    The manifest records which files existed before promotion.
    """

    backup_dir = (
        VERSION_DIR / f"backup_{timestamp}"
    )

    backup_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    present_files = []

    try:
        for name, source in PRODUCTION_FILES.items():

            if source.is_file():
                destination = backup_dir / name

                shutil.copy2(
                    source,
                    destination,
                )

                present_files.append(name)

        write_json(
            backup_dir / "backup_manifest.json",
            {
                "timestamp": timestamp,
                "present_files": present_files,
                "backed_up_at": datetime.now().isoformat(),
            },
        )

        return backup_dir

    except Exception:
        shutil.rmtree(
            backup_dir,
            ignore_errors=True,
        )
        raise


def restore_production(backup_dir):
    """
    Restore the complete production artifact set.

    Files that did not exist before promotion are removed.
    """

    backup_dir = Path(backup_dir)

    manifest = read_json(
        backup_dir / "backup_manifest.json"
    )

    if not isinstance(manifest, dict):
        raise RuntimeError(
            "Backup manifest missing or invalid."
        )

    present_files = set(
        manifest.get("present_files", [])
    )

    for name, destination in PRODUCTION_FILES.items():

        if name in present_files:

            source = backup_dir / name

            if not source.is_file():
                raise RuntimeError(
                    f"Backup artifact missing: {source}"
                )

            atomic_copy(
                source,
                destination,
            )

        elif destination.exists():
            destination.unlink()


# ============================================================
# MODEL VERSION ARCHIVE
# ============================================================

def save_version(
    timestamp,
    candidate_dir,
    candidate_metrics,
    candidate_parameters,
    artifact_status,
):
    """
    Archive the validated candidate.

    If candidate LSTM training failed, retain a copy of the
    existing production LSTM instead of replacing it.
    """

    candidate_dir = Path(candidate_dir)

    version_path = (
        VERSION_DIR / timestamp
    )

    version_path.mkdir(
        parents=True,
        exist_ok=False,
    )

    shutil.copy2(
        candidate_dir / "xgboost_pipeline.joblib",
        version_path / "xgboost_pipeline.joblib",
    )

    candidate_lstm = (
        candidate_dir / "lstm_model.pt"
    )

    production_lstm = (
        MODEL_DIR / "lstm_model.pt"
    )

    if candidate_lstm.is_file():

        shutil.copy2(
            candidate_lstm,
            version_path / "lstm_model.pt",
        )

        lstm_version_source = "Candidate LSTM"

    elif production_lstm.is_file():

        shutil.copy2(
            production_lstm,
            version_path / "lstm_model.pt",
        )

        lstm_version_source = "Previous production LSTM"

    else:
        lstm_version_source = "Unavailable"

    for filename in [
        "model_metrics.json",
        "forecast_predictions.csv",
        "sarima_benchmark.csv",
    ]:

        source = candidate_dir / filename

        if source.is_file():
            shutil.copy2(
                source,
                version_path / filename,
            )

    manifest = {
        "version": timestamp,
        "created_at": datetime.now().isoformat(),
        "model": "XGBoost",
        "evaluation_partition": "test",
        "evaluation_metrics": candidate_metrics,
        "parameters": candidate_parameters,
        "artifact_status": artifact_status,
        "lstm_version_source": lstm_version_source,
        "status": "Validated candidate",
    }

    write_json(
        version_path / "manifest.json",
        manifest,
    )

    return version_path


def update_version_status(version_path, status):
    manifest_path = (
        Path(version_path) / "manifest.json"
    )

    manifest = read_json(manifest_path)

    if not isinstance(manifest, dict):
        raise ValueError(
            "Candidate version manifest is invalid."
        )

    manifest["status"] = status
    manifest["updated_at"] = datetime.now().isoformat()

    write_json(
        manifest_path,
        manifest,
    )


# ============================================================
# MODEL REGISTRY
# ============================================================

def update_registry(
    version_path,
    metrics,
    parameters,
    timestamp,
):
    registry = read_json(REGISTRY_PATH)

    if registry is None:
        registry = {}

    if not isinstance(registry, dict):
        raise ValueError(
            "Model registry must contain a JSON object."
        )

    versions = registry.get("versions", [])

    if not isinstance(versions, list):
        raise ValueError(
            "Model registry versions must be a list."
        )

    for entry in versions:

        if (
            isinstance(entry, dict)
            and entry.get("status") == "Production"
        ):
            entry["status"] = "Archived"

    versions.append({
        "version": timestamp,
        "path": version_path.relative_to(MODEL_DIR.parent).as_posix(),
        "created_at": datetime.now().isoformat(),
        "status": "Production",
        "model": "XGBoost",
        "evaluation_partition": "test",
        "evaluation_metrics": metrics,
        "parameters": parameters,
    })

    registry["project"] = "DemandCast"
    registry["versions"] = versions
    registry["production_version"] = timestamp
    registry["updated_at"] = datetime.now().isoformat()

    write_json(
        REGISTRY_PATH,
        registry,
    )


# ============================================================
# CANDIDATE VALIDATION
# ============================================================

def validate_candidate(
    baseline_result,
    candidate_report,
):
    """
    Compare baseline and candidate on the exact same held-out
    test observations.

    Promotion is blocked if the evaluation signatures,
    dates or observation counts differ.
    """

    if baseline_result.get("evaluation_partition") != "test":
        raise ValueError(
            "Baseline must be evaluated on the test partition."
        )

    baseline_metrics = baseline_result.get(
        "metrics",
        {},
    )

    candidate_metrics = (
        candidate_report
        .get("metrics", {})
        .get("XGBoost")
    )

    if not isinstance(candidate_metrics, dict):
        raise ValueError(
            "Candidate XGBoost test metrics unavailable."
        )

    baseline_signature = baseline_result.get(
        "evaluation_data_signature"
    )

    candidate_signature = candidate_report.get(
        "test_data_signature"
    )

    if (
        not baseline_signature
        or not candidate_signature
        or baseline_signature != candidate_signature
    ):
        raise ValueError(
            "Baseline and candidate test-data signatures differ. "
            "Promotion is blocked."
        )

    baseline_start = baseline_result.get(
        "evaluation_start"
    )

    baseline_end = baseline_result.get(
        "evaluation_end"
    )

    candidate_split = candidate_report.get(
        "split",
        {},
    )

    candidate_start = candidate_split.get(
        "test_start"
    )

    candidate_end = candidate_split.get(
        "test_end"
    )

    if (
        baseline_start != candidate_start
        or baseline_end != candidate_end
    ):
        raise ValueError(
            "Baseline and candidate test periods differ. "
            "Promotion is blocked."
        )

    baseline_observations = int(
        baseline_metrics["observations"]
    )

    candidate_observations = int(
        candidate_metrics["observations"]
    )

    candidate_test_rows = int(
        candidate_split["test_rows"]
    )

    if (
        baseline_observations != candidate_observations
        or candidate_observations != candidate_test_rows
    ):
        raise ValueError(
            "Baseline and candidate test observation counts differ. "
            "Promotion is blocked."
        )

    baseline = float(
        baseline_metrics["WMAPE"]
    )

    candidate = float(
        candidate_metrics["WMAPE"]
    )

    if (
        not np.isfinite(baseline)
        or not np.isfinite(candidate)
        or baseline <= 0
        or candidate < 0
    ):
        raise ValueError(
            "Invalid baseline or candidate test WMAPE."
        )

    relative_improvement = (
        baseline - candidate
    ) / baseline

    passed = (
        relative_improvement
        >= MIN_RELATIVE_WMAPE_IMPROVEMENT
    )

    return {
        "passed": bool(passed),
        "baseline_wmape": baseline,
        "candidate_wmape": candidate,
        "relative_improvement": relative_improvement,
        "relative_improvement_percent": (
            relative_improvement * 100
        ),
        "minimum_required_improvement": (
            MIN_RELATIVE_WMAPE_IMPROVEMENT
        ),
        "evaluation_partition": "test",
        "test_start": candidate_start,
        "test_end": candidate_end,
        "observations": candidate_observations,
        "test_data_signature_verified": True,
    }


# ============================================================
# SAFE PRODUCTION PROMOTION
# ============================================================

def verify_promoted_artifacts():
    """
    Verify production model, metrics, predictions, SARIMA report
    and registry after promotion.
    """

    verify_xgboost_artifact(MODEL_DIR)

    required_files = [
        METRICS_PATH,
        OUTPUT_DIR / "forecast_predictions.csv",
        OUTPUT_DIR / "sarima_benchmark.csv",
        REGISTRY_PATH,
    ]

    for path in required_files:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(
                f"Promoted production artifact is missing or empty: {path}"
            )

    production_metrics = read_json(
        METRICS_PATH
    )

    if not isinstance(production_metrics, dict):
        raise RuntimeError(
            "Promoted production metrics report is invalid."
        )

    production_registry = read_json(
        REGISTRY_PATH
    )

    if not isinstance(production_registry, dict):
        raise RuntimeError(
            "Promoted production registry is invalid."
        )

    if not production_registry.get("production_version"):
        raise RuntimeError(
            "Production registry has no production version."
        )

    return True


def promote_candidate(
    candidate_dir,
    candidate_metrics,
    candidate_parameters,
    timestamp,
    version_path,
    artifact_status,
):
    """
    Promote validated artifacts.

    Rollback is handled by the outer workflow.
    """

    candidate_dir = Path(candidate_dir)

    atomic_copy(
        candidate_dir / "xgboost_pipeline.joblib",
        MODEL_DIR / "xgboost_pipeline.joblib",
    )

    candidate_lstm = (
        candidate_dir / "lstm_model.pt"
    )

    if candidate_lstm.is_file():

        atomic_copy(
            candidate_lstm,
            MODEL_DIR / "lstm_model.pt",
        )

    atomic_copy(
        candidate_dir / "model_metrics.json",
        METRICS_PATH,
    )

    atomic_copy(
        candidate_dir / "forecast_predictions.csv",
        OUTPUT_DIR / "forecast_predictions.csv",
    )

    atomic_copy(
        candidate_dir / "sarima_benchmark.csv",
        OUTPUT_DIR / "sarima_benchmark.csv",
    )

    update_registry(
        version_path,
        candidate_metrics,
        candidate_parameters,
        timestamp,
    )

    update_version_status(
        version_path,
        "Production",
    )

    verify_promoted_artifacts()

    return True


# ============================================================
# RETRAINING LOCK
# ============================================================

def acquire_lock():
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        with LOCK_PATH.open(
            "x",
            encoding="utf-8",
        ) as file:

            file.write(
                json.dumps({
                    "started_at": datetime.now().isoformat(),
                    "purpose": "DemandCast model retraining",
                })
            )

    except FileExistsError:
        raise RuntimeError(
            "A retraining lock already exists. "
            "Check that another retraining process is not running "
            f"before removing: {LOCK_PATH}"
        )


def release_lock():
    if LOCK_PATH.exists():
        LOCK_PATH.unlink()


# ============================================================
# COMPLETE RETRAINING WORKFLOW
# ============================================================

def run_retraining(force=False):
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    print(
        "\n========== DEMANDCAST MLOPS RETRAINING =========="
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VERSION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    STAGING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    lock_acquired = False

    try:
        acquire_lock()
        lock_acquired = True

    except RuntimeError as exc:
        return {
            "status": "Already running",
            "timestamp": timestamp,
            "error": str(exc),
            "production_model_changed": False,
        }

    candidate_dir = (
        STAGING_DIR / timestamp
    )

    backup_dir = None
    version_path = None

    promotion_started = False
    final_status = "Failed"

    try:
        # ----------------------------------------------------
        # 1. DATA QUALITY GATE
        # ----------------------------------------------------

        print("\nValidating original training data...")

        quality = validate_training_data()

        print(
            f"Data quality: {quality['status']} "
            f"| Rows: {quality['rows']}"
        )

        # ----------------------------------------------------
        # 2. RETRAINING TRIGGER
        # ----------------------------------------------------

        trigger = check_retraining_trigger(
            force=force
        )

        print(
            "\nRetraining trigger:",
            trigger["trigger"],
        )

        if not trigger["should_retrain"]:

            result = {
                "status": "Skipped",
                "timestamp": timestamp,
                "reasons": trigger["reasons"],
                "data_quality": quality,
                "production_model_changed": False,
            }

            append_training_log(result)
            write_json(RESULT_PATH, result)

            final_status = "Skipped"

            print(
                "\nMonitoring does not recommend retraining."
            )

            return result

        for reason in trigger["reasons"]:
            print("-", reason)

        # ----------------------------------------------------
        # 3. VERIFY PRODUCTION BASELINE
        # ----------------------------------------------------

        production_model = (
            MODEL_DIR / "xgboost_pipeline.joblib"
        )

        if (
            not production_model.is_file()
            and REQUIRE_BASELINE
        ):
            raise RuntimeError(
                "Production XGBoost model is missing. "
                "Candidate promotion requires a verified baseline."
            )

        verify_xgboost_artifact(MODEL_DIR)

        print(
            "\nEvaluating existing production model on test data..."
        )

        baseline_result = evaluate_existing_model(
            model_path=production_model,
            validation_only=False,
        )

        if baseline_result.get("evaluation_partition") != "test":
            raise RuntimeError(
                "Production baseline was not evaluated on the test partition."
            )

        baseline_metrics = baseline_result["metrics"]

        print(
            "Production test WMAPE:",
            f"{baseline_metrics['WMAPE']:.4f}%",
        )

        print(
            "Production test observations:",
            baseline_metrics["observations"],
        )

        # ----------------------------------------------------
        # 4. CREATE ISOLATED STAGING DIRECTORY
        # ----------------------------------------------------

        candidate_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        candidate_metrics_path = (
            candidate_dir / "model_metrics.json"
        )

        candidate_predictions_path = (
            candidate_dir / "forecast_predictions.csv"
        )

        candidate_sarima_path = (
            candidate_dir / "sarima_benchmark.csv"
        )

        # ----------------------------------------------------
        # 5. TRAIN CANDIDATE
        # ----------------------------------------------------

        print(
            "\nTraining isolated candidate models..."
        )

        candidate_report = train_all(
            model_dir=candidate_dir,
            metrics_path=candidate_metrics_path,
            predictions_path=candidate_predictions_path,
            optimize=True,
            sarima_path=candidate_sarima_path,
        )

        artifact_status = verify_candidate_artifacts(
            candidate_dir
        )

        print(
            "\nCandidate artifact verification:"
        )

        print(
            json.dumps(
                artifact_status,
                indent=4,
            )
        )

        # ----------------------------------------------------
        # 6. VALIDATE CANDIDATE TEST METRICS
        # ----------------------------------------------------

        candidate_test_metrics = (
            candidate_report
            .get("metrics", {})
            .get("XGBoost")
        )

        if not isinstance(candidate_test_metrics, dict):
            raise RuntimeError(
                "Candidate XGBoost test metrics unavailable."
            )

        candidate_parameters = (
            candidate_report.get(
                "xgboost_parameters",
                {},
            )
        )

        print(
            "\nCandidate test WMAPE:",
            f"{candidate_test_metrics['WMAPE']:.4f}%",
        )

        # ----------------------------------------------------
        # 7. VERIFY SAME TEST DATA AND COMPARE PERFORMANCE
        # ----------------------------------------------------

        validation = validate_candidate(
            baseline_result,
            candidate_report,
        )

        print("\nTest-set validation report:")

        print(
            json.dumps(
                validation,
                indent=4,
            )
        )

        if not validation["passed"]:

            result = {
                "status": "Rejected",
                "timestamp": timestamp,
                "trigger": trigger["trigger"],
                "reasons": trigger["reasons"],
                "data_quality": quality,
                "validation": validation,
                "candidate_parameters": candidate_parameters,
                "artifact_status": artifact_status,
                "production_model_changed": False,
            }

            append_training_log(result)
            write_json(RESULT_PATH, result)

            final_status = "Rejected"

            print(
                "\nCandidate rejected. "
                "Production artifacts remain unchanged."
            )

            return result

        # ----------------------------------------------------
        # 8. BACK UP PRODUCTION ARTIFACTS
        # ----------------------------------------------------

        print(
            "\nBacking up production artifacts..."
        )

        backup_dir = backup_production(
            timestamp
        )

        # ----------------------------------------------------
        # 9. ARCHIVE CANDIDATE VERSION
        # ----------------------------------------------------

        version_path = save_version(
            timestamp,
            candidate_dir,
            candidate_test_metrics,
            candidate_parameters,
            artifact_status,
        )

        # ----------------------------------------------------
        # 10. PROMOTE CANDIDATE
        # ----------------------------------------------------

        print(
            "\nPromoting validated candidate..."
        )

        promotion_started = True

        promote_candidate(
            candidate_dir,
            candidate_test_metrics,
            candidate_parameters,
            timestamp,
            version_path,
            artifact_status,
        )

        # ----------------------------------------------------
        # 11. SUCCESS
        # ----------------------------------------------------

        result = {
            "status": "Promoted",
            "timestamp": timestamp,
            "trigger": trigger["trigger"],
            "reasons": trigger["reasons"],
            "data_quality": quality,
            "validation": validation,
            "candidate_parameters": candidate_parameters,
            "artifact_status": artifact_status,
            "version_path": str(version_path),
            "backup_path": str(backup_dir),
            "production_model_changed": True,
        }

        append_training_log(result)
        write_json(RESULT_PATH, result)

        final_status = "Promoted"

        print(
            "\nCandidate promoted successfully."
        )

        print(
            "Production version:",
            version_path,
        )

        return result

    except Exception as exc:

        print(
            "\nRETRAINING FAILED:",
            str(exc),
        )

        restored = False
        restoration_error = None

        if (
            promotion_started
            and backup_dir is not None
        ):

            try:
                print(
                    "\nRestoring previous production artifacts..."
                )

                restore_production(
                    backup_dir
                )

                restored = True

                if version_path is not None:
                    update_version_status(
                        version_path,
                        "Promotion failed - rolled back",
                    )

                print(
                    "Production restoration completed."
                )

            except Exception as restore_exc:
                restoration_error = str(
                    restore_exc
                )

                print(
                    "CRITICAL: Restoration failed:",
                    restoration_error,
                )

        result = {
            "status": "Failed",
            "timestamp": timestamp,
            "error": str(exc),
            "production_model_changed": (
                promotion_started and not restored
            ),
            "production_model_restored": (
                restored if promotion_started else None
            ),
            "restoration_error": restoration_error,
        }

        try:
            append_training_log(result)
            write_json(RESULT_PATH, result)

        except Exception as logging_exc:
            print(
                "Could not save failure report:",
                logging_exc,
            )

        traceback.print_exc()

        final_status = "Failed"

        return result

    finally:

        # ----------------------------------------------------
        # 12. ARCHIVE OR CLEAN UP CANDIDATE
        # ----------------------------------------------------

        if candidate_dir.exists():

            try:
                if final_status in {
                    "Rejected",
                    "Failed",
                }:

                    archive_name = (
                        f"{final_status.lower()}_{timestamp}"
                    )

                    archive_path = (
                        VERSION_DIR / archive_name
                    )

                    shutil.move(
                        str(candidate_dir),
                        str(archive_path),
                    )

                    print(
                        "Candidate archived:",
                        archive_path,
                    )

                else:
                    shutil.rmtree(
                        candidate_dir,
                        ignore_errors=True,
                    )

            except Exception as cleanup_exc:
                print(
                    "Candidate cleanup warning:",
                    cleanup_exc,
                )

        # ----------------------------------------------------
        # 13. RELEASE LOCK
        # ----------------------------------------------------

        if lock_acquired:
            try:
                release_lock()
            except Exception as lock_exc:
                print(
                    "Warning: could not release retraining lock:",
                    lock_exc,
                )


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "DemandCast MLOps retraining and safe model promotion."
        )
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Run retraining regardless of monitoring triggers. "
            "Data quality and validation gates remain active."
        ),
    )

    args = parser.parse_args()

    result = run_retraining(
        force=args.force
    )

    print(
        "\n========== RETRAINING RESULT =========="
    )

    print(
        json.dumps(
            result,
            indent=4,
        )
    )
