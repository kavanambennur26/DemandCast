
import json
import random
import warnings
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import (
    MODEL_DIR,
    OUTPUT_DIR,
    METRICS_PATH,
    PREDICTIONS_PATH,
    DATE_COL,
    TARGET,
    GROUP_COLS,
)

from src.data_pipeline import load_and_prepare, feature_columns

warnings.filterwarnings("ignore")

SEED = 42
ENCODER_LENGTH = 28

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# METRICS
# ============================================================

def wmape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        raise ValueError("No valid observations available for WMAPE.")

    denominator = np.sum(np.abs(actual))

    if denominator == 0:
        return 0.0

    return float(
        np.sum(np.abs(actual - predicted))
        / denominator * 100
    )


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        raise ValueError(
            "No valid observations available for metrics."
        )

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "WMAPE": wmape(actual, predicted),
        "observations": int(len(actual)),
    }


def relative_wmape_improvement(baseline, candidate):
    baseline = float(baseline)
    candidate = float(candidate)

    if (
        not np.isfinite(baseline)
        or not np.isfinite(candidate)
        or baseline <= 0
    ):
        return None

    return float(
        (baseline - candidate) / baseline * 100
    )


def evaluation_data_signature(df):
    """
    Create a deterministic SHA-256 signature for an evaluation
    partition.

    The signature identifies the exact dates, groups and actual
    demand values used during evaluation. It allows the
    retraining workflow to verify that the baseline and candidate
    were evaluated on identical test observations.
    """

    columns = [DATE_COL, *GROUP_COLS, TARGET]

    missing = [
        column for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Cannot create evaluation signature. "
            f"Missing columns: {missing}"
        )

    frame = df[columns].copy()

    frame[DATE_COL] = pd.to_datetime(
        frame[DATE_COL],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    frame = frame.sort_values(
        [DATE_COL, *GROUP_COLS]
    ).reset_index(drop=True)

    hashed = pd.util.hash_pandas_object(
        frame,
        index=False,
    )

    return hashlib.sha256(
        hashed.to_numpy().tobytes()
    ).hexdigest()


# ============================================================
# CHRONOLOGICAL DATA SPLIT
# ============================================================

def prepare_splits(df):
    df = df.sort_values(
        [DATE_COL, *GROUP_COLS]
    ).reset_index(drop=True)

    unique_dates = np.sort(df[DATE_COL].unique())

    if len(unique_dates) < 100:
        raise ValueError(
            "Insufficient unique dates for chronological training."
        )

    train_end = pd.Timestamp(
        unique_dates[int(len(unique_dates) * 0.70) - 1]
    )

    val_end = pd.Timestamp(
        unique_dates[int(len(unique_dates) * 0.85) - 1]
    )

    train_df = df[
        df[DATE_COL] <= train_end
    ].copy()

    val_df = df[
        (df[DATE_COL] > train_end)
        & (df[DATE_COL] <= val_end)
    ].copy()

    test_df = df[
        df[DATE_COL] > val_end
    ].copy()

    if (
        train_df.empty
        or val_df.empty
        or test_df.empty
    ):
        raise ValueError(
            "Chronological split produced an empty partition."
        )

    return (
        train_df,
        val_df,
        test_df,
        train_end,
        val_end,
    )


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor(df, features):
    categorical = [
        col for col in features
        if (
            col in GROUP_COLS
            or col in [
                "Category",
                "Region",
                "Seasonality",
                "Weather Condition",
            ]
            or pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        )
    ]

    numerical = [
        col for col in features
        if col not in categorical
    ]

    transformers = []

    if numerical:
        transformers.append(
            (
                "num",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="median"),
                    ),
                ]),
                numerical,
            )
        )

    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent"),
                    ),
                    (
                        "onehot",
                        OneHotEncoder(handle_unknown="ignore"),
                    ),
                ]),
                categorical,
            )
        )

    if not transformers:
        raise ValueError(
            "No usable numerical or categorical features found."
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return preprocessor, categorical, numerical


# ============================================================
# XGBOOST HYPERPARAMETER SEARCH
# ============================================================

def get_parameter_candidates():
    """
    Deterministic hyperparameter search space.

    The validation set selects parameters.
    The final test set is reserved for reporting.
    """

    return [
        {
            "n_estimators": 200,
            "max_depth": 3,
            "learning_rate": 0.03,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 3,
            "reg_lambda": 1.0,
        },
        {
            "n_estimators": 250,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 3,
            "reg_lambda": 1.0,
        },
        {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.03,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
            "min_child_weight": 5,
            "reg_lambda": 2.0,
        },
        {
            "n_estimators": 350,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.90,
            "colsample_bytree": 0.85,
            "min_child_weight": 2,
            "reg_lambda": 1.5,
        },
        {
            "n_estimators": 400,
            "max_depth": 5,
            "learning_rate": 0.03,
            "subsample": 0.85,
            "colsample_bytree": 0.90,
            "min_child_weight": 3,
            "reg_lambda": 2.0,
        },
        {
            "n_estimators": 250,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.80,
            "colsample_bytree": 0.85,
            "min_child_weight": 5,
            "reg_lambda": 3.0,
        },
    ]


def optimize_xgboost(
    X_train,
    y_train,
    X_val,
    y_val,
    parameter_candidates=None,
):
    """
    Select XGBoost hyperparameters using validation WMAPE.
    """

    candidates = (
        parameter_candidates
        if parameter_candidates is not None
        else get_parameter_candidates()
    )

    if not candidates:
        raise ValueError(
            "No XGBoost parameter candidates were provided."
        )

    best_model = None
    best_parameters = None
    best_metrics = None
    search_results = []

    print("\nStarting XGBoost hyperparameter optimization...")

    for index, parameters in enumerate(candidates, start=1):
        print(
            f"\nCandidate {index}/{len(candidates)}: "
            f"{parameters}"
        )

        model = XGBRegressor(
            **parameters,
            objective="reg:squarederror",
            eval_metric="rmse",
            early_stopping_rounds=20,
            n_jobs=4,
            random_state=SEED,
            tree_method="hist",
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        predictions = np.maximum(
            0,
            model.predict(X_val),
        )

        metrics = calculate_metrics(
            y_val,
            predictions,
        )

        search_results.append({
            "parameters": parameters,
            "validation_metrics": metrics,
        })

        print(
            f"Validation WMAPE: {metrics['WMAPE']:.4f}%"
        )

        if (
            best_metrics is None
            or metrics["WMAPE"] < best_metrics["WMAPE"]
        ):
            best_model = model
            best_parameters = parameters.copy()
            best_metrics = metrics

    if best_model is None:
        raise RuntimeError(
            "XGBoost optimization failed."
        )

    print("\nBest XGBoost parameters:")
    print(json.dumps(best_parameters, indent=4))

    print(
        f"Best validation WMAPE: "
        f"{best_metrics['WMAPE']:.4f}%"
    )

    return (
        best_model,
        best_parameters,
        best_metrics,
        search_results,
    )


# ============================================================
# LSTM MODEL
# ============================================================

class DemandLSTM(nn.Module):

    def __init__(self, input_size=1, hidden_size=32):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        self.dropout = nn.Dropout(0.15)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        last_output = output[:, -1, :]
        return self.fc(self.dropout(last_output))


def create_lstm_sequences(df, train_end, val_end):
    sequences = []
    targets = []
    dates = []
    groups = []

    for group, series in df.groupby(
        GROUP_COLS,
        sort=False,
    ):
        series = series.sort_values(DATE_COL)

        values = series[TARGET].to_numpy(
            dtype=np.float32
        )

        series_dates = series[DATE_COL].to_numpy()

        for i in range(ENCODER_LENGTH, len(series)):
            sequences.append(
                values[i - ENCODER_LENGTH:i]
            )

            targets.append(values[i])
            dates.append(
                pd.Timestamp(series_dates[i])
            )

            groups.append(group)

    if not sequences:
        raise ValueError(
            "No LSTM sequences could be generated."
        )

    X = np.asarray(
        sequences,
        dtype=np.float32,
    )

    y = np.asarray(
        targets,
        dtype=np.float32,
    )

    dates = pd.to_datetime(dates)

    train_mask = dates <= train_end

    val_mask = (
        (dates > train_end)
        & (dates <= val_end)
    )

    test_mask = dates > val_end

    if not train_mask.any():
        raise ValueError(
            "No LSTM training sequences."
        )

    scale_values = X[train_mask].reshape(-1)

    mean = float(scale_values.mean())
    std = float(scale_values.std())

    if std == 0 or not np.isfinite(std):
        std = 1.0

    X = (X - mean) / std
    y = (y - mean) / std

    X = X.reshape(
        -1,
        ENCODER_LENGTH,
        1,
    )

    return (
        X[train_mask],
        y[train_mask],
        X[val_mask],
        y[val_mask],
        X[test_mask],
        y[test_mask],
        dates[test_mask],
        np.asarray(groups, dtype=object)[test_mask],
        mean,
        std,
    )


def train_lstm(
    df,
    train_end,
    val_end,
    model_dir=None,
):
    model_dir = Path(
        model_dir or MODEL_DIR
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        test_dates,
        test_groups,
        mean,
        std,
    ) = create_lstm_sequences(
        df,
        train_end,
        val_end,
    )

    if (
        len(X_train) == 0
        or len(X_val) == 0
        or len(X_test) == 0
    ):
        raise ValueError(
            "Insufficient data for LSTM chronological split."
        )

    train_ds = TensorDataset(
        torch.tensor(X_train),
        torch.tensor(y_train),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=256,
        shuffle=True,
    )

    model = DemandLSTM()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    criterion = nn.MSELoss()

    best_loss = float("inf")
    best_state = None

    patience = 3
    waiting = 0

    X_val_tensor = torch.tensor(X_val)
    y_val_tensor = torch.tensor(y_val)

    for epoch in range(12):
        model.train()

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()

            predictions = model(batch_x).squeeze(-1)

            loss = criterion(
                predictions,
                batch_y,
            )

            loss.backward()
            optimizer.step()

        model.eval()

        with torch.no_grad():
            val_predictions = model(
                X_val_tensor
            ).squeeze(-1)

            val_loss = criterion(
                val_predictions,
                y_val_tensor,
            ).item()

        print(
            f"LSTM Epoch {epoch + 1}/12 - "
            f"Validation Loss: {val_loss:.5f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss

            best_state = {
                key: value.clone()
                for key, value in model.state_dict().items()
            }

            waiting = 0

        else:
            waiting += 1

        if waiting >= patience:
            print(
                "LSTM early stopping activated."
            )
            break

    if best_state is None:
        raise RuntimeError(
            "LSTM training did not produce a valid checkpoint."
        )

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        predictions = model(
            torch.tensor(X_test)
        ).squeeze(-1).numpy()

    predictions = np.maximum(
        0,
        predictions * std + mean,
    )

    actual = np.maximum(
        0,
        y_test * std + mean,
    )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": mean,
            "std": std,
            "sequence_length": ENCODER_LENGTH,
            "hidden_size": 32,
        },
        model_dir / "lstm_model.pt",
    )

    return (
        actual,
        predictions,
        test_dates,
        test_groups,
    )


# ============================================================
# SEASONAL NAIVE BASELINE
# ============================================================

def seasonal_naive_predictions(df, target_df):
    lookup = df.set_index(
        GROUP_COLS + [DATE_COL]
    )[TARGET]

    predictions = []

    for _, row in target_df.iterrows():
        previous_date = (
            row[DATE_COL] - pd.Timedelta(days=7)
        )

        key = (
            tuple(row[col] for col in GROUP_COLS)
            + (previous_date,)
        )

        predictions.append(
            lookup.get(key, np.nan)
        )

    return np.asarray(
        predictions,
        dtype=float,
    )


# ============================================================
# SARIMA BENCHMARK
# ============================================================

def sarima_benchmark(
    train_df,
    test_df,
    max_series=5,
):
    """
    Fit SARIMA using training observations only.

    Validation and test observations are never used to fit
    the SARIMA model. Forecasts are evaluated against the
    corresponding held-out test observations.

    This is a limited benchmark over at most five series.
    """

    results = []

    selected_groups = (
        train_df[GROUP_COLS]
        .drop_duplicates()
        .head(max_series)
        .itertuples(index=False, name=None)
    )

    for group in selected_groups:

        train_series = train_df[
            (train_df[GROUP_COLS[0]] == group[0])
            & (train_df[GROUP_COLS[1]] == group[1])
        ].sort_values(DATE_COL)

        test_series = test_df[
            (test_df[GROUP_COLS[0]] == group[0])
            & (test_df[GROUP_COLS[1]] == group[1])
        ].sort_values(DATE_COL)

        if len(train_series) < 60 or test_series.empty:
            continue

        try:
            indexed_train = (
                train_series
                .set_index(DATE_COL)[TARGET]
                .asfreq("D")
            )

            if indexed_train.notna().sum() < 60:
                continue

            sarima = SARIMAX(
                indexed_train.astype(float),
                order=(1, 1, 1),
                seasonal_order=(1, 1, 0, 7),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )

            fitted = sarima.fit(
                disp=False,
                maxiter=50,
            )

            forecast = fitted.forecast(
                steps=len(test_series)
            )

            forecast_values = np.asarray(
                forecast,
                dtype=float,
            )

            if len(forecast_values) != len(test_series):
                raise ValueError(
                    "SARIMA forecast length does not match test series."
                )

            for date, actual, prediction in zip(
                test_series[DATE_COL],
                test_series[TARGET],
                forecast_values,
            ):
                if not np.isfinite(prediction):
                    continue

                results.append({
                    "Store ID": group[0],
                    "Product ID": group[1],
                    "Date": date,
                    "Actual": float(actual),
                    "SARIMA": max(
                        0.0,
                        float(prediction),
                    ),
                })

        except Exception as exc:
            print(
                f"SARIMA skipped for {group}: {exc}"
            )

    return pd.DataFrame(
        results,
        columns=[
            "Store ID",
            "Product ID",
            "Date",
            "Actual",
            "SARIMA",
        ],
    )


# ============================================================
# EXISTING PRODUCTION MODEL EVALUATION
# ============================================================

def evaluate_existing_model(
    model_path=None,
    validation_only=True,
):
    """
    Evaluate an existing XGBoost model on the current
    chronological validation or test partition.

    The returned evaluation signature allows the retraining
    workflow to confirm that baseline and candidate evaluations
    use exactly the same observations.
    """

    model_path = Path(
        model_path
        or MODEL_DIR / "xgboost_pipeline.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Existing model not found: {model_path}"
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
        raise ValueError(
            "Existing model bundle has an unsupported format."
        )

    # Do not rewrite the production processed-data artifact
    # merely to evaluate the existing model.
    df = load_and_prepare(save=False)

    (
        train_df,
        val_df,
        test_df,
        train_end,
        val_end,
    ) = prepare_splits(df)

    evaluation_df = (
        val_df if validation_only else test_df
    )

    features = bundle["features"]

    missing = [
        col for col in features
        if col not in evaluation_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing production model features: {missing}"
        )

    X = bundle["preprocessor"].transform(
        evaluation_df[features]
    )

    predictions = np.maximum(
        0,
        bundle["model"].predict(X),
    )

    actual = evaluation_df[TARGET].to_numpy(
        dtype=float
    )

    metrics = calculate_metrics(
        actual,
        predictions,
    )

    return {
        "metrics": metrics,
        "actual": actual,
        "predictions": predictions,
        "evaluation_start": str(
            evaluation_df[DATE_COL].min().date()
        ),
        "evaluation_end": str(
            evaluation_df[DATE_COL].max().date()
        ),
        "evaluation_data_signature": (
            evaluation_data_signature(evaluation_df)
        ),
        "observations": int(len(evaluation_df)),
        "evaluation_partition": (
            "validation"
            if validation_only
            else "test"
        ),
    }


# ============================================================
# COMPLETE TRAINING PIPELINE
# ============================================================

def train_all(
    model_dir=None,
    metrics_path=None,
    predictions_path=None,
    optimize=True,
    parameter_candidates=None,
    sarima_path=None,
):
    """
    Train XGBoost, LSTM, seasonal-naive and SARIMA models.

    Artifact destinations can be redirected to a staging folder.

    sarima_path:
        Optional destination for the SARIMA benchmark CSV.
        This prevents candidate retraining from overwriting
        the production SARIMA report.
    """

    model_dir = Path(
        model_dir or MODEL_DIR
    )

    metrics_path = Path(
        metrics_path or METRICS_PATH
    )

    predictions_path = Path(
        predictions_path or PREDICTIONS_PATH
    )

    sarima_path = Path(
        sarima_path
        or OUTPUT_DIR / "sarima_benchmark.csv"
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    sarima_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading prepared demand dataset...")

    # Candidate training must not overwrite the shared
    # processed dataset used by the production application.
    df = load_and_prepare(save=False)

    (
        train_df,
        val_df,
        test_df,
        train_end,
        val_end,
    ) = prepare_splits(df)

    print(f"Training rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")

    features = feature_columns(df)

    if not features:
        raise ValueError(
            "No model features were selected."
        )

    missing_features = [
        col for col in features
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    preprocessor, categorical, numerical = (
        build_preprocessor(df, features)
    )

    X_train = preprocessor.fit_transform(
        train_df[features]
    )

    X_val = preprocessor.transform(
        val_df[features]
    )

    X_test = preprocessor.transform(
        test_df[features]
    )

    y_train = train_df[TARGET].to_numpy()
    y_val = val_df[TARGET].to_numpy()
    y_test = test_df[TARGET].to_numpy()

    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    print("\nTraining XGBoost...")

    if optimize:

        (
            model,
            best_parameters,
            best_validation_metrics,
            search_results,
        ) = optimize_xgboost(
            X_train,
            y_train,
            X_val,
            y_val,
            parameter_candidates,
        )

    else:
        best_parameters = {
            "n_estimators": 250,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
        }

        model = XGBRegressor(
            **best_parameters,
            objective="reg:squarederror",
            eval_metric="rmse",
            early_stopping_rounds=20,
            n_jobs=4,
            random_state=SEED,
            tree_method="hist",
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        validation_predictions = np.maximum(
            0,
            model.predict(X_val),
        )

        best_validation_metrics = calculate_metrics(
            y_val,
            validation_predictions,
        )

        search_results = []

    validation_predictions = np.maximum(
        0,
        model.predict(X_val),
    )

    xgb_predictions = np.maximum(
        0,
        model.predict(X_test),
    )

    xgb_validation_metrics = calculate_metrics(
        y_val,
        validation_predictions,
    )

    xgb_test_metrics = calculate_metrics(
        y_test,
        xgb_predictions,
    )

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": model,
            "features": features,
            "categorical": categorical,
            "numerical": numerical,
            "best_parameters": best_parameters,
            "seed": SEED,
        },
        model_dir / "xgboost_pipeline.joblib",
    )

    # --------------------------------------------------------
    # SEASONAL NAIVE BASELINE
    # --------------------------------------------------------

    print("\nEvaluating seasonal-naive baseline...")

    seasonal_validation = seasonal_naive_predictions(
        df,
        val_df,
    )

    valid_val = np.isfinite(
        seasonal_validation
    )

    seasonal_test = seasonal_naive_predictions(
        df,
        test_df,
    )

    valid_test = np.isfinite(
        seasonal_test
    )

    results = {
        "XGBoost": xgb_test_metrics,
    }

    validation_results = {
        "XGBoost": xgb_validation_metrics,
    }

    if valid_val.any():
        validation_results["Seasonal Naive"] = (
            calculate_metrics(
                y_val[valid_val],
                seasonal_validation[valid_val],
            )
        )

    if valid_test.any():
        results["Seasonal Naive"] = (
            calculate_metrics(
                y_test[valid_test],
                seasonal_test[valid_test],
            )
        )

    # --------------------------------------------------------
    # FAIR XGBOOST VS SEASONAL-NAIVE COMPARISON
    # --------------------------------------------------------

    common_test_mask = (
        valid_test
        & np.isfinite(xgb_predictions)
        & np.isfinite(y_test)
    )

    baseline_comparison = {
        "available": False,
        "evaluation_partition": "test",
        "observations": 0,
    }

    common_xgb_metrics = None
    common_baseline_metrics = None

    if common_test_mask.any():

        common_actual = y_test[common_test_mask]

        common_xgb = xgb_predictions[common_test_mask]

        common_baseline = seasonal_test[common_test_mask]

        common_xgb_metrics = calculate_metrics(
            common_actual,
            common_xgb,
        )

        common_baseline_metrics = calculate_metrics(
            common_actual,
            common_baseline,
        )

        improvement = relative_wmape_improvement(
            common_baseline_metrics["WMAPE"],
            common_xgb_metrics["WMAPE"],
        )

        baseline_comparison = {
            "available": True,
            "evaluation_partition": "test",
            "observations": int(len(common_actual)),
            "XGBoost_WMAPE": common_xgb_metrics["WMAPE"],
            "Seasonal_Naive_WMAPE": (
                common_baseline_metrics["WMAPE"]
            ),
            "relative_wmape_reduction_percent": improvement,
            "target_minimum_reduction_percent": 15.0,
            "target_met": (
                improvement is not None
                and improvement >= 15.0
            ),
            "note": (
                "Both models are compared on exactly the "
                "same test observations."
            ),
        }

    # --------------------------------------------------------
    # LSTM
    # --------------------------------------------------------

    print("\nTraining LSTM...")

    lstm_status = "failed"

    try:

        (
            lstm_actual,
            lstm_predictions,
            lstm_dates,
            lstm_groups,
        ) = train_lstm(
            df,
            train_end,
            val_end,
            model_dir=model_dir,
        )

        results["LSTM"] = calculate_metrics(
            lstm_actual,
            lstm_predictions,
        )

        lstm_status = "trained"

    except Exception as exc:
        print(
            f"LSTM training failed: {exc}"
        )

        lstm_status = f"failed: {exc}"

    # --------------------------------------------------------
    # SARIMA
    # --------------------------------------------------------

    print(
        "\nRunning leakage-safe SARIMA benchmark..."
    )

    sarima_df = sarima_benchmark(
        train_df,
        test_df,
    )

    if not sarima_df.empty:

        results["SARIMA (sample of 5 series)"] = (
            calculate_metrics(
                sarima_df["Actual"].to_numpy(),
                sarima_df["SARIMA"].to_numpy(),
            )
        )

    # Always write the report, including an empty result,
    # to avoid retaining an outdated SARIMA file.
    sarima_df.to_csv(
        sarima_path,
        index=False,
    )

    # --------------------------------------------------------
    # PREDICTION REPORT
    # --------------------------------------------------------

    predictions_df = test_df[
        [DATE_COL, *GROUP_COLS, TARGET]
    ].copy()

    predictions_df["XGBoost_Prediction"] = (
        xgb_predictions
    )

    predictions_df["Seasonal_Naive_Prediction"] = (
        seasonal_test
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------------
    # FAIR MODEL REPORTING
    # --------------------------------------------------------

    comparable_results = {}

    if common_xgb_metrics is not None:
        comparable_results["XGBoost"] = common_xgb_metrics

    if common_baseline_metrics is not None:
        comparable_results["Seasonal Naive"] = (
            common_baseline_metrics
        )

    best_comparable_model = (
        min(
            comparable_results,
            key=lambda name: comparable_results[name]["WMAPE"],
        )
        if comparable_results
        else "Unavailable"
    )

    # --------------------------------------------------------
    # MODEL REPORT
    # --------------------------------------------------------

    report = {
        "split": {
            "training_end": str(train_end.date()),
            "validation_start": str(
                val_df[DATE_COL].min().date()
            ),
            "validation_end": str(
                val_df[DATE_COL].max().date()
            ),
            "test_start": str(
                test_df[DATE_COL].min().date()
            ),
            "test_end": str(
                test_df[DATE_COL].max().date()
            ),
            "training_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
        },

        "test_data_signature": evaluation_data_signature(
            test_df
        ),

        "metrics": results,

        "validation_metrics": validation_results,

        "best_test_wmape_model": best_comparable_model,

        "best_comparable_test_model": best_comparable_model,

        "baseline_comparison": baseline_comparison,

        "xgboost_parameters": best_parameters,

        "xgboost_best_validation_metrics": (
            best_validation_metrics
        ),

        "hyperparameter_optimization": {
            "enabled": bool(optimize),
            "candidates_tested": len(search_results),
            "search_results": search_results,
        },

        "lstm_status": lstm_status,

        "feature_count": len(features),

        "sarima_series_evaluated": (
            int(
                sarima_df.groupby(GROUP_COLS).ngroups
            )
            if not sarima_df.empty
            else 0
        ),

        "sarima_evaluation_note": (
            "SARIMA is fitted using training observations only "
            "and evaluated on the held-out test partition. "
            "The benchmark covers at most five series."
        ),

        "wmape_target": {
            "target": (
                "At least 15% reduction versus the "
                "seasonal-naive baseline."
            ),
            "verified": baseline_comparison.get(
                "target_met",
                False,
            ),
            "evaluation_partition": "test",
        },

        "evaluation_note": (
            "XGBoost validation metrics are used for candidate "
            "selection. The test partition is reserved for final "
            "reporting. XGBoost and Seasonal Naive are compared "
            "on common test observations. LSTM and SARIMA use "
            "different evaluation subsets and should not be "
            "treated as directly comparable rankings. This "
            "pipeline evaluates rolling one-step predictions, "
            "not a complete open-loop 14-day forecast."
        ),
    }

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    # --------------------------------------------------------
    # CONSOLE SUMMARY
    # --------------------------------------------------------

    print("\n========== MODEL RESULTS ==========")

    for name, metric in results.items():
        print(
            f"{name}: "
            f"MAE={metric['MAE']:.3f}, "
            f"RMSE={metric['RMSE']:.3f}, "
            f"WMAPE={metric['WMAPE']:.2f}%"
        )

    print("\nValidation results:")

    for name, metric in validation_results.items():
        print(
            f"{name}: "
            f"WMAPE={metric['WMAPE']:.2f}%"
        )

    if baseline_comparison["available"]:
        print("\nCommon test-set comparison:")

        print(
            "XGBoost WMAPE:",
            f"{baseline_comparison['XGBoost_WMAPE']:.2f}%",
        )

        print(
            "Seasonal Naive WMAPE:",
            f"{baseline_comparison['Seasonal_Naive_WMAPE']:.2f}%",
        )

        print(
            "Relative WMAPE reduction:",
            f"{baseline_comparison['relative_wmape_reduction_percent']:.2f}%",
        )

        print(
            "15% reduction target:",
            "MET" if baseline_comparison["target_met"] else "NOT MET",
        )

    print(
        f"\nBest comparable test model: "
        f"{best_comparable_model}"
    )

    print(f"Metrics saved to: {metrics_path}")
    print(f"Predictions saved to: {predictions_path}")
    print(f"SARIMA report saved to: {sarima_path}")
    print(f"Model artifacts saved to: {model_dir}")

    return report


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":
    train_all()

