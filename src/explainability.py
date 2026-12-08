
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from pathlib import Path

from src.config import MODEL_DIR, OUTPUT_DIR
from src.data_pipeline import load_and_prepare


RANDOM_STATE = 42
DEFAULT_SAMPLE_SIZE = 500
MAX_DISPLAY_FEATURES = 20


def load_model_bundle():
    model_path = MODEL_DIR / "xgboost_pipeline.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Run python -m src.modeling first."
        )

    bundle = joblib.load(model_path)

    required = {"preprocessor", "model", "features"}

    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError(
            "Unexpected XGBoost artifact format. "
            "Expected preprocessor, model and features."
        )

    return bundle


def prepare_explainability_data(bundle, sample_size):
    print("Loading prepared demand dataset...")

    df = load_and_prepare()

    features = bundle["features"]

    missing = [col for col in features if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing model features in dataset: {missing}"
        )

    sample = df[features].sample(
        n=min(sample_size, len(df)),
        random_state=RANDOM_STATE
    )

    preprocessor = bundle["preprocessor"]

    transformed = preprocessor.transform(sample)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed,
        columns=feature_names,
        index=sample.index
    )

    if not np.isfinite(transformed_df.to_numpy()).all():
        raise ValueError(
            "Non-finite values found after preprocessing."
        )

    return df, sample, transformed_df


def calculate_shap_values(model, transformed_df):
    print("Calculating SHAP values...")

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(transformed_df)

    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_values.shape}"
        )

    if shap_values.shape != transformed_df.shape:
        raise ValueError(
            "SHAP values do not match transformed feature dimensions."
        )

    return explainer, shap_values


def save_global_reports(shap_values, transformed_df):
    print("Creating global explainability reports...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_names = transformed_df.columns

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean Absolute SHAP": np.abs(shap_values).mean(axis=0),
        "Mean SHAP": shap_values.mean(axis=0)
    }).sort_values(
        "Mean Absolute SHAP",
        ascending=False
    )

    importance_path = OUTPUT_DIR / "shap_feature_importance.csv"

    importance_df.to_csv(
        importance_path,
        index=False
    )

    # SHAP summary plot
    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        shap_values,
        transformed_df,
        show=False,
        max_display=MAX_DISPLAY_FEATURES
    )

    plt.tight_layout()

    summary_path = OUTPUT_DIR / "shap_summary.png"

    plt.savefig(
        summary_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    # SHAP global importance bar plot
    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        shap_values,
        transformed_df,
        plot_type="bar",
        show=False,
        max_display=MAX_DISPLAY_FEATURES
    )

    plt.tight_layout()

    bar_path = OUTPUT_DIR / "shap_importance.png"

    plt.savefig(
        bar_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    return importance_df, {
        "summary_plot": str(summary_path),
        "importance_plot": str(bar_path),
        "importance_csv": str(importance_path)
    }


def save_local_explanation(
    explainer,
    shap_values,
    transformed_df,
    sample_position=0
):
    print("Creating individual prediction explanation...")

    if not 0 <= sample_position < len(transformed_df):
        raise ValueError("Invalid sample position.")

    row = transformed_df.iloc[sample_position]

    explanation = shap.Explanation(
        values=shap_values[sample_position],
        base_values=explainer.expected_value,
        data=row.to_numpy(),
        feature_names=transformed_df.columns.tolist()
    )

    plt.figure(figsize=(12, 8))

    shap.plots.waterfall(
        explanation,
        max_display=MAX_DISPLAY_FEATURES,
        show=False
    )

    plt.tight_layout()

    local_path = OUTPUT_DIR / "shap_local_explanation.png"

    plt.savefig(
        local_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    local_importance = pd.DataFrame({
        "Feature": transformed_df.columns,
        "SHAP Value": shap_values[sample_position]
    })

    local_importance["Absolute SHAP"] = (
        local_importance["SHAP Value"].abs()
    )

    local_importance = local_importance.sort_values(
        "Absolute SHAP",
        ascending=False
    )

    local_path_csv = OUTPUT_DIR / "shap_local_explanation.csv"

    local_importance.to_csv(
        local_path_csv,
        index=False
    )

    return str(local_path), str(local_path_csv)


def create_shap_report(sample_size=DEFAULT_SAMPLE_SIZE):

    print("\n========== DEMANDCAST SHAP EXPLAINABILITY ==========\n")

    bundle = load_model_bundle()

    model = bundle["model"]

    df, sample, transformed_df = prepare_explainability_data(
        bundle,
        sample_size
    )

    explainer, shap_values = calculate_shap_values(
        model,
        transformed_df
    )

    importance_df, global_files = save_global_reports(
        shap_values,
        transformed_df
    )

    local_plot, local_csv = save_local_explanation(
        explainer,
        shap_values,
        transformed_df
    )

    report = {
        "project": "DemandCast",
        "model": "XGBoost",
        "explainability_method": "SHAP TreeExplainer",
        "sample_size": int(len(sample)),
        "original_feature_count": int(len(bundle["features"])),
        "transformed_feature_count": int(len(transformed_df.columns)),
        "top_10_features": importance_df.head(10).to_dict(
            orient="records"
        ),
        "global_explainability": global_files,
        "local_explainability": {
            "plot": local_plot,
            "feature_values": local_csv
        },
        "limitations": [
            "SHAP explanations describe the fitted model, not causality.",
            "Global importance is calculated on the sampled dataset.",
            "Categorical variables may appear as multiple encoded features."
        ]
    }

    report_path = OUTPUT_DIR / "shap_report.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n========== TOP 10 IMPORTANT FEATURES ==========")

    print(
        importance_df.head(10).to_string(index=False)
    )

    print("\n========== GENERATED FILES ==========")

    for path in [
        *global_files.values(),
        local_plot,
        local_csv,
        str(report_path)
    ]:
        print(path)

    print("\nSHAP explainability completed successfully.")

    return report


if __name__ == "__main__":
    create_shap_report()
