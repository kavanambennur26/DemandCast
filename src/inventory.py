
import json
import warnings

import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    OUTPUT_DIR,
    GROUP_COLS,
    DATE_COL,
    TARGET,
)


# ============================================================
# DEMANDCAST INVENTORY INTELLIGENCE
# ============================================================

FORECAST_DAYS = 14
DEFAULT_LEAD_TIME = 7
SERVICE_LEVEL_Z = 1.645
HISTORY_DAYS = 28

LIVE_FORECAST_FILE = OUTPUT_DIR / "live_tft_forecasts.csv"
HISTORICAL_FORECAST_FILE = OUTPUT_DIR / "tft_forecasts.csv"

REQUIRED_FORECAST_COLUMNS = [
    *GROUP_COLS,
    "Forecast Date",
    "Horizon Day",
    "P50",
]


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def normalize_group_ids(df):
    """Normalize store and product identifiers."""

    df = df.copy()

    for column in GROUP_COLS:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

    return df


def load_data():
    """Load and validate the original demand dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = [
        DATE_COL,
        *GROUP_COLS,
        TARGET,
        "Inventory Level",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing inventory dataset columns: {missing}"
        )

    df[DATE_COL] = pd.to_datetime(
        df[DATE_COL],
        errors="coerce",
    ).dt.normalize()

    for column in [TARGET, "Inventory Level"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = normalize_group_ids(df)

    df = df.dropna(
        subset=[
            DATE_COL,
            *GROUP_COLS,
            TARGET,
            "Inventory Level",
        ]
    )

    if df.empty:
        raise ValueError(
            "No valid inventory observations remain after cleaning."
        )

    numeric_values = df[
        [TARGET, "Inventory Level"]
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Inventory dataset contains non-finite numeric values."
        )

    if (df[TARGET] < 0).any():
        raise ValueError(
            "Demand contains negative values."
        )

    duplicate_count = df.duplicated(
        subset=[*GROUP_COLS, DATE_COL]
    ).sum()

    if duplicate_count:
        raise ValueError(
            f"Inventory dataset contains {duplicate_count} "
            "duplicate store-product-date records."
        )

    df = df.sort_values(
        [*GROUP_COLS, DATE_COL]
    ).reset_index(drop=True)

    return df


# ============================================================
# TFT FORECAST VALIDATION
# ============================================================

def load_tft_forecasts(df=None):
    """
    Load and validate a 14-day TFT forecast.

    Priority:
        1. API-generated live TFT forecast.
        2. Historical TFT forecast.

    Validation includes:
        - Required columns.
        - Valid identifiers and dates.
        - Finite, nonnegative P50 predictions.
        - Integer horizons from 1 through 14.
        - No duplicate store-product-horizon records.
        - Exactly 14 consecutive forecast dates.
        - One forecast origin per store-product combination.
        - Forecast origin matching the latest historical date.

    Important:
        Horizon Day 1 is the day AFTER the forecast origin.

        Therefore:
            Forecast Origin = Forecast Date - Horizon Day

        This matches the DemandCast TFT API convention.
    """

    if df is None:
        df = load_data()

    if LIVE_FORECAST_FILE.exists():
        path = LIVE_FORECAST_FILE
        source_name = "Live TFT API forecast"

    elif HISTORICAL_FORECAST_FILE.exists():
        path = HISTORICAL_FORECAST_FILE
        source_name = "Historical TFT forecast"

    else:
        print(
            "No TFT forecast file found. "
            "Historical demand fallback will be used."
        )
        return None

    print(f"Loading {source_name}: {path}")

    try:
        forecasts = pd.read_csv(path)

        missing = [
            column
            for column in REQUIRED_FORECAST_COLUMNS
            if column not in forecasts.columns
        ]

        if missing:
            raise ValueError(
                f"Missing forecast columns: {missing}"
            )

        if forecasts.empty:
            raise ValueError(
                "Forecast file contains no records."
            )

        forecasts = normalize_group_ids(forecasts)

        forecasts["Forecast Date"] = pd.to_datetime(
            forecasts["Forecast Date"],
            errors="coerce",
        ).dt.normalize()

        forecasts["Horizon Day"] = pd.to_numeric(
            forecasts["Horizon Day"],
            errors="coerce",
        )

        forecasts["P50"] = pd.to_numeric(
            forecasts["P50"],
            errors="coerce",
        )

        forecasts = forecasts.dropna(
            subset=[
                *GROUP_COLS,
                "Forecast Date",
                "Horizon Day",
                "P50",
            ]
        ).copy()

        if forecasts.empty:
            raise ValueError(
                "No valid forecast records remain after cleaning."
            )

        # Validate horizon values.
        horizon_values = forecasts[
            "Horizon Day"
        ].to_numpy(dtype=float)

        if not np.isfinite(horizon_values).all():
            raise ValueError(
                "Forecast horizons contain non-finite values."
            )

        if not np.equal(
            horizon_values,
            np.floor(horizon_values),
        ).all():
            raise ValueError(
                "Forecast horizons must be whole numbers."
            )

        forecasts["Horizon Day"] = (
            forecasts["Horizon Day"].astype(int)
        )

        # Validate predictions.
        p50_values = forecasts[
            "P50"
        ].to_numpy(dtype=float)

        if not np.isfinite(p50_values).all():
            raise ValueError(
                "TFT forecasts contain non-finite P50 values."
            )

        if (forecasts["P50"] < 0).any():
            raise ValueError(
                "TFT forecasts contain negative demand values."
            )

        # Accept only the configured forecast horizon.
        forecasts = forecasts[
            forecasts["Horizon Day"].between(
                1,
                FORECAST_DAYS,
            )
        ].copy()

        if forecasts.empty:
            raise ValueError(
                "No forecasts are available within the "
                f"{FORECAST_DAYS}-day horizon."
            )

        # Reject duplicate predictions.
        duplicate_count = forecasts.duplicated(
            subset=[
                *GROUP_COLS,
                "Horizon Day",
            ]
        ).sum()

        if duplicate_count:
            raise ValueError(
                "Forecast file contains duplicate "
                "store-product-horizon records."
            )

        # ----------------------------------------------------
        # CORRECT FORECAST ORIGIN RECONSTRUCTION
        # ----------------------------------------------------
        #
        # API convention:
        # Horizon 1 = origin + 1 day
        # Horizon 2 = origin + 2 days
        # ...
        # Horizon 14 = origin + 14 days
        #
        # Therefore origin = forecast date - horizon.
        # ----------------------------------------------------

        forecasts["Forecast Origin"] = (
            forecasts["Forecast Date"]
            - pd.to_timedelta(
                forecasts["Horizon Day"],
                unit="D",
            )
        )

        # Every store-product combination must have
        # exactly one forecast origin.
        origin_counts = (
            forecasts.groupby(GROUP_COLS)[
                "Forecast Origin"
            ].nunique()
        )

        if (origin_counts != 1).any():
            raise ValueError(
                "A store-product combination contains "
                "multiple forecast origins."
            )

        # Select the latest origin for each combination.
        latest_origins = (
            forecasts.groupby(GROUP_COLS)[
                "Forecast Origin"
            ]
            .max()
            .reset_index()
        )

        forecasts = forecasts.merge(
            latest_origins,
            on=[
                *GROUP_COLS,
                "Forecast Origin",
            ],
            how="inner",
            validate="many_to_one",
        )

        # ----------------------------------------------------
        # VALIDATE COMPLETE 14-DAY FORECAST WINDOWS
        # ----------------------------------------------------

        expected_horizons = np.arange(
            1,
            FORECAST_DAYS + 1,
        )

        validated_groups = []

        for keys, group in forecasts.groupby(
            GROUP_COLS,
            sort=False,
        ):
            group = group.sort_values(
                "Horizon Day"
            ).copy()

            actual_horizons = group[
                "Horizon Day"
            ].to_numpy(dtype=int)

            if not np.array_equal(
                actual_horizons,
                expected_horizons,
            ):
                raise ValueError(
                    f"Incomplete TFT horizon for {keys}. "
                    f"Expected {expected_horizons.tolist()}, "
                    f"received {actual_horizons.tolist()}."
                )

            origin = group[
                "Forecast Origin"
            ].iloc[0]

            expected_dates = pd.date_range(
                start=origin + pd.Timedelta(days=1),
                periods=FORECAST_DAYS,
                freq="D",
            )

            actual_dates = pd.DatetimeIndex(
                group["Forecast Date"]
            )

            if not actual_dates.equals(expected_dates):
                raise ValueError(
                    f"Forecast dates are not consecutive for {keys}. "
                    f"Expected {expected_dates.tolist()}, "
                    f"received {actual_dates.tolist()}."
                )

            if group["Forecast Date"].duplicated().any():
                raise ValueError(
                    f"Duplicate forecast dates for {keys}."
                )

            validated_groups.append(group)

        if not validated_groups:
            raise ValueError(
                "No complete store-product forecast windows found."
            )

        forecasts = pd.concat(
            validated_groups,
            ignore_index=True,
        )

        # ----------------------------------------------------
        # FORECAST FRESHNESS VALIDATION
        # ----------------------------------------------------

        latest_history = (
            df.groupby(GROUP_COLS)[DATE_COL]
            .max()
            .reset_index()
            .rename(
                columns={
                    DATE_COL: "Latest History Date"
                }
            )
        )

        forecast_origins = (
            forecasts[
                [*GROUP_COLS, "Forecast Origin"]
            ]
            .drop_duplicates()
        )

        freshness = forecast_origins.merge(
            latest_history,
            on=GROUP_COLS,
            how="left",
            validate="one_to_one",
        )

        if freshness[
            "Latest History Date"
        ].isna().any():
            raise ValueError(
                "Some forecast combinations do not exist "
                "in the historical dataset."
            )

        stale = freshness[
            freshness["Forecast Origin"]
            != freshness["Latest History Date"]
        ]

        if not stale.empty:
            examples = stale.head(5).to_dict(
                orient="records"
            )

            raise ValueError(
                "TFT forecasts are stale or do not originate "
                "from the latest historical observations. "
                f"Examples: {examples}"
            )

        # ----------------------------------------------------
        # FINAL FORECAST METADATA
        # ----------------------------------------------------

        forecasts = forecasts.sort_values(
            [*GROUP_COLS, "Horizon Day"]
        ).reset_index(drop=True)

        forecasts.attrs["forecast_source"] = source_name
        forecasts.attrs["forecast_file"] = str(path)

        forecasts.attrs["validated_combinations"] = int(
            forecasts.groupby(GROUP_COLS).ngroups
        )

        forecasts.attrs["forecast_origin"] = (
            forecasts["Forecast Origin"]
            .min()
            .strftime("%Y-%m-%d")
        )

        print(
            "TFT forecast validation successful:",
            len(forecasts),
            "records across",
            forecasts.groupby(GROUP_COLS).ngroups,
            "store-product combinations.",
        )

        print(
            "Forecast origin:",
            forecasts["Forecast Origin"].min().strftime(
                "%Y-%m-%d"
            ),
        )

        return forecasts

    except Exception as exc:
        warnings.warn(
            f"{source_name} rejected: {exc}. "
            "Historical demand fallback will be used.",
            RuntimeWarning,
        )

        return None


# ============================================================
# STOCKOUT RISK
# ============================================================

def classify_stockout_risk(
    days_cover,
    reorder_point,
    inventory,
    lead_time_days,
):
    if inventory <= 0:
        return "Critical"

    if inventory <= reorder_point:
        return "High"

    if days_cover <= lead_time_days + 3:
        return "Medium"

    return "Low"


# ============================================================
# INVENTORY CALCULATION
# ============================================================

def calculate_inventory(
    lead_time_days=DEFAULT_LEAD_TIME,
    service_level_z=SERVICE_LEVEL_Z,
):
    """
    Generate inventory recommendations using validated TFT
    forecasts wherever available.

    Historical demand is used when a valid current TFT
    forecast is unavailable.
    """

    if (
        not isinstance(lead_time_days, (int, np.integer))
        or isinstance(lead_time_days, bool)
        or lead_time_days <= 0
    ):
        raise ValueError(
            "Lead time must be a positive integer."
        )

    try:
        service_level_z = float(service_level_z)
    except (TypeError, ValueError):
        raise ValueError(
            "Service level factor must be numeric."
        )

    if (
        not np.isfinite(service_level_z)
        or service_level_z <= 0
    ):
        raise ValueError(
            "Service level factor must be positive and finite."
        )

    print("\nLoading inventory data...")

    df = load_data()
    forecasts = load_tft_forecasts(df)

    forecast_lookup = {}

    # Capture metadata BEFORE grouping because pandas
    # group operations do not reliably preserve DataFrame attrs.
    forecast_source_name = (
        forecasts.attrs.get(
            "forecast_source",
            "TFT P50",
        )
        if forecasts is not None
        else None
    )

    if forecasts is not None:
        for keys, group in forecasts.groupby(GROUP_COLS):
            forecast_lookup[keys] = group.sort_values(
                "Horizon Day"
            )

    results = []

    for keys, group in df.groupby(GROUP_COLS):
        group = group.sort_values(DATE_COL)

        store_id, product_id = keys
        latest = group.iloc[-1]

        current_inventory = max(
            0.0,
            float(latest["Inventory Level"]),
        )

        history = (
            group[TARGET]
            .tail(HISTORY_DAYS)
            .clip(lower=0)
        )

        average_daily_demand = float(
            history.mean()
        )

        demand_std = float(
            history.std(ddof=1)
        )

        if not np.isfinite(demand_std):
            demand_std = 0.0

        # ----------------------------------------------------
        # FORECAST SELECTION
        # ----------------------------------------------------

        forecast_source = "Historical average"
        forecast_origin = None

        forecast_demand = (
            average_daily_demand * FORECAST_DAYS
        )

        forecast_daily_demand = average_daily_demand

        product_forecasts = forecast_lookup.get(keys)

        if (
            product_forecasts is not None
            and len(product_forecasts) == FORECAST_DAYS
        ):
            forecast_demand = float(
                product_forecasts["P50"].sum()
            )

            forecast_daily_demand = (
                forecast_demand / FORECAST_DAYS
            )

            forecast_source = forecast_source_name

            forecast_origin = (
                product_forecasts[
                    "Forecast Origin"
                ].iloc[0].strftime("%Y-%m-%d")
            )

        # ----------------------------------------------------
        # SAFETY STOCK AND REORDER POINT
        # ----------------------------------------------------

        safety_stock = (
            service_level_z
            * demand_std
            * np.sqrt(lead_time_days)
        )

        lead_time_demand = (
            forecast_daily_demand * lead_time_days
        )

        reorder_point = (
            lead_time_demand + safety_stock
        )

        target_stock = (
            forecast_demand + safety_stock
        )

        recommended_order = max(
            0.0,
            target_stock - current_inventory,
        )

        if forecast_daily_demand > 0:
            days_cover = (
                current_inventory / forecast_daily_demand
            )
        else:
            days_cover = np.inf

        risk = classify_stockout_risk(
            days_cover,
            reorder_point,
            current_inventory,
            lead_time_days,
        )

        excess_stock = max(
            0.0,
            current_inventory - target_stock * 1.5,
        )

        # ----------------------------------------------------
        # INVENTORY ACTION
        # ----------------------------------------------------

        if risk == "Critical":
            action = "Urgent replenishment"

        elif risk == "High":
            action = "Place replenishment order"

        elif risk == "Medium":
            action = "Monitor inventory"

        elif excess_stock > 0:
            action = "Review excess inventory"

        else:
            action = "Stock level sufficient"

        results.append({
            "Store ID": store_id,
            "Product ID": product_id,
            "Last Updated": latest[DATE_COL],
            "Forecast Origin": forecast_origin,
            "Current Inventory": round(
                current_inventory,
                2,
            ),
            "Historical Daily Demand": round(
                average_daily_demand,
                2,
            ),
            "Forecast Daily Demand": round(
                forecast_daily_demand,
                2,
            ),
            "14-Day Forecast Demand": round(
                forecast_demand,
                2,
            ),
            "Lead Time Days": lead_time_days,
            "Safety Stock": round(
                safety_stock,
                2,
            ),
            "Lead Time Demand": round(
                lead_time_demand,
                2,
            ),
            "Reorder Point": round(
                reorder_point,
                2,
            ),
            "Target Stock": round(
                target_stock,
                2,
            ),
            "Recommended Order Quantity": round(
                recommended_order,
                2,
            ),
            "Days of Inventory": (
                round(days_cover, 2)
                if np.isfinite(days_cover)
                else None
            ),
            "Stockout Risk": risk,
            "Excess Inventory": round(
                excess_stock,
                2,
            ),
            "Recommendation": action,
            "Forecast Source": forecast_source,
        })

    result = pd.DataFrame(results)

    if result.empty:
        raise ValueError(
            "Inventory calculation produced no recommendations."
        )

    risk_order = {
        "Critical": 0,
        "High": 1,
        "Medium": 2,
        "Low": 3,
    }

    result["_risk_order"] = (
        result["Stockout Risk"].map(risk_order)
    )

    result = result.sort_values(
        [
            "_risk_order",
            "Recommended Order Quantity",
        ],
        ascending=[True, False],
    ).drop(
        columns="_risk_order"
    ).reset_index(drop=True)

    return result


# ============================================================
# INVENTORY REPORT
# ============================================================

def generate_inventory_report(
    lead_time_days=DEFAULT_LEAD_TIME,
    service_level_z=SERVICE_LEVEL_Z,
):
    print(
        "\n========== DEMANDCAST INVENTORY INTELLIGENCE =========="
    )

    inventory = calculate_inventory(
        lead_time_days,
        service_level_z,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        OUTPUT_DIR / "inventory_recommendations.csv"
    )

    inventory.to_csv(
        csv_path,
        index=False,
    )

    risk_counts = (
        inventory["Stockout Risk"]
        .value_counts()
        .to_dict()
    )

    forecast_counts = (
        inventory["Forecast Source"]
        .value_counts()
        .to_dict()
    )

    live_forecast_count = int(
        forecast_counts.get(
            "Live TFT API forecast",
            0,
        )
    )

    historical_tft_count = int(
        forecast_counts.get(
            "Historical TFT forecast",
            0,
        )
    )

    fallback_count = int(
        forecast_counts.get(
            "Historical average",
            0,
        )
    )

    forecast_origin_values = (
        inventory["Forecast Origin"]
        .dropna()
        .unique()
        .tolist()
    )

    report = {
        "project": "DemandCast",
        "module": "Inventory Intelligence",
        "total_store_product_pairs": int(
            len(inventory)
        ),
        "forecast_horizon_days": FORECAST_DAYS,
        "lead_time_days": int(lead_time_days),
        "service_level_z": float(service_level_z),
        "risk_distribution": {
            key: int(value)
            for key, value in risk_counts.items()
        },
        "critical_items": int(
            (
                inventory["Stockout Risk"] == "Critical"
            ).sum()
        ),
        "high_risk_items": int(
            (
                inventory["Stockout Risk"] == "High"
            ).sum()
        ),
        "medium_risk_items": int(
            (
                inventory["Stockout Risk"] == "Medium"
            ).sum()
        ),
        "low_risk_items": int(
            (
                inventory["Stockout Risk"] == "Low"
            ).sum()
        ),
        "total_recommended_order_units": round(
            float(
                inventory[
                    "Recommended Order Quantity"
                ].sum()
            ),
            2,
        ),
        "total_excess_inventory_units": round(
            float(
                inventory["Excess Inventory"].sum()
            ),
            2,
        ),
        "forecast_sources": {
            key: int(value)
            for key, value in forecast_counts.items()
        },
        "forecast_validation": {
            "live_forecast_file": str(
                LIVE_FORECAST_FILE
            ),
            "historical_forecast_file": str(
                HISTORICAL_FORECAST_FILE
            ),
            "live_forecast_combinations": live_forecast_count,
            "historical_tft_combinations": historical_tft_count,
            "historical_average_fallback_combinations": fallback_count,
            "forecast_origins": forecast_origin_values,
            "freshness_rule": (
                "Forecast origin must equal the latest "
                "available historical date for each "
                "store-product combination."
            ),
            "origin_calculation": (
                "Forecast Date minus Horizon Day. "
                "Horizon Day 1 is the day after forecast origin."
            ),
        },
        "files": {
            "recommendations": str(csv_path),
        },
        "limitations": [
            "Lead time is a configurable assumption.",
            "Safety stock uses historical demand variability.",
            "TFT P50 forecasts are used only after structural "
            "and freshness validation.",
            "Historical average demand is used when a valid "
            "current TFT forecast is unavailable.",
            "Future inventory and other unknown covariates "
            "depend on assumptions made by the forecasting API.",
            "Supplier constraints and minimum order quantities "
            "are not supplied.",
            "Recommendations are planning estimates, not "
            "actual purchase orders.",
            "Forecasts based on old historical data are not "
            "treated as current forecasts.",
        ],
    }

    json_path = (
        OUTPUT_DIR / "inventory_report.json"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # CONSOLE SUMMARY
    # --------------------------------------------------------

    print("\nInventory summary:")

    print(
        f"Total combinations: {len(inventory)}"
    )

    print(
        f"Risk distribution: {risk_counts}"
    )

    print(
        "Forecast sources:",
        forecast_counts,
    )

    print(
        "Recommended order units:",
        report["total_recommended_order_units"],
    )

    print(
        "Excess inventory units:",
        report["total_excess_inventory_units"],
    )

    print(
        "\nTop 10 replenishment recommendations:"
    )

    print(
        inventory[
            [
                "Store ID",
                "Product ID",
                "Current Inventory",
                "Recommended Order Quantity",
                "Stockout Risk",
                "Recommendation",
                "Forecast Source",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nGenerated reports:")
    print(csv_path)
    print(json_path)

    print(
        "\nInventory intelligence completed successfully."
    )

    return inventory, report


if __name__ == "__main__":
    generate_inventory_report()
