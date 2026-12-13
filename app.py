import html
import json
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

DATA = DATA_DIR / "demand_forecasting.csv"
METRICS = OUTPUT_DIR / "model_metrics.json"
PREDICTIONS = OUTPUT_DIR / "forecast_predictions.csv"
MONITOR = OUTPUT_DIR / "monitoring_report.json"

LIVE_TFT = OUTPUT_DIR / "live_tft_forecasts.csv"
HISTORICAL_TFT = OUTPUT_DIR / "tft_forecasts.csv"

INVENTORY_CSV = OUTPUT_DIR / "inventory_recommendations.csv"
INVENTORY_JSON = OUTPUT_DIR / "inventory_report.json"

SHAP_FILES = {
    "Summary plot": OUTPUT_DIR / "shap_summary.png",
    "Feature importance": OUTPUT_DIR / "shap_importance.png",
    "Local explanation": OUTPUT_DIR / "shap_local_explanation.png",
}

API_URL = os.getenv(
    "DEMANDCAST_API_URL",
    "http://127.0.0.1:8000"
)


# ============================================================
# PAGE CONFIGURATION AND GLOBAL STYLE
# ============================================================

st.set_page_config(
    page_title="DemandCast | Forecast Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* --------------------------------------------------------
       Main application
    -------------------------------------------------------- */

    html,
    body,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    .stApp {
        background-color: #0b1220 !important;
        color: #e2e8f0 !important;
    }

    [data-testid="stMainBlockContainer"] {
        padding-top: 2rem;
    }

    /* --------------------------------------------------------
       Headings and normal text
    -------------------------------------------------------- */

    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
    }

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stText"],
    [data-testid="stCaptionContainer"],
    label {
        color: #e2e8f0 !important;
    }

    [data-testid="stCaptionContainer"] {
        color: #bdcce0 !important;
    }

    /* --------------------------------------------------------
       Sidebar
    -------------------------------------------------------- */

    [data-testid="stSidebar"] {
        background-color: #101b2d !important;
    }

    [data-testid="stSidebar"] * {
        color: #e5edf8 !important;
    }

    /* --------------------------------------------------------
       Metric cards
    -------------------------------------------------------- */

    [data-testid="stMetric"] {
        background-color: #1b2b45 !important;
        border: 1px solid #45617f !important;
        border-radius: 12px !important;
        padding: 18px !important;
        min-height: 112px !important;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.22) !important;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] *,
    [data-testid="stMetricDelta"] {
        color: #ffffff !important;
        opacity: 1 !important;
    }

    [data-testid="stMetricLabel"] {
        color: #dce8f7 !important;
        font-size: 0.92rem !important;
        font-weight: 650 !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.9rem !important;
        font-weight: 750 !important;
    }

    /* --------------------------------------------------------
       Buttons
    -------------------------------------------------------- */

    div.stButton > button,
    [data-testid="stDownloadButton"] button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        color: #ffffff !important;
        border: 1px solid #64748b !important;
    }

    div.stButton > button p,
    [data-testid="stDownloadButton"] button p {
        color: #ffffff !important;
    }

    /* --------------------------------------------------------
       Inputs and select boxes
    -------------------------------------------------------- */

    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] input,
    [data-testid="stTextArea"] textarea {
        background-color: #1e293b !important;
        color: #ffffff !important;
    }

    [data-testid="stNumberInput"] button {
        background-color: #334155 !important;
        color: #ffffff !important;
    }

    [data-testid="stNumberInput"] button svg,
    [data-testid="stSelectbox"] svg {
        color: #ffffff !important;
        fill: #ffffff !important;
    }

    /* --------------------------------------------------------
       Tables and dataframes
    -------------------------------------------------------- */

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }

    /* --------------------------------------------------------
       Expanders and progress bars
    -------------------------------------------------------- */

    [data-testid="stExpander"] {
        border: 1px solid #475569 !important;
        border-radius: 10px !important;
        background-color: #111c2e !important;
    }

    [data-testid="stProgressBar"] {
        background-color: #334155 !important;
    }

    /* --------------------------------------------------------
       Streamlit alerts (fallback styling)
    -------------------------------------------------------- */

    [data-testid="stAlert"] {
        background-color: #17243a !important;
        border: 1px solid #526783 !important;
        border-radius: 10px !important;
    }

    [data-testid="stAlert"] * {
        color: #ffffff !important;
        opacity: 1 !important;
    }

    /* --------------------------------------------------------
       Bordered containers
    -------------------------------------------------------- */

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #334155 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PAGE TITLE
# ============================================================

st.title("📈 DemandCast")

st.caption(
    "Multi-Horizon Demand Forecasting & Inventory Intelligence Platform"
)

st.markdown(
    """
    DemandCast combines machine-learning demand forecasting,
    probabilistic predictions, inventory optimization,
    explainability and model monitoring in one dashboard.
    """
)


# ============================================================
# REUSABLE HELPERS
# ============================================================

def render_notice(message, title=None, kind="info"):
    """
    Render readable custom notices using Streamlit's HTML renderer.
    Supports info, success, warning and error notices.
    """

    styles = {
        "info": {
            "background": "#172b4d",
            "border": "#3b82f6",
            "title": "#bfdbfe",
        },
        "success": {
            "background": "#123524",
            "border": "#22c55e",
            "title": "#bbf7d0",
        },
        "warning": {
            "background": "#422d12",
            "border": "#f59e0b",
            "title": "#fde68a",
        },
        "error": {
            "background": "#451b24",
            "border": "#ef4444",
            "title": "#fecaca",
        },
    }

    selected = styles.get(kind, styles["info"])

    safe_message = html.escape(str(message)).replace(
        "\n", "<br>"
    )

    safe_title = (
        html.escape(str(title))
        if title
        else ""
    )

    title_html = ""

    if safe_title:
        title_html = f"""
        <div style="
            color: {selected['title']};
            font-weight: 700;
            font-size: 15px;
            margin-bottom: 7px;
        ">
            {safe_title}
        </div>
        """

    notice_html = f"""
    <div style="
        background-color: {selected['background']};
        border: 1px solid {selected['border']};
        border-left: 5px solid {selected['border']};
        border-radius: 10px;
        padding: 14px 17px;
        margin: 8px 0 12px 0;
        color: #ffffff;
        font-family: sans-serif;
        font-size: 14px;
        line-height: 1.6;
        overflow-wrap: anywhere;
    ">
        {title_html}
        <div style="color: #ffffff;">
            {safe_message}
        </div>
    </div>
    """

    st.html(notice_html)



def load_json(path):
    """Safely load a JSON artifact."""

    if path is None or not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception as exc:
        render_notice(
            f"Could not read {path.name}: {exc}",
            title="Artifact loading error",
            kind="error",
        )
        return None


def load_csv(path):
    """Safely load a CSV artifact."""

    if path is None or not path.exists():
        return None

    try:
        return pd.read_csv(path)

    except Exception as exc:
        render_notice(
            f"Could not read {path.name}: {exc}",
            title="Artifact loading error",
            kind="error",
        )
        return None


def find_inventory_csv():

    candidates = [
        INVENTORY_CSV,
        *OUTPUT_DIR.glob("*inventory*.csv")
    ]

    for path in candidates:
        if path.exists():
            return path

    return None


def find_inventory_json():

    candidates = [
        INVENTORY_JSON,
        *OUTPUT_DIR.glob("*inventory*.json")
    ]

    for path in candidates:
        if path.exists():
            return path

    return None


def show_download(df, filename, label):

    if df is not None and not df.empty:

        st.download_button(
            label=label,
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv",
            use_container_width=True,
        )


def run_project_command(module_name):
    """Run an existing project module."""

    with st.spinner(f"Running {module_name}..."):

        try:

            result = subprocess.run(
                [sys.executable, "-m", module_name],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=1800,
            )

            if result.stdout:

                with st.expander(
                    "Execution output",
                    expanded=True
                ):
                    st.code(result.stdout[-12000:])

            if result.stderr:

                with st.expander(
                    "Warnings and diagnostic messages"
                ):
                    st.code(result.stderr[-6000:])

            if result.returncode == 0:

                render_notice(
                    f"{module_name} completed successfully.",
                    title="Operation completed",
                    kind="success",
                )

                return True

            render_notice(
                f"{module_name} exited with code {result.returncode}.",
                title="Operation failed",
                kind="error",
            )

        except subprocess.TimeoutExpired:

            render_notice(
                "The operation exceeded the 30-minute time limit.",
                title="Operation timed out",
                kind="error",
            )

        except Exception as exc:

            render_notice(
                f"Could not run {module_name}: {exc}",
                title="Execution error",
                kind="error",
            )

    return False


def metric_value(data, possible_names):

    if not isinstance(data, dict):
        return None

    for key in possible_names:

        if key in data:
            return data[key]

    return None


def format_metric(value, suffix=""):

    if value is None:
        return "N/A"

    try:
        return f"{float(value):,.3f}{suffix}"

    except (ValueError, TypeError):
        return str(value)


def pretty_key(key):

    return (
        str(key)
        .replace("_", " ")
        .replace("-", " ")
        .title()
    )


def render_structured_report(data, title="Report", show_scalars=True):
    """
    Render nested reports using readable text, bordered sections,
    and static tables.
    """

    st.subheader(title)

    if data is None:
        render_notice(
            "No report data is currently available.",
            kind="info",
        )
        return

    if isinstance(data, pd.DataFrame):
        if data.empty:
            render_notice("No records available.", kind="info")
        else:
            st.table(data)
        return

    if isinstance(data, list):
        if not data:
            render_notice("No records available.", kind="info")
        elif all(isinstance(item, dict) for item in data):
            st.table(pd.DataFrame(data))
        else:
            for item in data:
                st.markdown(f"- {item}")
        return

    if not isinstance(data, dict):
        st.write(str(data))
        return

    scalar_items = [
        (key, value)
        for key, value in data.items()
        if not isinstance(value, (dict, list))
        and value is not None
    ]

    if show_scalars and scalar_items:
        rows = []

        for key, value in scalar_items:
            if isinstance(value, bool):
                display_value = "Yes" if value else "No"
            elif isinstance(value, float):
                display_value = f"{value:,.4f}"
            elif isinstance(value, int):
                display_value = f"{value:,}"
            else:
                display_value = str(value)

            rows.append({
                "Metric": pretty_key(key),
                "Value": display_value
            })

        with st.container(border=True):
            st.table(pd.DataFrame(rows))

    nested_items = [
        (key, value)
        for key, value in data.items()
        if isinstance(value, (dict, list))
    ]

    for key, value in nested_items:
        st.markdown(f"#### {pretty_key(key)}")

        if not value:
            st.caption("No data available for this section.")
            continue

        if isinstance(value, dict):
            if all(
                not isinstance(item, (dict, list))
                for item in value.values()
            ):
                rows = [
                    {
                        "Name": pretty_key(k),
                        "Value": str(v)
                    }
                    for k, v in value.items()
                ]

                with st.container(border=True):
                    st.table(pd.DataFrame(rows))
            else:
                render_structured_report(
                    value,
                    title=pretty_key(key),
                    show_scalars=True
                )

        elif isinstance(value, list):
            if all(isinstance(item, dict) for item in value):
                with st.container(border=True):
                    st.table(pd.DataFrame(value))
            else:
                with st.container(border=True):
                    for item in value:
                        st.markdown(f"- {item}")
                        # ============================================================
# LOAD DATA AND ARTIFACTS
# ============================================================

if not DATA.exists():

    render_notice(
        "Dataset missing. Place demand_forecasting.csv inside the data folder.",
        title="Dataset not found",
        kind="error",
    )

    st.stop()


df = load_csv(DATA)

if df is None or df.empty:

    render_notice(
        "The source dataset could not be loaded.",
        title="Dataset loading failed",
        kind="error",
    )

    st.stop()


if "Date" not in df.columns or "Demand" not in df.columns:

    render_notice(
        "Dataset must contain Date and Demand columns.",
        title="Invalid dataset structure",
        kind="error",
    )

    st.stop()


df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df["Demand"] = pd.to_numeric(
    df["Demand"],
    errors="coerce"
)

df = df.dropna(
    subset=["Date", "Demand"]
).copy()


metrics = load_json(METRICS)
monitor = load_json(MONITOR)

live_forecasts = load_csv(LIVE_TFT)
historical_forecasts = load_csv(HISTORICAL_TFT)

predictions = load_csv(PREDICTIONS)


forecast_data = (
    live_forecasts
    if live_forecasts is not None
    and not live_forecasts.empty
    else historical_forecasts
)


forecast_source = (
    "Live TFT forecast"
    if forecast_data is live_forecasts
    else "Historical TFT test predictions"
    if forecast_data is not None
    else "No TFT forecast artifact available"
)


inventory_path = find_inventory_csv()
inventory_json_path = find_inventory_json()

inventory = (
    load_csv(inventory_path)
    if inventory_path
    else None
)

inventory_report = (
    load_json(inventory_json_path)
    if inventory_json_path
    else None
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Control Center")

st.sidebar.caption(
    "DemandCast project navigation"
)


page = st.sidebar.radio(
    "Select module",
    [
        "Overview",
        "Demand Forecasting",
        "Inventory Intelligence",
        "Model Performance",
        "Explainable AI",
        "Monitoring & MLOps",
        "API Status",
        "Data Quality",
    ],
)


st.sidebar.divider()

st.sidebar.write(
    "**Artifact availability**"
)


artifact_status = {

    "XGBoost metrics": METRICS.exists(),

    "TFT forecast": (
        LIVE_TFT.exists()
        or HISTORICAL_TFT.exists()
    ),

    "SHAP explanation": (
        SHAP_FILES["Summary plot"].exists()
    ),

    "Monitoring report": MONITOR.exists(),

    "Inventory report": (
        inventory_path is not None
    ),

    "FastAPI file": (
        ROOT / "api.py"
    ).exists(),
}


for name, available in artifact_status.items():

    st.sidebar.write(
        f"{'🟢' if available else '⚪'} {name}"
    )


st.sidebar.divider()

st.sidebar.caption(
    f"Last dashboard refresh: "
    f"{datetime.now():%d %b %Y, %H:%M:%S}"
)


if st.sidebar.button(
    "🔄 Refresh dashboard",
    use_container_width=True
):

    st.rerun()


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.header("Executive Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total records",
        f"{len(df):,}"
    )

    c2.metric(
        "Products",
        df["Product ID"].nunique()
        if "Product ID" in df.columns
        else "N/A"
    )

    c3.metric(
        "Stores",
        df["Store ID"].nunique()
        if "Store ID" in df.columns
        else "N/A"
    )

    c4.metric(
        "Average demand",
        f"{df['Demand'].mean():,.2f}"
    )

    st.divider()

    daily = (
        df.groupby("Date", as_index=False)["Demand"]
        .sum()
        .sort_values("Date")
    )

    st.plotly_chart(
        px.line(
            daily,
            x="Date",
            y="Demand",
            title="Total Daily Demand",
            template="plotly_dark"
        ),
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        if "Category" in df.columns:

            category_data = (
                df.groupby(
                    "Category",
                    as_index=False
                )["Demand"]
                .mean()
            )

            st.plotly_chart(
                px.bar(
                    category_data,
                    x="Category",
                    y="Demand",
                    title="Average Demand by Category",
                    template="plotly_dark"
                ),
                use_container_width=True
            )

    with right:

        if "Store ID" in df.columns:

            store_data = (
                df.groupby(
                    "Store ID",
                    as_index=False
                )["Demand"]
                .sum()
                .sort_values(
                    "Demand",
                    ascending=False
                )
            )

            st.plotly_chart(
                px.bar(
                    store_data,
                    x="Store ID",
                    y="Demand",
                    title="Total Demand by Store",
                    template="plotly_dark"
                ),
                use_container_width=True
            )

    st.subheader("System summary")

    available_count = sum(
        artifact_status.values()
    )

    st.progress(
        available_count / len(artifact_status),
        text=(
            f"{available_count}/"
            f"{len(artifact_status)} "
            "artifact groups available"
        )
    )

    render_notice(
        "Artifact availability indicates that files exist. "
        "It does not independently verify model accuracy or deployment health.",
        kind="info",
    )


# ============================================================
# DEMAND FORECASTING
# ============================================================

elif page == "Demand Forecasting":

    st.header("🔮 Multi-Horizon Demand Forecasting")

    if forecast_data is None or forecast_data.empty:

        render_notice(
            "No TFT forecast file found.",
            title="Forecast unavailable",
            kind="warning",
        )

        st.write(
            "Generate the live 14-day TFT forecast through "
            "the FastAPI service, then refresh this dashboard."
        )

        st.code(
            "Start the API with your existing API startup command."
        )

    else:

        render_notice(
            f"Forecast source: {forecast_source}",
            kind="success",
        )

        required = [
            "Store ID",
            "Product ID",
            "Forecast Date"
        ]

        missing = [
            col
            for col in required
            if col not in forecast_data.columns
        ]

        if missing:

            render_notice(
                f"Forecast artifact is missing columns: {missing}",
                title="Invalid forecast artifact",
                kind="error",
            )

        else:

            forecast_data["Forecast Date"] = pd.to_datetime(
                forecast_data["Forecast Date"],
                errors="coerce"
            )

            store_options = sorted(
                forecast_data["Store ID"]
                .dropna()
                .astype(str)
                .unique()
            )

            product_options = sorted(
                forecast_data["Product ID"]
                .dropna()
                .astype(str)
                .unique()
            )

            f1, f2 = st.columns(2)

            with f1:

                selected_store = st.selectbox(
                    "Select store",
                    store_options
                )

            with f2:

                selected_product = st.selectbox(
                    "Select product",
                    product_options
                )

            selected = forecast_data[
                (
                    forecast_data["Store ID"].astype(str)
                    == selected_store
                )
                &
                (
                    forecast_data["Product ID"].astype(str)
                    == selected_product
                )
            ].copy()

            selected = selected.sort_values(
                "Forecast Date"
            )

            if selected.empty:

                render_notice(
                    "No forecasts available for this selection.",
                    kind="warning",
                )

            else:

                median_col = next(
                    (
                        col
                        for col in [
                            "P50",
                            "Predicted Demand",
                            "Prediction"
                        ]
                        if col in selected.columns
                    ),
                    None
                )

                if median_col:

                    st.plotly_chart(
                        px.line(
                            selected,
                            x="Forecast Date",
                            y=median_col,
                            markers=True,
                            title="Forecasted Demand",
                            template="plotly_dark"
                        ),
                        use_container_width=True
                    )

                if all(
                    col in selected.columns
                    for col in ["P10", "P50", "P90"]
                ):

                    fig = go.Figure()

                    fig.add_trace(
                        go.Scatter(
                            x=selected["Forecast Date"],
                            y=selected["P90"],
                            line=dict(width=0),
                            name="P90"
                        )
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=selected["Forecast Date"],
                            y=selected["P10"],
                            fill="tonexty",
                            fillcolor="rgba(0,150,255,0.18)",
                            line=dict(width=0),
                            name="P10–P90 uncertainty interval"
                        )
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=selected["Forecast Date"],
                            y=selected["P50"],
                            mode="lines+markers",
                            name="P50 median forecast"
                        )
                    )

                    fig.update_layout(
                        title=(
                            "Probabilistic Forecast: "
                            "P10, P50 and P90"
                        ),
                        template="plotly_dark"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                if "Horizon Day" in selected.columns:

                    st.metric(
                        "Forecast horizon",
                        f"{selected['Horizon Day'].nunique()} days"
                    )

                st.dataframe(
                    selected,
                    use_container_width=True,
                    hide_index=True
                )

                show_download(
                    selected,
                    "demandcast_selected_forecast.csv",
                    "⬇️ Download selected forecast"
                )

                if (
                    "Actual Demand" in selected.columns
                    and median_col
                ):

                    comparison = selected.dropna(
                        subset=[
                            "Actual Demand",
                            median_col
                        ]
                    )

                    if not comparison.empty:

                        st.subheader(
                            "Forecast versus actual"
                        )

                        fig = go.Figure()

                        fig.add_trace(
                            go.Scatter(
                                x=comparison["Forecast Date"],
                                y=comparison["Actual Demand"],
                                name="Actual demand"
                            )
                        )

                        fig.add_trace(
                            go.Scatter(
                                x=comparison["Forecast Date"],
                                y=comparison[median_col],
                                name="Forecast"
                            )
                        )

                        fig.update_layout(
                            template="plotly_dark"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

    st.caption(
        "Historical dataset limitation: the supplied dataset "
        "ends on "
        f"{df['Date'].max():%Y-%m-%d}. Forecast dates must "
        "be interpreted relative to the dataset, not as current "
        "real-world predictions."
    )
    # ============================================================
# INVENTORY INTELLIGENCE
# ============================================================

elif page == "Inventory Intelligence":

    st.header("📦 Inventory Intelligence")

    st.write(
        "Calculate reorder points, safety stock, inventory "
        "coverage and stock-risk recommendations using "
        "the existing inventory module."
    )

    lead_time = st.number_input(
        "Supplier lead time (days)",
        min_value=1,
        max_value=90,
        value=7
    )

    service_level = st.selectbox(
        "Service level",
        options=[
            1.282,
            1.645,
            1.960,
            2.326
        ],
        index=1,
        format_func=lambda x: {
            1.282: "90%",
            1.645: "95%",
            1.960: "97.5%",
            2.326: "99%"
        }[x]
    )

    if st.button(
        "Generate inventory recommendations",
        type="primary"
    ):

        try:

            from src.inventory import generate_inventory_report

            with st.spinner(
                "Calculating inventory recommendations..."
            ):

                generate_inventory_report(
                    lead_time_days=int(lead_time),
                    service_level_z=float(service_level)
                )

            render_notice(
                "Inventory report generated successfully.",
                title="Inventory calculation complete",
                kind="success",
            )

            st.rerun()

        except Exception as exc:

            render_notice(
                f"Inventory generation failed: {exc}",
                title="Inventory generation error",
                kind="error",
            )

    inventory_path = find_inventory_csv()
    inventory_json_path = find_inventory_json()

    inventory = (
        load_csv(inventory_path)
        if inventory_path
        else None
    )

    inventory_report = (
        load_json(inventory_json_path)
        if inventory_json_path
        else None
    )

    if inventory_report:

        st.subheader("Inventory Report Summary")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Store-product pairs",
            inventory_report.get(
                "total_store_product_pairs",
                0
            )
        )

        c2.metric(
            "High-risk items",
            inventory_report.get(
                "high_risk_items",
                0
            )
        )

        c3.metric(
            "Recommended order units",
            f"{inventory_report.get('total_recommended_order_units', 0):,.2f}"
        )

        c4.metric(
            "Excess inventory units",
            f"{inventory_report.get('total_excess_inventory_units', 0):,.2f}"
        )

        risk = inventory_report.get(
            "risk_distribution",
            {}
        )

        if risk:

            risk_df = pd.DataFrame(
                list(risk.items()),
                columns=[
                    "Risk Level",
                    "Items"
                ]
            )

            st.plotly_chart(
                px.pie(
                    risk_df,
                    names="Risk Level",
                    values="Items",
                    hole=0.45,
                    title="Inventory Risk Distribution",
                    template="plotly_dark"
                ),
                use_container_width=True
            )

        sources = inventory_report.get(
            "forecast_sources",
            {}
        )

        if sources:

            st.subheader("Forecast Sources")

            st.dataframe(
                pd.DataFrame(
                    list(sources.items()),
                    columns=[
                        "Forecast Source",
                        "Store-product pairs"
                    ]
                ),
                use_container_width=True,
                hide_index=True
            )

        limitations = inventory_report.get(
            "limitations",
            []
        )

        if limitations:

            with st.expander(
                "Inventory assumptions and limitations"
            ):

                for item in limitations:
                    st.write(f"• {item}")

    if inventory is not None and not inventory.empty:

        st.subheader("Inventory Recommendations")

        risk_col = next(
            (
                col
                for col in inventory.columns
                if col.lower() in [
                    "risk",
                    "stock_risk",
                    "risk_level",
                    "stockout risk"
                ]
            ),
            None
        )

        if risk_col:

            risk_counts = (
                inventory[risk_col]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
                .reset_index()
            )

            risk_counts.columns = [
                "Risk",
                "Count"
            ]

            st.plotly_chart(
                px.bar(
                    risk_counts,
                    x="Risk",
                    y="Count",
                    title="Inventory Risk Distribution",
                    template="plotly_dark"
                ),
                use_container_width=True
            )

        st.dataframe(
            inventory,
            use_container_width=True,
            hide_index=True
        )

        show_download(
            inventory,
            "demandcast_inventory_recommendations.csv",
            "⬇️ Download inventory recommendations"
        )

    else:

        render_notice(
            "No inventory report found. Generate recommendations using the button above.",
            kind="info",
        )

    render_notice(
        "Recommendations depend on available historical inventory "
        "and forecast inputs. Supplier constraints and real-time "
        "stock feeds are not assumed.",
        title="Inventory planning limitation",
        kind="warning",
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.header(
        "📊 Model Performance and Evaluation"
    )

    if metrics is None:

        render_notice(
            "Model metrics are not available. Run the existing training and evaluation workflow.",
            title="Metrics unavailable",
            kind="warning",
        )

    else:

        render_structured_report(
            metrics,
            "Model Evaluation Summary"
        )

        st.caption(
            "Metrics are displayed from the saved evaluation report. "
            "Check the report's evaluation partition before comparing models."
        )

    if predictions is not None and not predictions.empty:

        st.subheader("Saved model predictions")

        st.dataframe(
            predictions.head(500),
            use_container_width=True
        )

        show_download(
            predictions,
            "demandcast_model_predictions.csv",
            "⬇️ Download model predictions"
        )

    if forecast_data is not None and not forecast_data.empty:

        st.subheader("TFT forecast evaluation data")

        if (
            "Actual Demand" in forecast_data.columns
            and "P50" in forecast_data.columns
        ):

            evaluation = forecast_data.dropna(
                subset=[
                    "Actual Demand",
                    "P50"
                ]
            ).copy()

            if not evaluation.empty:

                actual = evaluation["Actual Demand"]
                predicted = evaluation["P50"]

                mae = (
                    actual - predicted
                ).abs().mean()

                rmse = (
                    ((actual - predicted) ** 2).mean()
                ) ** 0.5

                wmape = (
                    (actual - predicted).abs().sum()
                    / actual.abs().sum()
                    * 100
                    if actual.abs().sum() != 0
                    else None
                )

                e1, e2, e3 = st.columns(3)

                e1.metric(
                    "TFT MAE",
                    f"{mae:.3f}"
                )

                e2.metric(
                    "TFT RMSE",
                    f"{rmse:.3f}"
                )

                e3.metric(
                    "TFT WMAPE",
                    f"{wmape:.2f}%"
                    if wmape is not None
                    else "N/A"
                )

                st.caption(
                    "These calculations use rows in the saved TFT "
                    "prediction file. They are not a new independent "
                    "test evaluation."
                )

    render_notice(
        "The project target of 15–20% WMAPE reduction must be "
        "assessed against a clearly defined baseline on the same "
        "holdout period. A model's individual WMAPE does not "
        "establish that target.",
        title="Evaluation guidance",
        kind="info",
    )


# ============================================================
# EXPLAINABLE AI
# ============================================================

elif page == "Explainable AI":

    st.header("🧠 Explainable AI — SHAP")

    st.write(
        "SHAP explanations help identify which input features "
        "influence the trained XGBoost model's predictions."
    )

    available_plots = {
        name: path
        for name, path in SHAP_FILES.items()
        if path.exists()
    }

    if available_plots:

        selected_plot = st.selectbox(
            "Select explanation",
            list(available_plots.keys())
        )

        st.image(
            str(available_plots[selected_plot]),
            caption=selected_plot,
            use_container_width=True
        )

        for name, path in available_plots.items():

            with st.expander(f"View {name}"):

                st.image(
                    str(path),
                    use_container_width=True
                )

    else:

        render_notice(
            "SHAP plots are not available. Run the existing explainability workflow.",
            title="SHAP artifacts unavailable",
            kind="warning",
        )

    shap_data_path = (
        OUTPUT_DIR / "shap_feature_importance.csv"
    )

    if shap_data_path.exists():

        shap_data = load_csv(shap_data_path)

        if shap_data is not None:

            st.subheader("SHAP feature importance")

            st.dataframe(
                shap_data,
                use_container_width=True
            )

            show_download(
                shap_data,
                "demandcast_shap_feature_importance.csv",
                "⬇️ Download SHAP importance"
            )

    shap_report = load_json(
        OUTPUT_DIR / "shap_report.json"
    )

    if shap_report:

        render_structured_report(
            shap_report,
            "SHAP Analysis Summary"
        )

    st.caption(
        "SHAP artifacts describe the model and samples used "
        "when the explanation files were generated."
    )


# ============================================================
# MONITORING AND MLOPS
# ============================================================

elif page == "Monitoring & MLOps":

    st.header("🛠️ Monitoring and MLOps")

    if monitor is not None:

        st.subheader("Data drift monitoring")

        potential_drift = monitor.get(
            "potential_drift_count",
            0
        )

        high_drift = monitor.get(
            "high_drift_count",
            0
        )

        quality = monitor.get(
            "data_quality_status",
            monitor.get(
                "data_quality",
                "Not reported"
            )
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Potential drift features",
            potential_drift
        )

        m2.metric(
            "High drift features",
            high_drift
        )

        m3.metric(
            "Data quality",
            str(quality)
        )

        render_structured_report(
            monitor,
            "Detailed Monitoring Report",
            show_scalars=False
        )

        drift_features = monitor.get(
            "potential_drift",
            []
        )

        if (
            isinstance(drift_features, list)
            and drift_features
        ):

            st.write(
                "Potentially drifting features"
            )

            st.dataframe(
                pd.DataFrame(
                    {"Feature": drift_features}
                ),
                use_container_width=True
            )

    else:

        render_notice(
            "Monitoring report not found.",
            title="Monitoring unavailable",
            kind="warning",
        )

    st.divider()

    st.subheader(
        "Monitoring and retraining operations"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "Run data monitoring",
            use_container_width=True
        ):

            if run_project_command("src.monitoring"):
                st.rerun()

    with col2:

        if st.button(
            "Run retraining workflow",
            type="primary",
            use_container_width=True
        ):

            if run_project_command("src.retrain"):
                st.rerun()

    render_notice(
        "Retraining can modify the production model if the "
        "existing promotion criteria are met. Review the "
        "execution output and model version after running it.",
        title="Retraining precaution",
        kind="warning",
    )

    versions_dir = MODEL_DIR / "versions"

    if versions_dir.exists():

        versions = sorted(
            [
                path
                for path in versions_dir.iterdir()
                if path.is_dir()
            ],
            key=lambda path: path.name,
            reverse=True
        )

        st.subheader("Model version history")

        if versions:

            st.dataframe(
                pd.DataFrame(
                    {
                        "Version": [
                            path.name
                            for path in versions
                        ],
                        "Directory": [
                            str(path.relative_to(ROOT))
                            for path in versions
                        ]
                    }
                ),
                use_container_width=True
            )

        else:

            render_notice(
                "No archived model versions found.",
                kind="info",
            )
            # ============================================================
# FASTAPI STATUS
# ============================================================

elif page == "API Status":

    st.header("🌐 FastAPI Service Status")

    st.markdown(
        f"**Configured API address:** `{API_URL}`"
    )

    if st.button(
        "Check API health",
        type="primary"
    ):

        try:

            response = requests.get(
                f"{API_URL}/health",
                timeout=60
            )

            st.metric(
                "HTTP status",
                response.status_code
            )

            if response.ok:

                render_notice(
                    "API health endpoint responded successfully.",
                    title="API connection successful",
                    kind="success",
                )

                try:

                    render_structured_report(
                        response.json(),
                        "Health Check Response"
                    )

                except ValueError:

                    st.code(response.text)

            else:

                render_notice(
                    "API health endpoint returned an error.",
                    title="API health check failed",
                    kind="error",
                )

                st.code(response.text)

        except requests.RequestException as exc:

            render_notice(
                f"API connection failed: {exc}",
                title="API connection error",
                kind="error",
            )

    if st.button(
        "Check model information"
    ):

        try:

            response = requests.get(
                f"{API_URL}/model/info",
                timeout=15
            )

            if response.ok:

                render_notice(
                    "Model information retrieved.",
                    title="Model information available",
                    kind="success",
                )

                try:

                    render_structured_report(
                        response.json(),
                        "API Model Information"
                    )

                except ValueError:

                    st.code(response.text)

            else:

                render_notice(
                    f"Model information request failed: {response.status_code}",
                    title="Model information error",
                    kind="error",
                )

                st.code(response.text)

        except requests.RequestException as exc:

            render_notice(
                f"API connection failed: {exc}",
                title="API connection error",
                kind="error",
            )

    render_notice(
        "Start the existing FastAPI service separately before "
        "checking its endpoints. The dashboard does not "
        "automatically start it.",
        title="API startup information",
        kind="info",
    )


# ============================================================
# DATA QUALITY
# ============================================================

elif page == "Data Quality":

    st.header("🔍 Data Quality and Dataset Inspection")

    st.subheader("Dataset profile")

    quality_checks = {
        "Total records": len(df),
        "Missing values": int(df.isna().sum().sum()),
        "Duplicate rows": int(df.duplicated().sum()),
        "Invalid dates": int(df["Date"].isna().sum()),
        "Negative demand records": int((df["Demand"] < 0).sum()),
        "Unique dates": int(df["Date"].nunique()),
    }

    q1, q2, q3 = st.columns(3)

    q1.metric(
        "Records",
        f"{quality_checks['Total records']:,}"
    )

    q2.metric(
        "Missing values",
        quality_checks["Missing values"]
    )

    q3.metric(
        "Duplicate rows",
        quality_checks["Duplicate rows"]
    )

    st.subheader("Detailed data quality checks")

    quality_table = pd.DataFrame([
        {
            "Quality Check": key,
            "Result": str(value)
        }
        for key, value in quality_checks.items()
    ])

    st.table(quality_table)

    st.divider()

    st.subheader("Missing values by column")

    missing = (
        df.isna()
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    missing.columns = [
        "Column",
        "Missing Values"
    ]

    st.table(missing)

    st.divider()

    st.subheader("Dataset preview")

    st.caption(
        "First 100 records from the processed dataset."
    )

    st.table(df.head(100))

    st.divider()

    st.subheader("Feature availability")

    render_notice(
        "Web search trends: Not available in the supplied dataset.",
        kind="info",
    )

    render_notice(
        "Macroeconomic indicators: Not available in the supplied dataset.",
        kind="info",
    )

    render_notice(
        "The supplied dataset does not contain actual web search "
        "trends or macroeconomic indicators. Availability flags are "
        "not real external observations. Future unknown variables "
        "must not be interpreted as known future facts.",
        title="External data limitation",
        kind="warning",
    )

    render_notice(
        "Holiday indicators are generated using a calendar library. "
        "Validate the selected holiday country against the intended "
        "retail market before production use.",
        title="Holiday calendar note",
        kind="info",
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "DemandCast | Multi-Horizon Demand Forecasting "
    "& Inventory Intelligence Platform"
)

st.caption(
    "Forecasts and inventory recommendations are decision-support "
    "outputs. Validate input freshness, model performance and "
    "business constraints before operational use."
)
