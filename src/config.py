from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
DATA_PATH = DATA_DIR / "demand_forecasting.csv"
PROCESSED_PATH = DATA_DIR / "processed_demand.csv"
METRICS_PATH = OUTPUT_DIR / "model_metrics.json"
PREDICTIONS_PATH = OUTPUT_DIR / "forecast_predictions.csv"
MONITORING_PATH = OUTPUT_DIR / "monitoring_report.json"

TARGET = "Demand"
GROUP_COLS = ["Store ID", "Product ID"]
DATE_COL = "Date"
SEED = 42

for folder in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)
