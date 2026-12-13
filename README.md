# DemandCast – Multi-Horizon Demand Forecasting & Inventory Intelligence

DemandCast is a machine-learning platform for retail and FMCG demand forecasting, inventory planning, explainable AI, and model monitoring.

It combines statistical forecasting, XGBoost, LSTM, and Temporal Fusion Transformer (TFT) models with a FastAPI backend and Streamlit dashboard.

## Live Deployment

| Component | Deployment |
|---|---|
| Streamlit Dashboard | [Open DemandCast](https://demandcast-ucdspwmm234tmpm55bon37.streamlit.app/) |
| FastAPI Backend | [Open API](https://demandcast-api-kamh.onrender.com) |
| API Health Check | [Check API Health](https://demandcast-api-kamh.onrender.com/health) |
| API Documentation | [Swagger UI](https://demandcast-api-kamh.onrender.com/docs) |

**Deployment architecture:**

- Streamlit Community Cloud hosts the interactive dashboard.
- Render hosts the FastAPI backend using Docker.
- The dashboard communicates with the backend through the configured `DEMANDCAST_API_URL` environment variable.
- Forecasting models and project data are packaged with the backend deployment.

**Free-tier hosting note:** The Render free service may spin down after inactivity. The first request after a period of inactivity can take longer while the service starts.

## Key Features

- Multi-horizon demand forecasting with a 14-day TFT forecast horizon.
- XGBoost demand prediction with chronological evaluation.
- LSTM and SARIMA benchmarking.
- Probabilistic TFT forecasts with P10, P50, and P90 quantiles.
- SHAP-based model explainability.
- Inventory intelligence and replenishment recommendations.
- Stockout-risk classification.
- Feature and target drift detection.
- Forecast performance monitoring.
- Candidate-model validation and guarded automatic retraining.
- FastAPI prediction and forecasting endpoints.
- Streamlit dashboard for forecasting, inventory, monitoring, and model performance.

## Technology Stack

- Python 3.12
- Pandas and NumPy
- Scikit-learn and XGBoost
- PyTorch and PyTorch Forecasting
- SHAP
- FastAPI and Uvicorn
- Streamlit
- Matplotlib and Seaborn
- Docker
- Render
- Streamlit Community Cloud

## Project Structure

```text
DemandCast/
├── api.py
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
├── data/
│   ├── demand_forecasting.csv
│   └── processed_demand.csv
├── models/
│   ├── xgboost_pipeline.joblib
│   ├── lstm_model.pt
│   ├── tft_model.ckpt
│   └── model_registry.json
├── outputs/
│   ├── forecast_predictions.csv
│   ├── tft_forecasts.csv
│   ├── live_tft_forecasts.csv
│   ├── inventory_recommendations.csv
│   ├── inventory_report.json
│   ├── monitoring_report.json
│   ├── drift_details.csv
│   └── shap_summary.png
└── src/
    ├── config.py
    ├── data_pipeline.py
    ├── modeling.py
    ├── train_tft.py
    ├── explainability.py
    ├── inventory.py
    ├── monitoring.py
    └── retrain.py
```

## Dataset

Place `demand_forecasting.csv` inside the `data/` directory.

The dataset contains 76,000 observations across 100 store-product combinations, covering 20 products and 5 stores.

Important fields include:

- Date
- Store ID
- Product ID
- Demand
- Inventory Level
- Promotion
- Price
- Competitor Pricing
- Weather Condition
- Seasonality

The available dataset covers January 2022 to January 2024.

## Installation

Python 3.12 is recommended.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the dataset in `data/demand_forecasting.csv`.

## Running the Project Locally

### 1. Train and evaluate forecasting models

```powershell
python -m src.modeling
```

### 2. Train the Temporal Fusion Transformer

```powershell
python -m src.train_tft
```

### 3. Generate explainability reports

```powershell
python -m src.explainability
```

### 4. Generate inventory recommendations

```powershell
python -m src.inventory
```

### 5. Run monitoring

```powershell
python -m src.monitoring
```

### 6. Run the Streamlit dashboard

```powershell
streamlit run app.py
```

### 7. Start the FastAPI service

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Local API documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `/` | API information |
| `/health` | Health check |
| `/model/info` | Model availability and information |
| `/predict` | XGBoost predictions |
| `/forecast/14-day` | TFT multi-horizon forecasts |

## Cloud Deployment

### Streamlit Community Cloud

1. Connect the GitHub repository to Streamlit Community Cloud.
2. Select `app.py` as the application entry point.
3. Configure the following application secret:

```toml
DEMANDCAST_API_URL = "https://demandcast-api-kamh.onrender.com"
```

4. Deploy the dashboard.

### Render – FastAPI Backend

The backend is deployed on Render using the repository's Dockerfile.

The Dockerfile starts the FastAPI application with Uvicorn on port 8000.

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

The deployed backend health endpoint is:

https://demandcast-api-kamh.onrender.com/health

A healthy response confirms that the API service is running and that the configured XGBoost model, TFT model, and dataset are available.

## Model Performance

Results from the recorded chronological evaluations:

| Model | Evaluation WMAPE | Baseline WMAPE | Relative Improvement |
|---|---:|---:|---:|
| XGBoost | 20.42% | 42.62% | 52.08% |
| TFT (14-day) | 32.45% | 44.35% | 26.84% |

Additional recorded results:

- LSTM WMAPE: 30.77%.
- SARIMA benchmark WMAPE: 75.85% on its evaluated series.

The XGBoost and TFT results come from different evaluation setups and should not be interpreted as a direct model-to-model comparison.

Both recorded baseline comparisons exceed the project's 15–20% improvement target. Results are dataset-specific and should be independently reproduced before production use.

## Inventory Intelligence

The inventory module integrates validated TFT forecasts with inventory data.

It calculates:

- Forecast demand over the planning horizon.
- Safety stock.
- Lead-time demand.
- Reorder points.
- Target inventory.
- Recommended replenishment quantities.
- Stockout risk.

The verified inventory workflow processed 100 store-product combinations using the validated TFT forecast artifact and generated CSV and JSON reports.

## Monitoring and MLOps

DemandCast includes:

- Numerical and categorical drift analysis.
- Population Stability Index (PSI).
- Statistical drift testing.
- Demand-distribution monitoring.
- Forecast-performance alerts.
- Retraining recommendations.
- Candidate artifact validation.
- Evaluation-data signature checks.
- Model promotion and rollback safeguards.

Candidate models are not automatically promoted unless the validation safeguards are satisfied.

## Explainable AI

SHAP is used to analyze feature contributions and provide global and local model explanations.

Generated reports include feature-importance data and visual explanations.

## Limitations

- The available dataset ends in January 2024. Generated forecasts are based on historical data and should not be treated as current real-world demand predictions.
- External web-search trends and macroeconomic indicators are not connected to live data sources.
- Future unknown covariates may require persistence assumptions or supplied future values.
- Holiday features depend on the configured market calendar.
- Forecast performance depends on the dataset and evaluation methodology.
- The free-tier Render service may experience cold starts after inactivity.

## Future Improvements

- Integrate live external economic and web-trend data.
- Configure cloud-based storage and scheduled monitoring.
- Add production-grade authentication and access controls.
- Monitor real-world forecasting performance as new observations arrive.
- Explore additional cloud infrastructure and scaling options.

## Project Status

DemandCast includes working forecasting, inventory intelligence, explainability, monitoring, retraining safeguards, API, and dashboard components.

The FastAPI backend is deployed on Render, and the Streamlit dashboard is deployed on Streamlit Community Cloud.

The deployed API health check has been verified successfully.
