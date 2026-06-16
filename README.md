# Coca-Cola (KO) Stock Analytics — Live & Updated

A full end-to-end Databricks project that ingests, processes, models, and visualises Coca-Cola historical stock data using Delta Live Tables, MLflow, and a Lakeview analytics dashboard.

---

## Architecture

```
CSV Data Files
     │
     ▼
DLT Pipeline (coca_cola_stock_pipeline.py)
     │  raw_stock_history → cleaned_stock_history → stock_metrics
     ▼
Unity Catalog  →  workspace.dev_coca_cola
     │
     ├──► MLflow Modeling (coca_cola_stock_modeling.py)
     │         ARIMA(1,1,1)  |  Holt-Winters Exponential Smoothing
     │
     ├──► Analysis Notebook (coca_cola_stock_analysis.ipynb)
     │
     └──► Lakeview Dashboard (coca_cola_stock_dashboard.lvdash.json)
               KPI cards · Price & SMA chart · Volume · Returns · Tables
```

---

## Project Structure

```
├── databricks.yml                        # Databricks Asset Bundle config
├── coca_cola_stock_pipeline.py           # Delta Live Tables pipeline
├── coca_cola_stock_modeling.py           # ARIMA & Holt-Winters forecasting
├── coca_cola_stock_analysis.ipynb        # EDA & visualisation notebook
├── coca_cola_stock_dashboard.lvdash.json # Lakeview dashboard definition
├── Coca-Cola_stock_history.csv           # Historical OHLCV data
├── Coca-Cola_stock_info.csv              # Stock metadata
└── requirements.txt                      # Python dependencies
```

---

## Features

### Delta Live Tables Pipeline
- Ingests raw historical OHLCV data from CSV
- Cleans and casts column types
- Computes derived metrics:
  - **Daily Return** — percentage change in adjusted close price
  - **SMA-50 / SMA-200** — 50-day and 200-day simple moving averages
  - **Rolling 21-day Volatility** — standard deviation of daily returns

### Forecasting Models (MLflow tracked)
| Model | Validation RMSE | Validation MAE |
|-------|:-:|:-:|
| ARIMA(1,1,1) | $7.57 | $6.05 |
| Holt-Winters (additive trend) | **$5.67** | **$4.36** |

Both models are logged as MLflow experiments under `/Users/<you>/coca_cola_stock_experiment`.

### Lakeview Dashboard
- **Latest Adj Close Price** — most recent trading day's closing price
- **Latest Trading Volume** — shares traded on the most recent day
- **Total Trading Days** — full historical record count
- **Stock Price & Moving Averages** — line chart with SMA-50 and SMA-200 overlays
- **Monthly Trading Volume** — bar chart of aggregated monthly volume
- **Monthly Average Daily Returns** — line chart of return trends
- **Yearly Performance Summary** — table with annual high, low, avg price, volume, returns, volatility
- **Overall Summary Statistics** — all-time aggregate metrics table

---

## Getting Started

### Prerequisites
- [Databricks CLI v0.200+](https://docs.databricks.com/dev-tools/cli/install.html)
- A Databricks workspace with Unity Catalog enabled
- Python 3.11+

### Setup

**1. Configure Databricks authentication**
```bash
databricks configure --profile "Coca Cola"
```

**2. Deploy the bundle**
```bash
databricks bundle deploy --profile "Coca Cola"
```

**3. Run the DLT pipeline** (creates all tables)
```bash
databricks bundle run coca_cola_stock_pipeline --profile "Coca Cola"
```

**4. Run the full analysis job** (modeling + notebook)
```bash
databricks bundle run coca_cola_analysis_job --profile "Coca Cola"
```

**5. Open the dashboard**

Navigate to **Dashboards** in your Databricks workspace and open **[dev] Coca-Cola Stock Analytics Dashboard**.

---

## Unity Catalog Tables

All tables are created in `workspace.dev_coca_cola`:

| Table | Type | Description |
|-------|------|-------------|
| `raw_stock_history` | Materialized View | Raw CSV ingestion |
| `raw_stock_info` | Materialized View | Stock metadata |
| `cleaned_stock_history` | Materialized View | Type-cast & null-filtered |
| `stock_metrics` | Materialized View | SMA, daily returns, volatility |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Orchestration | Databricks Asset Bundles |
| Data Pipeline | Delta Live Tables (DLT) |
| Data Storage | Unity Catalog (Delta Lake) |
| Compute | Databricks Serverless |
| ML Tracking | MLflow |
| Forecasting | statsmodels (ARIMA, Holt-Winters) |
| Visualisation | Databricks Lakeview Dashboard |
| Language | Python 3.11, PySpark |

---

## Data Source

Historical Coca-Cola (KO) stock data — OHLCV format, daily frequency, adjusted for splits and dividends.
