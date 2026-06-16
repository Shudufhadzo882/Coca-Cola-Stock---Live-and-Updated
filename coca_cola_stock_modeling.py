import os
os.environ["MLFLOW_TRACKING_URI"] = "databricks"
os.environ["MLFLOW_REGISTRY_URI"] = "databricks-uc"

import mlflow
import mlflow.statsmodels
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error
from pyspark.sql import SparkSession

# Initialize Spark
spark = SparkSession.builder.getOrCreate()

# Set MLflow experiment dynamically using the current user's workspace folder
try:
    user_name = spark.sql("SELECT current_user()").collect()[0][0]
    experiment_path = f"/Users/{user_name}/coca_cola_stock_experiment"
    print(f"Setting MLflow experiment to: {experiment_path}")
    mlflow.set_experiment(experiment_path)
except Exception as e:
    print(f"Failed to set experiment path dynamically: {e}. Falling back to /Shared/coca_cola_stock_experiment")
    mlflow.set_experiment("/Shared/coca_cola_stock_experiment")

# Load stock metrics from Unity Catalog dev_coca_cola schema
print("Loading cleaned stock history and metrics...")
df_spark = spark.read.table("workspace.dev_coca_cola.stock_metrics")
df = df_spark.toPandas()
df.rename(columns={"Adj_Close": "Adj Close"}, inplace=True)

# Format date and sort
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Downsample daily data to monthly (end of month), matching the analysis notebook
df.set_index('Date', inplace=True)
df_monthly = df.resample('M').last()

# Define target series (Adj Close)
series = df_monthly['Adj Close'].dropna()

# Chronological split
total_len = len(series)
train_size = int(total_len * 0.8)
val_size = int(total_len * 0.1)
test_size = total_len - train_size - val_size

train = series.iloc[:train_size]
val = series.iloc[train_size:train_size+val_size]
test = series.iloc[train_size+val_size:]

print(f"Data split: Train={len(train)}, Val={len(val)}, Test={len(test)}")

# 1. Train ARIMA (1,1,1) model
print("Training ARIMA(1, 1, 1)...")
with mlflow.start_run(run_name="ARIMA_Forecasting"):
    # Fit model
    arima_model = ARIMA(train, order=(1, 1, 1)).fit()
    
    # Predict on validation set
    predictions = arima_model.predict(start=len(train), end=len(train) + len(val) - 1, dynamic=True)
    predictions.index = val.index
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(val, predictions))
    mae = mean_absolute_error(val, predictions)
    
    print(f"ARIMA Validation Metrics: RMSE = ${rmse:.4f} | MAE = ${mae:.4f}")
    
    # Log parameters and metrics
    mlflow.log_param("model_type", "ARIMA")
    mlflow.log_param("order", "(1, 1, 1)")
    mlflow.log_metric("val_rmse", rmse)
    mlflow.log_metric("val_mae", mae)
    
    # Infer model signature
    from mlflow.models import infer_signature
    signature = infer_signature(train.to_frame(), predictions.to_frame())

    # Log model artifact to MLflow run
    mlflow.statsmodels.log_model(
        statsmodels_model=arima_model,
        artifact_path="model",
        signature=signature
    )

# 2. Train Holt-Winters Exponential Smoothing model
print("Training Holt-Winters...")
with mlflow.start_run(run_name="Holt_Winters_Forecasting"):
    # Fit model
    hw_model = ExponentialSmoothing(train, trend='add', seasonal=None).fit()
    
    # Predict on validation set
    predictions_hw = hw_model.predict(start=len(train), end=len(train) + len(val) - 1)
    predictions_hw.index = val.index
    
    # Calculate metrics
    rmse_hw = np.sqrt(mean_squared_error(val, predictions_hw))
    mae_hw = mean_absolute_error(val, predictions_hw)
    
    print(f"Holt-Winters Validation Metrics: RMSE = ${rmse_hw:.4f} | MAE = ${mae_hw:.4f}")
    
    # Log parameters and metrics
    mlflow.log_param("model_type", "Holt-Winters")
    mlflow.log_param("trend", "add")
    mlflow.log_metric("val_rmse", rmse_hw)
    mlflow.log_metric("val_mae", mae_hw)
    
    # Infer model signature
    from mlflow.models import infer_signature
    signature_hw = infer_signature(train.to_frame(), predictions_hw.to_frame())

    # Log model (do not register since ARIMA performs much better)
    mlflow.statsmodels.log_model(
        statsmodels_model=hw_model,
        artifact_path="model",
        signature=signature_hw
    )

print("Modeling and logging complete.")
