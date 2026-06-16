import dlt
from pyspark.sql.functions import col, to_date, lag, stddev, avg
from pyspark.sql.window import Window

@dlt.table(
    name="raw_stock_history",
    comment="Raw historical stock data for Coca-Cola"
)
def raw_stock_history():
    history_path = spark.conf.get("path.history")
    return (
        spark.read.format("csv")
        .option("header", "true")
        .option("inferSchema", "true")
        .load(history_path)
        .withColumnRenamed("Adj Close", "Adj_Close")
    )

@dlt.table(
    name="raw_stock_info",
    comment="Raw metadata info for Coca-Cola stock"
)
def raw_stock_info():
    info_path = spark.conf.get("path.info")
    return (
        spark.read.format("csv")
        .option("header", "true")
        .option("inferSchema", "true")
        .load(info_path)
    )

@dlt.table(
    name="cleaned_stock_history",
    comment="Cleaned historical stock data with proper types"
)
def cleaned_stock_history():
    return (
        dlt.read("raw_stock_history")
        .withColumn("Date", to_date(col("Date"), "yyyy-MM-dd"))
        .withColumn("Open", col("Open").cast("double"))
        .withColumn("High", col("High").cast("double"))
        .withColumn("Low", col("Low").cast("double"))
        .withColumn("Close", col("Close").cast("double"))
        .withColumn("Adj_Close", col("Adj_Close").cast("double"))
        .withColumn("Volume", col("Volume").cast("long"))
        .filter(col("Date").isNotNull())
    )

@dlt.table(
    name="stock_metrics",
    comment="Stock data with rolling averages, returns, and volatility"
)
def stock_metrics():
    df = dlt.read("cleaned_stock_history")
    
    # Define window for rolling metrics ordered by Date
    window_spec = Window.orderBy("Date")
    window_50 = Window.orderBy("Date").rowsBetween(-49, 0)
    window_200 = Window.orderBy("Date").rowsBetween(-199, 0)
    window_21 = Window.orderBy("Date").rowsBetween(-20, 0)
    
    # Calculate daily returns, rolling MAs, and rolling volatility
    df_metrics = (
        df.withColumn("Prev_Adj_Close", lag("Adj_Close", 1).over(window_spec))
        .withColumn("Daily_Return", (col("Adj_Close") - col("Prev_Adj_Close")) / col("Prev_Adj_Close"))
        .withColumn("SMA_50", avg("Adj_Close").over(window_50))
        .withColumn("SMA_200", avg("Adj_Close").over(window_200))
        .withColumn("Rolling_Volatility_21d", stddev("Daily_Return").over(window_21))
        .drop("Prev_Adj_Close")
    )
    
    return df_metrics
