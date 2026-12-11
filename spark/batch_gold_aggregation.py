from pyspark.sql import SparkSession
from pyspark.sql import functions as F

SILVER_PATH = "s3a://lakehouse/silver/messages_hudi/"
GOLD_DAILY_PATH = "s3a://lakehouse/gold/daily_stats_hudi/"
GOLD_SENDERS_PATH = "s3a://lakehouse/gold/top_senders_hudi/"

spark = (
    SparkSession.builder.appName("batch_gold_aggregation")
    .config("spark.executor.memory", "512m")
    .config("spark.sql.shuffle.partitions", "2")
    # S3A / MinIO
    .config("spark.hadoop.fs.s3a.endpoint", "http://minio:9000")
    .config("spark.hadoop.fs.s3a.access.key", "minioadmin")
    .config("spark.hadoop.fs.s3a.secret.key", "minioadmin")
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    # Hudi
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.sql.extensions", "org.apache.spark.sql.hudi.HoodieSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.hudi.catalog.HoodieCatalog")
    .config("spark.kryo.registrator", "org.apache.spark.HoodieSparkKryoRegistrar")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# Fonction temporaire, a remplacer par write_to_hudi_gold de Houssam
def write_to_hudi_gold(df, path, table_name, record_key):
    options = {
        "hoodie.table.name": table_name,
        "hoodie.datasource.write.recordkey.field": record_key,
        "hoodie.datasource.write.precombine.field": "updated_at",
        "hoodie.datasource.write.operation": "upsert",
        "hoodie.datasource.write.table.type": "COPY_ON_WRITE",
        "hoodie.datasource.write.keygenerator.class": "org.apache.hudi.keygen.NonpartitionedKeyGenerator",
        "hoodie.metadata.enable": "false",
    }
    df.write.format("hudi").options(**options).mode("overwrite").save(path)

# 1. Lecture de Silver
silver = spark.read.format("hudi").load(SILVER_PATH)
silver.createOrReplaceTempView("silver_messages")
print("Messages dans Silver:", silver.count())

# 2. Stats journalieres
daily = spark.sql("""
    SELECT
        CAST(DATE(CAST(timestamp AS TIMESTAMP)) AS STRING) AS stat_date,
        COUNT(*) AS total_messages,
        SUM(CASE WHEN predicted_label = 'spam' THEN 1 ELSE 0 END) AS spam_count,
        SUM(CASE WHEN predicted_label = 'ham' THEN 1 ELSE 0 END) AS ham_count,
        ROUND(100.0 * SUM(CASE WHEN predicted_label = 'spam' THEN 1 ELSE 0 END) / COUNT(*), 2) AS spam_rate
    FROM silver_messages
    GROUP BY DATE(CAST(timestamp AS TIMESTAMP))
""").withColumn("updated_at", F.current_timestamp().cast("string"))

# 3. Top 10 expediteurs de spam
top_senders = spark.sql("""
    SELECT sender, COUNT(*) AS spam_count
    FROM silver_messages
    WHERE predicted_label = 'spam'
    GROUP BY sender
    ORDER BY spam_count DESC
    LIMIT 10
""").withColumn("updated_at", F.current_timestamp().cast("string"))

daily.show(truncate=False)
top_senders.show(truncate=False)

# 4. Ecriture Gold
write_to_hudi_gold(daily, GOLD_DAILY_PATH, "spam_daily_stats", "stat_date")
write_to_hudi_gold(top_senders, GOLD_SENDERS_PATH, "top_spammers", "sender")

print("Gold ecrit:", GOLD_DAILY_PATH, GOLD_SENDERS_PATH)
spark.stop()