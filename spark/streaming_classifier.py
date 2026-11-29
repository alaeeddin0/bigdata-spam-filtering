from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml import PipelineModel

KAFKA_SERVERS = "kafka:29092"
TOPIC = "raw_messages"
BRONZE_PATH = "s3a://lakehouse/bronze/messages/"
SILVER_PATH = "s3a://lakehouse/silver/messages_hudi/"
MODEL_PATH = "s3a://lakehouse/models/spam_classifier/"
CHECKPOINT_BRONZE = "s3a://lakehouse/checkpoints/bronze/"
CHECKPOINT_SILVER = "s3a://lakehouse/checkpoints/silver/"

spark = (
    SparkSession.builder.appName("streaming_classifier")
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

schema = StructType([
    StructField("message_id", StringType()),
    StructField("sender", StringType()),
    StructField("content", StringType()),
    StructField("timestamp", StringType()),
    StructField("true_label", StringType()),
])

model = PipelineModel.load(MODEL_PATH)

# 1. Lecture Kafka
raw = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", KAFKA_SERVERS)
    .option("subscribe", TOPIC)
    .option("startingOffsets", "earliest")
    .load()
)

parsed = (
    raw.select(F.from_json(F.col("value").cast("string"), schema).alias("m"))
    .select("m.*")
    .dropna(subset=["message_id", "content"])
)

# 2. Bronze: donnees brutes en JSON
bronze_query = (
    parsed.writeStream.format("json")
    .option("path", BRONZE_PATH)
    .option("checkpointLocation", CHECKPOINT_BRONZE)
    .outputMode("append")
    .start()
)

# 3. Nettoyage du texte
cleaned = (
    parsed.withColumn("clean_text", F.lower(F.col("content")))
    .withColumn("clean_text", F.regexp_replace("clean_text", r"[^a-z0-9\s]", " "))
)

# 4. Ecriture Hudi Silver (fonction temporaire, a remplacer par celle de Houssam)
def write_to_hudi_silver(batch_df, batch_id):
    if batch_df.rdd.isEmpty():
        return
    scored = model.transform(batch_df)
    out = scored.select(
        "message_id", "sender", "content", "clean_text", "timestamp", "true_label",
        F.when(F.col("prediction") == 1.0, "spam").otherwise("ham").alias("predicted_label"),
    )
    hudi_options = {
        "hoodie.table.name": "messages_classified",
        "hoodie.datasource.write.recordkey.field": "message_id",
        "hoodie.datasource.write.precombine.field": "timestamp",
        "hoodie.datasource.write.operation": "upsert",
        "hoodie.datasource.write.table.type": "COPY_ON_WRITE",
        "hoodie.datasource.write.keygenerator.class": "org.apache.hudi.keygen.NonpartitionedKeyGenerator",
        "hoodie.metadata.enable": "false",
    }
    out.write.format("hudi").options(**hudi_options).mode("append").save(SILVER_PATH)
    out.select("message_id", "sender", "predicted_label", "true_label").show(truncate=False)

silver_query = (
    cleaned.writeStream.foreachBatch(write_to_hudi_silver)
    .option("checkpointLocation", CHECKPOINT_SILVER)
    .start()
)

spark.streams.awaitAnyTermination()