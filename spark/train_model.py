from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import json

DATA_PATH = "file:///opt/spark-apps/data/spam.csv"
MODEL_PATH = "s3a://lakehouse/models/spam_classifier/"
METRICS_PATH = "s3a://lakehouse/models/metrics/"

spark = (
    SparkSession.builder.appName("train_spam_model")
    .config("spark.executor.memory", "512m")
    .config("spark.cores.max", "1")
    .config("spark.hadoop.fs.s3a.endpoint", "http://minio:9000")
    .config("spark.hadoop.fs.s3a.access.key", "minioadmin")
    .config("spark.hadoop.fs.s3a.secret.key", "minioadmin")
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# 1. Chargement (Kaggle spam.csv: v1 = label, v2 = text)
raw = (
    spark.read.option("header", "true")
    .option("encoding", "ISO-8859-1")
    .option("multiLine", "true")
    .option("quote", '"')
    .option("escape", '"')
    .csv(DATA_PATH)
    .select(F.col("v1").alias("label_str"), F.col("v2").alias("text"))
    .filter(F.col("label_str").isin("spam", "ham"))
)
df = (
    raw.dropna()
    .withColumn("label", F.when(F.col("label_str") == "spam", 1.0).otherwise(0.0))
    # 2. Nettoyage: minuscules + suppression de la ponctuation
    .withColumn("clean_text", F.lower(F.col("text")))
    .withColumn("clean_text", F.regexp_replace("clean_text", r"[^a-z0-9\s]", " "))
    .select("label", "clean_text")
)
print("Total lignes:", df.count())
df.groupBy("label").count().show()

train, test = df.randomSplit([0.8, 0.2], seed=42)

# 3. Pipeline NLP + ML
pipeline = Pipeline(stages=[
    Tokenizer(inputCol="clean_text", outputCol="words"),
    StopWordsRemover(inputCol="words", outputCol="filtered"),
    HashingTF(inputCol="filtered", outputCol="tf", numFeatures=10000),
    IDF(inputCol="tf", outputCol="features"),
    LogisticRegression(featuresCol="features", labelCol="label", maxIter=20),
])

model = pipeline.fit(train)

# 4. Evaluation
pred = model.transform(test)

def metric(name, label=None):
    ev = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName=name)
    if label is not None:
        ev.setMetricLabel(label)
    return ev.evaluate(pred)

metrics = {
    "accuracy": metric("accuracy"),
    "precision_spam": metric("precisionByLabel", 1.0),
    "recall_spam": metric("recallByLabel", 1.0),
    "f1_spam": metric("fMeasureByLabel", 1.0),
}
print("=== METRIQUES ===")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

# 5. Sauvegarde sur MinIO
model.write().overwrite().save(MODEL_PATH)
jvm = spark._jvm
hadoop_conf = spark._jsc.hadoopConfiguration()
uri = jvm.java.net.URI(METRICS_PATH)
fs = jvm.org.apache.hadoop.fs.FileSystem.get(uri, hadoop_conf)

out_dir = jvm.org.apache.hadoop.fs.Path(METRICS_PATH)
if fs.exists(out_dir):
    fs.delete(out_dir, True)
fs.mkdirs(out_dir)

out_file = jvm.org.apache.hadoop.fs.Path(f"{METRICS_PATH.rstrip('/')}/metrics.json")
stream = fs.create(out_file, True)
stream.write(bytearray((json.dumps(metrics) + "\n").encode("utf-8")))
stream.close()
print("Modele sauvegarde:", MODEL_PATH)

spark.stop()