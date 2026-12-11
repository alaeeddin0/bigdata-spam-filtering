from pyspark.sql import functions as F

from hudi_utils import get_spark, write_to_hudi_silver

PATH = "s3a://lakehouse/silver/demo_upsert_hudi/"
COLUMNS = ["message_id", "sender", "content", "predicted_label", "timestamp"]

spark = get_spark("demo_upsert")
spark.sparkContext.setLogLevel("WARN")


def show(title, df):
    print(title)
    df.select("_hoodie_commit_time", "message_id", "content", "predicted_label").orderBy("message_id").show(truncate=False)
    print("Rows:", df.count())


first = spark.createDataFrame(
    [
        ("msg_1", "+212600000001", "You won a free iPhone", "spam", "2026-12-11T10:00:00Z"),
        ("msg_2", "+212600000002", "Meeting moved to 6pm", "spam", "2026-12-11T10:00:00Z"),
    ],
    COLUMNS,
)
write_to_hudi_silver(first, PATH)
before = spark.read.format("hudi").load(PATH)
show("BEFORE", before)
first_commit = before.agg(F.max("_hoodie_commit_time")).first()[0]

correction = spark.createDataFrame(
    [("msg_2", "+212600000002", "Meeting moved to 6pm", "ham", "2026-12-11T11:00:00Z")],
    COLUMNS,
)
write_to_hudi_silver(correction, PATH)
show("AFTER UPSERT", spark.read.format("hudi").load(PATH))

show("TIME TRAVEL", spark.read.format("hudi").option("as.of.instant", first_commit).load(PATH))

spark.stop()