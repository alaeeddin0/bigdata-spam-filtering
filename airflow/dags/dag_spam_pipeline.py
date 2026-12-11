from datetime import datetime, timedelta
import os
import re
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "lakehouse")
SILVER_PATH = os.getenv("SILVER_PATH", "silver/messages_hudi").strip("/")

REQUIRED_SILVER_COLS = {"message_id", "sender", "content", "clean_text", "timestamp", "predicted_label"}
_HUDI_FILE_RE = re.compile(r"^(.+)_([^_]+)_(\d{14,})\.parquet$")

SPARK_SUBMIT_CMD = (
    "PYTHONPATH=/opt/spark-apps spark-submit "
    "--master spark://spark-master:7077 "
    "--driver-memory 512m "
    "--conf spark.driver.extraClassPath=/opt/extra-jars/* "
    "--conf spark.executor.extraClassPath=/opt/extra-jars/* "
)

default_args = {
    "owner": "alaa",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}


def _select_active_hudi_files(all_files):
    parquet_files = [
        f for f in all_files
        if f.endswith(".parquet")
        and "/.hoodie/" not in f
        and not os.path.basename(f).startswith(".")
    ]
    hudi_groups = {}
    non_hudi = []
    for f in parquet_files:
        parent, name = f.rsplit("/", 1) if "/" in f else ("", f)
        match = _HUDI_FILE_RE.match(name)
        if match:
            file_id, _, commit_ts = match.groups()
            key = (parent, file_id)
            if key not in hudi_groups or commit_ts > hudi_groups[key][0]:
                hudi_groups[key] = (commit_ts, f)
        else:
            non_hudi.append(f)
    return [entry[1] for entry in hudi_groups.values()] + non_hudi


def check_silver_quality():
    import pandas as pd
    import s3fs

    fs = s3fs.S3FileSystem(
        key=MINIO_ACCESS_KEY,
        secret=MINIO_SECRET_KEY,
        client_kwargs={"endpoint_url": MINIO_ENDPOINT},
        use_listings_cache=False,
        skip_instance_cache=True,
    )

    full_path = f"{MINIO_BUCKET}/{SILVER_PATH}"
    if not fs.exists(full_path):
        raise FileNotFoundError(f"Zone Silver introuvable sur MinIO : s3a://{full_path}/")

    parquet_files = _select_active_hudi_files(fs.find(full_path))
    if not parquet_files:
        raise FileNotFoundError(f"Aucun fichier Parquet actif trouvé dans s3a://{full_path}/")

    frames = []
    for pfile in parquet_files:
        with fs.open(pfile, "rb") as f:
            frames.append(pd.read_parquet(f))

    df = pd.concat(frames, ignore_index=True)
    if "_hoodie_record_key" in df.columns and "_hoodie_commit_time" in df.columns:
        df = df.sort_values("_hoodie_commit_time", ascending=True).drop_duplicates(
            subset=["_hoodie_record_key"], keep="last"
        )

    row_count = len(df)
    if row_count == 0:
        raise ValueError("Contrôle qualité échoué : la table Silver Hudi est vide.")

    missing_cols = REQUIRED_SILVER_COLS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Contrôle qualité échoué : colonnes manquantes dans Silver : {sorted(missing_cols)}")

    for col in ("message_id", "timestamp", "predicted_label"):
        if df[col].isnull().any():
            raise ValueError(f"Contrôle qualité échoué : valeurs nulles détectées dans '{col}'.")

    counts = df["predicted_label"].value_counts().to_dict()
    print(f"Contrôle qualité Silver réussi (s3a://{full_path}/) : {row_count} messages ({counts}).")
    return row_count


with DAG(
    dag_id="il15_spam_batch_orchestration",
    default_args=default_args,
    description="Orchestration Lakehouse (MinIO + Spark + Hudi) : Qualité Silver -> Gold SQL -> Réentraînement MLlib",
    schedule_interval="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    tags=["bigdata", "il15", "spam", "lakehouse"],
) as dag:

    t1_check_silver = PythonOperator(
        task_id="check_silver_quality",
        python_callable=check_silver_quality,
    )

    t2_gold_aggregation = BashOperator(
        task_id="run_gold_aggregation",
        bash_command=f"{SPARK_SUBMIT_CMD}/opt/spark-apps/batch_gold_aggregation.py",
    )

    t3_retrain_ml = BashOperator(
        task_id="retrain_ml_model",
        bash_command=f"{SPARK_SUBMIT_CMD}/opt/spark-apps/train_model.py",
    )

    t1_check_silver >> t2_gold_aggregation >> t3_retrain_ml
