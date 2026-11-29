from datetime import datetime, timedelta
import os
import pandas as pd
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator

STORAGE_TYPE = os.getenv("STORAGE_TYPE", "local")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "lakehouse")
LOCAL_SILVER_PATH = "/opt/airflow/data/silver/messages_clean.parquet"
S3_SILVER_PATH = f"{MINIO_BUCKET}/silver/messages_clean.parquet"
MIN_SAMPLES_FOR_ML = 50

default_args = {
    "owner": "alaa",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}


def get_s3_fs():
    import s3fs
    return s3fs.S3FileSystem(
        key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        client_kwargs={"endpoint_url": os.getenv("MINIO_ENDPOINT", "http://minio:9000")},
    )


def check_silver_quality():
    if STORAGE_TYPE == "minio":
        fs = get_s3_fs()
        if not fs.exists(S3_SILVER_PATH):
            raise FileNotFoundError(f"Fichier Silver introuvable sur MinIO : s3://{S3_SILVER_PATH}")
        with fs.open(S3_SILVER_PATH, "rb") as f:
            df = pd.read_parquet(f)
    else:
        if not os.path.exists(LOCAL_SILVER_PATH):
            raise FileNotFoundError(f"Fichier Silver introuvable en local : {LOCAL_SILVER_PATH}")
        df = pd.read_parquet(LOCAL_SILVER_PATH)

    row_count = len(df)
    if row_count == 0:
        raise ValueError("Contrôle qualité échoué : la table Silver est vide.")

    if df["text"].isnull().sum() > 0 or df["is_spam"].isnull().sum() > 0:
        raise ValueError("Contrôle qualité échoué : valeurs nulles détectées dans 'text' ou 'is_spam'.")

    classes = set(df["is_spam"].unique())
    if not {0, 1}.issubset(classes):
        raise ValueError(f"Contrôle qualité échoué : les deux classes (0 et 1) sont requises, trouvé : {classes}")

    print(f"✅ Contrôle qualité réussi ({STORAGE_TYPE.upper()}) : {row_count} lignes valides.")
    return row_count


def decide_ml_retraining(**context):
    row_count = context["ti"].xcom_pull(task_ids="check_silver_quality")
    if row_count and row_count >= MIN_SAMPLES_FOR_ML:
        return "retrain_ml_model"
    return "skip_ml_retraining"


with DAG(
    dag_id="il15_spam_batch_orchestration",
    default_args=default_args,
    description="Pipeline hybride (Local/MinIO) : Qualité Silver -> Agrégats Parallèles -> ML",
    schedule_interval="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    tags=["bigdata", "il15", "spam"],
) as dag:

    t1_quality = PythonOperator(
        task_id="check_silver_quality",
        python_callable=check_silver_quality,
    )

    t2_daily_stats = BashOperator(
        task_id="compute_daily_gold_stats",
        bash_command="python /opt/airflow/spark/batch_gold_and_ml.py daily_stats",
    )

    t2_suspects = BashOperator(
        task_id="compute_suspect_senders",
        bash_command="python /opt/airflow/spark/batch_gold_and_ml.py suspects",
    )

    t3_branch = BranchPythonOperator(
        task_id="decide_ml_retraining",
        python_callable=decide_ml_retraining,
    )

    t4_retrain_ml = BashOperator(
        task_id="retrain_ml_model",
        bash_command="python /opt/airflow/spark/batch_gold_and_ml.py train_ml",
    )

    t4_skip_ml = EmptyOperator(task_id="skip_ml_retraining")

    t5_end = EmptyOperator(
        task_id="pipeline_completed",
        trigger_rule="none_failed_min_one_success",
    )

    t1_quality >> [t2_daily_stats, t2_suspects] >> t3_branch
    t3_branch >> [t4_retrain_ml, t4_skip_ml] >> t5_end