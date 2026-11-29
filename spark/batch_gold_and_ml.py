import os
import sys
import json
from datetime import datetime
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score

STORAGE_TYPE = os.getenv("STORAGE_TYPE", "local")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "lakehouse")
LOCAL_BASE = "/opt/airflow/data"


def get_s3_fs():
    import s3fs
    return s3fs.S3FileSystem(
        key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        client_kwargs={"endpoint_url": os.getenv("MINIO_ENDPOINT", "http://minio:9000")},
    )


def file_exists(rel_path):
    if STORAGE_TYPE == "minio":
        return get_s3_fs().exists(f"{MINIO_BUCKET}/{rel_path}")
    return os.path.exists(f"{LOCAL_BASE}/{rel_path}")


def read_parquet(rel_path):
    if STORAGE_TYPE == "minio":
        with get_s3_fs().open(f"{MINIO_BUCKET}/{rel_path}", "rb") as f:
            return pd.read_parquet(f)
    return pd.read_parquet(f"{LOCAL_BASE}/{rel_path}")


def write_parquet(df, rel_path):
    if STORAGE_TYPE == "minio":
        with get_s3_fs().open(f"{MINIO_BUCKET}/{rel_path}", "wb") as f:
            df.to_parquet(f, index=False)
    else:
        full_path = f"{LOCAL_BASE}/{rel_path}"
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        df.to_parquet(full_path, index=False)


def read_json(rel_path):
    if STORAGE_TYPE == "minio":
        with get_s3_fs().open(f"{MINIO_BUCKET}/{rel_path}", "r") as f:
            return json.load(f)
    with open(f"{LOCAL_BASE}/{rel_path}", "r") as f:
        return json.load(f)


def write_json(data, rel_path):
    if STORAGE_TYPE == "minio":
        with get_s3_fs().open(f"{MINIO_BUCKET}/{rel_path}", "w") as f:
            json.dump(data, f, indent=4)
    else:
        full_path = f"{LOCAL_BASE}/{rel_path}"
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w") as f:
            json.dump(data, f, indent=4)


def save_model(model, rel_path):
    if STORAGE_TYPE == "minio":
        with get_s3_fs().open(f"{MINIO_BUCKET}/{rel_path}", "wb") as f:
            joblib.dump(model, f)
    else:
        full_path = f"{LOCAL_BASE}/{rel_path}"
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        joblib.dump(model, full_path)


def run_daily_stats():
    df = read_parquet("silver/messages_clean.parquet")
    df["date"] = pd.to_datetime(df["timestamp"]).dt.date.astype(str)

    daily_stats = df.groupby("date").agg(
        total_messages=("message_id", "count"),
        spam_count=("is_spam", "sum")
    ).reset_index()
    daily_stats["ham_count"] = daily_stats["total_messages"] - daily_stats["spam_count"]
    daily_stats["spam_rate"] = round((daily_stats["spam_count"] / daily_stats["total_messages"]) * 100, 2)
    write_parquet(daily_stats, "gold/daily_spam_stats.parquet")
    print(f"✅ Table Gold [daily_spam_stats] mise à jour ({STORAGE_TYPE}).")


def run_suspect_senders():
    df = read_parquet("silver/messages_clean.parquet")
    suspects = df[df["is_spam"] == 1].groupby("sender").agg(
        spam_sent=("message_id", "count")
    ).reset_index().sort_values(by="spam_sent", ascending=False)
    write_parquet(suspects, "gold/top_suspect_senders.parquet")
    print(f"✅ Table Gold [top_suspect_senders] mise à jour ({STORAGE_TYPE}).")


def run_train_ml():
    df = read_parquet("silver/messages_clean.parquet")
    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["is_spam"], test_size=0.2, random_state=42)

    spam_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression())
    ])
    spam_pipeline.fit(X_train, y_train)
    y_pred = spam_pipeline.predict(X_test)

    new_f1 = round(f1_score(y_test, y_pred) * 100, 2)
    old_f1 = read_json("gold/model_metrics.json").get("f1_score", 0.0) if file_exists("gold/model_metrics.json") else 0.0

    promoted = new_f1 >= old_f1 or not file_exists("gold/spam_model.joblib")
    status = "Promu (Champion)" if promoted else "Rejeté (Moins performant)"

    metrics = {
        "run_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred) * 100, 2),
        "recall": round(recall_score(y_test, y_pred) * 100, 2),
        "f1_score": new_f1,
        "samples_trained": len(X_train),
        "status": status
    }

    if promoted:
        save_model(spam_pipeline, "gold/spam_model.joblib")
        write_json(metrics, "gold/model_metrics.json")
        print(f"🏆 Nouveau modèle promu en production (F1: {new_f1}% >= {old_f1}%).")
    else:
        print(f"⚠️ Modèle rejeté (F1: {new_f1}% < {old_f1}%). L'ancien modèle est conservé.")

    new_run_df = pd.DataFrame([metrics])
    if file_exists("gold/model_history.parquet"):
        history_df = pd.concat([read_parquet("gold/model_history.parquet"), new_run_df], ignore_index=True)
    else:
        history_df = new_run_df
    write_parquet(history_df, "gold/model_history.parquet")


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "all"
    if task == "daily_stats":
        run_daily_stats()
    elif task == "suspects":
        run_suspect_senders()
    elif task == "train_ml":
        run_train_ml()
    else:
        run_daily_stats()
        run_suspect_senders()
        run_train_ml()