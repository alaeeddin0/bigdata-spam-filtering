# Data Lake and Lakehouse: handover (branch `feat/hudi-houssam`)

The branch starts from `feat/spark+ML`.

## Run

```bash
docker compose -f docker-compose.dev.yml up -d --build spark-master spark-worker kafka
docker compose -f docker-compose.dev.yml exec kafka kafka-topics --bootstrap-server kafka:29092 --create --if-not-exists --topic raw_messages --partitions 3 --replication-factor 1
docker compose -f docker-compose.dev.yml exec spark-master //opt/spark/bin/spark-submit //opt/spark-apps/train_model.py
docker compose -f docker-compose.dev.yml exec spark-master //opt/spark/bin/spark-submit //opt/spark-apps/streaming_classifier.py
```

In a second terminal:

```bash
docker compose -f docker-compose.dev.yml exec -T kafka kafka-console-producer --bootstrap-server kafka:29092 --topic raw_messages < spark/data/test_messages.jsonl
docker compose -f docker-compose.dev.yml exec spark-master //opt/spark/bin/spark-submit //opt/spark-apps/batch_gold_aggregation.py
```

Train the model before starting the streaming job. Upsert demo: `spark/demo_upsert.py`.

| Service | Address |
|---|---|
| MinIO console | http://localhost:9001 (minioadmin / minioadmin) |
| Spark UI | http://localhost:8081 |

## Data (bucket `lakehouse`)

| Path | Format | Columns |
|---|---|---|
| `bronze/messages/` | JSON | message_id, sender, content, timestamp, true_label |
| `silver/messages_hudi/` | Hudi, key `message_id` | message_id, sender, content, clean_text, timestamp, true_label, predicted_label |
| `gold/daily_stats_hudi/` | Hudi, key `stat_date` | stat_date, total_messages, spam_count, ham_count, spam_rate, updated_at |
| `gold/top_senders_hudi/` | Hudi, key `sender` | sender, spam_count, updated_at |
| `models/spam_classifier/` | Spark MLlib | |
| `models/metrics/` | JSON | accuracy, precision_spam, recall_spam, f1_spam |

## Changes that affect the team

- MinIO uses `cgr.dev/chainguard/minio`, because `minio/minio` is no longer on Docker Hub.
- `jars-init` downloads the connector JARs automatically.
- Spark UI moved to port 8081.
- Write to Hudi through `spark/hudi_utils.py`.

## To do together

- Dashboard (Alaa): read the Gold Hudi tables. Do not use `pandas.read_parquet` on a Hudi folder, because it also contains old file versions. We need to choose how to read them.
- Dashboard (Alaa): the date column is `stat_date`, not `date`.
- Airflow (Alaa): run `batch_gold_aggregation.py` on `spark-master`, and use a port that is free (8080 is often taken).
- Compose (all): merge the three compose files into one and add the producer.
- Model (Ayoub, Alaa): keep one model, Spark MLlib.
- Final check (all): start from an empty clone with no existing volumes.
