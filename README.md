# Filtrage de spam Big Data — IL-15

Pipeline de données temps réel et batch pour ingérer des SMS, les classifier (`spam` / `ham`) avec Spark MLlib, les stocker dans un lakehouse MinIO + Apache Hudi, puis les restituer avec Airflow et Streamlit.

## Architecture

```text
Dataset SMS
    │  producer/stream_messages.py
    ▼
Kafka (topic: raw_messages)
    │
    ▼
Spark Structured Streaming ──► Bronze : MinIO /bronze/messages/ (JSON)
    │ nettoyage + modèle MLlib
    ▼
Silver : Hudi /silver/messages_hudi/
    │  DAG Airflow quotidien
    ▼
Gold : Hudi /gold/daily_stats_hudi/ et /gold/top_senders_hudi/
    │
    ▼
Dashboard Streamlit
```

## Composants

| Rôle | Implémentation |
| --- | --- |
| Ingestion | Kafka 3.7.0 (`confluentinc/cp-kafka:7.6.1`) en mode KRaft ; producteur Python avec `kafka-python-ng==2.2.2` |
| Stockage | MinIO, bucket `lakehouse`, zones Bronze / Silver / Gold / Models |
| Lakehouse | Apache Hudi 0.15.0, écritures Silver par `message_id` et Gold par clé métier |
| Traitement | Spark 3.5.3, Structured Streaming et Spark SQL |
| Machine learning | Pipeline MLlib TF-IDF + régression logistique ; métriques accuracy, précision, rappel et F1 |
| Orchestration | Airflow 2.10.3 avec PostgreSQL 15 et `LocalExecutor` |
| Restitution | Streamlit 1.40.0, pandas 2.2.3, s3fs 2024.10.0 et Plotly 5.24.1 |

Les connecteurs Hudi, Kafka et S3A sont téléchargés automatiquement dans `jars/` au premier démarrage.

## Prérequis

- Docker Desktop avec Docker Compose v2.
- Au moins 8 Go de RAM disponibles pour Docker (16 Go recommandés).
- Les ports `9000`, `9001`, `9092`, `7077`, `8081`, `8082` et `8501` libres.

## Démarrage

Depuis la racine du projet :

```powershell
docker compose up --build -d
docker compose ps
```

Le premier démarrage télécharge les images Docker et les JARs Maven. Le scénario est ensuite démarré automatiquement : création du bucket et du topic, entraînement initial, producteur Kafka et job Spark Streaming.

Interfaces locales :

| Interface | Adresse | Identifiants |
| --- | --- | --- |
| Console MinIO | [http://localhost:9001](http://localhost:9001) | `minioadmin` / `minioadmin` |
| API MinIO | [http://localhost:9000](http://localhost:9000) | — |
| Spark Master | [http://localhost:8081](http://localhost:8081) | — |
| Airflow | [http://localhost:8082](http://localhost:8082) | `admin` / `admin` |
| Dashboard | [http://localhost:8501](http://localhost:8501) | — |

Le dashboard affiche des données après l'écriture de messages dans Silver et l'exécution du DAG Airflow `il15_spam_batch_orchestration`. Celui-ci est planifié chaque jour et peut aussi être lancé manuellement depuis Airflow.

Pour consulter l'état et les journaux :

```powershell
docker compose ps
docker compose logs -f spark-streaming
docker compose logs -f producer
```

Pour arrêter les services sans supprimer les données :

```powershell
docker compose down
```

Pour repartir entièrement de zéro (suppression des données MinIO et Airflow) :

```powershell
docker compose down -v
docker compose up --build -d
```

## Contrats de données

### Message Kafka

Topic : `raw_messages`

```json
{
  "message_id": "msg_00124",
  "sender": "+212600000000",
  "content": "Félicitations ! Vous avez gagné un iPhone, cliquez ici...",
  "timestamp": "2026-11-15T18:30:00Z",
  "true_label": "spam"
}
```

### Zones MinIO

| Zone / chemin | Format | Contenu |
| --- | --- | --- |
| `bronze/messages/` | JSON | Messages bruts reçus de Kafka |
| `silver/messages_hudi/` | Hudi | Messages nettoyés et classifiés |
| `gold/daily_stats_hudi/` | Hudi | Volumes et taux de spam quotidiens |
| `gold/top_senders_hudi/` | Hudi | Top 10 des expéditeurs de spam |
| `models/spam_classifier/` | Spark MLlib | Modèle entraîné |
| `models/metrics/` | JSON | Métriques du modèle |

## Organisation du dépôt

```text
producer/       Producteur Kafka et jeu de données SMS
spark/          Entraînement MLlib, streaming, agrégations Gold et utilitaires Hudi
airflow/dags/   DAG de contrôle Silver → Gold → réentraînement
dashboard/      Application Streamlit
jars/           Connecteurs téléchargés au démarrage
docs/           Notes techniques sur le data lake
```

## Vérifications fonctionnelles

1. Vérifier dans les journaux du producteur que des messages sont envoyés vers `raw_messages`.
2. Vérifier dans MinIO que `bronze/messages/` puis `silver/messages_hudi/` contiennent des fichiers.
3. Lancer manuellement le DAG `il15_spam_batch_orchestration` dans Airflow et vérifier les trois tâches : `check_silver_quality`, `run_gold_aggregation`, `retrain_ml_model`.
4. Ouvrir le dashboard et contrôler les KPI, l'évolution quotidienne et les expéditeurs suspects.
5. Pour démontrer un upsert Hudi, exécuter `spark/demo_upsert.py` via `spark-submit` dans le conteneur Spark.

## Écart connu avec la roadmap

Le projet met en œuvre l'architecture et les versions Kafka, Spark, Hudi, Airflow et dashboard prévues. L'image MinIO est cependant `cgr.dev/chainguard/minio:latest` plutôt que l'image/version figée dans la roadmap (`minio/minio:RELEASE.2024-10-13T13-34-11Z`). Pour une conformité stricte et une démonstration reproductible, il est recommandé de figer également cette image à une version validée.
