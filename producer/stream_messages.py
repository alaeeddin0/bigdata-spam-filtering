import csv
import json
import os
import random
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone

from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
TOPIC = os.getenv("KAFKA_TOPIC", "raw_messages")
RATE = float(os.getenv("MSG_PER_SEC", "10"))
DATASET = os.getenv("DATASET_PATH", "data/SMSSpamCollection")
LOOP_FOREVER = os.getenv("LOOP_FOREVER", "true").lower() == "true"
SPREAD_DAYS = int(os.getenv("TS_SPREAD_DAYS", "0"))

_rng = random.Random(42)


def make_phone(rng):
    return f"+212{rng.choice(['6', '7'])}{rng.randint(0, 99999999):08d}"


SPAMMERS = [make_phone(_rng) for _ in range(15)]
NORMAL_SENDERS = [make_phone(_rng) for _ in range(300)]


def load_dataset(path):
    rows = []
    with open(path, encoding="latin-1", newline="") as f:
        if path.endswith(".csv"):
            reader = csv.reader(f)
            next(reader)
            pairs = (r[:2] for r in reader)
        else:
            pairs = (line.rstrip("\n").split("\t", 1) for line in f)
        for pair in pairs:
            if len(pair) == 2 and pair[0] in ("spam", "ham") and pair[1].strip():
                rows.append((pair[0], pair[1].strip()))
    return rows


def pick_sender(label):
    if label == "spam" and random.random() < 0.7:
        return random.choice(SPAMMERS)
    return random.choice(NORMAL_SENDERS)


def make_timestamp():
    ts = datetime.now(timezone.utc)
    if SPREAD_DAYS > 0:
        ts -= timedelta(seconds=random.randint(0, SPREAD_DAYS * 86400))
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(retries=30, delay=5):
    for i in range(1, retries + 1):
        try:
            return KafkaProducer(
                bootstrap_servers=BOOTSTRAP,
                value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8"),
                acks="all",
                linger_ms=20,
            )
        except NoBrokersAvailable:
            print(f"[retry {i}/{retries}] Kafka pas prêt, nouvelle tentative dans {delay}s...")
            time.sleep(delay)
    print("Impossible de se connecter à Kafka.")
    sys.exit(1)


def main():
    rows = load_dataset(DATASET)
    print(f"{len(rows)} messages chargés depuis {DATASET}")
    producer = connect()
    print(f"Connecté à {BOOTSTRAP} -> topic '{TOPIC}' à {RATE} msg/s")

    sent = 0
    try:
        while True:
            random.shuffle(rows)
            for label, text in rows:
                sender = pick_sender(label)
                msg = {
                    "message_id": f"msg_{uuid.uuid4().hex[:12]}",
                    "sender": sender,
                    "content": text,
                    "timestamp": make_timestamp(),
                    "true_label": label,
                }
                producer.send(TOPIC, key=sender, value=msg)
                sent += 1
                if sent % 100 == 0:
                    print(f"{sent} messages envoyés")
                time.sleep(1.0 / RATE)
            if not LOOP_FOREVER:
                break
    except KeyboardInterrupt:
        print("Arrêt demandé.")
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    main()