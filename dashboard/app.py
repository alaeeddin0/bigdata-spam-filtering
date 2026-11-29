import os
import json
import random
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IL-15 | Monitoring Anti-Spam", page_icon="🛡️", layout="wide")

STORAGE_TYPE = os.getenv("STORAGE_TYPE", "local")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "lakehouse")
LOCAL_BASE = "/app/data"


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


def read_json(rel_path):
    if STORAGE_TYPE == "minio":
        with get_s3_fs().open(f"{MINIO_BUCKET}/{rel_path}", "r") as f:
            return json.load(f)
    with open(f"{LOCAL_BASE}/{rel_path}", "r") as f:
        return json.load(f)


def get_model_version(rel_path):
    if STORAGE_TYPE == "minio":
        info = get_s3_fs().info(f"{MINIO_BUCKET}/{rel_path}")
        return str(info.get("LastModified", info.get("ETag", "v1")))
    return os.path.getmtime(f"{LOCAL_BASE}/{rel_path}")


@st.cache_resource
def load_spam_model(rel_path, version_key):
    if STORAGE_TYPE == "minio":
        with get_s3_fs().open(f"{MINIO_BUCKET}/{rel_path}", "rb") as f:
            return joblib.load(f)
    return joblib.load(f"{LOCAL_BASE}/{rel_path}")


# --- BARRE LATÉRALE : SIMULATEUR EN DIRECT ---
with st.sidebar:
    st.header("🧪 Testeur Anti-Spam en Direct")
    st.caption(f"Source de données : **{STORAGE_TYPE.upper()}**")

    if file_exists("gold/spam_model.joblib"):
        model = load_spam_model("gold/spam_model.joblib", get_model_version("gold/spam_model.joblib"))

        if "user_msg_input" not in st.session_state:
            st.session_state["user_msg_input"] = ""

        st.markdown("**Exemples rapides :**")
        col_ex1, col_ex2 = st.columns(2)
        if col_ex1.button("📩 Test Spam", use_container_width=True):
            st.session_state["user_msg_input"] = random.choice([
                "URGENT : Félicitations, vous avez gagné un crédit gratuit ! Cliquez ici.",
                "Alerte sécurité : votre compte bancaire est bloqué, confirmez vos identifiants.",
                "Offre exclusive : 1000€ offerts immédiatement, répondez OUI par SMS."
            ])
        if col_ex2.button("💼 Test Légitime", use_container_width=True):
            st.session_state["user_msg_input"] = random.choice([
                "Bonjour, la réunion de projet est confirmée demain matin en salle TP.",
                "Peux-tu m'envoyer ton code sur GitHub avant ce soir ?",
                "Votre commande a bien été expédiée, livraison prévue sous 48 heures."
            ])

        user_msg = st.text_area(
            "Saisissez un SMS ou e-mail à analyser :",
            key="user_msg_input",
            height=130,
            placeholder="Écrivez un message ici..."
        )

        if st.button("🔍 Analyser le message", type="primary", use_container_width=True):
            if user_msg.strip():
                prediction = model.predict([user_msg])[0]
                proba = model.predict_proba([user_msg])[0]
                spam_prob = round(proba[1] * 100, 1)
                ham_prob = round(proba[0] * 100, 1)

                if prediction == 1:
                    st.error(f"🚨 **SPAM DÉTECTÉ** (Confiance : {spam_prob} %)")
                else:
                    st.success(f"✅ **MESSAGE LÉGITIME** (Confiance : {ham_prob} %)")

                tfidf = model.named_steps["tfidf"]
                clf = model.named_steps["clf"]
                vec = tfidf.transform([user_msg]).toarray()[0]
                feature_names = tfidf.get_feature_names_out()
                scores = vec * clf.coef_[0]

                spam_words = [
                    feature_names[i] for i in np.argsort(scores)[::-1]
                    if scores[i] > 0
                ][:4]

                if spam_words:
                    st.info(f"🔎 **Mots-clés à risque repérés :** {', '.join(spam_words)}")
            else:
                st.warning("Veuillez saisir un texte avant d'analyser.")
    else:
        st.info("⏳ Modèle non disponible. Déclenchez le DAG Airflow pour générer `spam_model.joblib`.")

    st.divider()
    st.subheader("⚙️ Paramètres d'Alerte")
    alert_threshold = st.slider("Seuil critique de spam (%)", min_value=10, max_value=80, value=35, step=5)

# --- CORPS PRINCIPAL DU DASHBOARD ---
st.title("🛡️ Tableau de Bord — Filtrage de Spam à Grande Échelle (IL-15)")

if not file_exists("gold/daily_spam_stats.parquet"):
    st.warning("⚠️ Aucune donnée trouvée dans la Zone Gold. Lancez d'abord le DAG dans Airflow !")
    st.stop()

df_daily = read_parquet("gold/daily_spam_stats.parquet").sort_values("date")
df_suspects = read_parquet("gold/top_suspect_senders.parquet")
metrics = read_json("gold/model_metrics.json")

# --- SYSTÈME D'ALERTE AUTOMATIQUE ---
latest_day = df_daily.iloc[-1]
latest_rate = latest_day["spam_rate"]
latest_date = latest_day["date"]

if latest_rate >= alert_threshold:
    st.error(
        f"🚨 **ALERTE PIC DE SPAM DÉTECTÉ ({latest_date}) :** Le taux de spam a atteint **{latest_rate} %** "
        f"(au-dessus du seuil critique de {alert_threshold} %). Vérifiez les expéditeurs suspects."
    )
else:
    st.success(
        f"✅ **Trafic normal ({latest_date}) :** Taux de spam à **{latest_rate} %** "
        f"(sous le seuil d'alerte de {alert_threshold} %)."
    )

# --- ONGLETS DE NAVIGATION ---
tab1, tab2 = st.tabs(["📊 Supervision & Alertes", "🧠 Explicabilité & Suivi IA"])

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    total_msg = int(df_daily["total_messages"].sum())
    total_spam = int(df_daily["spam_count"].sum())
    global_rate = round((total_spam / total_msg) * 100, 1) if total_msg > 0 else 0

    col1.metric("Messages Analysés", f"{total_msg:,}")
    col2.metric("Spams Bloqués", f"{total_spam:,}")
    col3.metric("Taux de Spam Global", f"{global_rate} %")
    col4.metric("Précision Modèle ML", f"{metrics['precision']} %", f"Rappel : {metrics['recall']} %")

    st.divider()

    left, right = st.columns([2, 1])

    with left:
        st.subheader("📈 Évolution quotidienne : Spams vs Messages Légitimes")
        chart_data = df_daily.set_index("date")[["spam_count", "ham_count"]]
        st.bar_chart(chart_data)

    with right:
        st.subheader("🚨 Top Expéditeurs Suspects")
        st.dataframe(df_suspects, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("🔍 Quels mots déclenchent le filtre anti-spam ?")
    st.caption("Poids appris par le modèle TF-IDF + Régression Logistique dans la Zone Gold.")

    if file_exists("gold/spam_model.joblib"):
        model = load_spam_model("gold/spam_model.joblib", get_model_version("gold/spam_model.joblib"))
        feature_names = model.named_steps["tfidf"].get_feature_names_out()
        coefs = model.named_steps["clf"].coef_[0]

        top_spam_idx = np.argsort(coefs)[::-1][:10]
        top_ham_idx = np.argsort(coefs)[:10]

        col_w1, col_w2 = st.columns(2)
        with col_w1:
            st.markdown("**🚨 Top 10 mots indicateurs de SPAM**")
            df_spam_words = pd.DataFrame({
                "Mot-clé": feature_names[top_spam_idx],
                "Poids (Score Spam)": np.round(coefs[top_spam_idx], 3)
            })
            st.dataframe(df_spam_words, use_container_width=True, hide_index=True)

        with col_w2:
            st.markdown("**✅ Top 10 mots indicateurs de MESSAGE LÉGITIME**")
            df_ham_words = pd.DataFrame({
                "Mot-clé": feature_names[top_ham_idx],
                "Poids (Score Légitime)": np.round(np.abs(coefs[top_ham_idx]), 3)
            })
            st.dataframe(df_ham_words, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📉 Historique des réentraînements orchestrés par Airflow")
    if file_exists("gold/model_history.parquet"):
        df_hist = read_parquet("gold/model_history.parquet")
        st.line_chart(df_hist.set_index("run_timestamp")[["accuracy", "precision", "recall"]])
        st.dataframe(df_hist, use_container_width=True, hide_index=True)