import json
import os
import re
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ---------- Palette & Configuration ----------
VERT = "#2EC4B6"
ROUGE = "#FF6B6B"
BLEU = "#4C8DFF"
VIOLET = "#9B5DE5"
AMBRE = "#F4A261"
GRIS = "#8A94A6"
FOND_CARTE = "#1E2230"
ECHELLE_RISQUE = [[0, VERT], [0.5, AMBRE], [1, ROUGE]]

st.set_page_config(page_title="IL-15 | Monitoring Anti-Spam", page_icon="🛡️", layout="wide")

st.markdown(f"""
<style>
.block-container {{padding-top: 1.5rem; padding-bottom: 2rem;}}
.titre {{font-size: 2.1rem; font-weight: 700; margin-bottom: 0;}}
.sous-titre {{color: {GRIS}; margin-top: .2rem; margin-bottom: 1.2rem;}}
.carte {{background: {FOND_CARTE}; border-radius: 14px; padding: 18px 20px;
         border-left: 5px solid var(--accent); height: 100%;}}
.carte .label {{color: {GRIS}; font-size: .82rem; text-transform: uppercase; letter-spacing: .06em;}}
.carte .valeur {{font-size: 1.95rem; font-weight: 700; margin-top: 4px;}}
.carte .detail {{color: {GRIS}; font-size: .84rem; margin-top: 2px;}}
.section {{font-size: 1.12rem; font-weight: 600; margin: 1.1rem 0 .4rem;}}
</style>
""", unsafe_allow_html=True)

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "lakehouse")

SILVER_PATH = os.getenv("SILVER_PATH", "silver/messages_hudi").strip("/")
GOLD_DAILY_PATH = os.getenv("GOLD_DAILY_PATH", "gold/daily_stats_hudi").strip("/")
GOLD_SENDERS_PATH = os.getenv("GOLD_SENDERS_PATH", "gold/top_senders_hudi").strip("/")
METRICS_PATH = os.getenv("METRICS_PATH", "models/metrics").strip("/")

_HUDI_FILE_RE = re.compile(r"^(.+)_([^_]+)_(\d{14,})\.parquet$")


# ---------- Accès MinIO S3 & Apache Hudi ----------
def get_s3_fs():
    import s3fs
    return s3fs.S3FileSystem(
        key=MINIO_ACCESS_KEY,
        secret=MINIO_SECRET_KEY,
        client_kwargs={"endpoint_url": MINIO_ENDPOINT},
        use_listings_cache=False,
        skip_instance_cache=True,
    )


def _select_active_hudi_files(all_files):
    """Sélectionne uniquement la dernière version Parquet par fileId Hudi (hors .hoodie/)."""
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


def table_exists(rel_path):
    fs = get_s3_fs()
    full_path = f"{MINIO_BUCKET}/{rel_path.strip('/')}"
    if not fs.exists(full_path):
        return False
    files = fs.find(full_path)
    if any(f.endswith(".json") and not os.path.basename(f).startswith(".") for f in files):
        return True
    return len(_select_active_hudi_files(files)) > 0


@st.cache_data(ttl=30)
def read_hudi_table(rel_path):
    """Lit le dernier snapshot d'une table Hudi Copy-On-Write sur MinIO."""
    fs = get_s3_fs()
    full_path = f"{MINIO_BUCKET}/{rel_path.strip('/')}"
    if not fs.exists(full_path):
        raise FileNotFoundError(f"Chemin MinIO introuvable : s3a://{full_path}/")

    parquet_files = _select_active_hudi_files(fs.find(full_path))
    if not parquet_files:
        raise FileNotFoundError(f"Aucun fichier Parquet actif dans s3a://{full_path}/")

    frames = []
    for pfile in parquet_files:
        with fs.open(pfile, "rb") as f:
            frames.append(pd.read_parquet(f))

    df = pd.concat(frames, ignore_index=True)
    if "_hoodie_record_key" in df.columns and "_hoodie_commit_time" in df.columns:
        df = df.sort_values("_hoodie_commit_time", ascending=True).drop_duplicates(
            subset=["_hoodie_record_key"], keep="last"
        )
    hoodie_cols = [c for c in df.columns if c.startswith("_hoodie_")]
    if hoodie_cols:
        df = df.drop(columns=hoodie_cols)
    return df.reset_index(drop=True)


@st.cache_data(ttl=30)
def read_spark_metrics(rel_path=METRICS_PATH):
    """Lit les métriques JSON exportées par spark/train_model.py."""
    fs = get_s3_fs()
    full_path = f"{MINIO_BUCKET}/{rel_path.strip('/')}"
    if not fs.exists(full_path):
        return None
    json_files = [
        f for f in fs.find(full_path)
        if f.endswith(".json") and not os.path.basename(f).startswith(".")
    ]
    if not json_files:
        return None
    with fs.open(json_files[0], "r") as f:
        line = f.readline().strip()
        return json.loads(line) if line else None


# ---------- Helpers d'affichage ----------
def nombre(x, decimales=0):
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",")


def mise_en_page(fig, hauteur=340):
    fig.update_layout(
        height=hauteur,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
        legend=dict(orientation="h", y=-0.18),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(138,148,166,0.15)")
    return fig


def carte(label, valeur, detail, accent):
    st.markdown(
        f'<div class="carte" style="--accent:{accent}"><div class="label">{label}</div>'
        f'<div class="valeur">{valeur}</div><div class="detail">{detail}</div></div>',
        unsafe_allow_html=True,
    )


# ---------- Barre latérale ----------
with st.sidebar:
    st.header("⚙️ Contrôles & Alertes")
    alert_threshold = st.slider("Seuil critique de spam (%)", min_value=10, max_value=80, value=35, step=5)
    if st.button("🔄 Actualiser les données", use_container_width=True, type="primary"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("**Architecture Data Lakehouse (IL-15)**")
    st.markdown(
        "🥉 **Bronze :** `bronze/messages/` (JSON Kafka)  \n"
        "🥈 **Silver :** `silver/messages_hudi/` (Hudi + MLlib)  \n"
        "🥇 **Gold :** `gold/daily_stats_hudi/` & `top_senders_hudi/`  \n"
        "🤖 **Modèle :** `models/spam_classifier/` (Spark MLlib)"
    )
    st.divider()
    st.caption(f"MinIO : `{MINIO_ENDPOINT}`  \nBucket : `{MINIO_BUCKET}`")


# ---------- En-tête ----------
st.markdown('<p class="titre">🛡️ Monitoring — Filtrage de Spam à Grande Échelle</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sous-titre">Data Lakehouse MinIO + Apache Hudi · Spark Streaming & SQL · Orchestration Airflow</p>',
    unsafe_allow_html=True,
)

if not table_exists(GOLD_DAILY_PATH):
    st.warning(
        "⚠️ Aucune table Gold trouvée dans MinIO (`gold/daily_stats_hudi/`). "
        "Assurez-vous que le streaming Spark écrit dans Silver puis déclenchez le DAG `il15_spam_batch_orchestration` dans Airflow."
    )
    st.stop()

df_daily = read_hudi_table(GOLD_DAILY_PATH).sort_values("stat_date")
df_suspects = (
    read_hudi_table(GOLD_SENDERS_PATH).sort_values("spam_count", ascending=False)
    if table_exists(GOLD_SENDERS_PATH)
    else pd.DataFrame(columns=["sender", "spam_count", "updated_at"])
)
metrics = read_spark_metrics() or {}

total_msg = int(df_daily["total_messages"].sum())
total_spam = int(df_daily["spam_count"].sum())
total_ham = int(df_daily["ham_count"].sum())
global_rate = round((total_spam / total_msg) * 100, 1) if total_msg > 0 else 0.0

acc_pct = round(float(metrics.get("accuracy", 0.0)) * 100, 1)
prec_pct = round(float(metrics.get("precision_spam", 0.0)) * 100, 1)
rec_pct = round(float(metrics.get("recall_spam", 0.0)) * 100, 1)
f1_pct = round(float(metrics.get("f1_spam", 0.0)) * 100, 1)
last_updated = str(df_daily["updated_at"].max()) if "updated_at" in df_daily.columns else "N/A"

# ---------- Bannière d'alerte dynamique ----------
latest_day = df_daily.iloc[-1]
latest_rate = float(latest_day["spam_rate"])
latest_date = str(latest_day["stat_date"])

if latest_rate >= alert_threshold:
    st.error(
        f"🚨 **ALERTE PIC DE SPAM ({latest_date}) :** Taux journalier à **{nombre(latest_rate, 1)} %** "
        f"(supérieur au seuil critique de {alert_threshold} %)."
    )
else:
    st.success(
        f"✅ **Trafic sous contrôle ({latest_date}) :** Taux journalier à **{nombre(latest_rate, 1)} %** "
        f"(inférieur au seuil critique de {alert_threshold} %)."
    )

# ---------- 4 Cartes KPI ----------
c1, c2, c3, c4 = st.columns(4)
with c1:
    carte("Messages Analysés", nombre(total_msg), f"sur {len(df_daily)} jours · MAJ : {last_updated[:19]}", BLEU)
with c2:
    carte("Spams Détectés", nombre(total_spam), f"{nombre(global_rate, 1)} % du volume total", ROUGE)
with c3:
    carte("Messages Légitimes", nombre(total_ham), f"{nombre(100 - global_rate, 1)} % du volume sain", VERT)
with c4:
    carte(
        "Score F1 (Spark MLlib)",
        f"{nombre(f1_pct, 1)} %" if metrics else "N/A",
        f"Précision : {nombre(prec_pct, 1)} % · Rappel : {nombre(rec_pct, 1)} %",
        VIOLET,
    )

st.write("")
onglet1, onglet2, onglet3 = st.tabs(["📊 Vue d'ensemble Gold", "🤖 Modèle Spark MLlib", "🗂️ Explorateur Lakehouse"])

# ======================= ONGLET 1 : VUE D'ENSEMBLE GOLD =======================
with onglet1:
    g, m, d = st.columns([1, 1, 1.2])

    with g:
        st.markdown('<p class="section">Taux de spam global</p>', unsafe_allow_html=True)
        jauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=global_rate,
            number={"suffix": " %", "font": {"size": 40}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": ROUGE if global_rate >= alert_threshold else VERT, "thickness": 0.3},
                "steps": [
                    {"range": [0, 25], "color": "rgba(46,196,182,0.22)"},
                    {"range": [25, 45], "color": "rgba(244,162,97,0.22)"},
                    {"range": [45, 100], "color": "rgba(255,107,107,0.22)"},
                ],
                "threshold": {"line": {"color": AMBRE, "width": 3}, "thickness": 0.75, "value": alert_threshold},
                "borderwidth": 0,
            },
        ))
        st.plotly_chart(mise_en_page(jauge, 290), use_container_width=True)

    with m:
        st.markdown('<p class="section">Répartition du trafic</p>', unsafe_allow_html=True)
        donut = go.Figure(go.Pie(
            labels=["Légitimes (Ham)", "Spams bloqués"],
            values=[total_ham, total_spam],
            hole=0.65,
            marker=dict(colors=[VERT, ROUGE]),
            textinfo="percent",
            sort=False,
        ))
        donut.add_annotation(text=f"<b>{nombre(total_msg)}</b><br>messages", showarrow=False, font=dict(size=17))
        st.plotly_chart(mise_en_page(donut, 290), use_container_width=True)

    with d:
        st.markdown('<p class="section">Part des top expéditeurs suspects</p>', unsafe_allow_html=True)
        if not df_suspects.empty:
            top5 = df_suspects.head(5)
            donut_senders = go.Figure(go.Pie(
                labels=top5["sender"],
                values=top5["spam_count"],
                hole=0.55,
                marker=dict(colors=[ROUGE, AMBRE, VIOLET, BLEU, VERT]),
                textinfo="percent",
            ))
            st.plotly_chart(mise_en_page(donut_senders, 290), use_container_width=True)
        else:
            st.info("Aucun expéditeur suspect détecté pour le moment.")

    st.markdown('<p class="section">Évolution quotidienne : Volume de messages & Taux de spam (%)</p>', unsafe_allow_html=True)
    combo = make_subplots(specs=[[{"secondary_y": True}]])
    combo.add_trace(
        go.Bar(x=df_daily["stat_date"], y=df_daily["ham_count"], name="Légitimes", marker=dict(color=VERT, opacity=0.85)),
        secondary_y=False,
    )
    combo.add_trace(
        go.Bar(x=df_daily["stat_date"], y=df_daily["spam_count"], name="Spams", marker=dict(color=ROUGE, opacity=0.9)),
        secondary_y=False,
    )
    combo.add_trace(
        go.Scatter(
            x=df_daily["stat_date"],
            y=df_daily["spam_rate"],
            name="Taux de spam (%)",
            mode="lines+markers+text",
            line=dict(color=AMBRE, width=3),
            marker=dict(size=9),
            text=[f"{nombre(v, 1)} %" for v in df_daily["spam_rate"]],
            textposition="top center",
        ),
        secondary_y=True,
    )
    combo.update_layout(barmode="stack")
    combo.update_yaxes(title_text="Nombre de messages", secondary_y=False)
    combo.update_yaxes(title_text="Taux de spam (%)", range=[0, 100], secondary_y=True, showgrid=False)
    st.plotly_chart(mise_en_page(combo, 370), use_container_width=True)

    col_g, col_d = st.columns(2)
    with col_g:
        st.markdown('<p class="section">Top 10 expéditeurs suspects</p>', unsafe_allow_html=True)
        if not df_suspects.empty:
            s_sorted = df_suspects.head(10).sort_values("spam_count", ascending=True)
            fig_horiz = go.Figure(go.Bar(
                x=s_sorted["spam_count"],
                y=s_sorted["sender"],
                orientation="h",
                text=s_sorted["spam_count"],
                textposition="outside",
                marker=dict(color=s_sorted["spam_count"], colorscale=[[0, AMBRE], [1, ROUGE]]),
            ))
            fig_horiz.update_xaxes(title="Spams envoyés", range=[0, max(1, int(s_sorted["spam_count"].max())) * 1.18])
            st.plotly_chart(mise_en_page(fig_horiz, 350), use_container_width=True)
        else:
            st.info("Aucun expéditeur suspect enregistré.")

    with col_d:
        st.markdown('<p class="section">Taux de spam journalier vs Seuil critique</p>', unsafe_allow_html=True)
        fig_rate = go.Figure(go.Bar(
            x=df_daily["stat_date"],
            y=df_daily["spam_rate"],
            text=[f"{nombre(v, 1)} %" for v in df_daily["spam_rate"]],
            textposition="outside",
            marker=dict(color=df_daily["spam_rate"], colorscale=ECHELLE_RISQUE, cmin=0, cmax=80),
        ))
        fig_rate.add_hline(
            y=alert_threshold,
            line_dash="dot",
            line_color=AMBRE,
            annotation_text=f"Seuil alerte ({alert_threshold} %)",
            annotation_position="top left",
        )
        fig_rate.update_yaxes(range=[0, 100], title="Taux de spam (%)")
        st.plotly_chart(mise_en_page(fig_rate, 350), use_container_width=True)

# ======================= ONGLET 2 : MODÈLE SPARK MLLIB =======================
with onglet2:
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            carte("Accuracy", f"{nombre(acc_pct, 2)} %", "Évaluation globale (Spark MLlib)", BLEU)
        with m2:
            carte("Précision (Spam)", f"{nombre(prec_pct, 2)} %", "Fiabilité des alertes spam", VERT)
        with m3:
            carte("Rappel (Spam)", f"{nombre(rec_pct, 2)} %", "Part des spams capturés", AMBRE)
        with m4:
            carte("F1-Score (Spam)", f"{nombre(f1_pct, 2)} %", "Pipeline TF-IDF + RegLog", VIOLET)

        st.markdown('<p class="section">Synthèse des métriques Spark MLlib</p>', unsafe_allow_html=True)
        fig_m = go.Figure(go.Bar(
            x=["Accuracy", "Précision (Spam)", "Rappel (Spam)", "F1-Score (Spam)"],
            y=[acc_pct, prec_pct, rec_pct, f1_pct],
            text=[f"{nombre(v, 2)} %" for v in (acc_pct, prec_pct, rec_pct, f1_pct)],
            textposition="outside",
            marker=dict(color=[BLEU, VERT, AMBRE, VIOLET]),
        ))
        fig_m.update_yaxes(range=[0, 110], title="Score (%)")
        st.plotly_chart(mise_en_page(fig_m, 330), use_container_width=True)
    else:
        st.info("⏳ Métriques Spark MLlib introuvables dans `models/metrics/`. Lancez `train_model.py` ou le DAG Airflow.")

    if table_exists(SILVER_PATH):
        df_silver = read_hudi_table(SILVER_PATH)
        if {"true_label", "predicted_label"}.issubset(df_silver.columns):
            st.markdown('<p class="section">Matrice de confusion temps réel (Zone Silver)</p>', unsafe_allow_html=True)
            cm = pd.crosstab(df_silver["true_label"], df_silver["predicted_label"], rownames=["Réel"], colnames=["Prédit"])
            st.dataframe(cm, use_container_width=True)

# ======================= ONGLET 3 : EXPLORATEUR LAKEHOUSE =======================
with onglet3:
    tables = {
        "gold/daily_stats_hudi": df_daily,
        "gold/top_senders_hudi": df_suspects,
    }
    if table_exists(SILVER_PATH):
        tables["silver/messages_hudi (500 derniers)"] = read_hudi_table(SILVER_PATH).tail(500)

    nom = st.selectbox("Sélectionner une table Hudi sur MinIO", list(tables))
    st.dataframe(tables[nom], use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Télécharger cette table en CSV",
        tables[nom].to_csv(index=False).encode("utf-8"),
        file_name=f"{nom.split('/')[-1].split(' ')[0]}.csv",
        mime="text/csv",
    )
