"""Dashboard Streamlit WhatsApp CRM DM — Klasifikasi Intent & Segmentasi K-Means.

Jalankan dari root proyek:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CLASS_DISPLAY,
    CLASS_LABELS,
    FEATURE_DISPLAY,
    FIGURE_DIR,
    PERSONA_DORMANT,
    PERSONA_FRESH,
    PERSONA_META,
    PERSONA_MODERATE,
    PERSONA_ORDER,
    PERSONA_OUTREACH,
    RAW_FEATURES,
    TARGET_ARI,
    TARGET_MACRO_F1,
    TARGET_SALES_RECALL,
    TARGET_SILHOUETTE,
)
from src.intent_model import get_normalized_phrases, infer_text  # noqa: E402

st.set_page_config(
    page_title="WhatsApp CRM DM — K-Means & Intent Segmentation",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1320px; }
.hero {
    background: linear-gradient(135deg, #0f766e 0%, #115e59 55%, #134e4a 100%);
    color: #f8fafc; border-radius: 18px; padding: 1.35rem 1.6rem; margin-bottom: 1.1rem;
    box-shadow: 0 8px 24px rgba(15, 118, 110, 0.18);
}
.hero h1 { color: #ffffff; font-size: 1.65rem; margin: 0 0 0.25rem 0; line-height: 1.2; }
.hero p { margin: 0; color: #ccfbf1; font-size: 0.95rem; }
.kpi-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 0.95rem 1.05rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05); height: 100%;
}
.kpi-label { color: #64748b; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
.kpi-value { color: #0f172a; font-size: 1.85rem; font-weight: 700; margin: 0.15rem 0 0.1rem 0; line-height: 1.1; }
.kpi-target { color: #64748b; font-size: 0.78rem; margin-bottom: 0.45rem; }
.badge { display: inline-block; padding: 0.14rem 0.55rem; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }
.badge-pass { background: #dcfce7; color: #166534; }
.badge-fail { background: #fee2e2; color: #991b1b; }
.badge-warn { background: #fef3c7; color: #92400e; }
.badge-info { background: #dbeafe; color: #1e40af; }
.persona-card {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 14px; padding: 1rem 1.1rem;
    border-left-width: 6px; border-left-style: solid; margin-bottom: 0.75rem;
}
.persona-title { font-weight: 700; font-size: 1.02rem; color: #0f172a; }
.persona-meta { color: #64748b; font-size: 0.82rem; margin: 0.15rem 0 0.5rem 0; }
.persona-action { color: #334155; font-size: 0.9rem; }
.flow-box {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 0.75rem 0.85rem;
    font-size: 0.82rem; color: #334155; min-height: 112px;
}
.flow-title { font-weight: 700; color: #0f766e; font-size: 0.8rem; margin-bottom: 0.25rem; text-transform: uppercase; letter-spacing: 0.02em; }
.small-muted { color: #64748b; font-size: 0.82rem; }
code.norm { background: #f1f5f9; padding: 0.15rem 0.35rem; border-radius: 6px; color: #0f172a; }
.guide-step { background: #ffffff; border: 1px solid #e2e8f0; border-left: 5px solid #0f766e; border-radius: 12px; padding: 0.85rem 1.05rem; margin-bottom: 0.8rem; }
.guide-step h4 { margin: 0 0 0.3rem 0; font-size: 1rem; color: #0f172a; }
.guide-step p, .guide-step li { color: #334155; font-size: 0.9rem; margin-bottom: 0.25rem; }
.script-box { background: #0f172a; color: #e2e8f0; border-radius: 12px; padding: 0.9rem 1.05rem; font-size: 0.9rem; line-height: 1.6; }
.script-box b { color: #5eead4; font-weight: 600; }
.guide-callout { background: #fffbeb; border: 1px solid #fde68a; border-radius: 12px; padding: 0.8rem 1rem; color: #78350f; font-size: 0.9rem; }
.route-pill { display: inline-block; background: #0f172a; color: #5eead4; padding: 0.15rem 0.5rem; border-radius: 6px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }
.qa-q { font-weight: 700; color: #0f172a; margin: 0.55rem 0 0.15rem 0; font-size: 0.92rem; }
.qa-a { color: #334155; font-size: 0.9rem; margin-bottom: 0.35rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

REQUIRED_ARTIFACTS = [
    ARTIFACTS_DIR / "metrics.json",
    ARTIFACTS_DIR / "intent_model.joblib",
    ARTIFACTS_DIR / "segmentation_model.joblib",
    ARTIFACTS_DIR / "cluster_profiles.csv",
    ARTIFACTS_DIR / "contact_segments.csv",
    ARTIFACTS_DIR / "model_comparison.csv",
    ARTIFACTS_DIR / "review_queue.csv",
    ARTIFACTS_DIR / "k_evaluation.csv",
]

PERSONA_COLORS = {
    PERSONA_FRESH: "#1b9e77",
    PERSONA_MODERATE: "#377eb8",
    PERSONA_OUTREACH: "#e6ab02",
    PERSONA_DORMANT: "#999999",
}

PERSONA_SHORT = {
    PERSONA_FRESH: "Fresh Lead",
    PERSONA_MODERATE: "Moderate",
    PERSONA_OUTREACH: "High Outreach",
    PERSONA_DORMANT: "Dormant",
}


@st.cache_resource(show_spinner=False)
def load_intent_bundle():
    return joblib.load(ARTIFACTS_DIR / "intent_model.joblib")


@st.cache_resource(show_spinner=False)
def load_segmentation_bundle():
    return joblib.load(ARTIFACTS_DIR / "segmentation_model.joblib")


@st.cache_data(show_spinner=False)
def load_metrics():
    with open(ARTIFACTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv(name: str):
    return pd.read_csv(ARTIFACTS_DIR / name)


def _figure_path(name: str) -> Path:
    return FIGURE_DIR / name


def _show_figure(name: str, caption: str | None = None) -> None:
    path = _figure_path(name)
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Grafik belum tersedia: {path.name}. Jalankan `python -m src.pipeline run-all`.")


def _kpi_card(label: str, value: str, target_text: str, passed: bool, note: str = "") -> None:
    status = '<span class="badge badge-pass">LULUS KPI</span>' if passed else '<span class="badge badge-fail">BELUM LULUS</span>'
    note_html = f'<div class="kpi-target">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-target">{target_text}</div>
            {status} {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _badge(label: str, variant: str = "info") -> str:
    return f'<span class="badge badge-{variant}">{label}</span>'


def _format_number(value) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value):.3f}"


GUIDE_ROUTE = "panduan"


def _current_route() -> str:
    value = st.query_params.get("page", "")
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value).strip().lower()


def _open_guide() -> None:
    st.query_params["page"] = GUIDE_ROUTE
    st.rerun()


def _close_guide() -> None:
    if "page" in st.query_params:
        del st.query_params["page"]
    st.rerun()


def render_sidebar(metrics: dict, in_guide: bool = False) -> str:
    with st.sidebar:
        st.markdown("### 💬 WhatsApp CRM DM")
        st.caption("Grand Design: Implementasi K-Means untuk Segmentasi Pelanggan")
        st.markdown("---")
        nav = ""
        if in_guide:
            st.info("📖 Mode **Panduan Presentasi** — halaman ini diakses lewat route `?page=panduan` dan tidak masuk navigasi utama.")
            st.button("← Kembali ke Dashboard", use_container_width=True, on_click=_close_guide)
        else:
            nav = st.radio(
                "Navigasi",
                [
                    "🏠 Ringkasan",
                    "💬 Klasifikasi Intent",
                    "👥 Segmentasi Pelanggan",
                    "🚩 Antrean Review Manual",
                    "📊 Evaluasi & Eksperimen",
                ],
                label_visibility="collapsed",
            )
            st.button("📖 Panduan Presentasi", use_container_width=True, on_click=_open_guide, help="Buka panduan praktik presentasi lewat route ?page=panduan")
        st.markdown("---")
        ds = metrics.get("dataset", {})
        st.caption("RINGKASAN DATASET")
        col1, col2 = st.columns(2)
        col1.metric("Sesi", f"{ds.get('n_sessions', 0):,}")
        col2.metric("Kontak", f"{ds.get('n_contacts', 0):,}")
        col1.metric("Kontak Sales", f"{ds.get('n_sales_contacts', 0):,}")
        col2.metric("Hard Test", f"{ds.get('n_hard_test', 0):,}")
        st.markdown("---")
        kpi = metrics.get("kpi_summary", {})
        st.caption("STATUS KPI")
        st.write("KPI utama:", "✅ Semua lulus" if kpi.get("overall_passed") else "⚠️ Ada yang belum lulus")
        st.caption(f"Model: {metrics.get('experiment_a', {}).get('best_model', '-')}")
        st.caption(f"K terpilih: {metrics.get('experiment_b', {}).get('selected_k', '-')}")
    return nav


# ---------------------------------------------------------------------------
# Halaman: Ringkasan
# ---------------------------------------------------------------------------

def render_overview(metrics: dict) -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>WhatsApp CRM Intelligence</h1>
            <p>Pipeline dua tahap: klasifikasi intent pesan masuk (TF-IDF + Linear SVM, dengan Ambiguity Gate)
            dan segmentasi engagement kontak sales menggunakan K-Means (k-means++, K = 2 s.d. 7).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    kpi = metrics.get("kpi_summary", {})
    cols = st.columns(4)
    cards = [
        ("Macro F1 — Hard Test", kpi.get("intent_macro_f1_hard_test", {}), lambda v: f"{v:.3f}", "Target ≥ 0,80"),
        ("Recall Sales — Hard Test", kpi.get("intent_sales_recall_hard_test", {}), lambda v: f"{v:.3f}", "Target ≥ 0,85"),
        ("Silhouette K-Means", kpi.get("segmentation_silhouette", {}), lambda v: f"{v:.3f}", "Target ≥ 0,25"),
        ("ARI Stabilisasi (10 seed)", kpi.get("segmentation_ari_mean", {}), lambda v: f"{v:.3f}", "Target ≥ 0,80"),
    ]
    for col, (label, item, fmt, target_text) in zip(cols, cards):
        with col:
            value = item.get("value", float("nan"))
            _kpi_card(label, fmt(value), target_text, bool(item.get("passed")), f"Nilai: {value:.4f}")

    st.markdown("#### Alur Sistem")
    flow_cols = st.columns(4)
    flow_boxes = [
        ("1 · Data Layer", "sessions.csv (3.000 sesi)<br>ambiguous_sessions.csv (80 sampel)<br>contact_engagement.csv (586 kontak sales)<br>hard_test.csv (40 pesan manual)"),
        ("2 · Preprocessing", "Teks: case folding, hapus tanda baca, rapikan spasi, kamus slang (248 entri).<br>Numerik: log1p → imputasi median → StandardScaler."),
        ("3 · Gate 1 & Gate 2", "Gate 1: TF-IDF + Linear SVM vs Naive Bayes, Logistic Regression, baseline mayoritas; Ambiguity Gate.<br>Gate 2: K-Means k-means++, optimasi K, benchmark RFM."),
        ("4 · Presentasi & Aksi", "Dashboard Streamlit, antrean review manual CS, profil persona & rekomendasi follow-up, evaluasi end-to-end."),
    ]
    for col, (title, body) in zip(flow_cols, flow_boxes):
        with col:
            st.markdown(f'<div class="flow-box"><div class="flow-title">{title}</div>{body}</div>', unsafe_allow_html=True)

    st.markdown("#### Karakteristik Dataset Sintetis")
    left, right = st.columns([1.05, 1])
    with left:
        ds = metrics.get("dataset", {})
        counts = ds.get("class_counts", {})
        dist = ds.get("class_distribution", {})
        rows = []
        for label in CLASS_LABELS:
            rows.append(
                {
                    "Intent": CLASS_DISPLAY.get(label, label),
                    "Jumlah Sesi": int(counts.get(label, 0)),
                    "Proporsi": f"{float(dist.get(label, 0.0)) * 100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        val = ds.get("validation", {})
        st.success(
            f"Validasi skema & integritas data: {val.get('passed_checks', 0)}/{val.get('total_checks', 0)} check lulus."
        )
        st.caption(
            f"Ambiguous sessions: {ds.get('n_ambiguous', 0)} sampel · Hard test: {ds.get('n_hard_test', 0)} pesan · "
            f"Kontak sales: {ds.get('n_sales_contacts', 0)} · Total kontak: {ds.get('n_contacts', 0)}"
        )
    with right:
        count_series = pd.Series({CLASS_DISPLAY.get(k, k): counts.get(k, 0) for k in CLASS_LABELS})
        st.bar_chart(count_series, height=260)
        st.caption("Distribusi kelas sesi: Sales 40%, General 28%, Loker 17%, Magang 15%.")

    st.markdown("#### Persona Segmen & Rekomendasi Tindak Lanjut")
    profiles = load_csv("cluster_profiles.csv")
    persona_cols = st.columns(2)
    for i, row in profiles.iterrows():
        meta = PERSONA_META.get(str(row["persona"]), {})
        color = PERSONA_COLORS.get(str(row["persona"]), "#64748b")
        target_col = persona_cols[i % 2]
        with target_col:
            st.markdown(
                f"""
                <div class="persona-card" style="border-left-color:{color};">
                    <div class="persona-title">{row['persona']} {_badge(str(row['priority']) + ' · ' + f"{row['n_contacts']} kontak ({row['share']*100:.1f}%)", 'info')}</div>
                    <div class="persona-meta">{meta.get('reason', '')}</div>
                    <div class="persona-action"><b>Aksi:</b> {row['action']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Kesesuaian dengan Grand Design")
    exp_a = metrics.get("experiment_a", {})
    exp_b = metrics.get("experiment_b", {})
    exp_c = metrics.get("experiment_c", {})
    summary_rows = [
        ("FR-01 Ingesti & Validasi", "Validasi 4 CSV, tipe data, integritas relasi", "Lulus 34/34 check"),
        ("FR-02 Text Preprocessing", "Normalisasi teks + kamus slang", f"{len(get_normalized_phrases())} frasa ambigu terkurasi"),
        ("FR-03 Klasifikasi Intent", "TF-IDF + Linear SVM vs 3 pembanding", f"Model terpilih: {exp_a.get('best_model', '-')}"),
        ("FR-04 Ambiguity Gate", "Margin keyakinan rendah atau leksikon multitafsir", f"Flag {metrics.get('ambiguity_gate', {}).get('ambiguous_dataset', {}).get('flagged_total', 0)}/{metrics.get('ambiguity_gate', {}).get('ambiguous_dataset', {}).get('n_samples', 0)} sampel ambigu"),
        ("FR-05 Rekayasa Fitur Numerik", "6 fitur 30 hari, log1p, median, StandardScaler", "Pipeline sklearn tersimpan"),
        ("FR-06 Segmentasi K-Means", f"K={exp_b.get('selected_k', '-')} terpilih; elbow K={exp_b.get('elbow_k', '-')}", f"Silhouette {exp_b.get('silhouette', 0):.3f} · ARI {exp_b.get('ari_stability_mean', 0):.3f}"),
        ("FR-07 Reporting & Visualisasi", "Dashboard interaktif + grafik evaluasi", f"Eksperimen C: FN={exp_c.get('false_negatives', '-')}, FP={exp_c.get('false_positives', '-')}"),
    ]
    st.dataframe(
        pd.DataFrame(summary_rows, columns=["Kebutuhan", "Implementasi", "Hasil"]),
        hide_index=True,
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Halaman: Klasifikasi Intent
# ---------------------------------------------------------------------------

def render_intent(metrics: dict) -> None:
    st.title("💬 Klasifikasi Intent & Ambiguity Gate")
    st.caption(
        "Masukkan pesan pertama dari percakapan WhatsApp. Sistem memprediksi intent, menampilkan tingkat keyakinan, "
        "lalu menentukan apakah pesan aman dirutekan otomatis atau harus masuk antrean review manual CS."
    )
    bundle = load_intent_bundle()
    exp_a = metrics.get("experiment_a", {})
    gate = metrics.get("ambiguity_gate", {})

    examples = [
        "Halo kak, saya mau tanya harga sepatu sneakers untuk 20 pcs, ada diskon?",
        "Permisi, saya lihat lowongan posisi sales di Instagram. Syaratnya apa saja?",
        "Halo, saya mahasiswa butuh tempat PKL di divisi admin. Apakah bisa?",
        "Halo admin, saya dari vendor mau kirim penawaran harga produk ke perusahaan.",
        "Kak, saya mau tanya info lowongan untuk posisi admin. Masih ada?",
        "Min, ready kan sepatu ukuran 42? Saya mau beli dua pasang",
    ]
    st.session_state.setdefault("intent_text", examples[0])

    def _apply_example():
        selected = st.session_state.get("example_select", "")
        if selected:
            st.session_state["intent_text"] = selected

    left, right = st.columns([1.05, 1])
    with left:
        st.selectbox(
            "Contoh pesan cepat",
            ["— Pilih contoh pesan —"] + examples,
            key="example_select",
            on_change=_apply_example,
        )
        text = st.text_area(
            "Pesan masuk pertama",
            key="intent_text",
            height=130,
            placeholder="Tulis pesan WhatsApp di sini...",
        )
        st.caption("Model: " + str(bundle.get("model_name")) + f" · Threshold margin: {bundle.get('margin_threshold', 0):.3f}")
        if text and text.strip():
            result = infer_text(text.strip(), bundle)
        else:
            result = None
        with st.expander("Detail model & split"):
            split = exp_a.get("split", {})
            st.write(
                {
                    "model_terbaik": exp_a.get("best_model"),
                    "macro_f1_hard_test": round(exp_a.get("selected_model_hard_test", {}).get("macro_f1", 0), 4),
                    "recall_sales_hard_test": round(exp_a.get("selected_model_hard_test", {}).get("recall_sales", 0), 4),
                    "n_train_sessions": split.get("n_train_sessions"),
                    "n_val_sessions": split.get("n_val_sessions"),
                    "n_test_sessions": split.get("n_test_sessions"),
                    "n_tfidf_features": exp_a.get("n_tfidf_features"),
                    "ambig_phrase_count": gate.get("n_lexicon_phrases"),
                }
            )
    with right:
        if result is None:
            st.info("Tulis pesan atau pilih contoh untuk melihat hasil inferensi.")
        else:
            intent = result["predicted_intent"]
            is_amb = result["is_ambiguous"]
            st.markdown("##### Hasil Inferensi")
            res_cols = st.columns(3)
            with res_cols[0]:
                st.metric("Prediksi Intent", CLASS_DISPLAY.get(intent, intent))
            with res_cols[1]:
                st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
            with res_cols[2]:
                st.metric("Margin Top-1 vs Top-2", f"{result['margin']:.3f}")
            if is_amb:
                st.warning("⚠️ Ditandai AMBIGU — diteruskan ke antrean Review Manual CS")
                st.markdown("**Alasan gate:**")
                for reason in result["gate_reasons"]:
                    st.markdown(f"- {reason}")
            else:
                st.success("✅ Pesan lolos gate dan dapat dirutekan otomatis")
            st.markdown(f"**Rute tindakan:** {result['routing']}")
            if result["lexicon_hits"]:
                st.caption("Leksikon multitafsir terdeteksi: " + ", ".join(result["lexicon_hits"]))
            st.markdown("**Distribusi probabilitas kelas:**")
            probs = pd.DataFrame(
                {"Probabilitas": [result["probabilities"].get(lbl, 0.0) for lbl in CLASS_LABELS]},
                index=[CLASS_DISPLAY.get(lbl, lbl) for lbl in CLASS_LABELS],
            ).sort_values("Probabilitas", ascending=False)
            st.bar_chart(probs, height=220)
            st.markdown("**Teks setelah preprocessing (FR-02):**")
            st.code(result["normalized_text"] or "(kosong)", language=None)

    st.markdown("---")
    st.markdown("#### Ringkasan Ambiguity Gate")
    gate_cols = st.columns(4)
    amb = gate.get("ambiguous_dataset", {})
    tst = gate.get("test_split", {})
    gate_cols[0].metric("Sampel ambigu ter-flag", f"{amb.get('flagged_total', 0)}/{amb.get('n_samples', 0)}")
    gate_cols[1].metric("Flag rate data ambigu", f"{amb.get('flag_rate', 0) * 100:.1f}%")
    gate_cols[2].metric("False flag rate data uji", f"{tst.get('false_flag_rate', 0) * 100:.1f}%")
    gate_cols[3].metric("Coverage otomatis", f"{tst.get('coverage_auto', 0) * 100:.1f}%")
    st.caption(
        f"Ambang margin dipilih dari validasi (Youden's J): {gate.get('threshold_selection', {}).get('threshold', 0):.3f}. "
        f"Gate = margin < ambang ATAU mengandung frasa multitafsir dari {gate.get('n_lexicon_phrases', 0)} frasa terkurasi."
    )


# ---------------------------------------------------------------------------
# Halaman: Segmentasi Pelanggan
# ---------------------------------------------------------------------------

def render_segmentation(metrics: dict) -> None:
    st.title("👥 Segmentasi Engagement Kontak Sales (K-Means)")
    st.caption(
        "Enam fitur interaksi 30 hari ditransformasi dengan log1p, diimputasi median, dan diskalakan dengan StandardScaler "
        "sebelum dikelompokkan menggunakan K-Means (k-means++)."
    )
    exp_b = metrics.get("experiment_b", {})
    kpi = exp_b.get("kpi", {})
    cols = st.columns(5)
    with cols[0]:
        _kpi_card("Silhouette", f"{exp_b.get('silhouette', 0):.3f}", "Target ≥ 0,25", bool(kpi.get("passed")) and exp_b.get("silhouette", 0) >= TARGET_SILHOUETTE)
    with cols[1]:
        _kpi_card("ARI rata-rata", f"{exp_b.get('ari_stability_mean', 0):.3f}", "Target ≥ 0,80", exp_b.get("ari_stability_mean", 0) >= TARGET_ARI)
    cols[2].metric("K terpilih", exp_b.get("selected_k", "-"))
    cols[3].metric("K elbow", exp_b.get("elbow_k", "-"))
    cols[4].metric("Kontak sales", exp_b.get("n_contacts", 0))

    profiles = load_csv("cluster_profiles.csv")
    contacts = load_csv("contact_segments.csv")
    k_eval = load_csv("k_evaluation.csv")

    tabs = st.tabs(["Profil & Aksi", "Sebaran Klaster", "Optimasi K", "Daftar Kontak"])
    with tabs[0]:
        st.markdown("#### Profil Median Fitur Mentah per Segmen")
        for i, row in profiles.iterrows():
            color = PERSONA_COLORS.get(str(row["persona"]), "#64748b")
            st.markdown(
                f"""
                <div class="persona-card" style="border-left-color:{color};">
                    <div class="persona-title">{row['persona']} {_badge(str(row['priority_label']), 'info')}</div>
                    <div class="persona-meta">{int(row['n_contacts'])} kontak · {row['share']*100:.1f}% dari kontak sales · {PERSONA_META.get(str(row['persona']), {}).get('reason', '')}</div>
                    <div class="persona-action"><b>Rekomendasi tindak lanjut:</b> {row['action']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        display = profiles.copy()
        display["share"] = display["share"].map(lambda x: f"{x*100:.1f}%")
        rename = {
            "cluster": "Cluster",
            "persona": "Segmen / Persona",
            "n_contacts": "Jumlah Kontak",
            "share": "Proporsi",
            "priority": "Prioritas",
            **{f: FEATURE_DISPLAY.get(f, f) for f in RAW_FEATURES},
            "action": "Rekomendasi Aksi",
            "reason": "Alasan",
            "priority_label": "Label Prioritas",
        }
        show_cols = ["priority", "persona", "n_contacts", "share"] + RAW_FEATURES
        st.dataframe(
            display[show_cols].rename(columns=rename).round(3),
            hide_index=True,
            use_container_width=True,
        )
        _show_figure("cluster_profile_heatmap.png", "Heatmap profil median fitur per persona.")

    with tabs[1]:
        _show_figure("cluster_pca.png", "Proyeksi PCA 2D dari fitur engagement yang telah diskalakan.")
        counts = contacts["persona"].value_counts().reindex(PERSONA_ORDER).dropna()
        st.bar_chart(counts, height=260)

    with tabs[2]:
        _show_figure("elbow_silhouette.png", "Elbow Method dan Silhouette Coefficient untuk K = 2 s.d. 7.")
        _show_figure("ari_stability.png", "Stabilitas klaster diukur dengan ARI antar 10 variasi random seed.")
        eval_display = k_eval.copy()
        eval_display.columns = ["K", "Inertia", "Silhouette", "ARI Mean", "ARI Min", "ARI Std", "Jumlah Seed"]
        st.dataframe(eval_display.round(4), hide_index=True, use_container_width=True)

    with tabs[3]:
        col1, col2 = st.columns([1, 1.4])
        with col1:
            persona_options = ["Semua"] + [p for p in PERSONA_ORDER if p in set(contacts["persona"].astype(str))]
            persona_filter = st.selectbox("Filter segmen", persona_options)
        with col2:
            search = st.text_input("Cari contact_id", placeholder="Contoh: C00012")
        filtered = contacts.copy()
        if persona_filter != "Semua":
            filtered = filtered[filtered["persona"] == persona_filter]
        if search.strip():
            filtered = filtered[filtered["contact_id"].astype(str).str.contains(search.strip(), case=False, na=False)]
        table = filtered.copy()
        table["share"] = table["share"].map(lambda x: f"{x*100:.1f}%") if "share" in table.columns else table.get("share")
        rename_contacts = {
            "contact_id": "Contact ID",
            "cluster": "Cluster",
            "persona": "Segmen",
            "priority": "Prioritas",
            "priority_label": "Label Prioritas",
            "recommended_action": "Rekomendasi Aksi",
            "rfm_persona": "Segmen RFM",
            **{f: FEATURE_DISPLAY.get(f, f) for f in RAW_FEATURES},
        }
        st.caption(f"Menampilkan {len(filtered)} dari {len(contacts)} kontak sales.")
        st.dataframe(
            table.rename(columns=rename_contacts).round(3),
            hide_index=True,
            use_container_width=True,
            height=420,
        )
        st.download_button(
            "Unduh daftar kontak (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="contact_segments_filtered.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Halaman: Antrean Review Manual
# ---------------------------------------------------------------------------

def render_review(metrics: dict) -> None:
    st.title("🚩 Antrean Review Manual CS")
    st.caption(
        "Pesan dengan margin keyakinan rendah atau mengandung frasa multitafsir ditahan dari routing otomatis "
        "dan diarahkan ke antrean verifikasi manual CS (FR-04)."
    )
    gate = metrics.get("ambiguity_gate", {})
    amb = gate.get("ambiguous_dataset", {})
    tst = gate.get("test_split", {})
    cols = st.columns(4)
    cols[0].metric("Sampel ambigu ter-flag", f"{amb.get('flagged_total', 0)}/{amb.get('n_samples', 0)}")
    cols[1].metric("Flag rate data ambigu", f"{amb.get('flag_rate', 0) * 100:.1f}%")
    cols[2].metric("False flag rate data uji", f"{tst.get('false_flag_rate', 0) * 100:.1f}%")
    cols[3].metric("Ambang margin", f"{gate.get('margin_threshold', 0):.3f}")
    st.info(
        "Ambiguous Gate menggabungkan dua sinyal: (1) margin probabilitas top-1 vs top-2 di bawah ambang hasil validasi, "
        "atau (2) keberadaan frasa multitafsir pada leksikon terkurasi. Pesan yang ditandai tetap menyimpan prediksi model "
        "sebagai saran bagi CS, namun keputusan akhir berada pada verifikasi manual."
    )

    queue = load_csv("review_queue.csv")
    if len(queue) == 0:
        st.warning("Antrean review kosong.")
        return

    col1, col2, col3 = st.columns([1, 1, 1.4])
    with col1:
        source_options = ["Semua"] + sorted(queue["source"].dropna().unique().tolist())
        source_filter = st.selectbox("Sumber data", source_options)
    with col2:
        pred_options = ["Semua"] + sorted(queue["predicted_intent"].dropna().unique().tolist())
        pred_filter = st.selectbox("Prediksi intent", pred_options)
    with col3:
        search = st.text_input("Cari pesan / session_id", placeholder="Kata kunci...")

    filtered = queue.copy()
    if source_filter != "Semua":
        filtered = filtered[filtered["source"] == source_filter]
    if pred_filter != "Semua":
        filtered = filtered[filtered["predicted_intent"] == pred_filter]
    if search.strip():
        mask = (
            filtered["first_message_text"].astype(str).str.contains(search.strip(), case=False, na=False)
            | filtered["session_id"].astype(str).str.contains(search.strip(), case=False, na=False)
        )
        filtered = filtered[mask]

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.caption(f"Menampilkan {len(filtered)} dari {len(queue)} item antrean.")
    with col_b:
        channel_counts = queue["source"].value_counts()
        st.caption("Komposisi: " + " · ".join(f"{k}: {v}" for k, v in channel_counts.items()))

    display = filtered.copy()
    display["confidence"] = display["confidence"].round(3)
    display["margin"] = display["margin"].round(3)
    display = display.rename(
        columns={
            "review_id": "ID",
            "source": "Sumber",
            "session_id": "Session ID",
            "contact_id": "Contact ID",
            "first_message_text": "Pesan Pertama",
            "predicted_intent": "Saran Model",
            "confidence": "Confidence",
            "margin": "Margin",
            "gate_reason": "Alasan Gate",
            "reference_intent": "Label Referensi",
        }
    )
    st.dataframe(display, hide_index=True, use_container_width=True, height=460)
    st.download_button(
        "Unduh antrean review (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="review_queue_filtered.csv",
        mime="text/csv",
    )

    st.markdown("#### Distribusi Alasan Gate")
    reasons = (
        queue["gate_reason"].fillna("").str.split("; ").explode().str.strip().replace("", pd.NA).dropna()
    )
    reason_counts = reasons.value_counts().head(12)
    st.bar_chart(reason_counts, height=280)


# ---------------------------------------------------------------------------
# Halaman: Evaluasi & Eksperimen
# ---------------------------------------------------------------------------

def render_evaluation(metrics: dict) -> None:
    st.title("📊 Evaluasi & Eksperimen (A, B, C)")
    st.caption("Evaluasi bertingkat sesuai Grand Design: klasifikasi intent, segmentasi ground truth, dan propagasi kesalahan end-to-end.")

    exp_a = metrics.get("experiment_a", {})
    exp_b = metrics.get("experiment_b", {})
    exp_c = metrics.get("experiment_c", {})
    model_comp = load_csv("model_comparison.csv")
    hard_pred = load_csv("hard_test_predictions.csv")
    rfm_contingency = pd.read_csv(ARTIFACTS_DIR / "rfm_contingency.csv", index_col=0)
    exp_c_share = load_csv("experiment_c_share.csv")
    exp_c_contacts = load_csv("experiment_c_contacts.csv")

    tabs = st.tabs(["A · Klasifikasi Intent", "B · Segmentasi vs RFM", "C · End-to-End"])

    with tabs[0]:
        st.markdown("#### Perbandingan Model (Validasi, Uji, Hard Test)")
        pivot = model_comp.copy()
        pivot["split"] = pivot["split"].map({"val": "Val", "test": "Uji", "hard_test": "Hard Test"})
        display = pivot[["model", "split", "macro_f1", "recall_sales", "accuracy", "weighted_f1"]].copy()
        display.columns = ["Model", "Split", "Macro F1", "Recall Sales", "Accuracy", "Weighted F1"]
        st.dataframe(display.round(4), hide_index=True, use_container_width=True)
        st.caption(
            f"Model terpilih berdasarkan Macro F1 validasi: **{exp_a.get('best_model')}**. "
            f"Target hard test: Macro F1 ≥ {TARGET_MACRO_F1:.2f}, Recall Sales ≥ {TARGET_SALES_RECALL:.2f}."
        )
        _show_figure("intent_model_comparison.png")
        col1, col2 = st.columns(2)
        with col1:
            _show_figure("intent_confusion_matrix_hard_test.png")
        with col2:
            _show_figure("intent_confusion_matrix_test.png")

        st.markdown("#### Prediksi Hard Test (40 Pesan Tulisan Tangan)")
        wrong = hard_pred[~hard_pred["correct"]]
        st.caption(f"Benar {int(hard_pred['correct'].sum())}/{len(hard_pred)} pesan. Kesalahan: {len(wrong)}.")
        hp = hard_pred.copy()
        hp["confidence"] = hp["confidence"].round(3)
        hp["margin"] = hp["margin"].round(3)
        hp = hp.rename(
            columns={
                "sample_id": "ID",
                "message_text": "Pesan",
                "normalized_text": "Teks Ternormalisasi",
                "true_intent": "Label Sebenarnya",
                "predicted_intent": "Prediksi",
                "confidence": "Confidence",
                "margin": "Margin",
                "is_ambiguous": "Ambigu",
                "gate_reason": "Alasan Gate",
                "correct": "Benar",
            }
        )
        st.dataframe(hp, hide_index=True, use_container_width=True, height=420)

        per_class = pd.DataFrame(exp_a.get("selected_model_hard_test_per_class", {})).T
        if len(per_class):
            per_class = per_class[["precision", "recall", "f1", "support"]]
            per_class.columns = ["Precision", "Recall", "F1", "Support"]
            per_class.index = [CLASS_DISPLAY.get(i, i) for i in per_class.index]
            st.markdown("**Metrik per kelas — Hard Test**")
            st.dataframe(per_class.round(4), use_container_width=True)

    with tabs[1]:
        kpi_b = exp_b.get("kpi", {})
        cols = st.columns(4)
        with cols[0]:
            _kpi_card("Silhouette K-Means", f"{exp_b.get('silhouette', 0):.3f}", "Target ≥ 0,25", exp_b.get("silhouette", 0) >= TARGET_SILHOUETTE)
        cols[1].metric("Silhouette RFM Heuristik", _format_number(exp_b.get("rfm_benchmark", {}).get("rfm_silhouette")))
        cols[2].metric("ARI K-Means vs RFM", _format_number(exp_b.get("rfm_benchmark", {}).get("ari_vs_kmeans")))
        cols[3].metric("NMI K-Means vs RFM", _format_number(exp_b.get("rfm_benchmark", {}).get("nmi_vs_kmeans")))
        st.caption(exp_b.get("rfm_benchmark", {}).get("rule_description", ""))
        _show_figure("rfm_comparison.png", "Tabel kontingensi persona K-Means vs aturan heuristik RFM.")
        cont = rfm_contingency.copy()
        cont.index = [PERSONA_SHORT.get(str(i), str(i)) for i in cont.index]
        cont.columns = [PERSONA_SHORT.get(str(c), str(c)) for c in cont.columns]
        st.dataframe(cont, use_container_width=True)
        st.markdown(
            "**Catatan komparasi:** K-Means mengelompokkan berdasarkan kemiripan jarak Euclidean di ruang fitur "
            "yang telah diskalakan sehingga lebih adaptif menemukan struktur alami, sedangkan aturan RFM bersifat "
            "deterministik dan mudah diaudit tetapi kaku pada batas ambang manual."
        )

    with tabs[2]:
        st.markdown("#### Eksperimen C: Prediksi Sales → Segmentasi K-Means")
        st.caption(exp_c.get("caveat", ""))
        cols = st.columns(4)
        cols[0].metric("False Negatives (kontak sales hilang)", exp_c.get("false_negatives", 0), help="Kontak sales ground truth yang tidak diprediksi sales oleh model.")
        cols[1].metric("False Positives (kontaminasi)", exp_c.get("false_positives", 0), help="Kontak non-sales yang diprediksi sales dan ikut masuk ke klaster.")
        cols[2].metric("Tingkat kontaminasi", f"{exp_c.get('contamination_rate', 0) * 100:.2f}%")
        cols[3].metric("Recall sales (level kontak)", f"{exp_c.get('true_sales_recall_contact_level', 0) * 100:.1f}%")

        cols2 = st.columns(4)
        cols2[0].metric("Kontak teruji", exp_c.get("n_test_contacts", 0))
        cols2[1].metric("Kontak diprediksi sales", exp_c.get("n_predicted_sales_contacts", 0))
        cols2[2].metric("Silhouette B (ground truth)", _format_number(exp_c.get("silhouette_b_full")))
        cols2[3].metric("Silhouette C (end-to-end)", _format_number(exp_c.get("silhouette_c")))

        cols3 = st.columns(4)
        cols3[0].metric("ARI B vs C (kontak sales sama)", _format_number(exp_c.get("ari_b_vs_c_on_true_sales")))
        cols3[1].metric("Kecocokan persona B vs C", f"{exp_c.get('persona_agreement_on_true_sales', 0) * 100:.1f}%")
        cols3[2].metric("Rata-rata pergeseran centroid", _format_number(exp_c.get("mean_centroid_shift_scaled_l2")))
        cols3[3].metric("Kontak tersegmentasi", exp_c.get("n_contacts_segmented", 0))

        _show_figure("experiment_c_shift.png", "Proporsi persona pada Eksperimen B (ground truth penuh) vs Eksperimen C (end-to-end).")

        share = exp_c_share.copy()
        share["share_B"] = (share["share_B"] * 100).round(2)
        share["share_C"] = (share["share_C"] * 100).round(2)
        share["shift_pp"] = share["shift_pp"].round(2)
        share = share.rename(
            columns={
                "persona": "Persona",
                "persona_short": "Segmen",
                "share_B": "Share B (%)",
                "share_C": "Share C (%)",
                "shift_pp": "Pergeseran (pp)",
            }
        )
        st.markdown("**Pergeseran proporsi klaster**")
        st.dataframe(share, hide_index=True, use_container_width=True)

        shift = exp_c.get("centroid_shift_scaled_l2_by_persona", {})
        if shift:
            shift_df = pd.DataFrame(
                {"Persona": list(shift.keys()), "Pergeseran centroid (L2, ruang scaled B)": list(shift.values())}
            )
            st.markdown("**Pergeseran centroid per persona**")
            st.dataframe(shift_df.round(4), hide_index=True, use_container_width=True)

        st.markdown("**Kontak yang dialirkan ke segmentasi pada Eksperimen C**")
        show_cols = [
            "contact_id", "true_contact_intent", "predicted_intents", "predicted_sales", "max_sales_prob",
            "true_is_sales", "feature_source", "persona_c", "priority_c", "persona_b",
        ]
        display_c = exp_c_contacts[[c for c in show_cols if c in exp_c_contacts.columns]].copy()
        display_c["max_sales_prob"] = display_c["max_sales_prob"].round(3)
        display_c = display_c.rename(
            columns={
                "contact_id": "Contact ID",
                "true_contact_intent": "Intent Sebenarnya",
                "predicted_intents": "Prediksi Sesi",
                "predicted_sales": "Diprediksi Sales",
                "max_sales_prob": "Max P(Sales)",
                "true_is_sales": "Sales Sebenarnya",
                "feature_source": "Sumber Fitur",
                "persona_c": "Persona C",
                "priority_c": "Prioritas",
                "persona_b": "Persona B",
            }
        )
        st.dataframe(display_c, hide_index=True, use_container_width=True, height=360)


# ---------------------------------------------------------------------------
# Halaman route khusus: Panduan Presentasi (?page=panduan)
# ---------------------------------------------------------------------------

def render_presentation_guide(metrics: dict) -> None:
    exp_a = metrics.get("experiment_a", {})
    exp_b = metrics.get("experiment_b", {})
    exp_c = metrics.get("experiment_c", {})
    gate = metrics.get("ambiguity_gate", {})
    kpi = metrics.get("kpi_summary", {})
    ds = metrics.get("dataset", {})
    hard = exp_a.get("selected_model_hard_test", {})
    test = exp_a.get("selected_model_test", {})
    rfm = exp_b.get("rfm_benchmark", {})

    st.markdown(
        """
        <div class="hero">
            <h1>📖 Panduan Penggunaan untuk Praktik Presentasi</h1>
            <p>Halaman ini adalah <b>route khusus</b> <span class="route-pill">?page=panduan</span> — sengaja tidak
            ditambahkan ke navigasi utama. Gunakan sebagai cheat sheet saat gladi bersih dan presentasi demo.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"**Status artefak:** {ds.get('validation', {}).get('passed_checks', 0)}/{ds.get('validation', {}).get('total_checks', 0)} validasi lulus · "
        f"KPI utama: {'✅ semua lulus' if kpi.get('overall_passed') else '⚠️ belum semua lulus'} · "
        f"Model: **{exp_a.get('best_model', '-')}** · K terpilih: **{exp_b.get('selected_k', '-')}**"
    )
    st.button("← Kembali ke Dashboard", key="guide_back_top", on_click=_close_guide)

    tabs = st.tabs(
        [
            "🧭 Persiapan & Alur",
            "🎬 Skenario Demo",
            "❓ Bank Pertanyaan Penguji",
            "🛠️ Kendala Saat Demo",
            "✅ Checklist & Latihan",
        ]
    )

    # ------------------------------------------------------------------ Tab 1
    with tabs[0]:
        st.markdown("### Persiapan 5 menit sebelum tampil")
        col_prep, col_roles = st.columns([1.15, 1])
        with col_prep:
            st.markdown(
                f"""
                <div class="guide-step">
                    <h4>1 · Jalankan satu perintah</h4>
                    <p>Dari root proyek: <code>make</code> — menyiapkan conda env <code>whatsapp-crm-dm</code>,
                    generate data, validasi, Eksperimen A/B/C, test, lalu membuka dashboard.
                    Bila hanya ingin menyalakan ulang: <code>make dashboard</code>.</p>
                </div>
                <div class="guide-step">
                    <h4>2 · Siapkan dua tab browser</h4>
                    <p>Tab 1: <span class="route-pill">http://localhost:8501</span> untuk demo.
                    Tab 2: <span class="route-pill">http://localhost:8501/?page=panduan</span> untuk panduan ini
                    (tidak muncul di daftar navigasi sidebar).</p>
                </div>
                <div class="guide-step">
                    <h4>3 · Cek angka yang akan dikutip</h4>
                    <ul>
                        <li>Macro F1 hard test <b>{hard.get('macro_f1', 0):.4f}</b> · Recall sales hard test <b>{hard.get('recall_sales', 0):.4f}</b></li>
                        <li>Macro F1 uji <b>{test.get('macro_f1', 0):.4f}</b> · Recall sales uji <b>{test.get('recall_sales', 0):.4f}</b></li>
                        <li>Silhouette K={exp_b.get('selected_k', '-')} <b>{exp_b.get('silhouette', 0):.4f}</b> · Elbow K={exp_b.get('elbow_k', '-')} · ARI rata-rata <b>{exp_b.get('ari_stability_mean', 0):.4f}</b></li>
                        <li>Gate: <b>{gate.get('ambiguous_dataset', {}).get('flagged_total', 0)}/{gate.get('ambiguous_dataset', {}).get('n_samples', 0)}</b> sampel ambigu ter-flag;
                        false flag uji <b>{gate.get('test_split', {}).get('false_flag_rate', 0) * 100:.1f}%</b>; antrean review <b>{exp_a.get('n_review_queue', 0)}</b> item</li>
                        <li>Eksperimen C: FN <b>{exp_c.get('false_negatives', 0)}</b>, FP <b>{exp_c.get('false_positives', 0)}</b>,
                        kontaminasi <b>{exp_c.get('contamination_rate', 0) * 100:.2f}%</b></li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_roles:
            st.markdown(
                """
                <div class="guide-step">
                    <h4>Pembagian peran (3 orang)</h4>
                    <ul>
                        <li><b>Operator</b> — memegang layar, mengetik pesan demo, berpindah tab/halaman.</li>
                        <li><b>Narator</b> — menjelaskan alur, metrik, dan makna bisnis tiap segmen.</li>
                        <li><b>Penjawab</b> — menjawab pertanyaan penguji dengan merujuk angka di dashboard.</li>
                    </ul>
                </div>
                <div class="guide-step">
                    <h4>Aturan main saat demo</h4>
                    <ul>
                        <li>Sebut <b>angka target vs hasil</b>, bukan hanya “bagus”.</li>
                        <li>Selalu jujur: data <b>sintetis</b>, metrik adalah <i>proof of concept</i>.</li>
                        <li>Jangan buka seluruh halaman sekaligus; ikuti alur 5 halaman.</li>
                        <li>Kalau ada error, tetap tenang dan pakai rencana cadangan di tab <b>Kendala Saat Demo</b>.</li>
                    </ul>
                </div>
                <div class="guide-callout">
                    <b>Kalimat pembuka yang disarankan:</b> “Kami membangun pipeline dua gerbang: klasifikasi intent
                    dengan pengaman ambiguitas, lalu segmentasi K-Means untuk menentukan prioritas follow-up sales.”
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### Alokasi waktu presentasi (±10 menit)")
        timeline = pd.DataFrame(
            [
                ("0:00–1:00", "Pembukaan & masalah bisnis", "Pesan WhatsApp bercampur antara sales, loker, magang, general; sales tidak tahu siapa yang harus difollow-up.", "Narator"),
                ("1:00–2:30", "🏠 Ringkasan", "4 kartu KPI, diagram alur, dataset, 4 persona.", "Operator + Narator"),
                ("2:30–5:00", "💬 Klasifikasi Intent", "Demo 4 pesan: sales jelas, loker jelas, dua pesan ambigu → Review Manual CS.", "Operator + Narator"),
                ("5:00–7:30", "👥 Segmentasi Pelanggan", "Profil persona, heatmap/PCA, bukti K=4 (silhouette & elbow & ARI), tabel kontak.", "Narator"),
                ("7:30–8:15", "🚩 Antrean Review Manual", "158 item, filter alasan gate, unduh CSV untuk CS.", "Operator"),
                ("8:15–9:30", "📊 Evaluasi A/B/C", "Hard test, benchmark RFM, propagasi kesalahan end-to-end.", "Narator + Penjawab"),
                ("9:30–10:00", "Penutup & batasan", "UU PDP, data sintetis, rencana migrasi data riil.", "Semua"),
            ],
            columns=["Waktu", "Bagian", "Yang ditunjukkan / dikatakan", "Pemeran"],
        )
        st.dataframe(timeline, hide_index=True, use_container_width=True)
        st.caption("Tips: latihan 10 menit harus selesai 9 menit agar ada ruang untuk interupsi. Jangan membaca angka dari layar; hafalkan 4 KPI utama.")

        st.markdown("### Peta route & navigasi")
        st.markdown(
            f"""
            - Navigasi sidebar utama tetap berisi 5 halaman: Ringkasan, Klasifikasi Intent, Segmentasi Pelanggan, Antrean Review Manual, Evaluasi & Eksperimen.
            - Panduan ini **tidak** ditambahkan ke daftar navigasi; aksesnya lewat route <span class="route-pill">?page=panduan</span>,
              atau tombol <b>📖 Panduan Presentasi</b> di bawah navigasi/sidebar.
            - Tombol <b>← Kembali ke Dashboard</b> menghapus query parameter dan mengembalikan tampilan ke halaman normal.
            - Route dapat ditulis langsung: <code>http://localhost:8501/?page=panduan</code>.
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------ Tab 2
    with tabs[1]:
        st.markdown("### Skenario demo per halaman")
        st.caption("Urutan klik, contoh input, dan narasi. Semua contoh di bawah sudah diuji terhadap model Linear SVM yang tersimpan.")

        st.markdown(
            """
            <div class="guide-step">
                <h4>Langkah 1 · 🏠 Ringkasan (±1,5 menit)</h4>
                <p><b>Klik:</b> halaman Ringkasan (default).</p>
                <p><b>Narasi:</b> “Empat KPI Grand Design semuanya lulus: Macro F1 hard test 0,97; Recall sales 1,0;
                Silhouette 0,62; ARI 1,0. Dataset sintetis berisi 3.000 sesi dari 1.460 kontak, dengan 586 kontak sales
                yang masuk ke segmentasi. Validasi skema 34/34 check.”</p>
                <p><b>Tunjukkan:</b> kartu KPI → tabel distribusi kelas (sales 40%, general 28%, loker 17%, magang 15%) →
                kartu 4 persona dan rekomendasi aksinya.</p>
            </div>
            <div class="guide-step">
                <h4>Langkah 2 · 💬 Klasifikasi Intent (±2,5 menit)</h4>
                <p><b>Klik:</b> halaman Klasifikasi Intent. Pilih contoh cepat atau tempel pesan, amati panel kanan:
                label prediksi, confidence, margin, status gate, alasan, rute, distribusi probabilitas, dan teks hasil preprocessing.</p>
                <p><b>Urutan demo yang disarankan:</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        demo_cases = pd.DataFrame(
            [
                ("Sales jelas", "Kak, saya mau order 10 pcs produk ini, berapa harganya?", "sales", "98,6%", "0,974", "LOLOS", "Sales Lead → CRM & K-Means"),
                ("Loker jelas", "Selamat pagi, saya mau apply kerja sebagai customer service, syaratnya apa?", "loker", "98,2%", "0,971", "LOLOS", "Teruskan ke HR (Rekrutmen)"),
                ("Ambigu: loker × sales", "Permisi, saya lihat lowongan posisi sales di Instagram. Syaratnya apa saja?", "loker", "98,8%", "0,981", "AMBIGU — leksikon `posisi sales`", "Review Manual CS"),
                ("Ambigu: vendor × sales", "Halo admin, saya dari vendor mau kirim penawaran harga produk ke perusahaan.", "general", "93,6%", "0,881", "AMBIGU — leksikon `penawaran harga`", "Review Manual CS"),
                ("Ambigu: sales × kantor", "Halo min, saya mau order untuk kantor, minta info harga grosir dong.", "sales", "97,7%", "0,962", "AMBIGU — leksikon `buat kantor`", "Review Manual CS"),
                ("Ambigu: magang × sales", "Kak, apakah ada program magang di bagian sales? Saya mahasiswa.", "magang", "98,5%", "0,974", "AMBIGU — leksikon `magang di bagian sales`", "Review Manual CS"),
                ("Hard test (contoh)", "Min, ready kan sepatu ukuran 42? Saya mau beli dua pasang", "sales", "97,3%", "0,956", "LOLOS", "Sales Lead → CRM & K-Means"),
            ],
            columns=["Skenario", "Pesan yang diketik", "Prediksi", "Conf.", "Margin", "Gate", "Rute"],
        )
        st.dataframe(demo_cases, hide_index=True, use_container_width=True)

        st.markdown(
            """
            <div class="script-box">
                <b>Narasi untuk kasus ambigu (poin penting presentasi):</b><br>
                “Lihat: model sangat yakin (98,8%) bahwa pesan ‘lowongan posisi sales’ itu <b>loker</b>. Tapi kalau
                langsung dirutekan otomatis, unit HR bisa bingung atau salah meneruskan. Karena itu Ambiguity Gate
                menandai pesan ini berdasarkan frasa multitafsir <b>‘posisi sales’</b> dan mengirimnya ke
                <b>antrean Review Manual CS</b> — prediksi model tetap ditampilkan sebagai saran, bukan keputusan akhir.”<br><br>
                <b>Tunjukkan juga:</b> teks hasil preprocessing di bawah grafik probabilitas — “order” menjadi “beli”,
                “gk” menjadi “tidak”, URL/email menjadi token <code>url</code>/<code>email</code>.
                Ini bukti FR-02 bekerja sebelum TF-IDF.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="guide-step">
                <h4>Langkah 3 · 👥 Segmentasi Pelanggan (±2,5 menit)</h4>
                <p><b>Klik:</b> halaman Segmentasi Pelanggan, lalu jelajahi 4 tab:</p>
                <ul>
                    <li><b>Profil & Aksi</b> — tunjukkan 4 kartu persona: Fresh Lead (P1, follow-up segera), Moderate (P2, nurturing),
                    High Outreach Low Response (P3, kurangi broadcast & personalisasi), Dormant (P4, reaktivasi berkala).
                    Tunjukkan heatmap median fitur.</li>
                    <li><b>Sebaran Klaster</b> — proyeksi PCA 2D: 4 kelompok terpisah jelas (struktur sintetis).</li>
                    <li><b>Optimasi K</b> — tunjukkan grafik elbow + silhouette: K=4 silhouette <b>{exp_b.get('silhouette', 0):.4f}</b>,
                    lebih tinggi dari K=2 (<b>{next((r['silhouette'] for r in exp_b.get('k_evaluation', []) if r['k'] == 2), 0):.4f}</b>),
                    K=5 (<b>{next((r['silhouette'] for r in exp_b.get('k_evaluation', []) if r['k'] == 5), 0):.4f}</b>),
                    K=6, K=7. Elbow juga menunjuk K=4. ARI 10 seed = <b>{exp_b.get('ari_stability_mean', 0):.4f}</b>.</li>
                    <li><b>Daftar Kontak</b> — filter segmen “High-Engagement / Fresh Lead”, cari <code>C00003</code>,
                    lalu tunjukkan tombol unduh CSV untuk tim sales.</li>
                </ul>
            </div>
            <div class="script-box">
                <b>Kalimat kunci:</b> “K-Means mengelompokkan kontak berdasarkan <b>kemiripan pola engagement</b> di ruang
                fitur terskala — log1p, imputasi median, StandardScaler — bukan memprediksi probabilitas closing.
                Keputusan transaksi tetap di tangan tim bisnis.”
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="guide-step">
                <h4>Langkah 4 · 🚩 Antrean Review Manual (±45 detik)</h4>
                <p><b>Klik:</b> halaman Antrean Review Manual. Tunjukkan total <b>{exp_a.get('n_review_queue', 0)} item</b>
                (gabungan 80 sampel ambigu + 78 sesi uji yang ter-flag). Coba filter <b>Sumber = ambiguous_sessions</b> dan
                <b>Prediksi intent = sales</b>, lalu tunjukkan grafik distribusi alasan gate.</p>
                <p><b>Poin:</b> gate tidak membuang pesan — ia menahan keputusan otomatis dan memberi CS konteks
                (pesan, saran model, confidence, margin, alasan gate) untuk verifikasi cepat.</p>
            </div>
            <div class="guide-step">
                <h4>Langkah 5 · 📊 Evaluasi & Eksperimen (±1,5 menit)</h4>
                <ul>
                    <li><b>Tab A — Klasifikasi:</b> tabel perbandingan 4 model. Linear SVM terpilih (val Macro F1 0,9624);
                    hard test Macro F1 <b>{hard.get('macro_f1', 0):.4f}</b>, recall sales <b>{hard.get('recall_sales', 0):.4f}</b>.
                    Tunjukkan confusion matrix hard test dan peringatan bahwa satu-satunya error adalah 1 pesan loker → sales.
                    Ingatkan baseline mayoritas hanya 0,10.</li>
                    <li><b>Tab B — Segmentasi vs RFM:</b> Silhouette RFM <b>{rfm.get('rfm_silhouette', 0):.4f}</b> vs K-Means
                    <b>{exp_b.get('silhouette', 0):.4f}</b>; ARI vs RFM <b>{rfm.get('ari_vs_kmeans', 0):.4f}</b> (tinggi = sepakat,
                    tetapi K-Means lebih baik memisahkan). RFM deterministik dan mudah diaudit.</li>
                    <li><b>Tab C — End-to-End:</b> 219 kontak uji → 86 diprediksi sales (88 sejati) → FN <b>{exp_c.get('false_negatives', 0)}</b>,
                    FP <b>{exp_c.get('false_positives', 0)}</b>, kontaminasi <b>{exp_c.get('contamination_rate', 0) * 100:.2f}%</b>.
                    Untuk kontak sales sejati, ARI B vs C = <b>{exp_c.get('ari_b_vs_c_on_true_sales', 0):.4f}</b> dan kecocokan persona 100%.
                    Sebutkan bahwa kontak FP memakai profil engagement bayangan dari data intermediate — simulasi eksplisit,
                    dan Eksperimen C modular sesuai Grand Design.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------ Tab 3
    with tabs[2]:
        st.markdown("### Bank pertanyaan penguji & jawaban singkat")
        st.caption("Latih jawaban dengan angka yang ada di dashboard; jangan berdebat dengan data.")
        qa = [
            (
                "Kenapa split 70/15/15 berdasarkan contact_id, bukan per sesi?",
                "Satu kontak bisa punya 1–3 sesi dengan intent yang sama. Jika split per sesi, sesi milik kontak yang sama bisa masuk train dan test sekaligus (data leakage) sehingga skor terlalu optimis. Split per contact_id memastikan kontak tidak tumpang-tindih antar-himpunan (1.022 / 219 / 219 kontak).",
            ),
            (
                "Kenapa Linear SVM yang dipilih, padahal Naive Bayes nilai validasinya sama?",
                "Keduanya mencapai Macro F1 validasi 0,9624. Sesuai tie-break urutan evaluasi, Linear SVM dipilih. SVM juga dikalibrasi (CalibratedClassifierCV, sigmoid, CV 3) agar menghasilkan probabilitas untuk menghitung margin pada Ambiguity Gate. Multinomial NB tetap ditampilkan sebagai pembanding yang kompetitif.",
            ),
            (
                "Kenapa K = 4? Apakah hanya karena cocok dengan 4 persona?",
                "Tidak. K dipilih murni dari data: silhouette K=4 = 0,6188 adalah yang tertinggi (K=2 0,5863; K=3 0,5436; K=5 0,5525; K=6 0,4528; K=7 0,4562), Elbow Method juga menunjuk K=4, dan ARI 10 seed = 1,0. Kebetulan jumlahnya sama dengan 4 persona bisnis; pemetaan nama persona baru dilakukan setelah K terpilih.",
            ),
            (
                "Silhouette 0,62 tinggi — apakah karena data sintetis?",
                "Ya, ini proof of concept: data sintetis dibangkitkan dari 4 profil persona dengan sebaran terkendali sehingga struktur klaster memang terpisah. Kami tidak mengklaim angka ini akan sama pada data produksi; metrik ini membuktikan pipeline, preprocessing, pemilihan K, dan mekanisme evaluasi bekerja.",
            ),
            (
                "Kenapa Ambiguity Gate butuh leksikon? Bukankah margin cukup?",
                "Model sangat yakin pada frasa yang mirip data pelatihan (margin > 0,9), termasuk pada pesan ambigu. Margin-only hanya menangkap 4 dari 80 sampel ambigu. Leksikon 46 frasa multitafsir menangkap 80/80 (100%), dengan konsekuensi false flag rate 17,2% pada data uji — trade-off yang wajar agar salah routing lintas unit bisa dicegah, dan cakupan otomatis tetap 82,8%.",
            ),
            (
                "Kenapa hard test Macro F1 = 0,9749, bukan 1,0?",
                "Dari 40 pesan tulisan tangan (10 per kelas), hanya 1 pesan berlabel loker yang diprediksi sales. Seluruh 10 pesan sales benar sehingga recall sales = 1,0, tetapi precision sales turun menjadi 0,909 (10/11). Kami sengaja membuat hard test tidak terlalu mudah agar evaluasinya informatif.",
            ),
            (
                "Kenapa hard test lebih tinggi dari data uji (0,9749 vs 0,9545)?",
                "Data uji berisi noise anotasi level kontak (14 pasang kontak sales ↔ non-sales bertukar label) dan template tumpang-tindih, sedangkan hard test adalah pesan relatif bersih dengan label pasti. Perbedaan ini wajar dan sekaligus menguji apakah pipeline tahan terhadap label noise.",
            ),
            (
                "Di Eksperimen C, silhouette C (0,6289) lebih tinggi dari B (0,6188). Apakah kontaminasi malah memperbaiki klaster?",
                "Bukan. Segmentasi C hanya dijalankan pada subset kontak uji yang diprediksi sales (86 kontak), sehingga komposisinya berbeda dari populasi penuh B (586 kontak) — ini efek seleksi, bukan perbaikan. Perbandingan adilnya adalah ARI B vs C pada kontak sales sejati yang sama: 1,0 dan kecocokan persona 100%. Kontaminasi 2,33% (2 FP) menggeser centroid rata-rata 0,16 unit scaled.",
            ),
            (
                "Dari mana data engagement kontak non-sales di Eksperimen C?",
                "Dua kontak false positive tidak punya baris di contact_engagement.csv (yang hanya berisi kontak sales sejati). Untuk mengukur sensitivitas kontaminasi, kami memakai profil bayangan dari data/intermediate/nonsales_engagement_shadow.csv dan menandainya di kolom feature_source. Ini simulasi eksplisit; di produksi fitur tersebut berasal dari CRM yang sama. Eksperimen C juga modular dan bisa dipangkas tanpa memengaruhi A/B.",
            ),
            (
                "Apa kelebihan K-Means dibanding aturan RFM?",
                "Silhouette label K-Means (0,6188) lebih tinggi dari RFM (0,5626), dan ukuran klaster lebih seimbang. ARI K-Means vs RFM 0,8753 menunjukkan keduanya sepakat tinggi, tetapi RFM kaku pada ambang manual (mis. 10 kontak Dormant jatuh ke Moderate). RFM tetap berguna sebagai pembanding yang deterministik dan mudah diaudit.",
            ),
            (
                "Bagaimana kepatuhan UU PDP?",
                "Seluruh data sintetis, tanpa nomor telepon/nama asli; contact_id pseudonim; hanya 6 fitur agregat 30 hari dan label yang disimpan, bukan isi percakapan jangka panjang. Untuk produksi: anonimisasi/pseudonimisasi identitas, enkripsi, kontrol akses berbasis peran, kebijakan retensi, dan dasar hukum pemrosesan sesuai UU No. 27/2022 — tanpa mengubah logika model.",
            ),
            (
                "Apa batasan terbesar sistem ini?",
                "Data sintetis berbasis template membuat metrik klasifikasi tinggi; leksikon ambigu dikurasi manual sehingga perlu diperluas dari temuan antrean review; ambang margin 0,60 jenuh di batas atas pencarian; K-Means tidak memprediksi closing; dan persona bergantung pada anchor sehingga penamaan perlu ditinjau bila distribusi bergeser.",
            ),
        ]
        for i, (q, a) in enumerate(qa, 1):
            st.markdown(f'<div class="qa-q">{i}. {q}</div><div class="qa-a">{a}</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ Tab 4
    with tabs[3]:
        st.markdown("### Jika ada kendala saat demo")
        troubleshooting = pd.DataFrame(
            [
                ("Port 8501 sudah dipakai", "Jalankan di port lain: `conda run -n whatsapp-crm-dm streamlit run app/streamlit_app.py --server.port 8502`, atau hentikan proses lama: `lsof -ti:8501 | xargs kill`."),
                ("Perintah `make` gagal karena conda tidak ditemukan", "Pastikan Miniconda ada di PATH (`conda --version`). Make memakai `conda info --base`; bila perlu set `CONDA_BASE=/Users/<user>/miniconda3`."),
                ("Halaman dashboard kosong / artefak belum lengkap", "Jalankan `make pipeline` lalu refresh. Pipeline membuat model, CSV, grafik, dan metrics.json."),
                ("Perubahan data tidak muncul", "Jalankan `make pipeline` (memakai `--regenerate`). Refresh browser dengan hard reload (Cmd/Ctrl+Shift+R)."),
                ("Dashboard terasa lambat saat pertama dibuka", "Muat halaman sekali sebelum presentasi agar cache `joblib`/CSV/JSON terbentuk. Model dimuat lewat `st.cache_resource`."),
                ("Input teks demo salah ketik / hasil tak terduga", "Jelaskan bahwa preprocessing memetakan slang; gunakan tombol contoh cepat atau daftar pesan di tab Skenario Demo yang sudah teruji."),
                ("Laptop/proyektor bermasalah di tengah demo", "Buka grafik statis di `artifacts/figures/` (PNG) dan `artifacts/metrics.json` sebagai cadangan; tetap lanjutkan narasi."),
                ("Ingin kembali dari Panduan ke Dashboard", "Klik tombol “← Kembali ke Dashboard” di sidebar/halaman, atau hapus `?page=panduan` dari URL."),
            ],
            columns=["Masalah", "Solusi cepat"],
        )
        st.dataframe(troubleshooting, hide_index=True, use_container_width=True)
        st.markdown(
            """
            <div class="guide-step">
                <h4>Rencana cadangan tanpa aplikasi hidup</h4>
                <p>Semua bukti ada sebagai berkas statis: <code>artifacts/metrics.json</code> (semua angka),
                <code>artifacts/figures/</code> (9 grafik PNG), dan CSV evaluasi. Bila Streamlit bermasalah,
                tampilkan grafik elbow/silhouette, PCA, heatmap profil, dan confusion matrix langsung dari folder tersebut.</p>
            </div>
            <div class="guide-callout">
                <b>Jangan panik:</b> penguji menilai pemahaman alur dan keputusan desain. Jika error tak terduga,
                akui singkat, tunjukkan rencana cadangan, lalu lanjut ke poin metrik dan batasan.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------ Tab 5
    with tabs[4]:
        st.markdown("### Checklist latihan & gladi bersih")
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown(
                """
                <div class="guide-step">
                    <h4>H-1 sebelum presentasi</h4>
                    <ul>
                        <li>Jalankan <code>make</code> dari kondisi bersih; pastikan 4 KPI lulus dan 10/10 test lulus.</li>
                        <li>Hafalkan 4 angka KPI: <b>0,9749 · 1,0000 · 0,6188 · 1,0000</b> (hard F1, recall sales, silhouette, ARI).</li>
                        <li>Latih simulasi 2–3 kali dengan stopwatch, target ≤ 9 menit.</li>
                        <li>Bagi peran operator / narator / penjawab dan latih pergantiannya.</li>
                        <li>Siapkan tab dashboard + tab panduan + folder `artifacts/figures/` sebagai cadangan offline.</li>
                    </ul>
                </div>
                <div class="guide-step">
                    <h4>Saat mulai presentasi</h4>
                    <ul>
                        <li>Buka <code>http://localhost:8501</code>; pastikan halaman Ringkasan tampil normal.</li>
                        <li>Perbesar browser (Ctrl/Cmd +) agar angka terbaca proyektor.</li>
                        <li>Mulai dari masalah bisnis, bukan dari istilah teknis.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_r:
            st.markdown(
                """
                <div class="guide-step">
                    <h4>Urutan latihan yang disarankan</h4>
                    <ol>
                        <li><b>Latihan 1 — Hafalan alur:</b> tanpa melihat catatan, tunjukkan 5 halaman berurutan.</li>
                        <li><b>Latihan 2 — Demo input:</b> ketik 4 pesan dari tab Skenario Demo dan ucapkan narasinya.</li>
                        <li><b>Latihan 3 — Tanya-jawab:</b> rekan bertanya 5 pertanyaan acak dari Bank Pertanyaan.</li>
                        <li><b>Gladi bersih:</b> rekam layar, evaluasi kecepatan dan kejelasan angka.</li>
                    </ol>
                </div>
                <div class="guide-step">
                    <h4>Setelah presentasi</h4>
                    <ul>
                        <li>Catat pertanyaan penguji yang belum terjawab untuk perbaikan laporan.</li>
                        <li>Simpan tangkapan layar dashboard final sebagai lampiran.</li>
                        <li>Jangan mengubah dataset/seed setelah gladi bersih agar angka tidak berubah.</li>
                    </ul>
                </div>
                <div class="guide-callout">
                    <b>Kalimat penutup:</b> “Pipeline ini siap dimigrasikan ke data riil karena skemanya kompatibel
                    dan identitas sudah dipseudonimkan; langkah berikutnya adalah kalibrasi pada data produksi dan
                    memperluas leksikon ambiguitas dari antrean review manual.”
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("**Link cepat:**")
        c1, c2 = st.columns(2)
        c1.link_button("🏠 Buka Dashboard", "/", use_container_width=True)
        c2.link_button("📖 Muat ulang Panduan", "/?page=panduan", use_container_width=True)


def main() -> None:
    missing = [str(p) for p in REQUIRED_ARTIFACTS if not p.exists()]
    if missing:
        st.error("Artefak pipeline belum lengkap. Jalankan pipeline terlebih dahulu:")
        st.code("make pipeline\nmake dashboard", language="bash")
        st.write("File yang belum ditemukan:")
        for item in missing:
            st.write(f"- `{item}`")
        return

    metrics = load_metrics()
    in_guide = _current_route() == GUIDE_ROUTE
    page = render_sidebar(metrics, in_guide=in_guide)
    if in_guide:
        render_presentation_guide(metrics)
        return
    if page == "🏠 Ringkasan":
        render_overview(metrics)
    elif page == "💬 Klasifikasi Intent":
        render_intent(metrics)
    elif page == "👥 Segmentasi Pelanggan":
        render_segmentation(metrics)
    elif page == "🚩 Antrean Review Manual":
        render_review(metrics)
    elif page == "📊 Evaluasi & Eksperimen":
        render_evaluation(metrics)


if __name__ == "__main__":
    main()
