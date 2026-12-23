"""Test integrasi untuk dataset, model, segmentasi, dan KPI (setelah pipeline dijalankan)."""
from __future__ import annotations

import json

import joblib
import pandas as pd
import pytest

from src.config import (
    ARTIFACTS_DIR,
    CLASS_LABELS,
    DATA_RAW_DIR,
    FIGURE_DIR,
    K_RANGE,
    PERSONA_ORDER,
    RAW_FEATURES,
    TARGET_ARI,
    TARGET_MACRO_F1,
    TARGET_SALES_RECALL,
    TARGET_SILHOUETTE,
)
from src.data_validation import validate_datasets
from src.intent_model import infer_text
from src.segmentation import rfm_heuristic_segments


def _require(path):
    if not path.exists():
        pytest.skip(f"Artefak belum tersedia: {path}. Jalankan `python -m src.pipeline run-all`.")


@pytest.fixture(scope="module")
def metrics():
    path = ARTIFACTS_DIR / "metrics.json"
    _require(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_dataset_contract_and_validation():
    report = validate_datasets(write_report=False)
    assert report["passed"] is True
    assert report["summary"]["n_sessions"] == 3000
    assert report["summary"]["n_hard_test"] >= 40
    assert report["summary"]["n_ambiguous"] >= 20

    sessions = pd.read_csv(DATA_RAW_DIR / "sessions.csv")
    assert list(sessions.columns) == [
        "session_id", "contact_id", "timestamp_start", "first_message_text", "intent_label"
    ]
    counts = sessions["intent_label"].value_counts().to_dict()
    assert counts == {"sales": 1200, "general": 840, "loker": 510, "magang": 450}

    hard = pd.read_csv(DATA_RAW_DIR / "hard_test.csv")
    assert len(hard) == 40
    assert set(hard["true_intent"].value_counts().to_dict().values()) == {10}

    engagement = pd.read_csv(DATA_RAW_DIR / "contact_engagement.csv")
    assert list(engagement.columns) == ["contact_id"] + RAW_FEATURES
    assert engagement["response_rate"].dropna().between(0, 1).all()
    assert engagement["active_days"].dropna().between(0, 30).all()
    assert engagement["days_since_last_interaction"].dropna().between(0, 30).all()


def test_kpi_targets_met(metrics):
    kpi = metrics["kpi_summary"]
    assert kpi["overall_passed"] is True
    assert kpi["intent_macro_f1_hard_test"]["value"] >= TARGET_MACRO_F1
    assert kpi["intent_sales_recall_hard_test"]["value"] >= TARGET_SALES_RECALL
    assert kpi["segmentation_silhouette"]["value"] >= TARGET_SILHOUETTE
    assert kpi["segmentation_ari_mean"]["value"] >= TARGET_ARI
    assert metrics["experiment_b"]["selected_k"] in K_RANGE
    assert metrics["experiment_b"]["selected_k"] == 4
    assert metrics["experiment_b"]["elbow_k"] == 4


def test_intent_model_bundle_and_inference():
    bundle_path = ARTIFACTS_DIR / "intent_model.joblib"
    _require(bundle_path)
    bundle = joblib.load(bundle_path)
    assert bundle["model_name"] in {
        "Majority Baseline", "Multinomial Naive Bayes", "Logistic Regression", "Linear SVM"
    }
    sales_result = infer_text("Kak, saya mau order 10 pcs produk ini, berapa harganya?", bundle)
    assert sales_result["predicted_intent"] == "sales"
    assert "Sales Lead" in sales_result["routing"]
    assert 0.0 <= sales_result["confidence"] <= 1.0
    assert 0.0 <= sales_result["margin"] <= 1.0
    assert set(sales_result["probabilities"].keys()) == set(CLASS_LABELS)

    ambiguous_result = infer_text("Kak, apakah ada program magang di bagian sales? Saya mahasiswa.", bundle)
    assert ambiguous_result["is_ambiguous"] is True
    assert "Review Manual" in ambiguous_result["routing"]
    assert ambiguous_result["gate_reasons"]


def test_segmentation_bundle_and_profiles():
    seg_path = ARTIFACTS_DIR / "segmentation_model.joblib"
    profiles_path = ARTIFACTS_DIR / "cluster_profiles.csv"
    contacts_path = ARTIFACTS_DIR / "contact_segments.csv"
    _require(seg_path)
    _require(profiles_path)
    _require(contacts_path)

    bundle = joblib.load(seg_path)
    profiles = pd.read_csv(profiles_path)
    contacts = pd.read_csv(contacts_path)
    assert len(profiles) == 4
    assert set(profiles["persona"]) == set(PERSONA_ORDER)
    assert len(contacts) == bundle["n_contacts"]
    assert int(profiles["n_contacts"].sum()) == len(contacts)
    assert abs(float(profiles["share"].sum()) - 1.0) < 1e-6
    assert contacts["persona"].isin(PERSONA_ORDER).all()
    assert bundle["selected_k"] == 4


def test_numeric_pipeline_and_rfm_labels():
    seg_path = ARTIFACTS_DIR / "segmentation_model.joblib"
    _require(seg_path)
    bundle = joblib.load(seg_path)
    engagement = pd.read_csv(DATA_RAW_DIR / "contact_engagement.csv")
    X = bundle["numeric_pipe"].transform(engagement[RAW_FEATURES])
    assert X.shape == (len(engagement), 6)
    assert pd.notna(X).all()
    rfm = rfm_heuristic_segments(engagement)
    assert set(rfm.unique()).issubset(set(PERSONA_ORDER))
    assert len(rfm) == len(engagement)


def test_required_artifacts_and_figures_exist(metrics):
    required = [
        "metrics.json", "validation_report.json", "intent_model.joblib", "segmentation_model.joblib",
        "model_comparison.csv", "intent_predictions_test.csv", "hard_test_predictions.csv",
        "ambiguous_predictions.csv", "review_queue.csv", "k_evaluation.csv",
        "cluster_profiles.csv", "contact_segments.csv", "rfm_contingency.csv",
        "experiment_c_contacts.csv", "experiment_c_share.csv",
    ]
    for name in required:
        assert (ARTIFACTS_DIR / name).exists(), f"Artefak hilang: {name}"
    figures = [
        "elbow_silhouette.png", "ari_stability.png", "cluster_pca.png",
        "cluster_profile_heatmap.png", "rfm_comparison.png", "intent_model_comparison.png",
        "intent_confusion_matrix_hard_test.png", "intent_confusion_matrix_test.png",
        "experiment_c_shift.png",
    ]
    for name in figures:
        assert (FIGURE_DIR / name).exists(), f"Grafik hilang: {name}"
    assert metrics["experiment_c"]["n_test_contacts"] > 0
    assert metrics["ambiguity_gate"]["ambiguous_dataset"]["flag_rate"] >= 0.8
