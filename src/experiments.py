"""Orkestrasi Eksperimen A (Klasifikasi), B (Segmentasi), C (End-to-End) + penyimpanan artefak."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.config import (
    ARTIFACTS_DIR,
    CLASS_LABELS,
    DATA_INTERMEDIATE_DIR,
    DATA_RAW_DIR,
    FEATURE_DISPLAY,
    FIGURE_DIR,
    K_RANGE,
    PERSONA_DORMANT,
    PERSONA_FRESH,
    PERSONA_META,
    PERSONA_MODERATE,
    PERSONA_ORDER,
    PERSONA_OUTREACH,
    RAW_FEATURES,
    RANDOM_SEED,
    REFERENCE_DATE,
    TARGET_ARI,
    TARGET_MACRO_F1,
    TARGET_SALES_RECALL,
    TARGET_SILHOUETTE,
)
from src.data_generation import generate_all
from src.data_validation import validate_datasets
from src.intent_model import (
    MODEL_NAMES,
    build_pipeline,
    compute_gate_metrics,
    evaluate_predictions,
    make_ambiguous_flag_frame,
    make_hard_test_prediction_frame,
    make_test_prediction_frame,
    predict_with_scores,
    select_margin_threshold,
    split_sessions_by_contact,
)
from src.preprocessing import build_numeric_pipeline, fit_numeric_pipeline
from src.reporting import (
    plot_ari_stability,
    plot_cluster_evaluation,
    plot_cluster_pca,
    plot_cluster_profile_heatmap,
    plot_confusion_matrix,
    plot_experiment_c_share,
    plot_model_comparison,
    plot_rfm_contingency,
)
from src.segmentation import (
    assign_personas,
    build_cluster_profiles,
    build_contact_segments,
    evaluate_k_range,
    fit_final_kmeans,
    rfm_benchmark,
    select_k,
)

PERSONA_SHORT = {
    PERSONA_FRESH: "Fresh Lead",
    PERSONA_MODERATE: "Moderate",
    PERSONA_OUTREACH: "High Outreach",
    PERSONA_DORMANT: "Dormant",
}


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ---------------------------------------------------------------------------
# Eksperimen A: Klasifikasi Intent + Ambiguity Gate
# ---------------------------------------------------------------------------

def run_experiment_a(
    sessions_df: pd.DataFrame,
    ambiguous_df: pd.DataFrame,
    hard_test_df: pd.DataFrame,
    artifacts_dir: Path = ARTIFACTS_DIR,
    figure_dir: Path = FIGURE_DIR,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    artifacts_dir = Path(artifacts_dir)
    figure_dir = Path(figure_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, split_info = split_sessions_by_contact(sessions_df, seed=seed)
    print(
        f"[Eksperimen A] Split berbasis kontak: train={split_info['n_train_sessions']} sesi/"
        f"{split_info['n_train_contacts']} kontak, val={split_info['n_val_sessions']} sesi, "
        f"test={split_info['n_test_sessions']} sesi"
    )

    pipelines: Dict[str, Any] = {}
    metrics_by_model: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []

    y_train = train_df["intent_label"].tolist()
    y_val = val_df["intent_label"].tolist()
    y_test = test_df["intent_label"].tolist()
    y_hard = hard_test_df["true_intent"].tolist()
    x_train = train_df["first_message_text"].astype(str).tolist()
    x_val = val_df["first_message_text"].astype(str).tolist()
    x_test = test_df["first_message_text"].astype(str).tolist()
    x_hard = hard_test_df["message_text"].astype(str).tolist()

    for name in MODEL_NAMES:
        pipe = build_pipeline(name, seed=seed)
        pipe.fit(x_train, y_train)
        pipelines[name] = pipe
        model_metrics = {
            "val": evaluate_predictions(y_val, pipe.predict(x_val)),
            "test": evaluate_predictions(y_test, pipe.predict(x_test)),
            "hard_test": evaluate_predictions(y_hard, pipe.predict(x_hard)),
        }
        metrics_by_model[name] = model_metrics
        for split_name in ["val", "test", "hard_test"]:
            m = model_metrics[split_name]
            comparison_rows.append(
                {
                    "model": name,
                    "split": split_name,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "weighted_f1": m["weighted_f1"],
                    "recall_sales": m["recall_sales"],
                    "precision_sales": m["precision_sales"],
                    "f1_sales": m["f1_sales"],
                    "n_samples": m["n_samples"],
                }
            )
        print(
            f"  - {name:26s} | val macro-F1={model_metrics['val']['macro_f1']:.4f} | "
            f"test macro-F1={model_metrics['test']['macro_f1']:.4f} | "
            f"hard macro-F1={model_metrics['hard_test']['macro_f1']:.4f}, "
            f"recall sales={model_metrics['hard_test']['recall_sales']:.4f}"
        )

    comparison_df = pd.DataFrame(comparison_rows)

    # Pilih model terbaik berdasarkan Macro F1 validasi; tie-break Recall Sales validasi
    best_name = max(
        MODEL_NAMES,
        key=lambda n: (
            metrics_by_model[n]["val"]["macro_f1"],
            metrics_by_model[n]["val"]["recall_sales"],
            metrics_by_model[n]["hard_test"]["macro_f1"],
        ),
    )
    best_pipe = pipelines[best_name]
    print(f"[Eksperimen A] Model terpilih: {best_name}")

    # Ambiguity Gate: ambang margin dari validasi (clear) vs ambiguous_sessions
    amb_texts = ambiguous_df["first_message_text"].astype(str).tolist()
    val_res = predict_with_scores(best_pipe, x_val)
    amb_res = predict_with_scores(best_pipe, amb_texts)
    threshold_info = select_margin_threshold(amb_res["margin"], val_res["margin"])
    margin_threshold = float(threshold_info["threshold"])

    bundle: Dict[str, Any] = {
        "model_name": best_name,
        "pipeline": best_pipe,
        "labels": list(CLASS_LABELS),
        "margin_threshold": margin_threshold,
        "seed": seed,
        "split_info": {k: v for k, v in split_info.items() if not k.endswith("contact_ids")},
        "n_tfidf_features": int(len(best_pipe.named_steps["tfidf"].vocabulary_)),
    }

    gate_metrics = compute_gate_metrics(bundle, ambiguous_df, test_df, val_df)
    gate_metrics["threshold_selection"] = threshold_info

    # Frame prediksi & antrean review manual
    test_pred_df = make_test_prediction_frame(test_df, best_pipe, margin_threshold)
    hard_pred_df = make_hard_test_prediction_frame(hard_test_df, best_pipe, margin_threshold)
    amb_flag_df = make_ambiguous_flag_frame(ambiguous_df, best_pipe, margin_threshold)

    review_frames = []
    amb_flagged = amb_flag_df[amb_flag_df["is_ambiguous"]].copy()
    if len(amb_flagged):
        review_frames.append(
            pd.DataFrame(
                {
                    "source": "ambiguous_sessions",
                    "session_id": amb_flagged["session_id"],
                    "contact_id": amb_flagged["contact_id"],
                    "first_message_text": amb_flagged["first_message_text"],
                    "predicted_intent": amb_flagged["predicted_intent"],
                    "confidence": amb_flagged["confidence"],
                    "margin": amb_flagged["margin"],
                    "gate_reason": amb_flagged["gate_reason"],
                    "reference_intent": amb_flagged["ground_truth_intent"],
                }
            )
        )
    test_flagged = test_pred_df[test_pred_df["is_ambiguous"]].copy()
    if len(test_flagged):
        review_frames.append(
            pd.DataFrame(
                {
                    "source": "test_split",
                    "session_id": test_flagged["session_id"],
                    "contact_id": test_flagged["contact_id"],
                    "first_message_text": test_flagged["first_message_text"],
                    "predicted_intent": test_flagged["predicted_intent"],
                    "confidence": test_flagged["confidence"],
                    "margin": test_flagged["margin"],
                    "gate_reason": test_flagged["gate_reason"],
                    "reference_intent": test_flagged["true_intent"],
                }
            )
        )
    if review_frames:
        review_queue = pd.concat(review_frames, ignore_index=True).sort_values(
            ["margin", "session_id"]
        ).reset_index(drop=True)
    else:
        review_queue = pd.DataFrame(
            columns=[
                "source", "session_id", "contact_id", "first_message_text", "predicted_intent",
                "confidence", "margin", "gate_reason", "reference_intent",
            ]
        )
    review_queue.insert(0, "review_id", [f"R{i:04d}" for i in range(1, len(review_queue) + 1)])

    selected_test_metrics = metrics_by_model[best_name]["test"]
    selected_hard_metrics = metrics_by_model[best_name]["hard_test"]

    # Simpan artefak Eksperimen A
    joblib.dump(bundle, artifacts_dir / "intent_model.joblib")
    comparison_df.to_csv(artifacts_dir / "model_comparison.csv", index=False)
    test_pred_df.to_csv(artifacts_dir / "intent_predictions_test.csv", index=False)
    hard_pred_df.to_csv(artifacts_dir / "hard_test_predictions.csv", index=False)
    amb_flag_df.to_csv(artifacts_dir / "ambiguous_predictions.csv", index=False)
    review_queue.to_csv(artifacts_dir / "review_queue.csv", index=False)

    plot_model_comparison(comparison_df, figure_dir / "intent_model_comparison.png")
    labels = selected_hard_metrics["labels"]
    plot_confusion_matrix(
        selected_hard_metrics["confusion_matrix"],
        labels,
        f"Confusion Matrix Hard Test — {best_name}",
        figure_dir / "intent_confusion_matrix_hard_test.png",
    )
    plot_confusion_matrix(
        selected_test_metrics["confusion_matrix"],
        labels,
        f"Confusion Matrix Data Uji — {best_name}",
        figure_dir / "intent_confusion_matrix_test.png",
        cmap="Greens",
    )

    kpi_macro = float(selected_hard_metrics["macro_f1"])
    kpi_recall = float(selected_hard_metrics["recall_sales"])
    metrics: Dict[str, Any] = {
        "split": {k: v for k, v in split_info.items() if not k.endswith("contact_ids")},
        "model_comparison": {
            name: {
                split_name: {
                    key: metrics_by_model[name][split_name][key]
                    for key in [
                        "accuracy",
                        "macro_f1",
                        "weighted_f1",
                        "recall_sales",
                        "precision_sales",
                        "f1_sales",
                    ]
                }
                for split_name in ["val", "test", "hard_test"]
            }
            for name in MODEL_NAMES
        },
        "best_model": best_name,
        "selected_model_test": {
            key: selected_test_metrics[key]
            for key in ["accuracy", "macro_f1", "weighted_f1", "recall_sales", "precision_sales", "f1_sales"]
        },
        "selected_model_test_per_class": selected_test_metrics["per_class"],
        "selected_model_test_confusion_matrix": selected_test_metrics["confusion_matrix"],
        "selected_model_hard_test": {
            key: selected_hard_metrics[key]
            for key in ["accuracy", "macro_f1", "weighted_f1", "recall_sales", "precision_sales", "f1_sales"]
        },
        "selected_model_hard_test_per_class": selected_hard_metrics["per_class"],
        "selected_model_hard_test_confusion_matrix": selected_hard_metrics["confusion_matrix"],
        "selected_model_hard_test_report_text": selected_hard_metrics["report_text"],
        "kpi": {
            "macro_f1_target": TARGET_MACRO_F1,
            "sales_recall_target": TARGET_SALES_RECALL,
            "macro_f1_hard_test": kpi_macro,
            "sales_recall_hard_test": kpi_recall,
            "passed": bool(kpi_macro >= TARGET_MACRO_F1 and kpi_recall >= TARGET_SALES_RECALL),
        },
        "ambiguity_gate": gate_metrics,
        "n_review_queue": int(len(review_queue)),
        "n_tfidf_features": bundle["n_tfidf_features"],
    }

    return {
        "metrics": metrics,
        "bundle": bundle,
        "comparison_df": comparison_df,
        "test_pred_df": test_pred_df,
        "hard_pred_df": hard_pred_df,
        "amb_flag_df": amb_flag_df,
        "review_queue": review_queue,
        "split": (train_df, val_df, test_df, split_info),
    }


# ---------------------------------------------------------------------------
# Eksperimen B: Segmentasi K-Means Ground Truth
# ---------------------------------------------------------------------------

def run_experiment_b(
    engagement_df: pd.DataFrame,
    artifacts_dir: Path = ARTIFACTS_DIR,
    figure_dir: Path = FIGURE_DIR,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    artifacts_dir = Path(artifacts_dir)
    figure_dir = Path(figure_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    engagement_df = engagement_df.reset_index(drop=True)
    pipe = fit_numeric_pipeline(engagement_df)
    X_scaled = pipe.transform(engagement_df[RAW_FEATURES])
    print(f"[Eksperimen B] Matriks fitur engagement: {X_scaled.shape[0]} kontak x {X_scaled.shape[1]} fitur")

    k_eval_rows, _ = evaluate_k_range(X_scaled, k_values=K_RANGE, seeds=list(range(seed, seed + 10)))
    selected_k, elbow_k, selected_sil, selected_ari = select_k(k_eval_rows)
    kmeans = fit_final_kmeans(X_scaled, selected_k, seed=seed)
    labels = kmeans.labels_.astype(int)
    final_sil = float(silhouette_score(X_scaled, labels))
    cluster_to_persona = assign_personas(kmeans, pipe, selected_k)
    profiles = build_cluster_profiles(engagement_df[RAW_FEATURES], labels, cluster_to_persona)
    contact_segments = build_contact_segments(engagement_df, labels, cluster_to_persona)
    personas_ordered = np.array([cluster_to_persona[int(lbl)] for lbl in labels])

    rfm = rfm_benchmark(engagement_df, X_scaled, personas_ordered)
    rfm_labels = rfm.pop("rfm_labels")
    contact_segments = contact_segments.merge(
        pd.DataFrame({"contact_id": engagement_df["contact_id"].values, "rfm_persona": rfm_labels}),
        on="contact_id",
        how="left",
    )

    k_eval_df = pd.DataFrame(k_eval_rows)
    contingency_df = pd.crosstab(
        pd.Categorical(personas_ordered, categories=PERSONA_ORDER),
        pd.Categorical(rfm_labels, categories=PERSONA_ORDER),
        rownames=["kmeans_persona"],
        colnames=["rfm_persona"],
        dropna=False,
    )

    seg_bundle: Dict[str, Any] = {
        "numeric_pipe": pipe,
        "kmeans": kmeans,
        "selected_k": int(selected_k),
        "elbow_k": int(elbow_k),
        "cluster_to_persona": {int(k): str(v) for k, v in cluster_to_persona.items()},
        "feature_names": list(RAW_FEATURES),
        "persona_order": list(PERSONA_ORDER),
        "silhouette": final_sil,
        "ari_mean": selected_ari,
        "seed": seed,
        "n_contacts": int(len(engagement_df)),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(seg_bundle, artifacts_dir / "segmentation_model.joblib")
    k_eval_df.to_csv(artifacts_dir / "k_evaluation.csv", index=False)
    profiles.to_csv(artifacts_dir / "cluster_profiles.csv", index=False)
    contact_segments.to_csv(artifacts_dir / "contact_segments.csv", index=False)
    contingency_df.to_csv(artifacts_dir / "rfm_contingency.csv")

    plot_cluster_evaluation(
        k_eval_df, selected_k, elbow_k, figure_dir / "elbow_silhouette.png"
    )
    plot_ari_stability(k_eval_df, selected_k, figure_dir / "ari_stability.png")
    plot_cluster_pca(X_scaled, personas_ordered.tolist(), figure_dir / "cluster_pca.png")
    plot_cluster_profile_heatmap(profiles, figure_dir / "cluster_profile_heatmap.png")
    plot_rfm_contingency(contingency_df, figure_dir / "rfm_comparison.png")

    rfm_sil = rfm["rfm_silhouette"]
    rfm_ari = rfm["ari_vs_kmeans"]
    metrics: Dict[str, Any] = {
        "n_contacts": int(len(engagement_df)),
        "selected_k": int(selected_k),
        "elbow_k": int(elbow_k),
        "silhouette": final_sil,
        "ari_stability_mean": float(selected_ari),
        "ari_stability_min": float(
            k_eval_df.loc[k_eval_df["k"] == selected_k, "ari_min"].iloc[0]
        ),
        "k_evaluation": k_eval_df.to_dict(orient="records"),
        "cluster_to_persona": {str(k): v for k, v in cluster_to_persona.items()},
        "cluster_profiles": profiles.to_dict(orient="records"),
        "rfm_benchmark": {
            **rfm,
            "rfm_silhouette": rfm_sil,
            "ari_vs_kmeans": rfm_ari,
        },
        "kpi": {
            "silhouette_target": TARGET_SILHOUETTE,
            "ari_target": TARGET_ARI,
            "silhouette": final_sil,
            "ari_mean": float(selected_ari),
            "passed": bool(final_sil >= TARGET_SILHOUETTE and selected_ari >= TARGET_ARI),
        },
        "selected_k_lambda_note": (
            "K terpilih = argmax Silhouette Coefficient pada rentang K=2..7; "
            "K elbow dilaporkan sebagai verifikasi titik infleksi inertia."
        ),
    }
    print(
        f"[Eksperimen B] K terpilih={selected_k} (elbow={elbow_k}) | "
        f"Silhouette={final_sil:.4f} | ARI rata-rata={selected_ari:.4f}"
    )
    print("[Eksperimen B] Persona:", {k: v for k, v in cluster_to_persona.items()})

    return {
        "metrics": metrics,
        "bundle": seg_bundle,
        "k_eval_df": k_eval_df,
        "profiles": profiles,
        "contact_segments": contact_segments,
        "contingency_df": contingency_df,
        "X_scaled": X_scaled,
        "labels": labels,
        "personas_ordered": personas_ordered,
        "rfm_labels": rfm_labels,
    }


# ---------------------------------------------------------------------------
# Eksperimen C: Evaluasi Pipeline Integrasi End-to-End + Error Propagation
# ---------------------------------------------------------------------------

def run_experiment_c(
    intent_bundle: Dict[str, Any],
    split_pack: Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]],
    engagement_df: pd.DataFrame,
    shadow_df: pd.DataFrame,
    seg_bundle: Dict[str, Any],
    artifacts_dir: Path = ARTIFACTS_DIR,
    figure_dir: Path = FIGURE_DIR,
) -> Dict[str, Any]:
    artifacts_dir = Path(artifacts_dir)
    figure_dir = Path(figure_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, split_info = split_pack
    intent_pipe = intent_bundle["pipeline"]
    sales_index = list(intent_bundle["labels"]).index("sales")

    texts = test_df["first_message_text"].astype(str).tolist()
    res = predict_with_scores(intent_pipe, texts)
    test_pred = test_df.copy().reset_index(drop=True)
    test_pred["predicted_intent"] = res["labels"].astype(str)
    test_pred["p_sales"] = res["probabilities"][:, sales_index]

    contact_agg = (
        test_pred.groupby("contact_id")
        .agg(
            true_contact_intent=("intent_label", "first"),
            predicted_sales=("predicted_intent", lambda s: bool((s == "sales").any())),
            n_sessions=("session_id", "count"),
            max_sales_prob=("p_sales", "max"),
            predicted_intents=("predicted_intent", lambda s: "|".join(sorted(set(s)))),
        )
        .reset_index()
    )
    contact_agg["true_is_sales"] = contact_agg["true_contact_intent"] == "sales"

    true_sales_test = contact_agg[contact_agg["true_is_sales"]]
    true_nonsales_test = contact_agg[~contact_agg["true_is_sales"]]
    predicted_sales = contact_agg[contact_agg["predicted_sales"]]

    fn_mask = contact_agg["true_is_sales"] & ~contact_agg["predicted_sales"]
    fp_mask = ~contact_agg["true_is_sales"] & contact_agg["predicted_sales"]
    false_negatives = int(fn_mask.sum())
    false_positives = int(fp_mask.sum())

    # Semua kontak yang diprediksi sales dialirkan ke modul segmentasi.
    # Kontak true-sales memakai profil contact_engagement.csv; false positive memakai
    # profil bayangan non-sales (simulasi kontaminasi, file intermediate).
    features_all = pd.concat(
        [
            engagement_df[["contact_id"] + RAW_FEATURES].assign(feature_source="ground_truth_sales"),
            shadow_df[["contact_id"] + RAW_FEATURES].assign(feature_source="nonsales_shadow"),
        ],
        ignore_index=True,
    )
    selected = predicted_sales.merge(features_all, on="contact_id", how="left")
    missing_features = selected[RAW_FEATURES].isna().all(axis=1).sum()
    if missing_features:
        selected = selected[~selected[RAW_FEATURES].isna().all(axis=1)].reset_index(drop=True)

    selected = selected.reset_index(drop=True)

    # Fit pipeline segmentasi end-to-end pada himpunan predicted-sales
    pipe_c = fit_numeric_pipeline(selected)
    X_c = pipe_c.transform(selected[RAW_FEATURES])
    k = int(seg_bundle["selected_k"])
    kmeans_c = fit_final_kmeans(X_c, k, seed=seg_bundle["seed"])
    labels_c = kmeans_c.labels_.astype(int)
    sil_c = float(silhouette_score(X_c, labels_c))
    mapping_c = assign_personas(kmeans_c, pipe_c, k)
    personas_c = np.array([mapping_c[int(lbl)] for lbl in labels_c])

    selected["cluster_c"] = labels_c
    selected["persona_c"] = personas_c
    selected["priority_c"] = [PERSONA_META.get(p, PERSONA_META[PERSONA_MODERATE])["priority"] for p in personas_c]

    # Persona kontak berdasarkan model ground truth Eksperimen B (untuk kontak true-sales)
    pipe_b = seg_bundle["numeric_pipe"]
    kmeans_b = seg_bundle["kmeans"]
    mapping_b = seg_bundle["cluster_to_persona"]
    X_sel_b = pipe_b.transform(selected[RAW_FEATURES])
    labels_b_all = kmeans_b.predict(X_sel_b)
    selected["persona_b"] = [mapping_b[int(lbl)] for lbl in labels_b_all]

    # Perbandingan pada kontak true-sales yang sama
    common = selected[selected["true_is_sales"]].copy()
    if len(common) > 1:
        ari_b_vs_c = float(adjusted_rand_score(common["persona_b"], common["persona_c"]))
        agreement = float((common["persona_b"] == common["persona_c"]).mean())
        cm_bc = pd.crosstab(common["persona_b"], common["persona_c"]).to_dict(orient="index")
    else:  # pragma: no cover
        ari_b_vs_c = float("nan")
        agreement = float("nan")
        cm_bc = {}

    # Pergeseran share persona: B (ground truth penuh) vs C (end-to-end)
    profiles_b_path = artifacts_dir / "cluster_profiles.csv"
    if profiles_b_path.exists():
        profiles_b = pd.read_csv(profiles_b_path)
        share_b_map = dict(zip(profiles_b["persona"], profiles_b["share"]))
    else:  # fallback dari model bundle: hitung pada seluruh engagement_df
        b_personas_all = np.array([mapping_b[int(lbl)] for lbl in kmeans_b.labels_])
        vc = pd.Series(b_personas_all).value_counts(normalize=True).to_dict()
        share_b_map = {p: float(vc.get(p, 0.0)) for p in PERSONA_ORDER}

    share_c_map = {
        p: float((selected["persona_c"] == p).mean()) if len(selected) else 0.0 for p in PERSONA_ORDER
    }
    share_rows = []
    for p in PERSONA_ORDER:
        share_b = float(share_b_map.get(p, 0.0))
        share_c = float(share_c_map.get(p, 0.0))
        share_rows.append(
            {
                "persona": p,
                "persona_short": PERSONA_SHORT.get(p, p),
                "share_B": share_b,
                "share_C": share_c,
                "shift_pp": (share_c - share_b) * 100.0,
            }
        )
    share_df = pd.DataFrame(share_rows)
    share_long = pd.concat(
        [
            share_df[["persona_short", "share_B"]].rename(columns={"share_B": "share"}).assign(
                scenario="Eksperimen B (Ground Truth)"
            ),
            share_df[["persona_short", "share_C"]].rename(columns={"share_C": "share"}).assign(
                scenario="Eksperimen C (End-to-End)"
            ),
        ],
        ignore_index=True,
    )

    # Pergeseran centroid pada ruang scaled model B (common space)
    log_b_path = None
    centroid_shift: Dict[str, float] = {}
    b_centroids = {}
    c_medians = selected.groupby("persona_c")[RAW_FEATURES].median()
    for p in PERSONA_ORDER:
        if p in mapping_b.values() and p in c_medians.index:
            cluster_id_b = [cid for cid, persona in mapping_b.items() if persona == p]
            if not cluster_id_b:
                continue
            cid = cluster_id_b[0]
            b_centroid = kmeans_b.cluster_centers_[cid]
            # Transformasi median C memakai pipeline B agar berada pada ruang skala yang sama
            c_vec = pipe_b.transform(c_medians.loc[[p]])[0]
            centroid_shift[p] = float(np.linalg.norm(c_vec - b_centroid))
    mean_shift = float(np.mean(list(centroid_shift.values()))) if centroid_shift else float("nan")

    # Metrik
    n_test_contacts = int(len(contact_agg))
    n_true_sales_test = int(len(true_sales_test))
    n_true_nonsales_test = int(len(true_nonsales_test))
    n_pred_sales = int(len(predicted_sales))
    metrics: Dict[str, Any] = {
        "n_test_contacts": n_test_contacts,
        "n_true_sales_test_contacts": n_true_sales_test,
        "n_true_nonsales_test_contacts": n_true_nonsales_test,
        "n_predicted_sales_contacts": n_pred_sales,
        "n_contacts_segmented": int(len(selected)),
        "n_missing_feature_contacts": int(missing_features),
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "false_negative_rate": float(false_negatives / n_true_sales_test) if n_true_sales_test else 0.0,
        "false_positive_rate": float(false_positives / n_true_nonsales_test) if n_true_nonsales_test else 0.0,
        "contamination_rate": float(false_positives / n_pred_sales) if n_pred_sales else 0.0,
        "selected_share_of_test_contacts": float(n_pred_sales / n_test_contacts) if n_test_contacts else 0.0,
        "true_sales_recall_contact_level": float(1 - false_negatives / n_true_sales_test)
        if n_true_sales_test
        else 0.0,
        "silhouette_b_full": float(seg_bundle["silhouette"]),
        "silhouette_c": sil_c,
        "ari_b_vs_c_on_true_sales": ari_b_vs_c,
        "persona_agreement_on_true_sales": agreement,
        "contingency_b_vs_c_on_true_sales": cm_bc,
        "centroid_shift_scaled_l2_by_persona": centroid_shift,
        "mean_centroid_shift_scaled_l2": mean_shift,
        "share_b": {p: float(share_b_map.get(p, 0.0)) for p in PERSONA_ORDER},
        "share_c": {p: float(share_c_map.get(p, 0.0)) for p in PERSONA_ORDER},
        "share_shift_pp": {row["persona"]: float(row["shift_pp"]) for row in share_rows},
        "k_selected": k,
        "caveat": (
            "Kontak false positive (non-sales yang diprediksi sales) memperoleh profil engagement "
            "bayangan dari data/intermediate/nonsales_engagement_shadow.csv semata-mata untuk mengukur "
            "sensitivitas kontaminasi klaster pada Eksperimen C."
        ),
    }

    selected_out = selected.copy()
    # Urutkan kolom agar mudah dibaca di dashboard
    base_cols = [
        "contact_id", "true_contact_intent", "predicted_intents", "predicted_sales",
        "max_sales_prob", "n_sessions", "true_is_sales", "feature_source",
    ] + RAW_FEATURES + ["cluster_c", "persona_c", "priority_c", "persona_b"]
    selected_out = selected_out[[c for c in base_cols if c in selected_out.columns]]
    selected_out.to_csv(artifacts_dir / "experiment_c_contacts.csv", index=False)
    share_df.to_csv(artifacts_dir / "experiment_c_share.csv", index=False)
    plot_experiment_c_share(share_long, figure_dir / "experiment_c_shift.png")

    print(
        f"[Eksperimen C] Test contacts={n_test_contacts} | pred sales={n_pred_sales} | "
        f"FN={false_negatives}, FP={false_positives} | kontaminasi={metrics['contamination_rate']:.2%} | "
        f"Silhouette C={sil_c:.4f}"
    )

    return {
        "metrics": metrics,
        "share_df": share_df,
        "selected_contacts": selected_out,
    }


# ---------------------------------------------------------------------------
# Pipeline utama
# ---------------------------------------------------------------------------

def run_all(
    seed: int = RANDOM_SEED,
    regenerate: bool = False,
    raw_dir: Path = DATA_RAW_DIR,
    intermediate_dir: Path = DATA_INTERMEDIATE_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    figure_dir: Path = FIGURE_DIR,
) -> Dict[str, Any]:
    raw_dir = Path(raw_dir)
    intermediate_dir = Path(intermediate_dir)
    artifacts_dir = Path(artifacts_dir)
    figure_dir = Path(figure_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    required = [
        raw_dir / "sessions.csv",
        raw_dir / "ambiguous_sessions.csv",
        raw_dir / "contact_engagement.csv",
        raw_dir / "hard_test.csv",
        intermediate_dir / "nonsales_engagement_shadow.csv",
    ]
    if regenerate or not all(p.exists() for p in required):
        print("[Data] Membuat 4 dataset sintetis + profil shadow non-sales...")
        generate_all(raw_dir=raw_dir, intermediate_dir=intermediate_dir, seed=seed)

    print("[Validasi] Memeriksa skema, tipe data, dan integritas relasi...")
    validation_report = validate_datasets(raw_dir=raw_dir, write_report=True, artifacts_dir=artifacts_dir)
    print(
        f"[Validasi] PASSED {validation_report['passed_checks']}/{validation_report['total_checks']} checks"
    )

    sessions_df = pd.read_csv(raw_dir / "sessions.csv")
    ambiguous_df = pd.read_csv(raw_dir / "ambiguous_sessions.csv")
    engagement_df = pd.read_csv(raw_dir / "contact_engagement.csv")
    hard_test_df = pd.read_csv(raw_dir / "hard_test.csv")
    shadow_df = pd.read_csv(intermediate_dir / "nonsales_engagement_shadow.csv")

    exp_a = run_experiment_a(
        sessions_df, ambiguous_df, hard_test_df, artifacts_dir=artifacts_dir, figure_dir=figure_dir, seed=seed
    )
    exp_b = run_experiment_b(
        engagement_df, artifacts_dir=artifacts_dir, figure_dir=figure_dir, seed=seed
    )
    exp_c = run_experiment_c(
        exp_a["bundle"],
        exp_a["split"],
        engagement_df,
        shadow_df,
        exp_b["bundle"],
        artifacts_dir=artifacts_dir,
        figure_dir=figure_dir,
    )

    kpi_macro = exp_a["metrics"]["kpi"]["macro_f1_hard_test"]
    kpi_recall = exp_a["metrics"]["kpi"]["sales_recall_hard_test"]
    kpi_sil = exp_b["metrics"]["silhouette"]
    kpi_ari = exp_b["metrics"]["ari_stability_mean"]
    kpi_summary = {
        "intent_macro_f1_hard_test": {
            "value": kpi_macro,
            "target": TARGET_MACRO_F1,
            "passed": bool(kpi_macro >= TARGET_MACRO_F1),
        },
        "intent_sales_recall_hard_test": {
            "value": kpi_recall,
            "target": TARGET_SALES_RECALL,
            "passed": bool(kpi_recall >= TARGET_SALES_RECALL),
        },
        "segmentation_silhouette": {
            "value": kpi_sil,
            "target": TARGET_SILHOUETTE,
            "passed": bool(kpi_sil >= TARGET_SILHOUETTE),
        },
        "segmentation_ari_mean": {
            "value": kpi_ari,
            "target": TARGET_ARI,
            "passed": bool(kpi_ari >= TARGET_ARI),
        },
        "overall_passed": bool(
            kpi_macro >= TARGET_MACRO_F1
            and kpi_recall >= TARGET_SALES_RECALL
            and kpi_sil >= TARGET_SILHOUETTE
            and kpi_ari >= TARGET_ARI
        ),
    }

    metrics: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "architecture_reference_date": REFERENCE_DATE,
        "dataset": {
            "n_sessions": int(len(sessions_df)),
            "n_contacts": int(sessions_df["contact_id"].nunique()),
            "n_sales_contacts": int(len(engagement_df)),
            "n_ambiguous": int(len(ambiguous_df)),
            "n_hard_test": int(len(hard_test_df)),
            "class_distribution": sessions_df["intent_label"].value_counts(normalize=True).round(4).to_dict(),
            "class_counts": sessions_df["intent_label"].value_counts().to_dict(),
            "feature_display": FEATURE_DISPLAY,
            "validation": {
                "passed": validation_report["passed"],
                "passed_checks": validation_report["passed_checks"],
                "total_checks": validation_report["total_checks"],
            },
        },
        "experiment_a": exp_a["metrics"],
        "ambiguity_gate": exp_a["metrics"]["ambiguity_gate"],
        "experiment_b": exp_b["metrics"],
        "experiment_c": exp_c["metrics"],
        "kpi_summary": kpi_summary,
    }

    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(metrics), f, indent=2, ensure_ascii=False)

    print("\n=== RINGKASAN KPI ===")
    for key, value in kpi_summary.items():
        if key == "overall_passed":
            print(f"  overall_passed: {value}")
        else:
            status = "LULUS" if value["passed"] else "BELUM"
            print(f"  {key}: {value['value']:.4f} (target {value['target']:.2f}) -> {status}")

    return metrics
