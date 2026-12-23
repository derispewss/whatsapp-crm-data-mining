"""FR-02, FR-03, FR-04: Text preprocessing, klasifikasi intent, dan Ambiguity Gate."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    AMBIGUOUS_PHRASES,
    CLASS_LABELS,
    RANDOM_SEED,
    ROUTING_MAP,
    TARGET_MACRO_F1,
    TARGET_SALES_RECALL,
)
from src.preprocessing import normalize_text

MODEL_NAMES = [
    "Majority Baseline",
    "Multinomial Naive Bayes",
    "Logistic Regression",
    "Linear SVM",
]


def build_text_vectorizer() -> TfidfVectorizer:
    """TF-IDF word n-gram (1,2) dengan preprocessing teks Bahasa Indonesia."""
    return TfidfVectorizer(
        preprocessor=normalize_text,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )


def build_model(name: str, seed: int = RANDOM_SEED):
    if name == "Majority Baseline":
        return DummyClassifier(strategy="most_frequent")
    if name == "Multinomial Naive Bayes":
        return MultinomialNB(alpha=0.5)
    if name == "Logistic Regression":
        return LogisticRegression(
            max_iter=3000,
            random_state=seed,
            class_weight="balanced",
            C=5.0,
        )
    if name == "Linear SVM":
        base = LinearSVC(
            random_state=seed,
            class_weight="balanced",
            C=1.0,
            max_iter=10000,
        )
        return CalibratedClassifierCV(estimator=base, cv=3, method="sigmoid")
    raise ValueError(f"Model tidak dikenal: {name}")


def build_pipeline(name: str, seed: int = RANDOM_SEED) -> Pipeline:
    return Pipeline(
        steps=[
            ("tfidf", build_text_vectorizer()),
            ("clf", build_model(name, seed=seed)),
        ]
    )


def split_sessions_by_contact(
    sessions_df: pd.DataFrame, seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Split 70/15/15 pada level contact_id (mencegah kebocoran data antar-himpunan)."""
    contact_labels = sessions_df.groupby("contact_id")["intent_label"].first()
    contact_ids = contact_labels.index.to_numpy()

    train_ids, temp_ids = train_test_split(
        contact_ids,
        test_size=0.30,
        random_state=seed,
        stratify=contact_labels.loc[contact_ids].to_numpy(),
    )
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        random_state=seed,
        stratify=contact_labels.loc[temp_ids].to_numpy(),
    )

    train_df = sessions_df[sessions_df["contact_id"].isin(train_ids)].reset_index(drop=True)
    val_df = sessions_df[sessions_df["contact_id"].isin(val_ids)].reset_index(drop=True)
    test_df = sessions_df[sessions_df["contact_id"].isin(test_ids)].reset_index(drop=True)

    train_contacts = set(train_ids.tolist())
    val_contacts = set(val_ids.tolist())
    test_contacts = set(test_ids.tolist())
    assert train_contacts.isdisjoint(val_contacts)
    assert train_contacts.isdisjoint(test_contacts)
    assert val_contacts.isdisjoint(test_contacts)

    split_info = {
        "seed": seed,
        "n_contacts_total": int(len(contact_ids)),
        "n_train_contacts": int(len(train_contacts)),
        "n_val_contacts": int(len(val_contacts)),
        "n_test_contacts": int(len(test_contacts)),
        "n_train_sessions": int(len(train_df)),
        "n_val_sessions": int(len(val_df)),
        "n_test_sessions": int(len(test_df)),
        "train_class_distribution": train_df["intent_label"].value_counts(normalize=True).round(4).to_dict(),
        "val_class_distribution": val_df["intent_label"].value_counts(normalize=True).round(4).to_dict(),
        "test_class_distribution": test_df["intent_label"].value_counts(normalize=True).round(4).to_dict(),
        "val_contact_ids": sorted(val_contacts),
        "test_contact_ids": sorted(test_contacts),
    }
    return train_df, val_df, test_df, split_info


def _get_classes(pipe: Pipeline) -> List[str]:
    classes = getattr(pipe, "classes_", None)
    if classes is None:
        classes = pipe.named_steps["clf"].classes_
    return [str(c) for c in classes]


def predict_with_scores(pipe: Pipeline, texts: List[str]) -> Dict[str, Any]:
    """Prediksi label + probabilitas + confidence + margin top1-top2."""
    if len(texts) == 0:
        return {
            "labels": np.array([], dtype=object),
            "probabilities": np.zeros((0, len(CLASS_LABELS))),
            "confidence": np.array([]),
            "margin": np.array([]),
            "classes": list(CLASS_LABELS),
        }
    labels = pipe.predict(texts)
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(texts)
    else:  # pragma: no cover - fallback untuk model tanpa predict_proba
        decision = pipe.decision_function(texts)
        if decision.ndim == 1:
            decision = np.column_stack([-decision, decision])
        decision = decision - decision.max(axis=1, keepdims=True)
        exp = np.exp(decision)
        proba = exp / exp.sum(axis=1, keepdims=True)
    classes = _get_classes(pipe)

    # Selaraskan urutan kolom probabilitas dengan CLASS_LABELS
    class_to_col = {c: i for i, c in enumerate(classes)}
    aligned = np.zeros((proba.shape[0], len(CLASS_LABELS)))
    for j, label in enumerate(CLASS_LABELS):
        if label in class_to_col:
            aligned[:, j] = proba[:, class_to_col[label]]

    sorted_proba = np.sort(aligned, axis=1)
    top1 = sorted_proba[:, -1]
    top2 = sorted_proba[:, -2] if aligned.shape[1] > 1 else np.zeros_like(top1)
    return {
        "labels": labels,
        "probabilities": aligned,
        "confidence": top1,
        "margin": top1 - top2,
        "classes": list(CLASS_LABELS),
    }


def evaluate_predictions(
    y_true: List[str] | np.ndarray,
    y_pred: List[str] | np.ndarray,
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    labels = labels or CLASS_LABELS
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )
    per_class = {}
    for i, label in enumerate(labels):
        per_class[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    idx_sales = labels.index("sales")
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0)),
        "recall_sales": float(per_class["sales"]["recall"]),
        "precision_sales": float(per_class["sales"]["precision"]),
        "f1_sales": float(per_class["sales"]["f1"]),
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "labels": list(labels),
        "n_samples": int(len(y_true_arr)),
        "report_text": classification_report(
            y_true_arr, y_pred_arr, labels=labels, zero_division=0, digits=3
        ),
    }


# ---------------------------------------------------------------------------
# Ambiguity Gate (FR-04)
# ---------------------------------------------------------------------------

def get_normalized_phrases() -> List[Tuple[str, Tuple[str, ...]]]:
    phrases = []
    for raw in AMBIGUOUS_PHRASES:
        norm = normalize_text(raw)
        tokens = tuple(norm.split())
        if tokens:
            phrases.append((raw, tokens))
    return phrases


def detect_lexicon_triggers(normalized_text: str, phrases: Optional[List[Tuple[str, Tuple[str, ...]]]] = None) -> List[str]:
    """Deteksi frasa multitafsir pada teks yang sudah dinormalisasi (subsequence token)."""
    if not normalized_text:
        return []
    phrases = phrases or get_normalized_phrases()
    text_tokens = normalized_text.split()
    if not text_tokens:
        return []
    n = len(text_tokens)
    matched: List[str] = []
    for raw, phrase_tokens in phrases:
        m = len(phrase_tokens)
        if m == 0 or m > n:
            continue
        found = any(
            tuple(text_tokens[i : i + m]) == phrase_tokens for i in range(n - m + 1)
        )
        if found:
            # Hindari duplikasi sinonim mentah yang sama setelah normalisasi
            if raw not in matched:
                matched.append(raw)
    return matched


def select_margin_threshold(
    margins_ambiguous: np.ndarray, margins_clear: np.ndarray
) -> Dict[str, Any]:
    """Pilih ambang margin memakai Youden's J pada data validasi vs ambiguous_sessions."""
    candidates = np.unique(
        np.concatenate([margins_ambiguous, margins_clear, np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])])
    )
    best_threshold = 0.15
    best_score = -np.inf
    best_tpr = 0.0
    best_fpr = 0.0
    for t in candidates:
        tpr = float(np.mean(margins_ambiguous < t)) if len(margins_ambiguous) else 0.0
        fpr = float(np.mean(margins_clear < t)) if len(margins_clear) else 0.0
        score = tpr - fpr
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and tpr > best_tpr):
            best_score = score
            best_threshold = float(t)
            best_tpr = tpr
            best_fpr = fpr
    # Jaga ambang tetap masuk akal untuk probabilitas margin [0, 1]
    best_threshold = float(np.clip(round(best_threshold, 4), 0.02, 0.60))
    return {
        "threshold": best_threshold,
        "youden_j": float(best_score),
        "margin_only_flag_rate_ambiguous": float(np.mean(margins_ambiguous < best_threshold)),
        "margin_only_false_flag_rate_clear": float(np.mean(margins_clear < best_threshold)),
    }


def apply_gate(
    raw_text: str,
    margin: float,
    threshold: float,
    phrases: Optional[List[Tuple[str, Tuple[str, ...]]]] = None,
) -> Dict[str, Any]:
    normalized = normalize_text(raw_text)
    lexicon_hits = detect_lexicon_triggers(normalized, phrases)
    low_margin = bool(margin < threshold)
    reasons: List[str] = []
    if low_margin:
        reasons.append(f"margin < {threshold:.4f}")
    if lexicon_hits:
        reasons.append("leksikon multitafsir: " + ", ".join(lexicon_hits))
    return {
        "normalized_text": normalized,
        "is_ambiguous": bool(low_margin or lexicon_hits),
        "low_margin": low_margin,
        "lexicon_hits": lexicon_hits,
        "gate_reasons": reasons,
    }


def infer_text(text: str, bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Inferensi lengkap 1 pesan: intent, probabilitas, margin, gate, dan rute tindakan."""
    pipe = bundle["pipeline"]
    threshold = float(bundle["margin_threshold"])
    phrases = get_normalized_phrases()
    result = predict_with_scores(pipe, [text])
    proba = result["probabilities"][0]
    labels = result["classes"]
    predicted = str(result["labels"][0])
    confidence = float(result["confidence"][0])
    margin = float(result["margin"][0])
    gate = apply_gate(text, margin, threshold, phrases)
    if gate["is_ambiguous"]:
        routing = ROUTING_MAP["ambiguous"]
    else:
        routing = ROUTING_MAP.get(predicted, "Teruskan ke Admin")
    return {
        "text": text,
        "normalized_text": gate["normalized_text"],
        "predicted_intent": predicted,
        "confidence": confidence,
        "margin": margin,
        "probabilities": {label: float(proba[i]) for i, label in enumerate(labels)},
        "is_ambiguous": gate["is_ambiguous"],
        "low_margin": gate["low_margin"],
        "lexicon_hits": gate["lexicon_hits"],
        "gate_reasons": gate["gate_reasons"],
        "routing": routing,
    }


def compute_gate_metrics(
    bundle: Dict[str, Any],
    ambiguous_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluasi Ambiguity Gate pada ambiguous_sessions dan data uji/validasi bersih."""
    pipe = bundle["pipeline"]
    threshold = float(bundle["margin_threshold"])
    phrases = get_normalized_phrases()

    def flag_texts(texts: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[str]]]:
        res = predict_with_scores(pipe, texts)
        flags = []
        reasons_all = []
        lexicon_only = []
        margin_only = []
        for text, margin in zip(texts, res["margin"]):
            gate = apply_gate(text, float(margin), threshold, phrases)
            flags.append(gate["is_ambiguous"])
            reasons_all.append(gate["gate_reasons"])
            lexicon_only.append(bool(gate["lexicon_hits"]))
            margin_only.append(bool(gate["low_margin"]))
        return (
            np.asarray(flags, dtype=bool),
            np.asarray(margin_only, dtype=bool),
            np.asarray(lexicon_only, dtype=bool),
            reasons_all,
        )

    amb_texts = ambiguous_df["first_message_text"].astype(str).tolist()
    amb_res = predict_with_scores(pipe, amb_texts)
    amb_flags, amb_margin_flags, amb_lex_flags, amb_reasons = flag_texts(amb_texts)

    test_texts = test_df["first_message_text"].astype(str).tolist()
    test_res = predict_with_scores(pipe, test_texts)
    test_flags, test_margin_flags, test_lex_flags, test_reasons = flag_texts(test_texts)

    val_texts = val_df["first_message_text"].astype(str).tolist()
    val_flags, val_margin_flags, val_lex_flags, _ = flag_texts(val_texts)

    amb_correct = (amb_res["labels"] == ambiguous_df["ground_truth_intent"].to_numpy())
    non_flagged_mask = ~test_flags
    test_correct = (test_res["labels"] == test_df["intent_label"].to_numpy())

    return {
        "margin_threshold": threshold,
        "n_lexicon_phrases": len(phrases),
        "ambiguous_dataset": {
            "n_samples": int(len(ambiguous_df)),
            "flagged_total": int(amb_flags.sum()),
            "flag_rate": float(amb_flags.mean()),
            "flagged_by_margin": int(amb_margin_flags.sum()),
            "flagged_by_lexicon": int(amb_lex_flags.sum()),
            "raw_model_accuracy": float(amb_correct.mean()),
            "raw_macro_f1": float(
                f1_score(
                    ambiguous_df["ground_truth_intent"],
                    amb_res["labels"],
                    labels=CLASS_LABELS,
                    average="macro",
                    zero_division=0,
                )
            ),
        },
        "test_split": {
            "n_samples": int(len(test_df)),
            "false_flag_rate": float(test_flags.mean()),
            "flagged_by_margin": int(test_margin_flags.sum()),
            "flagged_by_lexicon": int(test_lex_flags.sum()),
            "coverage_auto": float(non_flagged_mask.mean()),
            "accuracy_after_gate": float(test_correct[non_flagged_mask].mean())
            if non_flagged_mask.any()
            else 0.0,
        },
        "val_split": {
            "n_samples": int(len(val_df)),
            "false_flag_rate": float(val_flags.mean()),
            "flagged_by_margin": int(val_margin_flags.sum()),
            "flagged_by_lexicon": int(val_lex_flags.sum()),
        },
    }


def make_ambiguous_flag_frame(
    ambiguous_df: pd.DataFrame, pipe: Pipeline, threshold: float
) -> pd.DataFrame:
    texts = ambiguous_df["first_message_text"].astype(str).tolist()
    res = predict_with_scores(pipe, texts)
    phrases = get_normalized_phrases()
    rows = []
    for i, row in ambiguous_df.reset_index(drop=True).iterrows():
        gate = apply_gate(str(row["first_message_text"]), float(res["margin"][i]), threshold, phrases)
        rows.append(
            {
                "session_id": row["session_id"],
                "contact_id": row["contact_id"],
                "first_message_text": row["first_message_text"],
                "ground_truth_intent": row["ground_truth_intent"],
                "predicted_intent": str(res["labels"][i]),
                "confidence": float(res["confidence"][i]),
                "margin": float(res["margin"][i]),
                "is_ambiguous": gate["is_ambiguous"],
                "gate_reason": "; ".join(gate["gate_reasons"]),
                "low_margin": gate["low_margin"],
                "lexicon_hits": ", ".join(gate["lexicon_hits"]),
            }
        )
    return pd.DataFrame(rows)


def make_test_prediction_frame(
    test_df: pd.DataFrame, pipe: Pipeline, threshold: float
) -> pd.DataFrame:
    texts = test_df["first_message_text"].astype(str).tolist()
    res = predict_with_scores(pipe, texts)
    phrases = get_normalized_phrases()
    rows = []
    for i, row in test_df.reset_index(drop=True).iterrows():
        gate = apply_gate(str(row["first_message_text"]), float(res["margin"][i]), threshold, phrases)
        rows.append(
            {
                "session_id": row["session_id"],
                "contact_id": row["contact_id"],
                "first_message_text": row["first_message_text"],
                "normalized_text": gate["normalized_text"],
                "true_intent": row["intent_label"],
                "predicted_intent": str(res["labels"][i]),
                "confidence": float(res["confidence"][i]),
                "margin": float(res["margin"][i]),
                "is_ambiguous": gate["is_ambiguous"],
                "gate_reason": "; ".join(gate["gate_reasons"]),
            }
        )
    return pd.DataFrame(rows)


def make_hard_test_prediction_frame(
    hard_test_df: pd.DataFrame, pipe: Pipeline, threshold: float
) -> pd.DataFrame:
    texts = hard_test_df["message_text"].astype(str).tolist()
    res = predict_with_scores(pipe, texts)
    phrases = get_normalized_phrases()
    rows = []
    for i, row in hard_test_df.reset_index(drop=True).iterrows():
        gate = apply_gate(str(row["message_text"]), float(res["margin"][i]), threshold, phrases)
        rows.append(
            {
                "sample_id": row["sample_id"],
                "message_text": row["message_text"],
                "normalized_text": gate["normalized_text"],
                "true_intent": row["true_intent"],
                "predicted_intent": str(res["labels"][i]),
                "confidence": float(res["confidence"][i]),
                "margin": float(res["margin"][i]),
                "is_ambiguous": gate["is_ambiguous"],
                "gate_reason": "; ".join(gate["gate_reasons"]),
                "correct": bool(str(res["labels"][i]) == str(row["true_intent"])),
            }
        )
    return pd.DataFrame(rows)
