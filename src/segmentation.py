"""FR-05 & FR-06: Rekayasa fitur numerik, K-Means, profil median, dan benchmark RFM."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from src.config import (
    ARI_SEEDS,
    K_RANGE,
    PERSONA_ANCHORS,
    PERSONA_DORMANT,
    PERSONA_FRESH,
    PERSONA_META,
    PERSONA_MODERATE,
    PERSONA_ORDER,
    PERSONA_OUTREACH,
    RANDOM_SEED,
    RAW_FEATURES,
)
from src.preprocessing import impute_raw_median


def elbow_k_from_inertia(k_values: List[int], inertias: List[float]) -> int:
    """Titik infleksi (knee) dengan jarak tegak lurus maksimum terhadap garis ujung-ke-ujung."""
    k_arr = np.asarray(k_values, dtype=float)
    y_arr = np.asarray(inertias, dtype=float)
    if len(k_arr) <= 2:
        return int(k_arr[0])
    x_norm = (k_arr - k_arr.min()) / (k_arr.max() - k_arr.min())
    y_norm = (y_arr - y_arr.min()) / (y_arr.max() - y_arr.min())
    x1, y1 = x_norm[0], y_norm[0]
    x2, y2 = x_norm[-1], y_norm[-1]
    denom = np.hypot(y2 - y1, x2 - x1)
    if denom == 0:
        return int(k_arr[0])
    distances = np.abs((y2 - y1) * x_norm - (x2 - x1) * y_norm + x2 * y1 - y2 * x1) / denom
    return int(k_arr[int(np.argmax(distances))])


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_values: List[int] = K_RANGE,
    seeds: List[int] = ARI_SEEDS,
    reference_seed: int = RANDOM_SEED,
    n_init: int = 10,
) -> Tuple[List[Dict[str, Any]], Dict[int, np.ndarray]]:
    """Evaluasi K-Means untuk setiap K: inertia, silhouette, stabilitas ARI antar-seed."""
    rows: List[Dict[str, Any]] = []
    reference_labels: Dict[int, np.ndarray] = {}
    for k in k_values:
        ref_model = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=reference_seed)
        ref_labels = ref_model.fit_predict(X_scaled)
        reference_labels[k] = ref_labels
        inertia = float(ref_model.inertia_)
        sil = float(silhouette_score(X_scaled, ref_labels))

        seed_labels = [ref_labels]
        for s in seeds:
            if s == reference_seed:
                continue
            km = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=s)
            seed_labels.append(km.fit_predict(X_scaled))
        pairwise = []
        for i in range(len(seed_labels)):
            for j in range(i + 1, len(seed_labels)):
                pairwise.append(float(adjusted_rand_score(seed_labels[i], seed_labels[j])))
        pairwise_arr = np.asarray(pairwise)
        rows.append(
            {
                "k": int(k),
                "inertia": inertia,
                "silhouette": sil,
                "ari_mean": float(pairwise_arr.mean()) if len(pairwise_arr) else 1.0,
                "ari_min": float(pairwise_arr.min()) if len(pairwise_arr) else 1.0,
                "ari_std": float(pairwise_arr.std()) if len(pairwise_arr) else 0.0,
                "n_seeds": len(seed_labels),
            }
        )
    return rows, reference_labels


def select_k(evaluation_rows: List[Dict[str, Any]]) -> Tuple[int, int, float, float]:
    """Pilih K berdasarkan Silhouette tertinggi; laporkan juga K elbow."""
    order = [row["k"] for row in sorted(evaluation_rows, key=lambda r: r["k"])]
    inertias = [row["inertia"] for row in sorted(evaluation_rows, key=lambda r: r["k"])]
    elbow_k = elbow_k_from_inertia(order, inertias)
    best_row = max(evaluation_rows, key=lambda r: (r["silhouette"], -r["k"]))
    return int(best_row["k"]), elbow_k, float(best_row["silhouette"]), float(best_row["ari_mean"])


def fit_final_kmeans(
    X_scaled: np.ndarray, k: int, seed: int = RANDOM_SEED, n_init: int = 20
) -> KMeans:
    model = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed)
    model.fit(X_scaled)
    return model


def assign_personas(
    kmeans: KMeans, numeric_pipe, k: int
) -> Dict[int, str]:
    """Petakan cluster K-Means ke persona bisnis melalui jarak centroid ke anchor persona."""
    anchors_df = pd.DataFrame([PERSONA_ANCHORS[p] for p in PERSONA_ORDER])[RAW_FEATURES]
    anchors_scaled = numeric_pipe.transform(anchors_df)
    centroids = kmeans.cluster_centers_
    cost = cdist(centroids, anchors_scaled, metric="euclidean")

    mapping: Dict[int, str] = {}
    n_anchors = len(PERSONA_ORDER)
    if k <= n_anchors:
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            mapping[int(r)] = PERSONA_ORDER[int(c)]
    else:
        # K > 4: empat cluster terdekat mendapat persona unik, sisanya varian persona terdekat
        used_clusters = set()
        used_anchors = set()
        pairs = sorted(
            [(float(cost[i, j]), i, j) for i in range(k) for j in range(n_anchors)]
        )
        for _, i, j in pairs:
            if i in used_clusters or j in used_anchors:
                continue
            mapping[int(i)] = PERSONA_ORDER[int(j)]
            used_clusters.add(i)
            used_anchors.add(j)
            if len(used_clusters) == n_anchors:
                break
        variant_counts: Dict[str, int] = {}
        for i in range(k):
            if i in mapping:
                continue
            nearest = int(np.argmin(cost[i]))
            base = PERSONA_ORDER[nearest]
            variant_counts[base] = variant_counts.get(base, 0) + 1
            mapping[int(i)] = f"{base} (Varian {variant_counts[base]})"
    return mapping


def _persona_meta_for(label: str) -> Dict[str, str]:
    for base, meta in PERSONA_META.items():
        if label == base or label.startswith(base + " ("):
            return meta
    return PERSONA_META[PERSONA_MODERATE]


def build_cluster_profiles(
    raw_features_df: pd.DataFrame,
    labels: np.ndarray,
    cluster_to_persona: Dict[int, str],
) -> pd.DataFrame:
    """Profil karakteristik berbasis nilai median fitur mentah per klaster."""
    temp = raw_features_df[RAW_FEATURES].copy()
    temp["cluster"] = np.asarray(labels).astype(int)
    grouped = temp.groupby("cluster")
    total = len(temp)
    rows = []
    for cluster_id, group in grouped:
        persona = cluster_to_persona.get(int(cluster_id), PERSONA_MODERATE)
        meta = _persona_meta_for(persona)
        row: Dict[str, Any] = {
            "cluster": int(cluster_id),
            "persona": persona,
            "n_contacts": int(len(group)),
            "share": float(len(group) / total),
        }
        for feature in RAW_FEATURES:
            row[feature] = float(group[feature].median())
        row["priority"] = meta["priority"]
        row["priority_label"] = meta["priority_label"]
        row["action"] = meta["action"]
        row["reason"] = meta["reason"]
        rows.append(row)
    profiles = pd.DataFrame(rows)
    priority_rank = {p: i for i, p in enumerate(["P1", "P2", "P3", "P4"])}
    profiles["_rank"] = profiles["priority"].map(lambda p: priority_rank.get(str(p)[:2], 9))
    profiles = profiles.sort_values(["_rank", "cluster"]).drop(columns="_rank").reset_index(drop=True)
    return profiles


def build_contact_segments(
    raw_features_df: pd.DataFrame,
    labels: np.ndarray,
    cluster_to_persona: Dict[int, str],
) -> pd.DataFrame:
    out = raw_features_df.copy().reset_index(drop=True)
    out["cluster"] = np.asarray(labels).astype(int)
    out["persona"] = out["cluster"].map(cluster_to_persona)
    out["priority"] = out["persona"].map(lambda p: _persona_meta_for(str(p))["priority"])
    out["priority_label"] = out["persona"].map(lambda p: _persona_meta_for(str(p))["priority_label"])
    out["recommended_action"] = out["persona"].map(lambda p: _persona_meta_for(str(p))["action"])
    out = out[
        ["contact_id"] + RAW_FEATURES + ["cluster", "persona", "priority", "priority_label", "recommended_action"]
    ]
    out = out.sort_values(["priority", "contact_id"]).reset_index(drop=True)
    return out


def rfm_heuristic_segments(raw_features_df: pd.DataFrame) -> pd.Series:
    """Aturan heuristik deterministik Recency-Frequency-Engagement (pembanding K-Means)."""
    df = impute_raw_median(raw_features_df[RAW_FEATURES])

    def recency_level(days: float) -> str:
        if days <= 7:
            return "high"
        if days <= 14:
            return "medium"
        return "low"

    def frequency_level(outgoing: float) -> str:
        if outgoing >= 35:
            return "high"
        if outgoing >= 12:
            return "medium"
        return "low"

    def engagement_level(response: float) -> str:
        if response >= 0.70:
            return "high"
        if response >= 0.40:
            return "medium"
        return "low"

    labels = []
    for days, outgoing, response in zip(
        df["days_since_last_interaction"], df["outgoing_msgs"], df["response_rate"]
    ):
        r = recency_level(float(days))
        f = frequency_level(float(outgoing))
        e = engagement_level(float(response))
        if r == "high" and e == "high":
            labels.append(PERSONA_FRESH)
        elif f == "high" and e == "low":
            labels.append(PERSONA_OUTREACH)
        elif r == "low" and f == "low" and e == "low":
            labels.append(PERSONA_DORMANT)
        else:
            labels.append(PERSONA_MODERATE)
    return pd.Series(labels, name="rfm_persona")


def rfm_benchmark(
    raw_features_df: pd.DataFrame,
    X_scaled: np.ndarray,
    kmeans_personas: List[str] | pd.Series | np.ndarray,
) -> Dict[str, Any]:
    rfm_labels = rfm_heuristic_segments(raw_features_df).to_numpy()
    kmeans_labels = np.asarray(kmeans_personas)
    rfm_codes = pd.Categorical(rfm_labels, categories=PERSONA_ORDER).codes
    sil_rfm = float(silhouette_score(X_scaled, rfm_codes)) if len(set(rfm_codes)) > 1 else float("nan")
    ari = float(adjusted_rand_score(kmeans_labels, rfm_labels))
    nmi = float(normalized_mutual_info_score(kmeans_labels, rfm_labels))

    contingency = pd.crosstab(
        pd.Categorical(kmeans_labels, categories=PERSONA_ORDER),
        pd.Categorical(rfm_labels, categories=PERSONA_ORDER),
        rownames=["kmeans_persona"],
        colnames=["rfm_persona"],
        dropna=False,
    )
    rfm_counts = pd.Series(rfm_labels).value_counts().to_dict()
    return {
        "rule_description": (
            "Recency: days_since_last_interaction (<=7 tinggi, <=14 sedang, >14 rendah); "
            "Frequency: outgoing_msgs (>=35 tinggi, >=12 sedang, <12 rendah); "
            "Engagement: response_rate (>=0.70 tinggi, >=0.40 sedang, <0.40 rendah)."
        ),
        "rfm_silhouette": sil_rfm,
        "ari_vs_kmeans": ari,
        "nmi_vs_kmeans": nmi,
        "rfm_counts": {k: int(v) for k, v in rfm_counts.items()},
        "contingency": contingency.to_dict(orient="index"),
        "rfm_labels": rfm_labels.tolist(),
    }


def describe_persona_fit(raw_features_df: pd.DataFrame, kmeans_personas: np.ndarray) -> Dict[str, Any]:
    """Ringkasan bisnis per persona (jumlah, share, median fitur) untuk laporan/dashboard."""
    df = raw_features_df[RAW_FEATURES].copy()
    df["persona"] = np.asarray(kmeans_personas)
    out: Dict[str, Any] = {}
    for persona in PERSONA_ORDER:
        sub = df[df["persona"] == persona]
        if len(sub) == 0:
            continue
        meta = PERSONA_META[persona]
        out[persona] = {
            "n_contacts": int(len(sub)),
            "share": float(len(sub) / len(df)),
            "priority": meta["priority"],
            "priority_label": meta["priority_label"],
            "action": meta["action"],
            "reason": meta["reason"],
            "median": {f: float(sub[f].median()) for f in RAW_FEATURES},
        }
    return out
