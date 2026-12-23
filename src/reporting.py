"""FR-07: Pembuatan grafik evaluasi dan visualisasi (matplotlib/seaborn)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from src.config import (
    CLASS_DISPLAY,
    FEATURE_SHORT,
    FIGURE_DIR,
    PERSONA_DORMANT,
    PERSONA_FRESH,
    PERSONA_MODERATE,
    PERSONA_ORDER,
    PERSONA_OUTREACH,
    RAW_FEATURES,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10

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


def _base_persona(label: str) -> str:
    for persona in PERSONA_ORDER:
        if str(label) == persona or str(label).startswith(persona + " ("):
            return persona
    return PERSONA_MODERATE


def _short_persona(label: str) -> str:
    return PERSONA_SHORT.get(_base_persona(label), str(label))


def _ensure_dir(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_cluster_evaluation(k_eval_df: pd.DataFrame, selected_k: int, elbow_k: int, path: Path) -> Path:
    path = _ensure_dir(Path(path))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    df = k_eval_df.sort_values("k")

    axes[0].plot(df["k"], df["inertia"], marker="o", color="#2c3e50", linewidth=2)
    axes[0].axvline(selected_k, color="#e74c3c", linestyle="--", label=f"K terpilih = {selected_k}")
    axes[0].axvline(elbow_k, color="#27ae60", linestyle=":", label=f"K elbow = {elbow_k}")
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("Jumlah Klaster (K)")
    axes[0].set_ylabel("Inertia / SSE")
    axes[0].set_xticks(df["k"].tolist())
    axes[0].legend()

    axes[1].plot(df["k"], df["silhouette"], marker="o", color="#8e44ad", linewidth=2)
    axes[1].axvline(selected_k, color="#e74c3c", linestyle="--", label=f"K terpilih = {selected_k}")
    axes[1].axhline(0.25, color="#7f8c8d", linestyle=":", label="Target KPI = 0.25")
    axes[1].set_title("Silhouette Coefficient per K")
    axes[1].set_xlabel("Jumlah Klaster (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(df["k"].tolist())
    axes[1].legend()

    fig.suptitle("Optimasi Jumlah Klaster K-Means (K = 2 s.d. 7)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_ari_stability(k_eval_df: pd.DataFrame, selected_k: int, path: Path) -> Path:
    path = _ensure_dir(Path(path))
    df = k_eval_df.sort_values("k")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(df["k"], df["ari_mean"], marker="o", color="#16a085", linewidth=2, label="ARI rata-rata antar-seed")
    ax.plot(df["k"], df["ari_min"], marker="s", color="#d35400", linewidth=1.6, linestyle="--", label="ARI minimum antar-seed")
    ax.axhline(0.80, color="#7f8c8d", linestyle=":", label="Target KPI = 0.80")
    ax.axvline(selected_k, color="#e74c3c", linestyle="--", label=f"K terpilih = {selected_k}")
    ax.set_ylim(0.5, 1.03)
    ax.set_xticks(df["k"].tolist())
    ax.set_xlabel("Jumlah Klaster (K)")
    ax.set_ylabel("Adjusted Rand Index")
    ax.set_title("Stabilitas Klaster terhadap 10 Variasi Random Seed")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_cluster_pca(X_scaled: np.ndarray, personas: List[str], path: Path) -> Path:
    path = _ensure_dir(Path(path))
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    base_personas = [_base_persona(p) for p in personas]
    df_plot = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "persona": base_personas,
        }
    )
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    present = [p for p in PERSONA_ORDER if p in set(base_personas)]
    for persona in present:
        sub = df_plot[df_plot["persona"] == persona]
        ax.scatter(
            sub["PC1"],
            sub["PC2"],
            s=18,
            alpha=0.65,
            color=PERSONA_COLORS.get(persona, "#555555"),
            label=f"{PERSONA_SHORT.get(persona, persona)} (n={len(sub)})",
            edgecolors="none",
        )
    for persona in present:
        sub = df_plot[df_plot["persona"] == persona]
        ax.scatter(
            sub["PC1"].mean(),
            sub["PC2"].mean(),
            s=260,
            marker="X",
            color=PERSONA_COLORS.get(persona, "#555555"),
            edgecolors="black",
            linewidths=1.2,
            zorder=5,
        )
    var1, var2 = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({var1:.1f}% variansi)")
    ax.set_ylabel(f"PC2 ({var2:.1f}% variansi)")
    ax.set_title("Sebaran Klaster Engagement dalam Ruang PCA 2D")
    ax.legend(title="Segmen", loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_cluster_profile_heatmap(profiles_df: pd.DataFrame, path: Path) -> Path:
    path = _ensure_dir(Path(path))
    profiles = profiles_df.copy()
    profiles["persona_short"] = profiles["persona"].map(_short_persona)
    matrix = profiles[RAW_FEATURES].astype(float)
    # Z-score antar klaster agar warna mencerminkan tinggi/rendah relatif
    z = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0).replace(0, 1)
    annot = np.empty(matrix.shape, dtype=object)
    for i, col in enumerate(RAW_FEATURES):
        for j in range(len(matrix)):
            val = matrix.iloc[j, i]
            if col == "response_rate":
                annot[j, i] = f"{val:.2f}"
            elif col in {"follow_up_count", "days_since_last_interaction", "active_days"}:
                annot[j, i] = f"{val:.1f}"
            else:
                annot[j, i] = f"{val:.0f}"

    col_labels = [
        "Pesan Masuk",
        "Pesan Keluar",
        "Follow-up",
        "Respons",
        "Hari Aktif",
        "Recency (hari)",
    ]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    sns.heatmap(
        z,
        ax=ax,
        annot=annot,
        fmt="",
        cmap="RdYlGn",
        center=0,
        linewidths=0.8,
        linecolor="white",
        xticklabels=col_labels,
        yticklabels=profiles["persona_short"].tolist(),
        cbar_kws={"label": "Skor-z relatif antar klaster"},
        annot_kws={"fontsize": 10, "fontweight": "bold"},
    )
    ax.set_title("Profil Median Fitur Mentah per Segmen (warna = relatif antar klaster)", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_model_comparison(comparison_df: pd.DataFrame, path: Path) -> Path:
    path = _ensure_dir(Path(path))
    df = comparison_df[comparison_df["split"].isin(["test", "hard_test"])].copy()
    df["split_label"] = df["split"].map({"test": "Data Uji (15%)", "hard_test": "Hard Test"})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    palette = {"Data Uji (15%)": "#377eb8", "Hard Test": "#e41a1c"}

    sns.barplot(
        data=df,
        x="model",
        y="macro_f1",
        hue="split_label",
        ax=axes[0],
        palette=palette,
    )
    axes[0].axhline(0.80, color="#2c3e50", linestyle="--", linewidth=1.2, label="Target 0.80")
    axes[0].set_ylim(0.5, 1.02)
    axes[0].set_title("Macro F1-Score per Model")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Macro F1")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(fontsize=8, loc="lower right")

    sns.barplot(
        data=df,
        x="model",
        y="recall_sales",
        hue="split_label",
        ax=axes[1],
        palette=palette,
    )
    axes[1].axhline(0.85, color="#2c3e50", linestyle="--", linewidth=1.2, label="Target 0.85")
    axes[1].set_ylim(0.5, 1.05)
    axes[1].set_title("Recall Kelas Sales per Model")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Recall Sales")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.suptitle("Eksperimen A: Komparasi Model Klasifikasi Intent", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_confusion_matrix(
    cm: List[List[int]], labels: List[str], title: str, path: Path, cmap: str = "Blues"
) -> Path:
    path = _ensure_dir(Path(path))
    display = [CLASS_DISPLAY.get(lbl, lbl) for lbl in labels]
    cm_arr = np.asarray(cm)
    annot = cm_arr.astype(str)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    sns.heatmap(
        cm_arr,
        annot=annot,
        fmt="",
        cmap=cmap,
        xticklabels=display,
        yticklabels=display,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Jumlah Sesi"},
        annot_kws={"fontsize": 11, "fontweight": "bold"},
    )
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Label Sebenarnya")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_rfm_contingency(contingency_df: pd.DataFrame, path: Path) -> Path:
    path = _ensure_dir(Path(path))
    df = contingency_df.copy()
    df.index = [_short_persona(p) for p in df.index]
    df.columns = [_short_persona(p) for p in df.columns]
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    sns.heatmap(
        df,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Jumlah Kontak"},
        annot_kws={"fontsize": 10, "fontweight": "bold"},
    )
    ax.set_xlabel("Segmen Heuristik RFM")
    ax.set_ylabel("Segmen K-Means")
    ax.set_title("Kesesuaian Segmen K-Means vs Aturan Heuristik RFM")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_experiment_c_share(share_df: pd.DataFrame, path: Path) -> Path:
    path = _ensure_dir(Path(path))
    df = share_df.copy()
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    sns.barplot(
        data=df,
        x="persona_short",
        y="share",
        hue="scenario",
        palette={"Eksperimen B (Ground Truth)": "#377eb8", "Eksperimen C (End-to-End)": "#e41a1c"},
        ax=ax,
    )
    ax.set_xlabel("Segmen")
    ax.set_ylabel("Proporsi Kontak")
    ax.set_title("Pergeseran Proporsi Klaster: Eksperimen B vs Eksperimen C")
    ax.legend(fontsize=8)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
