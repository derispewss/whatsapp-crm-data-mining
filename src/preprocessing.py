"""Modul preprocessing teks dan pipeline fitur numerik."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Iterable, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import RAW_FEATURES, SLANG_DICT_PATH

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Partikel/stopword percakapan yang tidak membawa makna intent
_PARTICLES = {"dong", "deh", "sih", "nih", "tuh", "yaa", "ya", "kok", "loh", "lho", "kek"}


@lru_cache(maxsize=1)
def load_slang_dict() -> dict:
    with open(SLANG_DICT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(text: object) -> str:
    """FR-02: case folding, pembersihan tanda baca, normalisasi spasi, dan pemetaan slang.

    Langkah:
    1. Lowercase (case folding).
    2. Ganti URL/email menjadi token penanda agar tidak merusak struktur kalimat.
    3. Hapus karakter non-alfanumerik dan rapikan spasi berlebih.
    4. Petakan setiap token melalui kamus slang bahasa Indonesia.
    """
    if text is None:
        return ""
    if isinstance(text, float) and np.isnan(text):
        return ""

    lowered = str(text).lower()
    lowered = _URL_RE.sub(" url ", lowered)
    lowered = _EMAIL_RE.sub(" email ", lowered)
    lowered = _NON_ALNUM_RE.sub(" ", lowered)
    lowered = _WHITESPACE_RE.sub(" ", lowered).strip()

    slang = load_slang_dict()
    out_tokens: List[str] = []
    for token in lowered.split():
        if token in _PARTICLES:
            continue
        mapped = slang.get(token, token)
        if not mapped:
            continue
        out_tokens.extend(mapped.split())
    return " ".join(out_tokens)


def normalize_series(series: Iterable[object]) -> List[str]:
    return [normalize_text(t) for t in series]


def tokenize_normalized(text: str) -> List[str]:
    if not text:
        return []
    return text.split()


class Log1pTransformer(BaseEstimator, TransformerMixin):
    """Transformasi log1p pada fitur numerik non-negatif."""

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.n_features_in_ = X_arr.shape[1]
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.log1p(np.clip(X_arr, a_min=0, a_max=None))


def build_numeric_pipeline() -> Pipeline:
    """FR-05: log1p -> imputasi median -> StandardScaler."""
    return Pipeline(
        steps=[
            ("log1p", Log1pTransformer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def fit_numeric_pipeline(df: pd.DataFrame) -> Pipeline:
    pipe = build_numeric_pipeline()
    pipe.fit(df[RAW_FEATURES])
    return pipe


def transform_numeric(pipe: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return pipe.transform(df[RAW_FEATURES])


def impute_raw_median(df: pd.DataFrame) -> pd.DataFrame:
    """Imputasi median pada skala fitur mentah (untuk pelaporan profil)."""
    out = df.copy()
    for col in RAW_FEATURES:
        out[col] = out[col].fillna(out[col].median())
    return out


def numeric_preview(df: pd.DataFrame, pipe: Pipeline) -> pd.DataFrame:
    """Return dataframe fitur setelah log1p, imputasi, dan scaling (untuk debug/analisis)."""
    out = df[RAW_FEATURES].copy()
    logged = np.log1p(np.clip(out.to_numpy(dtype=float), a_min=0, a_max=None))
    out = pd.DataFrame(logged, columns=RAW_FEATURES, index=df.index)
    out = pd.DataFrame(pipe.named_steps["imputer"].transform(out), columns=RAW_FEATURES, index=df.index)
    scaled = pipe.named_steps["scaler"].transform(out)
    return pd.DataFrame(scaled, columns=RAW_FEATURES, index=df.index)


# Fungsi no-op untuk memudahkan pemuatan FunctionTransformer jika diperlukan
IDENTITY = FunctionTransformer()
