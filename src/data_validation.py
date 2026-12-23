"""FR-01: Ingesti & validasi berkas CSV (tipe data, skema, integritas relasi)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.config import (
    ARTIFACTS_DIR,
    CLASS_LABELS,
    DATA_RAW_DIR,
    N_SESSIONS,
    RAW_FEATURES,
)

REQUIRED_COLUMNS = {
    "sessions": ["session_id", "contact_id", "timestamp_start", "first_message_text", "intent_label"],
    "ambiguous_sessions": ["session_id", "contact_id", "first_message_text", "ground_truth_intent"],
    "contact_engagement": ["contact_id"] + RAW_FEATURES,
    "hard_test": ["sample_id", "message_text", "true_intent"],
}


class DataValidationError(ValueError):
    """Dilempar bila berkas dataset tidak lolos validasi skema/integritas."""


def validate_datasets(
    raw_dir: Path = DATA_RAW_DIR,
    write_report: bool = True,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    raw_dir = Path(raw_dir)
    checks: List[Dict[str, Any]] = []

    def add_check(name: str, condition: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    paths = {
        "sessions": raw_dir / "sessions.csv",
        "ambiguous_sessions": raw_dir / "ambiguous_sessions.csv",
        "contact_engagement": raw_dir / "contact_engagement.csv",
        "hard_test": raw_dir / "hard_test.csv",
    }
    for key, path in paths.items():
        add_check(f"file_exists:{key}", path.exists(), str(path))
    if not all(path.exists() for path in paths.values()):
        missing = [str(p) for p in paths.values() if not p.exists()]
        raise DataValidationError(f"Berkas dataset belum lengkap: {missing}")

    sessions = pd.read_csv(paths["sessions"])
    ambiguous = pd.read_csv(paths["ambiguous_sessions"])
    engagement = pd.read_csv(paths["contact_engagement"])
    hard_test = pd.read_csv(paths["hard_test"])

    # --- Skema kolom tepat ---
    for key, df in [
        ("sessions", sessions),
        ("ambiguous_sessions", ambiguous),
        ("contact_engagement", engagement),
        ("hard_test", hard_test),
    ]:
        expected = REQUIRED_COLUMNS[key]
        add_check(
            f"schema_columns:{key}",
            list(df.columns) == expected,
            f"expected={expected}, actual={list(df.columns)}",
        )

    # --- sessions.csv ---
    add_check("sessions:no_null", not sessions.isna().any().any(), "semua kolom wajib terisi")
    add_check(
        "sessions:unique_session_id",
        sessions["session_id"].is_unique and not sessions["session_id"].duplicated().any(),
        f"n_sessions={len(sessions)}, n_unique={sessions['session_id'].nunique()}",
    )
    add_check(
        "sessions:class_labels_valid",
        set(sessions["intent_label"].unique()).issubset(set(CLASS_LABELS)),
        f"labels={sorted(sessions['intent_label'].unique().tolist())}",
    )
    add_check(
        "sessions:total_sessions_~3000",
        abs(len(sessions) - N_SESSIONS) <= 0.02 * N_SESSIONS,
        f"n_sessions={len(sessions)}, target={N_SESSIONS}",
    )
    try:
        parsed_ts = pd.to_datetime(sessions["timestamp_start"], errors="raise")
        ts_ok = True
        ts_detail = f"rentang={parsed_ts.min()} s.d. {parsed_ts.max()}"
    except Exception as exc:  # pragma: no cover - defensif
        ts_ok = False
        ts_detail = f"gagal parsing timestamp: {exc}"
    add_check("sessions:timestamp_valid", ts_ok, ts_detail)

    sessions_per_contact = sessions.groupby("contact_id").size()
    add_check(
        "sessions:1_to_3_sessions_per_contact",
        bool(((sessions_per_contact >= 1) & (sessions_per_contact <= 3)).all()),
        f"min={int(sessions_per_contact.min())}, max={int(sessions_per_contact.max())}, "
        f"n_contacts={int(sessions_per_contact.size)}",
    )
    intent_per_contact = sessions.groupby("contact_id")["intent_label"].nunique()
    add_check(
        "sessions:consistent_contact_intent",
        bool((intent_per_contact == 1).all()),
        "setiap kontak memiliki satu label intent dominan (tidak ada kebocoran label)",
    )
    class_dist = sessions["intent_label"].value_counts(normalize=True).round(4).to_dict()
    expected_dist = {"sales": 0.40, "general": 0.28, "loker": 0.17, "magang": 0.15}
    dist_ok = all(abs(class_dist.get(k, 0.0) - v) <= 0.01 for k, v in expected_dist.items())
    add_check(
        "sessions:class_distribution",
        dist_ok,
        f"actual={class_dist}, expected~{expected_dist}",
    )

    # --- ambiguous_sessions.csv ---
    add_check("ambiguous:no_null", not ambiguous.isna().any().any(), "semua kolom wajib terisi")
    add_check(
        "ambiguous:unique_session_id",
        ambiguous["session_id"].is_unique,
        f"n_rows={len(ambiguous)}",
    )
    add_check(
        "ambiguous:labels_valid",
        set(ambiguous["ground_truth_intent"].unique()).issubset(set(CLASS_LABELS)),
        f"labels={sorted(ambiguous['ground_truth_intent'].unique().tolist())}",
    )
    add_check("ambiguous:min_rows", len(ambiguous) >= 20, f"n_rows={len(ambiguous)}")

    # --- contact_engagement.csv ---
    add_check(
        "engagement:unique_contact_id",
        engagement["contact_id"].is_unique,
        f"n_rows={len(engagement)}",
    )
    add_check(
        "engagement:contact_id_no_null",
        not engagement["contact_id"].isna().any(),
        "contact_id wajib terisi",
    )
    numeric_types_ok = all(is_numeric_dtype(engagement[c]) for c in RAW_FEATURES)
    add_check(
        "engagement:numeric_dtypes",
        numeric_types_ok,
        f"dtypes={ {c: str(engagement[c].dtype) for c in RAW_FEATURES} }",
    )
    missing_rates = {c: float(engagement[c].isna().mean()) for c in RAW_FEATURES}
    add_check(
        "engagement:missing_rate_acceptable_for_imputation",
        all(rate <= 0.10 for rate in missing_rates.values()),
        f"missing_rates={ {k: round(v, 4) for k, v in missing_rates.items()} }",
    )
    numeric_ok = True
    numeric_detail: Dict[str, Any] = {}
    if numeric_types_ok:
        for col in RAW_FEATURES:
            col_values = engagement[col].dropna()
            min_val, max_val = float(col_values.min()), float(col_values.max())
            numeric_detail[col] = {"min": min_val, "max": max_val}
            if (col_values < 0).any():
                numeric_ok = False
        response_ok = bool(engagement["response_rate"].dropna().between(0, 1).all())
        active_ok = bool(engagement["active_days"].dropna().between(0, 30).all())
        recency_ok = bool(engagement["days_since_last_interaction"].dropna().between(0, 30).all())
        add_check("engagement:non_negative", numeric_ok, str(numeric_detail))
        add_check("engagement:response_rate_0_1", response_ok, "rasio respons dalam [0, 1]")
        add_check("engagement:active_days_0_30", active_ok, "jendela observasi 30 hari")
        add_check(
            "engagement:days_since_0_30",
            recency_ok,
            "faktor recency dalam jendela 30 hari",
        )
    else:
        add_check("engagement:non_negative", False, "kolom numerik tidak valid")

    sales_contacts = set(
        sessions.loc[sessions["intent_label"] == "sales", "contact_id"].unique().tolist()
    )
    engagement_contacts = set(engagement["contact_id"].astype(str).unique().tolist())
    add_check(
        "engagement:only_sales_contacts",
        engagement_contacts.issubset(sales_contacts),
        f"n_engagement={len(engagement_contacts)}, n_sales_contacts={len(sales_contacts)}",
    )
    add_check(
        "engagement:covers_all_sales_contacts",
        sales_contacts.issubset(engagement_contacts),
        "seluruh kontak sales memiliki profil engagement",
    )

    # --- hard_test.csv ---
    add_check("hard_test:no_null", not hard_test.isna().any().any(), "semua kolom wajib terisi")
    add_check(
        "hard_test:unique_sample_id",
        hard_test["sample_id"].is_unique,
        f"n_rows={len(hard_test)}",
    )
    add_check(
        "hard_test:labels_valid",
        set(hard_test["true_intent"].unique()).issubset(set(CLASS_LABELS)),
        f"labels={sorted(hard_test['true_intent'].unique().tolist())}",
    )
    hard_counts = hard_test["true_intent"].value_counts().to_dict()
    add_check(
        "hard_test:min_40_and_10_per_class",
        len(hard_test) >= 40 and all(hard_counts.get(k, 0) >= 10 for k in CLASS_LABELS),
        f"n_rows={len(hard_test)}, counts={hard_counts}",
    )

    passed = all(c["passed"] for c in checks)
    report: Dict[str, Any] = {
        "passed": passed,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": [c for c in checks if not c["passed"]],
        "checks": checks,
        "summary": {
            "n_sessions": int(len(sessions)),
            "n_contacts": int(sessions["contact_id"].nunique()),
            "n_sales_contacts": int(len(sales_contacts)),
            "class_distribution": {k: float(v) for k, v in class_dist.items()},
            "n_ambiguous": int(len(ambiguous)),
            "n_engagement": int(len(engagement)),
            "n_hard_test": int(len(hard_test)),
            "missing_rates_engagement": {k: round(v, 4) for k, v in missing_rates.items()},
        },
    }

    if write_report:
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with open(artifacts_dir / "validation_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    if not passed:
        failed_names = [c["name"] for c in checks if not c["passed"]]
        raise DataValidationError(f"Validasi dataset gagal: {failed_names}")

    return report


if __name__ == "__main__":
    result = validate_datasets()
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"PASSED: {result['passed_checks']}/{result['total_checks']} checks")
