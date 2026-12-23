"""CLI pipeline WhatsApp CRM DM.

Contoh:
    python -m src.pipeline run-all
    python -m src.pipeline generate-data
    python -m src.pipeline validate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Memungkinkan eksekusi `python src/pipeline.py` selain `python -m src.pipeline`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RANDOM_SEED  # noqa: E402
from src.data_generation import generate_all  # noqa: E402
from src.data_validation import validate_datasets  # noqa: E402
from src.experiments import run_all  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Pipeline K-Means WhatsApp CRM DM")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-data", help="Buat 4 dataset sintetis + shadow non-sales")
    p_gen.add_argument("--seed", type=int, default=RANDOM_SEED)

    sub.add_parser("validate", help="Validasi skema dan integritas dataset")

    p_run = sub.add_parser("run-all", help="Generate (bila perlu), validasi, Eksperimen A/B/C, artefak")
    p_run.add_argument("--seed", type=int, default=RANDOM_SEED)
    p_run.add_argument("--regenerate", action="store_true", help="Buat ulang dataset sebelum pipeline")

    args = parser.parse_args(argv)

    if args.command == "generate-data":
        paths = generate_all(seed=args.seed)
        for key, path in paths.items():
            print(f"{key:20s} -> {path}")
        return 0

    if args.command == "validate":
        report = validate_datasets()
        print(
            f"VALIDASI {'LULUS' if report['passed'] else 'GAGAL'}: "
            f"{report['passed_checks']}/{report['total_checks']} checks"
        )
        if not report["passed"]:
            for failed in report["failed_checks"]:
                print(f"  - {failed['name']}: {failed['detail']}")
            return 1
        return 0

    if args.command == "run-all":
        metrics = run_all(seed=args.seed, regenerate=args.regenerate)
        return 0 if metrics["kpi_summary"]["overall_passed"] else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
