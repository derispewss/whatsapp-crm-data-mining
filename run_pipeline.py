"""Entry point alternatif: python run_pipeline.py [--regenerate]."""
from __future__ import annotations

import argparse

from src.config import RANDOM_SEED
from src.experiments import run_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Jalankan seluruh pipeline WhatsApp CRM DM")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    metrics = run_all(seed=args.seed, regenerate=args.regenerate)
    return 0 if metrics["kpi_summary"]["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
