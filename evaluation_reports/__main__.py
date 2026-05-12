"""CLI: ``python -m evaluation_reports`` from repo root."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _setup_paths() -> None:
    dbr = _repo_root() / "databricks"
    if dbr.is_dir():
        sys.path.insert(0, str(dbr))
    # package import from repo root
    sys.path.insert(0, str(_repo_root()))


def main() -> int:
    _setup_paths()
    default_csv = os.environ.get("MARKETING_INCOMING_CSV", "").strip()
    parser = argparse.ArgumentParser(description="Generate centralized model evaluation evidence report")
    parser.add_argument("--csv", type=str, default=default_csv or None, help="Raw marketing CSV path")
    parser.add_argument("--max-rows", type=str, default="0", help="0 = all rows; else cap for smoke runs")
    parser.add_argument(
        "--output-parent",
        type=str,
        default=str(_repo_root() / "evaluation_reports"),
        help="Parent directory for run_<timestamp> folders",
    )
    parser.add_argument("--no-learning-curve", action="store_true", help="Skip Task 1 RF learning curve")
    args = parser.parse_args()

    mr = str(args.max_rows).strip()
    nrows = None if mr == "0" else int(mr)

    csv_path: Path
    if args.csv:
        csv_path = Path(args.csv)
    else:
        try:
            from config.pipeline_config import resolve_marketing_incoming_csv_path

            csv_path = resolve_marketing_incoming_csv_path()
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}")
            print("  Set MARKETING_INCOMING_CSV or pass --csv (path must exist on this machine).")
            return 2

    if not csv_path.is_file():
        print(f"ERROR: CSV not found: {csv_path}")
        return 2

    from pipelines.notebook_df_ml_preparation import build_df_ml_notebook, load_raw_marketing_csv

    print(f"Loading {csv_path} nrows={'ALL' if nrows is None else nrows}")
    raw = load_raw_marketing_csv(str(csv_path), nrows=nrows)
    df_ml = build_df_ml_notebook(raw)
    print(f"df_ml shape: {df_ml.shape}")

    from evaluation_reports.builder import build_evidence_report

    out = build_evidence_report(
        df_ml,
        csv_path=str(csv_path),
        nrows_read=nrows,
        parent_dir=Path(args.output_parent),
        run_learning_curve=not args.no_learning_curve,
    )
    print(f"\nEvidence bundle written to:\n  {out}\nOpen MODEL_EVIDENCE_INDEX.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
