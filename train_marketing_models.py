#!/usr/bin/env python3
"""
End-to-end supervised modeling aligned with ``marketing-and-product-analysis.ipynb``.

Loads raw marketing CSV → builds ``df_ml`` (``notebook_df_ml_preparation``) → runs Tasks 1–4
with the same splits, scalers, and estimators as ``pipelines/notebook_ml_training.py``,
printing **baselines vs models** and optional **learning-curve** diagnostics (Task 1).

**Notebook equivalent:** ``databricks/notebooks/04_ML_Modeling_and_Evidence.ipynb`` (same orchestration; edit parameters at the top of that notebook).

Usage (from repo root):

  python train_marketing_models.py
  python train_marketing_models.py --max-rows 50000
  python train_marketing_models.py --learning-curve
  python train_marketing_models.py --evaluation-evidence
  python train_marketing_models.py --evaluation-evidence --evaluation-parent E:/audit_reports

Defaults: ingest path from **MARKETING_INCOMING_CSV** (Databricks Volume/DBFS or any path the driver can read),
or optional local **synthetic_marketing_data_500k.csv** at repo root if present (not committed — data lives in Databricks).
``--max-rows 0`` = **read entire file**. Use ``--max-rows N`` for a faster smoke.

Env overrides:
  MARKETING_INCOMING_CSV — default path if ``--csv`` omitted (set this on Databricks jobs / local export path)
  ML_MAX_ROWS — default for ``--max-rows`` if CLI omits it (``0`` = all rows)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _setup_databricks_path() -> None:
    sys.path.insert(0, str(_repo_root() / "databricks"))


def _default_csv() -> Path:
    env = os.environ.get("MARKETING_INCOMING_CSV", "").strip()
    if env:
        return Path(env).expanduser()
    from config.pipeline_config import resolve_marketing_incoming_csv_path

    return resolve_marketing_incoming_csv_path()


def _parse_max_rows(s: str | None) -> int | None:
    if s is None or str(s).strip() == "":
        return None
    v = int(s)
    return v if v > 0 else None


def _print_holdout_classification_summary(
    y_te: np.ndarray,
    y_pred: np.ndarray,
    *,
    header: str,
) -> dict[str, object]:
    """``classification_report`` + ``confusion_matrix`` on **test only** (no leakage)."""
    y_te = np.asarray(y_te).ravel()
    y_pred = np.asarray(y_pred).ravel()
    labels = sorted(np.unique(np.concatenate([y_te, y_pred])))
    print(f"\n--- HOLDOUT (20%) — {header} — classification_report ---")
    print(
        classification_report(
            y_te, y_pred, labels=labels, digits=4, zero_division=0
        )
    )
    cm = confusion_matrix(y_te, y_pred, labels=labels)
    print("confusion_matrix [rows=true class, cols=predicted]:")
    print(cm)
    return {
        "labels": [int(x) for x in labels],
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_te, y_pred, labels=labels, digits=4, zero_division=0, output_dict=True
        ),
    }


def main() -> int:
    _setup_databricks_path()

    default_max = os.environ.get("ML_MAX_ROWS", "").strip()
    parser = argparse.ArgumentParser(description="Notebook-aligned marketing ML training")
    parser.add_argument("--csv", type=str, default=None, help="Path to raw 17-column marketing CSV")
    parser.add_argument(
        "--max-rows",
        type=str,
        default=default_max if default_max else "0",
        help="Rows to read (0 = entire file; default 0 for full 500k). Set ML_MAX_ROWS or pass e.g. 50000 for smoke.",
    )
    parser.add_argument(
        "--learning-curve",
        action="store_true",
        help="Run Task 1 RandomForest learning_curve (subsamples train if huge)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Optional path to write summary metrics JSON",
    )
    parser.add_argument(
        "--skip-holdout-reports",
        action="store_true",
        help="Skip classification_report / confusion_matrix on the 20%% holdout (faster, less output)",
    )
    parser.add_argument(
        "--evaluation-evidence",
        action="store_true",
        help="After training, write centralized evaluation bundle under evaluation_reports/run_<timestamp>/",
    )
    parser.add_argument(
        "--evaluation-parent",
        type=str,
        default="",
        help="Parent dir for evidence runs (default: <repo>/evaluation_reports)",
    )
    args = parser.parse_args()

    try:
        csv_path = Path(args.csv).expanduser() if args.csv else _default_csv()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        print(
            "  Set MARKETING_INCOMING_CSV to your Databricks Volume/DBFS path (cluster) "
            "or a local export path, or pass --csv."
        )
        return 2
    if not csv_path.is_file():
        print(f"ERROR: CSV not found or not a readable file: {csv_path}")
        print(
            "  Set MARKETING_INCOMING_CSV to your Databricks Volume/DBFS path (or local export), "
            "or pass --csv. See databricks/config/pipeline_config.py."
        )
        return 2

    mr = args.max_rows.strip()
    nrows = None if mr == "0" else _parse_max_rows(mr)

    from pipelines.notebook_df_ml_preparation import build_df_ml_notebook, load_raw_marketing_csv
    from pipelines.notebook_ml_training import (
        dummy_baselines_task1,
        dummy_baselines_task2,
        dummy_baselines_task3,
        dummy_baselines_task4,
        get_scaled_splits_task1,
        get_scaled_splits_task2,
        get_scaled_splits_task4,
        learning_curve_task1_random_forest,
        run_task1_tournament,
        run_task2_binary_success,
        run_task3_revenue_regression,
        run_task4_satisfaction,
    )

    print(f"Loading: {csv_path} (nrows={'ALL' if nrows is None else nrows})")
    if nrows is None and "500" in csv_path.name.lower():
        print(
            "  NOTE: Full 500k training can take a long time (10 models x 5-fold CV on ~400k train rows). "
            "Use --max-rows 50000 for a quicker check."
        )
    raw = load_raw_marketing_csv(str(csv_path), nrows=nrows)
    print(f"  raw rows: {len(raw):,}")
    df_ml = build_df_ml_notebook(raw)
    print(f"  df_ml rows: {len(df_ml):,} | columns: {df_ml.shape[1]} (expected 24)")
    print()

    summary: dict[str, object] = {
        "csv": str(csv_path),
        "nrows_read": nrows,
        "df_ml_rows": len(df_ml),
    }

    def banner(title: str) -> None:
        print("=" * 72)
        print(title)
        print("=" * 72)

    # --- Task 1 ---
    banner("TASK 1 — ROI tier (multiclass) | baselines vs 10-model tournament")
    b1 = dummy_baselines_task1(df_ml)
    print("Baselines (same 80/20 stratified split, scaled X):")
    print(b1.to_string())
    print()
    r1, m1 = run_task1_tournament(df_ml)
    r1_sorted = r1.sort_values("Test Acc", ascending=False)
    print("Models (5-fold CV on train; Test Acc / F1 / AUC on held-out 20%):")
    print(r1_sorted.to_string())
    best1_name = r1_sorted.index[0]
    best1 = r1_sorted.iloc[0]
    print(
        f"\nInterpretation: best model = **{best1_name}** | Test Acc = {best1['Test Acc']:.4f} vs **uniform random** = 0.3333 "
        f"(lift {best1['Test Acc'] - 1 / 3:+.4f}). "
        f"Stratified dummy Test Acc = {float(b1.loc['Dummy (stratified)', 'Test Acc']):.4f} is a noisy reference on a single split."
    )
    summary["task1_baselines"] = b1.to_dict()
    summary["task1_models"] = r1_sorted.to_dict()
    summary["task1_best_model"] = best1_name
    if not args.skip_holdout_reports:
        _, X_te1, _, y_te1, _ = get_scaled_splits_task1(df_ml)
        y_hat1 = m1[best1_name].predict(X_te1)
        summary["task1_holdout"] = _print_holdout_classification_summary(
            y_te1, y_hat1, header=f"Task 1 best: {best1_name} (ROI_Tier_Enc)"
        )
    print()

    if args.learning_curve:
        banner("LEARNING CURVE — Task 1 (RandomForest, 3-fold CV on train subset)")
        _, _, _, lc_sum = learning_curve_task1_random_forest(df_ml)
        print(json.dumps(lc_sum, indent=2))
        print(
            "If ``final_cv_val_acc`` tracks ``final_train_acc`` upward with more data, "
            "the model is extracting signal; a large ``train_val_gap`` suggests variance/overfit."
        )
        summary["task1_learning_curve"] = lc_sum
        print()

    # --- Task 2 ---
    banner("TASK 2 — Campaign Success (binary)")
    b2 = dummy_baselines_task2(df_ml)
    print("Baselines:")
    print(b2.to_string())
    print()
    r2, m2 = run_task2_binary_success(df_ml)
    r2_sorted = r2.sort_values("AUC", ascending=False)
    print("Models:")
    print(r2_sorted.to_string())
    best2_name = r2_sorted.index[0]
    summary["task2_baselines"] = b2.to_dict()
    summary["task2_models"] = r2_sorted.to_dict()
    summary["task2_best_model"] = best2_name
    if not args.skip_holdout_reports:
        _, X_te2, _, y_te2, _ = get_scaled_splits_task2(df_ml)
        y_hat2 = m2[best2_name].predict(X_te2)
        summary["task2_holdout"] = _print_holdout_classification_summary(
            y_te2, y_hat2, header=f"Task 2 best: {best2_name} (Success)"
        )
    print()

    # --- Task 3 ---
    banner("TASK 3 — Revenue regression (baseline vs full vs + engineered)")
    for label, var in (
        ("Baseline (3 feats)", "base"),
        ("All original (10 feats)", "full"),
        ("+ engineered (18 feats)", "aug"),
    ):
        b3 = dummy_baselines_task3(df_ml, var)
        r3, _ = run_task3_revenue_regression(df_ml, var)
        print(f"--- {label} ---")
        print("Dummies:")
        print(b3.to_string())
        print("Regressors:")
        print(r3.to_string())
        print()
        summary[f"task3_{var}_baselines"] = b3.to_dict()
        summary[f"task3_{var}_models"] = r3.to_dict()

    # --- Task 4 ---
    banner("TASK 4 — Customer satisfaction (multiclass)")
    b4 = dummy_baselines_task4(df_ml)
    print("Baselines:")
    print(b4.to_string())
    print()
    r4, m4 = run_task4_satisfaction(df_ml)
    r4_sorted = r4.sort_values("Test Acc", ascending=False)
    print("Models:")
    print(r4_sorted.to_string())
    best4_name = r4_sorted.index[0]
    summary["task4_baselines"] = b4.to_dict()
    summary["task4_models"] = r4_sorted.to_dict()
    summary["task4_best_model"] = best4_name
    if not args.skip_holdout_reports:
        _, X_te4, _, y_te4, _ = get_scaled_splits_task4(df_ml)
        y_hat4 = m4[best4_name].predict(X_te4)
        summary["task4_holdout"] = _print_holdout_classification_summary(
            y_te4, y_hat4, header=f"Task 4 best: {best4_name} (Customer_Satisfaction_Post_Refund)"
        )

    if args.output_json:
        out = Path(args.output_json)
        out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote JSON summary: {out}")

    if args.evaluation_evidence:
        sys.path.insert(0, str(_repo_root()))
        from evaluation_reports.builder import build_evidence_report

        parent = Path(args.evaluation_parent) if args.evaluation_parent.strip() else _repo_root() / "evaluation_reports"
        ev_run = build_evidence_report(
            df_ml,
            csv_path=str(csv_path),
            nrows_read=nrows,
            parent_dir=parent,
            run_learning_curve=args.learning_curve,
        )
        print(f"\nEvaluation evidence bundle: {ev_run}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
