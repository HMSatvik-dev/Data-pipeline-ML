"""
Centralized Model Evaluation Evidence Report builder.

Creates ``evaluation_reports/run_<timestamp>/`` with JSON, CSV, HTML, plots,
raw predictions, verification checks, and audit metadata.
"""

from __future__ import annotations

import csv
import html
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import label_binarize

from evaluation_reports import plotting as evplot
from evaluation_reports.verification import (
    DEFAULT_THRESHOLDS,
    VerificationBundle,
    check_no_nan_metrics,
    check_plot_files_exist,
    check_reproducibility_seed,
    check_scaler_fit_only_train,
    check_split_shapes,
    readiness_score,
    threshold_pass,
    write_verification_json,
)


def _setup_databricks_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    dbr = root / "databricks"
    if dbr.is_dir():
        sys.path.insert(0, str(dbr))
    return root


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", s).strip("_")


def _mkdirs(run: Path) -> dict[str, Path]:
    keys = (
        "confusion_matrices",
        "roc_curves",
        "pr_curves",
        "learning_curves",
        "calibration_curves",
        "feature_importance",
        "residual_plots",
        "drift_reports",
        "screenshots",
        "html_dashboard",
        "raw_predictions",
        "logs",
    )
    out: dict[str, Path] = {}
    for k in keys:
        p = run / k
        p.mkdir(parents=True, exist_ok=True)
        out[k] = p
    (run / "screenshots" / "ARTIFACTS.txt").write_text(
        "Reserved for manual QA screenshots (paste images here for audit packs).\n", encoding="utf-8"
    )
    (run / "calibration_curves" / "README.txt").write_text(
        "Binary tasks: calibration curves saved when predict_proba exists.\n"
        "Multiclass (Task 1/4): use per-class reliability or skip — OVR PR/ROC used instead.\n",
        encoding="utf-8",
    )
    return out


def _median_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import median_absolute_error

    return float(median_absolute_error(y_true, y_pred))


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    denom = np.maximum(np.abs(y), 1e-8)
    return float(np.mean(np.abs((y - p) / denom)))


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (str, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _append_ranking_rows(
    rows: list[dict[str, Any]],
    *,
    task_id: str,
    task_name: str,
    model_name: str,
    rank: int,
    metrics: dict[str, Any],
    baseline_ref: dict[str, float] | None,
    thresholds: dict[str, dict[str, float]],
    tkey: str,
) -> None:
    flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    pass_thr, thr_detail = threshold_pass(tkey, flat, thresholds)
    readiness = readiness_score(
        [
            pass_thr,
            not any(np.isnan(np.array(list(flat.values()), dtype=float))),
        ]
    )
    row = {
        "task_id": task_id,
        "task_name": task_name,
        "model_name": model_name,
        "rank": rank,
        "pass_thresholds": pass_thr,
        "threshold_detail": thr_detail,
        "production_readiness_score": round(readiness, 2),
        "baseline_snapshot_json": json.dumps(_json_safe(baseline_ref or {})),
    }
    row.update({f"m__{k}": v for k, v in flat.items()})
    rows.append(row)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def _multiclass_pr_auc(y_true: np.ndarray, y_prob: np.ndarray, labels: list[int]) -> float:
    Y = label_binarize(y_true, classes=labels)
    if Y.shape[1] == 0:
        return float("nan")
    return float(average_precision_score(Y, y_prob, average="weighted"))


def _classification_metrics_block(
    y_tr: np.ndarray,
    y_te: np.ndarray,
    p_tr: np.ndarray,
    p_te: np.ndarray,
    y_prob_tr: np.ndarray | None,
    y_prob_te: np.ndarray | None,
    labels: list[int],
    *,
    binary: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "train_accuracy": float(accuracy_score(y_tr, p_tr)),
        "test_accuracy": float(accuracy_score(y_te, p_te)),
        "train_f1_macro": float(f1_score(y_tr, p_tr, average="macro", zero_division=0)),
        "test_f1_macro": float(f1_score(y_te, p_te, average="macro", zero_division=0)),
        "train_f1_weighted": float(f1_score(y_tr, p_tr, average="weighted", zero_division=0)),
        "test_f1_weighted": float(f1_score(y_te, p_te, average="weighted", zero_division=0)),
        "train_precision_macro": float(precision_score(y_tr, p_tr, average="macro", zero_division=0)),
        "test_precision_macro": float(precision_score(y_te, p_te, average="macro", zero_division=0)),
        "train_recall_macro": float(recall_score(y_tr, p_tr, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_te, p_te, average="macro", zero_division=0)),
    }
    if binary:
        out["train_f1_binary"] = float(f1_score(y_tr, p_tr, average="binary", zero_division=0))
        out["test_f1_binary"] = float(f1_score(y_te, p_te, average="binary", zero_division=0))
        out["train_precision_binary"] = float(precision_score(y_tr, p_tr, zero_division=0))
        out["test_precision_binary"] = float(precision_score(y_te, p_te, zero_division=0))
        out["train_recall_binary"] = float(recall_score(y_tr, p_tr, zero_division=0))
        out["test_recall_binary"] = float(recall_score(y_te, p_te, zero_division=0))
        if y_prob_te is not None:
            out["test_roc_auc"] = float(roc_auc_score(y_te, y_prob_te))
            out["test_pr_auc"] = float(average_precision_score(y_te, y_prob_te))
        if y_prob_tr is not None:
            out["train_roc_auc"] = float(roc_auc_score(y_tr, y_prob_tr))
            out["train_pr_auc"] = float(average_precision_score(y_tr, y_prob_tr))
        if y_prob_te is not None:
            try:
                out["test_log_loss"] = float(log_loss(y_te, np.vstack([1 - y_prob_te, y_prob_te]).T))
            except Exception:
                out["test_log_loss"] = float("nan")
    else:
        if y_prob_te is not None:
            out["test_roc_auc_ovr_weighted"] = float(
                roc_auc_score(y_te, y_prob_te, multi_class="ovr", average="weighted")
            )
            out["test_pr_auc_weighted"] = _multiclass_pr_auc(y_te, y_prob_te, labels)
        if y_prob_tr is not None:
            out["train_roc_auc_ovr_weighted"] = float(
                roc_auc_score(y_tr, y_prob_tr, multi_class="ovr", average="weighted")
            )
            out["train_pr_auc_weighted"] = _multiclass_pr_auc(y_tr, y_prob_tr, labels)
        if y_prob_te is not None:
            try:
                out["test_log_loss"] = float(log_loss(y_te, y_prob_te, labels=labels))
            except Exception:
                out["test_log_loss"] = float("nan")
    out["overfitting_gap_accuracy"] = float(out["train_accuracy"] - out["test_accuracy"])
    return out


def _scrub_nan_floats(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _scrub_nan_floats(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_scrub_nan_floats(v) for v in o]
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


def _write_html_dashboard(
    run: Path,
    summary: dict[str, Any],
    ranking_rows: list[dict[str, Any]],
    plot_index: dict[str, str | None],
) -> None:
    dash = run / "html_dashboard"
    dash.mkdir(parents=True, exist_ok=True)
    master = run / "MODEL_EVIDENCE_INDEX.html"

    def esc(x: Any) -> str:
        return html.escape(str(x))

    rows_html = []
    for r in ranking_rows:
        cells = "".join(f"<td>{esc(r.get(k, ''))}</td>" for k in r)
        rows_html.append(f"<tr>{cells}</tr>")
    headers = list(ranking_rows[0].keys()) if ranking_rows else []
    thead = "".join(f"<th>{esc(h)}</th>" for h in headers)
    table = f"<table class='grid'><thead><tr>{thead}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"

    conc = summary.get("conclusions", {})
    ver = summary.get("verification", {})

    body = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>Model Evidence — {esc(summary.get("run_id",""))}</title>
<style>
body {{ font-family: Segoe UI, system-ui, sans-serif; margin: 24px; color: #1a1a1a; }}
h1,h2 {{ color: #0f172a; }}
table.grid {{ border-collapse: collapse; width: 100%; font-size: 12px; margin: 16px 0; }}
table.grid th, table.grid td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
table.grid th {{ background: #f1f5f9; }}
.pass {{ color: #15803d; }} .fail {{ color: #b91c1c; }}
ul.files {{ column-count: 2; }}
code {{ background: #f8fafc; padding: 2px 6px; }}
</style></head><body>
<h1>Model Evaluation Evidence</h1>
<p><strong>Run ID:</strong> <code>{esc(summary.get("run_id"))}</code> &nbsp;|&nbsp;
<strong>UTC:</strong> {esc(summary.get("created_at_utc"))} &nbsp;|&nbsp;
<strong>Rows df_ml:</strong> {esc(summary.get("df_ml_rows"))}</p>
<p><strong>Verification all_passed:</strong>
<span class="{'pass' if ver.get('all_passed') else 'fail'}">{esc(ver.get('all_passed'))}</span></p>

<h2>Model verification summary</h2>
{table if ranking_rows else "<p>No ranking rows.</p>"}

<h2>Conclusions</h2>
<pre>{esc(json.dumps(conc, indent=2))}</pre>

<h2>Artifact index (plots)</h2>
<ul class="files">{"".join(f"<li><a href='../{esc(rel)}'>{esc(key)}</a></li>" for key, rel in sorted(plot_index.items()) if rel)}</ul>

<h2>Machine-readable bundles</h2>
<ul>
  <li><a href="../metrics_summary.json">metrics_summary.json</a></li>
  <li><a href="../metrics_summary.csv">metrics_summary.csv</a></li>
  <li><a href="../model_rankings.csv">model_rankings.csv</a></li>
  <li><a href="../verification_checks.json">verification_checks.json</a></li>
</ul>
<p>Subfolders: confusion_matrices/, roc_curves/, pr_curves/, learning_curves/, calibration_curves/,
feature_importance/, residual_plots/, drift_reports/, raw_predictions/, logs/</p>
</body></html>"""

    (dash / "index.html").write_text(body, encoding="utf-8")

    master_links = "".join(
        f"<li><a href='{esc(rel)}'>{esc(key)}</a></li>" for key, rel in sorted(plot_index.items()) if rel
    )
    master.write_text(
        f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>Evidence Index — {esc(summary.get("run_id",""))}</title>
<style>body{{font-family:system-ui;margin:24px}} ul{{columns:2}} a{{word-break:break-all}}</style></head><body>
<h1>MODEL_EVIDENCE_INDEX</h1>
<p>Run <code>{esc(summary.get("run_id"))}</code> — <a href="html_dashboard/index.html">Open dashboard</a></p>
<h2>Verification</h2><p>all_passed: <strong>{esc(ver.get("all_passed"))}</strong> —
<a href="verification_checks.json">verification_checks.json</a></p>
<h2>Metrics</h2><ul><li><a href="metrics_summary.json">metrics_summary.json</a></li>
<li><a href="metrics_summary.csv">metrics_summary.csv</a></li>
<li><a href="model_rankings.csv">model_rankings.csv</a></li></ul>
<h2>Plots</h2><ul>{master_links}</ul>
<h2>Conclusions (summary)</h2><pre>{esc(json.dumps(conc, indent=2))}</pre>
</body></html>""",
        encoding="utf-8",
    )


def build_evidence_report(
    df_ml: pd.DataFrame,
    *,
    csv_path: str | None,
    nrows_read: int | None,
    parent_dir: Path | None = None,
    thresholds: dict[str, dict[str, float]] | None = None,
    run_learning_curve: bool = True,
) -> Path:
    """
    Build full evaluation tree. Returns path to ``run_<timestamp>`` directory.
    """
    _setup_databricks_path()
    from pipelines.notebook_ml_training import (
        NOTEBOOK_CV,
        NOTEBOOK_RANDOM_STATE,
        classifiers_notebook_task1,
        classifiers_notebook_task2,
        classifiers_notebook_task4,
        dummy_baselines_task1,
        dummy_baselines_task2,
        dummy_baselines_task3,
        dummy_baselines_task4,
        get_scaled_splits_task1,
        get_scaled_splits_task2,
        get_scaled_splits_task3,
        get_scaled_splits_task4,
        learning_curve_task1_random_forest,
        regressors_notebook_task3,
    )
    from pipelines.gold_ml_contract import notebook_revenue_feature_columns, notebook_task_feature_columns

    th = thresholds or DEFAULT_THRESHOLDS
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"run_{ts}"
    root = parent_dir or (Path(__file__).resolve().parent.parent / "evaluation_reports")
    run = root / run_id
    run.mkdir(parents=True, exist_ok=True)
    dirs = _mkdirs(run)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        log_lines.append(f"{datetime.now(timezone.utc).isoformat()} {msg}")

    log(f"START run_id={run_id} rows_df_ml={len(df_ml)}")

    summary: dict[str, Any] = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": NOTEBOOK_RANDOM_STATE,
        "csv_path": csv_path,
        "nrows_read": nrows_read,
        "df_ml_rows": len(df_ml),
        "test_size_fraction": 0.2,
        "scaler_policy": "StandardScaler fit on TRAIN split only; transform train+test (no test leakage).",
    }

    flat_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    plot_index: dict[str, str | None] = {}
    vb = VerificationBundle()

    check_reproducibility_seed(42, NOTEBOOK_RANDOM_STATE, vb)
    check_scaler_fit_only_train(
        "Scaler fit/transform is implemented in notebook_ml_training._train_test_scaled: "
        "fit_transform(train), transform(test).",
        vb,
    )

    # ----- Task 1 -----
    X_tr1, X_te1, y_tr1, y_te1, _ = get_scaled_splits_task1(df_ml)
    check_split_shapes(
        task="task1",
        n_train=len(y_tr1),
        n_test=len(y_te1),
        X_train_rows=X_tr1.shape[0],
        X_test_rows=X_te1.shape[0],
        y_train_len=len(y_tr1),
        y_test_len=len(y_te1),
        vb=vb,
    )
    labels1 = sorted(np.unique(np.concatenate([y_tr1, y_te1])).astype(int).tolist())
    b1 = dummy_baselines_task1(df_ml)
    summary["task1_baselines"] = b1.to_dict()
    feat_names1 = list(notebook_task_feature_columns(1))

    task1_models: dict[str, Any] = {}
    for name, est in classifiers_notebook_task1().items():
        clf = clone(est)
        cv_scores = cross_validate(
            clf,
            X_tr1,
            y_tr1,
            cv=NOTEBOOK_CV,
            scoring={"accuracy": "accuracy", "f1_weighted": "f1_weighted"},
            return_train_score=True,
            n_jobs=-1,
        )
        clf.fit(X_tr1, y_tr1)
        p_tr = clf.predict(X_tr1)
        p_te = clf.predict(X_te1)
        y_prob_tr = clf.predict_proba(X_tr1) if hasattr(clf, "predict_proba") else None
        y_prob_te = clf.predict_proba(X_te1) if hasattr(clf, "predict_proba") else None
        metrics = {
            "cv_val_accuracy_mean": float(np.mean(cv_scores["test_accuracy"])),
            "cv_val_accuracy_std": float(np.std(cv_scores["test_accuracy"])),
            "cv_train_accuracy_mean": float(np.mean(cv_scores["train_accuracy"])),
            "cv_train_accuracy_std": float(np.std(cv_scores["train_accuracy"])),
            "cv_val_f1_weighted_mean": float(np.mean(cv_scores["test_f1_weighted"])),
            "cv_val_f1_weighted_std": float(np.std(cv_scores["test_f1_weighted"])),
            "cv_overfit_gap_accuracy_mean": float(
                np.mean(cv_scores["train_accuracy"] - cv_scores["test_accuracy"])
            ),
        }
        metrics.update(
            _classification_metrics_block(
                y_tr1, y_te1, p_tr, p_te, y_prob_tr, y_prob_te, labels1, binary=False
            )
        )
        cr = classification_report(y_te1, p_te, labels=labels1, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_te1, p_te, labels=labels1)
        metrics["classification_report_test"] = cr
        metrics["confusion_matrix_test"] = cm.tolist()
        slug = _slug(name)
        cm_path = dirs["confusion_matrices"] / f"task1_{slug}_cm.png"
        evplot.plot_confusion_heatmap(y_te1, p_te, labels1, cm_path, f"Task 1 — {name}")
        plot_index[f"task1_{slug}_cm"] = str(cm_path.relative_to(run))
        if y_prob_te is not None:
            roc_p = dirs["roc_curves"] / f"task1_{slug}_roc_ovr.png"
            pr_p = dirs["pr_curves"] / f"task1_{slug}_pr_ovr.png"
            evplot.plot_roc_multiclass_ovr(y_te1, y_prob_te, labels1, roc_p, f"Task 1 ROC (OVR) — {name}")
            evplot.plot_pr_multiclass_ovr(y_te1, y_prob_te, labels1, pr_p, f"Task 1 PR (OVR) — {name}")
            plot_index[f"task1_{slug}_roc"] = str(roc_p.relative_to(run))
            plot_index[f"task1_{slug}_pr"] = str(pr_p.relative_to(run))
        fi_path = dirs["feature_importance"] / f"task1_{slug}_importance.png"
        if hasattr(clf, "feature_importances_"):
            evplot.plot_feature_importance_bar(feat_names1, np.asarray(clf.feature_importances_), fi_path, f"Task 1 — {name}")
            plot_index[f"task1_{slug}_fi"] = str(fi_path.relative_to(run))
        elif hasattr(clf, "coef_"):
            coef = np.asarray(clf.coef_)
            vec = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
            evplot.plot_feature_importance_bar(feat_names1, vec, fi_path, f"Task 1 — {name} (|coef|)")
            plot_index[f"task1_{slug}_fi"] = str(fi_path.relative_to(run))
        shap_p = dirs["feature_importance"] / f"task1_{slug}_shap.png"
        if evplot.plot_shap_summary(clf, X_tr1, feat_names1, shap_p):
            plot_index[f"task1_{slug}_shap"] = str(shap_p.relative_to(run))
        np.savez_compressed(
            dirs["raw_predictions"] / f"task1_{slug}_test.npz",
            y_true=y_te1,
            y_pred=p_te,
            y_proba=y_prob_te if y_prob_te is not None else np.array([]),
        )
        row = {
            "task": "task1",
            "model": name,
            **{k: v for k, v in metrics.items() if isinstance(v, (int, float))},
        }
        flat_rows.append(row)
        task1_models[name] = {"metrics": metrics, "model": clf}

    r1_sort = sorted(task1_models.items(), key=lambda x: x[1]["metrics"]["test_accuracy"], reverse=True)
    for rank, (name, pack) in enumerate(r1_sort, start=1):
        m = pack["metrics"]
        _append_ranking_rows(
            ranking_rows,
            task_id="1",
            task_name="ROI tier (multiclass)",
            model_name=name,
            rank=rank,
            metrics={
                "test_accuracy": m["test_accuracy"],
                "test_f1_weighted": m["test_f1_weighted"],
                "test_roc_auc_ovr_weighted": float(m.get("test_roc_auc_ovr_weighted", float("nan"))),
            },
            baseline_ref={"dummy_stratified_test_acc": float(b1.loc["Dummy (stratified)", "Test Acc"])},
            thresholds=th,
            tkey="task1",
        )
    summary["task1_models"] = {n: v["metrics"] for n, v in task1_models.items()}
    best1 = r1_sort[0][0]
    summary["task1_best_model"] = best1

    # Learning curve (Task 1 RF)
    if run_learning_curve:
        try:
            train_sizes, train_scores, val_scores, lc_summary = learning_curve_task1_random_forest(df_ml)
            summary["task1_learning_curve"] = lc_summary
            np.savez_compressed(
                dirs["learning_curves"] / "task1_random_forest_learning_curve.npz",
                train_sizes=train_sizes,
                train_scores=train_scores,
                val_scores=val_scores,
            )
            lc_plot = dirs["learning_curves"] / "task1_random_forest_learning_curve.png"
            evplot.plot_learning_curve(
                train_sizes, train_scores, val_scores, lc_plot, "Task 1 — RandomForest learning curve"
            )
            plot_index["task1_rf_learning_curve"] = str(lc_plot.relative_to(run))
        except Exception as e:
            log(f"learning_curve failed: {e}")
            summary["task1_learning_curve_error"] = str(e)

    # Drift — feature mean delta (scaled space)
    drift1 = {
        "feature": feat_names1,
        "mean_train": np.mean(X_tr1, axis=0).tolist(),
        "mean_test": np.mean(X_te1, axis=0).tolist(),
        "abs_mean_delta_per_feature": np.abs(X_tr1.mean(axis=0) - X_te1.mean(axis=0)).tolist(),
        "mean_abs_delta": float(np.mean(np.abs(X_tr1.mean(axis=0) - X_te1.mean(axis=0)))),
    }
    (dirs["drift_reports"] / "task1_train_test_mean_delta.json").write_text(
        json.dumps(drift1, indent=2), encoding="utf-8"
    )

    # ----- Task 2 -----
    X_tr2, X_te2, y_tr2, y_te2, _ = get_scaled_splits_task2(df_ml)
    check_split_shapes(
        task="task2",
        n_train=len(y_tr2),
        n_test=len(y_te2),
        X_train_rows=X_tr2.shape[0],
        X_test_rows=X_te2.shape[0],
        y_train_len=len(y_tr2),
        y_test_len=len(y_te2),
        vb=vb,
    )
    b2 = dummy_baselines_task2(df_ml)
    summary["task2_baselines"] = b2.to_dict()
    feat_names2 = list(notebook_task_feature_columns(2))
    task2_models: dict[str, Any] = {}
    for name, est in classifiers_notebook_task2().items():
        clf = clone(est)
        clf.fit(X_tr2, y_tr2)
        p_tr = clf.predict(X_tr2)
        p_te = clf.predict(X_te2)
        y_prob_tr = clf.predict_proba(X_tr2)[:, 1]
        y_prob_te = clf.predict_proba(X_te2)[:, 1]
        metrics = _classification_metrics_block(
            y_tr2, y_te2, p_tr, p_te, y_prob_tr, y_prob_te, [0, 1], binary=True
        )
        metrics["cv_note"] = "Task 2: no CV in notebook parity; only train vs holdout metrics."
        cr = classification_report(y_te2, p_te, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_te2, p_te)
        metrics["classification_report_test"] = cr
        metrics["confusion_matrix_test"] = cm.tolist()
        slug = _slug(name)
        cm_path = dirs["confusion_matrices"] / f"task2_{slug}_cm.png"
        evplot.plot_confusion_heatmap(y_te2, p_te, [0, 1], cm_path, f"Task 2 — {name}")
        roc_p = dirs["roc_curves"] / f"task2_{slug}_roc.png"
        pr_p = dirs["pr_curves"] / f"task2_{slug}_pr.png"
        cal_p = dirs["calibration_curves"] / f"task2_{slug}_calibration.png"
        evplot.plot_roc_binary(y_te2, y_prob_te, roc_p, f"Task 2 ROC — {name}")
        evplot.plot_pr_binary(y_te2, y_prob_te, pr_p, f"Task 2 PR — {name}")
        evplot.plot_calibration_binary(y_te2, y_prob_te, cal_p, f"Task 2 calibration — {name}")
        plot_index[f"task2_{slug}_cm"] = str(cm_path.relative_to(run))
        plot_index[f"task2_{slug}_roc"] = str(roc_p.relative_to(run))
        plot_index[f"task2_{slug}_pr"] = str(pr_p.relative_to(run))
        plot_index[f"task2_{slug}_cal"] = str(cal_p.relative_to(run))
        fi_path = dirs["feature_importance"] / f"task2_{slug}_importance.png"
        if hasattr(clf, "feature_importances_"):
            evplot.plot_feature_importance_bar(feat_names2, np.asarray(clf.feature_importances_), fi_path, f"Task 2 — {name}")
        elif hasattr(clf, "coef_"):
            coef = np.asarray(clf.coef_).ravel()
            evplot.plot_feature_importance_bar(feat_names2, np.abs(coef[: len(feat_names2)]), fi_path, f"Task 2 — {name}")
        shap_p = dirs["feature_importance"] / f"task2_{slug}_shap.png"
        evplot.plot_shap_summary(clf, X_tr2, feat_names2, shap_p)
        np.savez_compressed(
            dirs["raw_predictions"] / f"task2_{slug}_test.npz",
            y_true=y_te2,
            y_pred=p_te,
            y_proba_pos=y_prob_te,
        )
        flat_rows.append({"task": "task2", "model": name, **{k: v for k, v in metrics.items() if isinstance(v, (int, float))}})
        task2_models[name] = {"metrics": metrics, "model": clf}

    r2_sort = sorted(task2_models.items(), key=lambda x: x[1]["metrics"].get("test_roc_auc", 0.0), reverse=True)
    for rank, (name, pack) in enumerate(r2_sort, start=1):
        m = pack["metrics"]
        _append_ranking_rows(
            ranking_rows,
            task_id="2",
            task_name="Campaign success (binary)",
            model_name=name,
            rank=rank,
            metrics={
                "test_roc_auc": float(m.get("test_roc_auc", float("nan"))),
                "test_f1_binary": float(m.get("test_f1_binary", float("nan"))),
            },
            baseline_ref={"dummy_mf_accuracy": float(b2.loc["Dummy (most_frequent)", "Accuracy"])},
            thresholds=th,
            tkey="task2",
        )
    summary["task2_models"] = {n: v["metrics"] for n, v in task2_models.items()}
    summary["task2_best_model"] = r2_sort[0][0]

    drift2 = {
        "feature": feat_names2,
        "mean_train": np.mean(X_tr2, axis=0).tolist(),
        "mean_test": np.mean(X_te2, axis=0).tolist(),
    }
    (dirs["drift_reports"] / "task2_train_test_mean_delta.json").write_text(json.dumps(drift2, indent=2), encoding="utf-8")

    # ----- Task 3 (all variants) -----
    summary["task3"] = {}
    task3_aug_for_rank: list[tuple[str, dict[str, float], float, float]] = []
    for var in ("base", "full", "aug"):
        X_tr, X_te, y_tr, y_te, _ = get_scaled_splits_task3(df_ml, var)
        fn = list(notebook_revenue_feature_columns(var))
        b3 = dummy_baselines_task3(df_ml, var)
        summary["task3"][f"{var}_baselines"] = b3.to_dict()
        dummy_rmse = float(b3.loc["Dummy (mean)", "RMSE"])
        var_models: dict[str, Any] = {}
        for name, reg in regressors_notebook_task3().items():
            r = clone(reg)
            r.fit(X_tr, y_tr)
            p_tr = r.predict(X_tr)
            p_te = r.predict(X_te)
            metrics = {
                "train_r2": float(r2_score(y_tr, p_tr)),
                "test_r2": float(r2_score(y_te, p_te)),
                "train_mae": float(mean_absolute_error(y_tr, p_tr)),
                "test_mae": float(mean_absolute_error(y_te, p_te)),
                "train_rmse": float(np.sqrt(mean_squared_error(y_tr, p_tr))),
                "test_rmse": float(np.sqrt(mean_squared_error(y_te, p_te))),
                "train_medae": _median_absolute_error(y_tr, p_tr),
                "test_medae": _median_absolute_error(y_te, p_te),
                "train_mape": _mape(y_tr, p_tr),
                "test_mape": _mape(y_te, p_te),
                "overfitting_gap_rmse": float(
                    np.sqrt(mean_squared_error(y_tr, p_tr)) - np.sqrt(mean_squared_error(y_te, p_te))
                ),
                "cv_note": "Task 3: no CV in notebook parity; train vs test gap only.",
            }
            slug = _slug(name)
            res_p = dirs["residual_plots"] / f"task3_{var}_{slug}_residuals.png"
            evplot.plot_residuals(y_te, p_te, res_p, f"Task 3 ({var}) — {name}")
            pred_p = dirs["residual_plots"] / f"task3_{var}_{slug}_pred_dist.png"
            evplot.plot_prediction_distribution(y_te, p_te, pred_p, f"Task 3 ({var}) — {name}")
            plot_index[f"task3_{var}_{slug}_res"] = str(res_p.relative_to(run))
            plot_index[f"task3_{var}_{slug}_pred"] = str(pred_p.relative_to(run))
            if hasattr(r, "feature_importances_"):
                fi_p = dirs["feature_importance"] / f"task3_{var}_{slug}_importance.png"
                evplot.plot_feature_importance_bar(
                    fn, np.asarray(r.feature_importances_), fi_p, f"Task 3 ({var}) — {name}"
                )
                plot_index[f"task3_{var}_{slug}_fi"] = str(fi_p.relative_to(run))
            np.savez_compressed(
                dirs["raw_predictions"] / f"task3_{var}_{slug}_test.npz", y_true=y_te, y_pred=p_te
            )
            flat_rows.append(
                {"task": f"task3_{var}", "model": name, **{k: v for k, v in metrics.items() if isinstance(v, (int, float))}}
            )
            var_models[name] = metrics
            if var == "aug":
                ratio = float(metrics["test_rmse"] / dummy_rmse) if dummy_rmse else float("nan")
                task3_aug_for_rank.append((name, metrics, dummy_rmse, ratio))
        summary["task3"][f"{var}_models"] = var_models

    task3_aug_for_rank.sort(key=lambda x: x[1]["test_r2"], reverse=True)
    for rank, (name, metrics, dummy_rmse, ratio) in enumerate(task3_aug_for_rank, start=1):
        _append_ranking_rows(
            ranking_rows,
            task_id="3",
            task_name="Revenue regression (aug features)",
            model_name=name,
            rank=rank,
            metrics={
                "test_r2": metrics["test_r2"],
                "rmse_ratio_vs_dummy_mean": ratio,
            },
            baseline_ref={"dummy_mean_rmse": dummy_rmse},
            thresholds=th,
            tkey="task3_aug",
        )

    drift3: dict[str, Any] = {}
    for var in ("base", "full", "aug"):
        X_tr, X_te, _, _, _ = get_scaled_splits_task3(df_ml, var)
        drift3[var] = {
            "mean_abs_delta_scaled_features": float(np.mean(np.abs(X_tr.mean(axis=0) - X_te.mean(axis=0)))),
        }
    (dirs["drift_reports"] / "task3_train_test_mean_abs_delta.json").write_text(
        json.dumps(drift3, indent=2), encoding="utf-8"
    )

    # ----- Task 4 -----
    X_tr4, X_te4, y_tr4, y_te4, _ = get_scaled_splits_task4(df_ml)
    check_split_shapes(
        task="task4",
        n_train=len(y_tr4),
        n_test=len(y_te4),
        X_train_rows=X_tr4.shape[0],
        X_test_rows=X_te4.shape[0],
        y_train_len=len(y_tr4),
        y_test_len=len(y_te4),
        vb=vb,
    )
    labels4 = sorted(np.unique(np.concatenate([y_tr4, y_te4])).astype(int).tolist())
    b4 = dummy_baselines_task4(df_ml)
    summary["task4_baselines"] = b4.to_dict()
    feat_names4 = list(notebook_task_feature_columns(4))
    task4_models: dict[str, Any] = {}
    for name, est in classifiers_notebook_task4().items():
        clf = clone(est)
        cv_scores = cross_validate(
            clf,
            X_tr4,
            y_tr4,
            cv=NOTEBOOK_CV,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            return_train_score=True,
            n_jobs=-1,
        )
        clf.fit(X_tr4, y_tr4)
        p_tr = clf.predict(X_tr4)
        p_te = clf.predict(X_te4)
        y_prob_tr = clf.predict_proba(X_tr4) if hasattr(clf, "predict_proba") else None
        y_prob_te = clf.predict_proba(X_te4) if hasattr(clf, "predict_proba") else None
        metrics = {
            "cv_val_accuracy_mean": float(np.mean(cv_scores["test_accuracy"])),
            "cv_val_accuracy_std": float(np.std(cv_scores["test_accuracy"])),
            "cv_train_accuracy_mean": float(np.mean(cv_scores["train_accuracy"])),
            "cv_val_f1_macro_mean": float(np.mean(cv_scores["test_f1_macro"])),
            "cv_val_f1_macro_std": float(np.std(cv_scores["test_f1_macro"])),
            "cv_overfit_gap_accuracy_mean": float(
                np.mean(cv_scores["train_accuracy"] - cv_scores["test_accuracy"])
            ),
        }
        metrics.update(
            _classification_metrics_block(
                y_tr4, y_te4, p_tr, p_te, y_prob_tr, y_prob_te, labels4, binary=False
            )
        )
        cr = classification_report(y_te4, p_te, labels=labels4, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_te4, p_te, labels=labels4)
        metrics["classification_report_test"] = cr
        metrics["confusion_matrix_test"] = cm.tolist()
        slug = _slug(name)
        cm_path = dirs["confusion_matrices"] / f"task4_{slug}_cm.png"
        evplot.plot_confusion_heatmap(y_te4, p_te, labels4, cm_path, f"Task 4 — {name}")
        plot_index[f"task4_{slug}_cm"] = str(cm_path.relative_to(run))
        if y_prob_te is not None:
            roc_p = dirs["roc_curves"] / f"task4_{slug}_roc_ovr.png"
            pr_p = dirs["pr_curves"] / f"task4_{slug}_pr_ovr.png"
            evplot.plot_roc_multiclass_ovr(y_te4, y_prob_te, labels4, roc_p, f"Task 4 ROC (OVR) — {name}")
            evplot.plot_pr_multiclass_ovr(y_te4, y_prob_te, labels4, pr_p, f"Task 4 PR (OVR) — {name}")
            plot_index[f"task4_{slug}_roc"] = str(roc_p.relative_to(run))
            plot_index[f"task4_{slug}_pr"] = str(pr_p.relative_to(run))
        fi_path = dirs["feature_importance"] / f"task4_{slug}_importance.png"
        if hasattr(clf, "feature_importances_"):
            evplot.plot_feature_importance_bar(feat_names4, np.asarray(clf.feature_importances_), fi_path, f"Task 4 — {name}")
            plot_index[f"task4_{slug}_fi"] = str(fi_path.relative_to(run))
        elif hasattr(clf, "coef_"):
            coef = np.asarray(clf.coef_)
            vec = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
            evplot.plot_feature_importance_bar(feat_names4, vec, fi_path, f"Task 4 — {name} (|coef|)")
            plot_index[f"task4_{slug}_fi"] = str(fi_path.relative_to(run))
        shap_p = dirs["feature_importance"] / f"task4_{slug}_shap.png"
        if evplot.plot_shap_summary(clf, X_tr4, feat_names4, shap_p):
            plot_index[f"task4_{slug}_shap"] = str(shap_p.relative_to(run))
        np.savez_compressed(
            dirs["raw_predictions"] / f"task4_{slug}_test.npz",
            y_true=y_te4,
            y_pred=p_te,
            y_proba=y_prob_te if y_prob_te is not None else np.array([]),
        )
        flat_rows.append(
            {"task": "task4", "model": name, **{k: v for k, v in metrics.items() if isinstance(v, (int, float))}}
        )
        task4_models[name] = {"metrics": metrics, "model": clf}

    r4_sort = sorted(task4_models.items(), key=lambda x: x[1]["metrics"]["test_accuracy"], reverse=True)
    for rank, (name, pack) in enumerate(r4_sort, start=1):
        m = pack["metrics"]
        _append_ranking_rows(
            ranking_rows,
            task_id="4",
            task_name="Customer satisfaction (multiclass)",
            model_name=name,
            rank=rank,
            metrics={
                "test_accuracy": m["test_accuracy"],
                "test_f1_macro": m["test_f1_macro"],
            },
            baseline_ref={"dummy_stratified_test_acc": float(b4.loc["Dummy (stratified)", "Test Acc"])},
            thresholds=th,
            tkey="task4",
        )
    summary["task4_models"] = {n: v["metrics"] for n, v in task4_models.items()}
    summary["task4_best_model"] = r4_sort[0][0]

    drift4 = {
        "feature": feat_names4,
        "mean_train": np.mean(X_tr4, axis=0).tolist(),
        "mean_test": np.mean(X_te4, axis=0).tolist(),
        "mean_abs_delta": float(np.mean(np.abs(X_tr4.mean(axis=0) - X_te4.mean(axis=0)))),
    }
    (dirs["drift_reports"] / "task4_train_test_mean_delta.json").write_text(
        json.dumps(drift4, indent=2), encoding="utf-8"
    )

    summary["plot_artifact_index"] = plot_index
    summary["model_verification_table"] = ranking_rows
    summary["thresholds_config"] = th

    best3_aug = max(summary["task3"]["aug_models"].items(), key=lambda kv: kv[1]["test_r2"])[0]
    t4_best_name = summary["task4_best_model"]
    conclusions = {
        "best_model_per_task": {
            "task1": best1,
            "task2": summary["task2_best_model"],
            "task3_aug": best3_aug,
            "task4": t4_best_name,
        },
        "strongest_test_metrics_sketch": {
            "task1_test_accuracy": float(task1_models[best1]["metrics"]["test_accuracy"]),
            "task2_test_roc_auc": float(task2_models[summary["task2_best_model"]]["metrics"].get("test_roc_auc", float("nan"))),
            "task3_aug_best_test_r2": float(max(m["test_r2"] for m in summary["task3"]["aug_models"].values())),
            "task4_test_accuracy": float(task4_models[t4_best_name]["metrics"]["test_accuracy"]),
        },
        "overfitting_risk_notes": {
            "task1_cv_mean_train_minus_val_acc": float(task1_models[best1]["metrics"]["cv_overfit_gap_accuracy_mean"]),
            "task4_best_cv_overfit_gap": float(task4_models[t4_best_name]["metrics"]["cv_overfit_gap_accuracy_mean"]),
        },
        "drift_risk_notes": {
            "task1_mean_abs_scaled_feature_delta_train_vs_test": float(drift1["mean_abs_delta"]),
            "task2_mean_abs_delta": float(np.mean(np.abs(X_tr2.mean(axis=0) - X_te2.mean(axis=0)))),
        },
        "calibration_quality": {
            "task2": "Calibration curves saved for each binary classifier (holdout probabilities).",
            "task1_task4": "Multiclass: OVR ROC/PR + confusion matrices; dedicated reliability diagrams not exported.",
        },
        "deployment_recommendation": (
            "Review verification_checks.json and model_rankings.csv; promote per-task winners only if "
            "pass_thresholds aligns with business risk and drift/calibration are accepted."
        ),
    }
    summary["conclusions"] = conclusions

    summary = _scrub_nan_floats(summary)
    check_no_nan_metrics(summary, vb)
    check_plot_files_exist({k: str(run / v) for k, v in plot_index.items() if v}, vb)

    summary["verification"] = vb.to_dict()

    (run / "metrics_summary.json").write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")

    if flat_rows:
        keys: set[str] = set()
        for r in flat_rows:
            keys.update(r.keys())
        fieldnames = ["task", "model"] + sorted(k for k in keys if k not in ("task", "model"))
        _write_csv(run / "metrics_summary.csv", fieldnames, flat_rows)

    if ranking_rows:
        _write_csv(run / "model_rankings.csv", list(ranking_rows[0].keys()), ranking_rows)

    write_verification_json(run / "verification_checks.json", vb)

    log(f"END run_id={run_id} verification_all_passed={vb.all_passed}")
    (dirs["logs"] / "evaluation_run.log").write_text("\n".join(log_lines), encoding="utf-8")

    _write_html_dashboard(run, summary, ranking_rows, plot_index)

    return run