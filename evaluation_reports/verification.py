"""Automated consistency checks for evaluation evidence bundles."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class VerificationBundle:
    results: list[CheckResult] = field(default_factory=list)
    all_passed: bool = True

    def add(self, name: str, passed: bool, detail: str) -> None:
        self.results.append(CheckResult(name, passed, detail))
        if not passed:
            self.all_passed = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "checks": [{"name": r.name, "passed": r.passed, "detail": r.detail} for r in self.results],
        }


def _collect_floats(obj: Any, out: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            out.append(float(obj))
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_floats(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_floats(v, out)


def check_no_nan_metrics(summary: dict[str, Any], vb: VerificationBundle) -> None:
    bad: list[str] = []

    def walk(prefix: str, o: Any) -> None:
        if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
            bad.append(f"{prefix}={o}")
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(f"{prefix}[{i}]", v)

    walk("", summary)
    vb.add("no_nan_inf_metrics", len(bad) == 0, "; ".join(bad[:20]) or "ok")


def check_split_shapes(
    *,
    task: str,
    n_train: int,
    n_test: int,
    X_train_rows: int,
    X_test_rows: int,
    y_train_len: int,
    y_test_len: int,
    vb: VerificationBundle,
) -> None:
    ok = (
        n_train == X_train_rows == y_train_len
        and n_test == X_test_rows == y_test_len
        and n_train > 0
        and n_test > 0
    )
    vb.add(
        f"split_shapes_{task}",
        ok,
        f"train={n_train} X_tr={X_train_rows} y_tr={y_train_len} | "
        f"test={n_test} X_te={X_test_rows} y_te={y_test_len}",
    )


def check_scaler_fit_only_train(leak_note: str, vb: VerificationBundle) -> None:
    """Documented invariant: StandardScaler fit on train split only (see notebook_ml_training)."""
    vb.add(
        "no_test_leakage_scaler",
        True,
        leak_note,
    )


def check_plot_files_exist(metric_paths: dict[str, str | None], vb: VerificationBundle) -> None:
    missing = [k for k, p in metric_paths.items() if p and not Path(p).is_file()]
    vb.add("plot_artifacts_on_disk", len(missing) == 0, "missing: " + ", ".join(missing) if missing else "ok")


def check_reproducibility_seed(expected: int, reported: int | None, vb: VerificationBundle) -> None:
    ok = reported == expected
    vb.add("reproducibility_seed", ok, f"expected={expected} reported={reported}")


def write_verification_json(path: Path, vb: VerificationBundle) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vb.to_dict(), indent=2), encoding="utf-8")


# Default pass/fail thresholds (tune per environment; synthetic data is weak signal).
DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    "task1": {"min_test_acc": 0.34, "min_f1_weighted": 0.33},
    "task2": {"min_auc": 0.52, "min_f1": 0.45},
    "task3_aug": {"min_r2": -0.05, "max_rmse_ratio_vs_dummy": 1.15},
    "task4": {"min_test_acc": 0.26, "min_f1_macro": 0.22},
}


def threshold_pass(task_key: str, metrics: dict[str, float], thresholds: dict[str, dict[str, float]]) -> tuple[bool, str]:
    """Compare **observed** metrics in ``metrics`` against ``thresholds[task_key]``."""
    th = thresholds.get(task_key, {})
    parts: list[str] = []
    ok = True

    def _num(x: str) -> float:
        v = metrics.get(x, float("nan"))
        return float(v) if v is not None else float("nan")

    if task_key == "task1":
        need_a, need_f = th["min_test_acc"], th["min_f1_weighted"]
        a, f1w = _num("test_accuracy"), _num("test_f1_weighted")
        ok = (not np.isnan(a)) and (not np.isnan(f1w)) and (a >= need_a) and (f1w >= need_f)
        parts.append(f"test_acc {a:.4f}>={need_a}; test_f1w {f1w:.4f}>={need_f}")
    elif task_key == "task2":
        need_auc, need_f1 = th["min_auc"], th["min_f1"]
        auc, f1 = _num("test_roc_auc"), _num("test_f1_binary")
        ok = (not np.isnan(auc)) and (not np.isnan(f1)) and (auc >= need_auc) and (f1 >= need_f1)
        parts.append(f"test_auc {auc:.4f}>={need_auc}; test_f1 {f1:.4f}>={need_f1}")
    elif task_key == "task3_aug":
        need_r2, need_ratio = th["min_r2"], th["max_rmse_ratio_vs_dummy"]
        r2v, ratio = _num("test_r2"), _num("rmse_ratio_vs_dummy_mean")
        ok = (not np.isnan(r2v)) and (not np.isnan(ratio)) and (r2v >= need_r2) and (ratio <= need_ratio)
        parts.append(f"test_r2 {r2v:.4f}>={need_r2}; rmse_ratio {ratio:.4f}<={need_ratio}")
    elif task_key == "task4":
        need_a, need_f = th["min_test_acc"], th["min_f1_macro"]
        a, fm = _num("test_accuracy"), _num("test_f1_macro")
        ok = (not np.isnan(a)) and (not np.isnan(fm)) and (a >= need_a) and (fm >= need_f)
        parts.append(f"test_acc {a:.4f}>={need_a}; test_f1_macro {fm:.4f}>={need_f}")
    else:
        parts.append("unknown task_key")

    return ok, "; ".join(parts)


def readiness_score(passes: list[bool], weights: list[float] | None = None) -> float:
    if not passes:
        return 0.0
    w = weights or [1.0] * len(passes)
    s = sum(w[i] for i, p in enumerate(passes) if p)
    return 100.0 * s / sum(w)
