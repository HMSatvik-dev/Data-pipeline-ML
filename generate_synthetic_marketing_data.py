"""
Enterprise synthetic marketing dataset generation (10k -> 500k).

Strategy (per requirements):
- Source IDs (Campaign, Product, Customer, Flash_Sale, Bundle) are unique per row in
  the 10k sample; they are NOT learned by the deep generative model. We instead:
  1) Fit SDV GaussianCopula on numeric + low-cardinality categorical columns (learns
     marginal distributions, rank/correlation structure, tail behavior).
  2) Generate 500k joint samples.
  3) Attach new unique ID strings (same format as source) and resample
     (Flash_Sale_ID, Bundle_ID) pairs from the source joint to preserve co-occurrence
     while keeping row-level values non-copied.
  4) Apply mild multiplicative seasonality (mean ~1) without extra columns.
  5) Recompute derived features with the same formulas as the analysis notebook.
  6) ROI_Tier and Success use fixed thresholds from the source (no label leakage in fit).

Optional: set SYNTH_METHOD=ctgan for CTGANSynthesizer (slower, needs torch).

Outputs: parquet, csv, validation_report.json, plots, summary txt.
PySpark: used for distributed write / partitioned parquet.
"""

from __future__ import annotations

import json
import os
import random
import string
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import distance
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="We strongly recommend saving the metadata")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

RANDOM_SEED = 42
TARGET_ROWS = 500_000
SOURCE_CSV = Path(__file__).resolve().parent / "marketing_and_product_performance.csv"
OUT_DIR = Path(__file__).resolve().parent

SYNTH_METHOD = os.environ.get("SYNTH_METHOD", "gaussian_copula").lower()
CTGAN_EPOCHS = int(os.environ.get("CTGAN_EPOCHS", "150"))

NUMERIC_SYNTH_COLS = [
    "Budget",
    "Clicks",
    "Conversions",
    "Revenue_Generated",
    "ROI",
    "Subscription_Length",
    "Discount_Level",
    "Units_Sold",
    "Bundle_Price",
]
CAT_SYNTH_COLS = ["Subscription_Tier", "Common_Keywords", "Customer_Satisfaction_Post_Refund"]
FIT_COLS = NUMERIC_SYNTH_COLS + CAT_SYNTH_COLS

OUT_PARQUET = OUT_DIR / "synthetic_marketing_data_500k.parquet"
OUT_CSV = OUT_DIR / "synthetic_marketing_data_500k.csv"
OUT_REPORT = OUT_DIR / "validation_report.json"
OUT_CORR_PNG = OUT_DIR / "correlation_comparison.png"
OUT_DIST_PNG = OUT_DIR / "distribution_comparison.png"
OUT_SUMMARY = OUT_DIR / "synthetic_data_summary.txt"

ID_PREFIXES = {
    "Campaign_ID": "CMP",
    "Product_ID": "PROD",
    "Customer_ID": "CUST",
    "Flash_Sale_ID": "FLASH",
    "Bundle_ID": "BNDL",
}


@dataclass
class SourceThresholds:
    roi_q33: float
    roi_q67: float
    revenue_q75: float
    units_median: float


def _set_seeds() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)


def load_source() -> tuple[pd.DataFrame, SourceThresholds]:
    df = pd.read_csv(SOURCE_CSV)
    roi_q33, roi_q67 = df["ROI"].quantile([0.33, 0.67])
    th = SourceThresholds(
        roi_q33=float(roi_q33),
        roi_q67=float(roi_q67),
        revenue_q75=float(df["Revenue_Generated"].quantile(0.75)),
        units_median=float(df["Units_Sold"].median()),
    )
    return df, th


def fit_and_sample(train_df: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    data = train_df[FIT_COLS].copy()
    metadata = Metadata.detect_from_dataframe(data)

    if SYNTH_METHOD == "ctgan":
        synthesizer = CTGANSynthesizer(metadata, epochs=CTGAN_EPOCHS, verbose=False)
    else:
        synthesizer = GaussianCopulaSynthesizer(metadata, enforce_min_max_values=True)

    synthesizer.fit(data)
    # Batch sampling avoids rare peak RAM spikes on some platforms
    chunk = min(125_000, n_rows)
    parts = []
    remaining = n_rows
    rng = np.random.default_rng(RANDOM_SEED)
    while remaining > 0:
        take = min(chunk, remaining)
        parts.append(synthesizer.sample(num_rows=take))
        remaining -= take
    out = pd.concat(parts, ignore_index=True)
    return out


def _rand_codes(prefix: str, n: int, width: int = 6, rng: np.random.Generator | None = None) -> np.ndarray:
    """Alphanumeric codes matching style CMP_ABC123 (uppercase + digits)."""
    rng = rng or np.random.default_rng(RANDOM_SEED)
    alphabet = np.array(list(string.ascii_uppercase + string.digits))
    rows = []
    for _ in range(n):
        rows.append(prefix + "_" + "".join(rng.choice(alphabet, size=width)))
    return np.array(rows, dtype=object)


def _sample_flash_bundle_pairs(orig: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    pairs = orig[["Flash_Sale_ID", "Bundle_ID"]].drop_duplicates()
    weights = orig.groupby(["Flash_Sale_ID", "Bundle_ID"]).size().reindex(
        pd.MultiIndex.from_frame(pairs), fill_value=0
    )
    if weights.sum() == 0:
        idx = rng.choice(len(pairs), size=n, replace=True)
        return pairs.iloc[idx].reset_index(drop=True)
    p = weights.values.astype(float)
    p /= p.sum()
    idx = rng.choice(len(pairs), size=n, replace=True, p=p)
    return pairs.iloc[idx].reset_index(drop=True)


def mild_seasonality_noise(df: pd.DataFrame, rng: np.random.Generator) -> None:
    """Mean-preserving mild oscillation (implicit calendar effect)."""
    phase = rng.uniform(0, 2 * np.pi, size=len(df))
    amp = 0.022
    m = 1.0 + amp * np.sin(phase)
    df["Clicks"] = (df["Clicks"].astype(float) * m).clip(lower=1.0)
    m2 = 1.0 + (amp * 0.9) * np.cos(phase * 1.03)
    df["Revenue_Generated"] = (df["Revenue_Generated"].astype(float) * m2).clip(lower=0.0)


def round_and_clip(synth: pd.DataFrame) -> None:
    synth["Budget"] = synth["Budget"].clip(lower=100).astype(float)
    synth["Clicks"] = synth["Clicks"].clip(lower=1).round().astype(np.int64)
    synth["Conversions"] = synth["Conversions"].clip(lower=0).round().astype(np.int64)
    synth["Conversions"] = np.minimum(synth["Conversions"], synth["Clicks"]).astype(np.int64)
    synth["Revenue_Generated"] = synth["Revenue_Generated"].clip(lower=0).astype(float)
    synth["ROI"] = synth["ROI"].astype(float)
    synth["Subscription_Length"] = synth["Subscription_Length"].clip(lower=1).round().astype(np.int64)
    synth["Discount_Level"] = synth["Discount_Level"].clip(0, 100).round().astype(np.int64)
    synth["Units_Sold"] = synth["Units_Sold"].clip(lower=1).round().astype(np.int64)
    synth["Bundle_Price"] = synth["Bundle_Price"].clip(lower=1).astype(float)
    sat = synth["Customer_Satisfaction_Post_Refund"].round().astype(int)
    synth["Customer_Satisfaction_Post_Refund"] = sat.clip(1, 5)


def add_derived_features(df: pd.DataFrame, eps: float = 1e-9) -> pd.DataFrame:
    out = df.copy()
    out["conversion_rate"] = out["Conversions"] / (out["Clicks"] + eps)
    out["cost_per_conv"] = out["Budget"] / (out["Conversions"] + eps)
    out["clicks_per_budget"] = out["Clicks"] / (out["Budget"] + eps) * 1000
    out["rev_per_unit"] = out["Revenue_Generated"] / (out["Units_Sold"] + eps)
    out["bundle_efficiency"] = out["Revenue_Generated"] / (out["Bundle_Price"] + eps)
    out["log_budget"] = np.log1p(out["Budget"])
    out["log_clicks"] = np.log1p(out["Clicks"])
    out["campaign_scale"] = out["log_budget"] * out["log_clicks"]
    out["discount_volume"] = out["Discount_Level"] * out["Units_Sold"]
    out["sub_engagement"] = out["Subscription_Length"] * np.log1p(out["Units_Sold"])
    return out


def apply_labels(df: pd.DataFrame, th: SourceThresholds) -> pd.DataFrame:
    out = df.copy()
    out["ROI_Tier"] = pd.cut(
        out["ROI"],
        bins=[-np.inf, th.roi_q33, th.roi_q67, np.inf],
        labels=["Low", "Medium", "High"],
    )
    out["Success"] = (
        (out["Revenue_Generated"] > th.revenue_q75) & (out["Units_Sold"] > th.units_median)
    ).astype(np.int8)
    return out


def stitch_schema(
    synth_core: pd.DataFrame,
    orig: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    n = len(synth_core)
    df = synth_core.copy()
    mild_seasonality_noise(df, rng)
    round_and_clip(df)

    df["Campaign_ID"] = _rand_codes(ID_PREFIXES["Campaign_ID"], n, rng=rng)
    df["Product_ID"] = _rand_codes(ID_PREFIXES["Product_ID"], n, rng=rng)
    df["Customer_ID"] = _rand_codes(ID_PREFIXES["Customer_ID"], n, rng=rng)

    fb = _sample_flash_bundle_pairs(orig, n, rng).reset_index(drop=True)
    df["Flash_Sale_ID"] = fb["Flash_Sale_ID"].values
    df["Bundle_ID"] = fb["Bundle_ID"].values

    base_order = [
        "Campaign_ID",
        "Product_ID",
        "Budget",
        "Clicks",
        "Conversions",
        "Revenue_Generated",
        "ROI",
        "Customer_ID",
        "Subscription_Tier",
        "Subscription_Length",
        "Flash_Sale_ID",
        "Discount_Level",
        "Units_Sold",
        "Bundle_ID",
        "Bundle_Price",
        "Customer_Satisfaction_Post_Refund",
        "Common_Keywords",
    ]
    return df[base_order]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def ks_wasserstein_js(
    orig: pd.Series, synth: pd.Series
) -> dict[str, float]:
    o = orig.dropna().astype(float).values
    s = synth.dropna().astype(float).values
    rng = np.random.default_rng(RANDOM_SEED)
    if len(s) > 50_000:
        s = rng.choice(s, size=50_000, replace=False)
    stat, p = stats.ks_2samp(o, s)
    w = stats.wasserstein_distance(o, s)
    # Jensen-Shannon on normalized histograms (50 bins)
    lo, hi = min(o.min(), s.min()), max(o.max(), s.max())
    bins = np.linspace(lo, hi, 51)
    ho, _ = np.histogram(o, bins=bins, density=True)
    hs, _ = np.histogram(s, bins=bins, density=True)
    ho = ho / (ho.sum() + 1e-12)
    hs = hs / (hs.sum() + 1e-12)
    js = float(distance.jensenshannon(ho, hs, base=2))
    return {"ks_statistic": float(stat), "ks_pvalue": float(p), "wasserstein_1d": float(w), "jensen_shannon": js}


def correlation_frobenius(orig: pd.DataFrame, synth: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    c1 = orig[cols].corr()
    c2 = synth[cols].corr()
    pearson_frob = float(np.linalg.norm(c1.values - c2.values, ord="fro"))
    s1 = orig[cols].corr(method="spearman")
    s2 = synth[cols].corr(method="spearman")
    spearman_frob = float(np.linalg.norm(s1.values - s2.values, ord="fro"))
    return {"pearson_frobenius": pearson_frob, "spearman_frobenius": spearman_frob}


def privacy_nearest_copy_ratio(orig: pd.DataFrame, synth: pd.DataFrame, on: list[str], sample: int = 20_000) -> dict:
    """Fraction of synthetic rows within epsilon L_inf of some original row (should be ~0)."""
    rng = np.random.default_rng(RANDOM_SEED)
    o = orig[on].copy()
    s = synth[on].copy()
    for c in on:
        o[c] = pd.to_numeric(o[c], errors="coerce")
        s[c] = pd.to_numeric(s[c], errors="coerce")
    o = o.dropna().values
    s_idx = rng.choice(len(s), size=min(sample, len(s)), replace=False)
    s_sub = s.iloc[s_idx][on].values.astype(float)
    # Coarse rounding to detect near-duplicates
    scale = np.nanmax(o, axis=0) - np.nanmin(o, axis=0)
    eps = np.where(scale > 0, scale * 1e-4, 1e-6)
    hits = 0
    for row in s_sub:
        d = np.abs(o - row) / (eps + 1e-9)
        if np.any(np.all(d < 1.0, axis=1)):
            hits += 1
    return {"sample_size": int(len(s_sub)), "approx_exact_match_hits": int(hits), "approx_match_rate": float(hits / len(s_sub))}


def ml_utility_compare(orig: pd.DataFrame, synth: pd.DataFrame) -> dict[str, Any]:
    """Train simple models; evaluate Success prediction — train on each, test on original holdout."""
    feat_cols = [
        "Budget",
        "Clicks",
        "Conversions",
        "ROI",
        "Subscription_Length",
        "Discount_Level",
        "Units_Sold",
        "Bundle_Price",
    ]
    cat_cols = ["Subscription_Tier", "Common_Keywords"]

    def prep(df: pd.DataFrame) -> pd.DataFrame:
        d = add_derived_features(df)
        th = SourceThresholds(
            roi_q33=orig["ROI"].quantile(0.33),
            roi_q67=orig["ROI"].quantile(0.67),
            revenue_q75=orig["Revenue_Generated"].quantile(0.75),
            units_median=orig["Units_Sold"].median(),
        )
        d = apply_labels(d, th)
        return d

    orig_e = prep(orig)
    Xo = orig_e[feat_cols + cat_cols]
    yo = orig_e["Success"]

    X_train, X_test, y_train, y_test = train_test_split(
        Xo, yo, test_size=0.25, random_state=RANDOM_SEED, stratify=yo
    )

    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), feat_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    clf_orig = Pipeline([("pre", pre), ("gb", GradientBoostingClassifier(random_state=RANDOM_SEED, max_depth=4))])
    clf_orig.fit(X_train, y_train)
    p_o = clf_orig.predict(X_test)
    pr_o = clf_orig.predict_proba(X_test)[:, 1]

    synth_e = prep(synth.sample(min(200_000, len(synth)), random_state=RANDOM_SEED))
    Xs = synth_e[feat_cols + cat_cols]
    ys = synth_e["Success"]

    clf_syn = Pipeline(
        [
            ("pre", ColumnTransformer(
                [
                    ("num", StandardScaler(), feat_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ]
            )),
            ("gb", GradientBoostingClassifier(random_state=RANDOM_SEED, max_depth=4)),
        ]
    )
    clf_syn.fit(Xs, ys)
    p_s = clf_syn.predict(X_test)
    pr_s = clf_syn.predict_proba(X_test)[:, 1]

    reg_feats = feat_cols + cat_cols
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        Xo, orig_e["Revenue_Generated"], test_size=0.25, random_state=RANDOM_SEED
    )
    reg_o = Pipeline(
        [
            ("pre", ColumnTransformer(
                [
                    ("num", StandardScaler(), feat_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ]
            )),
            ("rf", RandomForestRegressor(n_estimators=80, random_state=RANDOM_SEED, max_depth=12)),
        ]
    )
    reg_o.fit(X_train_r, y_train_r)
    r2_o = r2_score(y_test_r, reg_o.predict(X_test_r))
    mae_o = mean_absolute_error(y_test_r, reg_o.predict(X_test_r))

    sub_reg = synth_e.sample(min(150_000, len(synth_e)), random_state=RANDOM_SEED)
    Xsr = sub_reg[reg_feats]
    ysr = sub_reg["Revenue_Generated"]
    reg_s = Pipeline(
        [
            ("pre", ColumnTransformer(
                [
                    ("num", StandardScaler(), feat_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ]
            )),
            ("rf", RandomForestRegressor(n_estimators=80, random_state=RANDOM_SEED, max_depth=12)),
        ]
    )
    reg_s.fit(Xsr, ysr)
    r2_s = r2_score(y_test_r, reg_s.predict(X_test_r))
    mae_s = mean_absolute_error(y_test_r, reg_s.predict(X_test_r))

    def safe_auc(y, pr):
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, pr))

    return {
        "classifier_train_on_original": {
            "accuracy": float(accuracy_score(y_test, p_o)),
            "f1": float(f1_score(y_test, p_o, zero_division=0)),
            "roc_auc": safe_auc(y_test, pr_o),
        },
        "classifier_train_on_synthetic_test_on_original_holdout": {
            "accuracy": float(accuracy_score(y_test, p_s)),
            "f1": float(f1_score(y_test, p_s, zero_division=0)),
            "roc_auc": safe_auc(y_test, pr_s),
        },
        "regression_train_on_original": {"r2": float(r2_o), "mae": float(mae_o)},
        "regression_train_on_synthetic_test_on_original": {"r2": float(r2_s), "mae": float(mae_s)},
    }


def plot_correlations(orig: pd.DataFrame, synth: pd.DataFrame, cols: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, df, title in [(axes[0], orig, "Original"), (axes[1], synth, "Synthetic")]:
        cm = df[cols].corr()
        sns.heatmap(cm, ax=ax, cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True)
        ax.set_title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close()


def plot_distributions(orig: pd.DataFrame, synth: pd.DataFrame, path: Path) -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    s = synth if len(synth) <= 80_000 else synth.iloc[rng.choice(len(synth), 80_000, replace=False)]
    cols = ["Budget", "Revenue_Generated", "ROI"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, c in enumerate(cols):
        sns.kdeplot(orig[c], ax=axes[0, i], label="original", fill=True, alpha=0.35)
        sns.kdeplot(s[c], ax=axes[0, i], label="synthetic", fill=True, alpha=0.35)
        axes[0, i].set_title(f"{c} (KDE)")
        axes[0, i].legend()
        nq = min(5000, len(orig), len(s))
        q = np.linspace(0, 1, nq, endpoint=False)
        oq = np.quantile(orig[c], q)
        sq = np.quantile(s[c], q)
        axes[1, i].scatter(oq, sq, s=4, alpha=0.35, c="#2E86AB")
        lim = min(oq.min(), sq.min()), max(oq.max(), sq.max())
        axes[1, i].plot(lim, lim, "k--", lw=1, alpha=0.7)
        axes[1, i].set_title(f"{c} (QQ: synth vs orig quantiles)")
        axes[1, i].set_xlabel("Original quantiles")
        axes[1, i].set_ylabel("Synthetic quantiles")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close()


def write_outputs(df: pd.DataFrame) -> dict[str, Any]:
    """Single-file parquet + CSV (pandas); optional Spark partitioned warehouse."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    info: dict[str, Any] = {}
    df.to_parquet(OUT_PARQUET, index=False, compression="snappy")
    df.to_csv(OUT_CSV, index=False)
    info["parquet_file"] = str(OUT_PARQUET)
    info["csv_file"] = str(OUT_CSV)

    part_dir = OUT_DIR / "synthetic_marketing_data_500k_partitioned"
    if sys.platform == "win32" and not os.environ.get("HADOOP_HOME"):
        info["spark_partitioned_write"] = (
            "skipped: set HADOOP_HOME (with winutils.exe) for local Spark I/O on Windows, "
            "or read the pandas-written Parquet with Spark in a cluster/WSL environment."
        )
        return info

    try:
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.appName("synthetic_marketing_partitioned")
            .master(os.environ.get("SPARK_MASTER", "local[*]"))
            .config("spark.sql.shuffle.partitions", "32")
            .getOrCreate()
        )
        sdf = spark.createDataFrame(df)
        sdf.repartition(8).write.mode("overwrite").parquet(str(part_dir))
        spark.stop()
        info["partitioned_parquet_dir"] = str(part_dir)
        info["spark_partitioned_write"] = "ok"
    except Exception as e:
        info["spark_partitioned_write"] = str(e)

    return info


def main() -> int:
    _set_seeds()
    t0 = time.time()
    rng = np.random.default_rng(RANDOM_SEED)

    orig, th = load_source()
    print(f"Loaded source {orig.shape}; thresholds ROI q33/q67={th.roi_q33:.4f}/{th.roi_q67:.4f}")

    print(f"Fitting synthesizer: {SYNTH_METHOD} …")
    synth_core = fit_and_sample(orig, TARGET_ROWS)
    synth = stitch_schema(synth_core, orig, rng)

    derived_full = add_derived_features(synth)
    labeled = apply_labels(derived_full, th)

    # --- Validation metrics (numeric + imbalance + correlations)
    numeric_compare = ["Budget", "Clicks", "Conversions", "Revenue_Generated", "ROI", "Units_Sold", "Bundle_Price"]
    dist_metrics = {c: ks_wasserstein_js(orig[c], synth[c]) for c in numeric_compare}

    corr_cols = [c for c in numeric_compare if c in synth.columns]
    corr_metrics = correlation_frobenius(orig, synth, corr_cols)

    imb_orig = orig.assign(
        Success=(
            (orig["Revenue_Generated"] > th.revenue_q75) & (orig["Units_Sold"] > th.units_median)
        ).astype(int)
    )
    pos_o = imb_orig["Success"].mean()
    pos_s = labeled["Success"].mean()

    roi_counts_o = pd.cut(
        orig["ROI"], bins=[-np.inf, th.roi_q33, th.roi_q67, np.inf], labels=["Low", "Medium", "High"]
    ).value_counts(normalize=True)
    roi_counts_s = labeled["ROI_Tier"].value_counts(normalize=True)

    privacy = privacy_nearest_copy_ratio(orig, synth, ["Budget", "Clicks", "Conversions", "Revenue_Generated", "ROI"])

    ml_metrics = ml_utility_compare(orig, synth)

    report = {
        "source_rows": len(orig),
        "synthetic_rows": len(synth),
        "method": SYNTH_METHOD,
        "elapsed_seconds_fit_sample_post": round(time.time() - t0, 2),
        "distribution_metrics_numeric": dist_metrics,
        "correlation_matrix_comparison": corr_metrics,
        "success_positive_rate_source": float(pos_o),
        "success_positive_rate_synthetic": float(pos_s),
        "roi_tier_distribution_source": {str(k): float(v) for k, v in roi_counts_o.items()},
        "roi_tier_distribution_synthetic": {str(k): float(v) for k, v in roi_counts_s.items()},
        "privacy_row_proximity": privacy,
        "ml_utility": ml_metrics,
        "thresholds_fixed_from_source": asdict(th),
    }

    plot_correlations(orig, synth, corr_cols, OUT_CORR_PNG)
    plot_distributions(orig, synth, OUT_DIST_PNG)

    write_info = write_outputs(synth)
    report["output_writer"] = write_info
    report["elapsed_seconds_fit_sample_post"] = round(time.time() - t0, 2)

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Summary text
    lines = [
        "Synthetic Marketing Dataset — Summary",
        "======================================",
        f"Method: Gaussian Copula (SDV) core joint model; IDs regenerated; flash/bundle pairs from source joint.",
        f"Synthesizer mode env SYNTH_METHOD={SYNTH_METHOD}",
        f"Rows: {len(synth)}",
        f"Columns (schema match): {list(synth.columns)}",
        "",
        "Fixed labels (thresholds from source 10k):",
        f"  ROI_Tier bins: (-inf, {th.roi_q33:.6f}], ({th.roi_q33:.6f}, {th.roi_q67:.6f}], ({th.roi_q67:.6f}, inf)",
        f"  Success if Revenue > {th.revenue_q75:.4f} AND Units_Sold > {th.units_median:.4f}",
        "",
        "Why not CTGAN-only on raw table: Campaign/Product/Customer/Flash/Bundle IDs are ~unique per row",
        "in the 10k sample; deep tabular models cannot learn stable category distributions for those columns.",
        "Copula models the continuous + low-cardinality joint; IDs are synthetically unique strings;",
        "Flash_Sale_ID / Bundle_ID preserve empirical co-occurrence via joint resampling.",
        "",
        "Outputs:",
        f"  {OUT_PARQUET}",
        f"  {OUT_CSV}",
        f"  {OUT_REPORT}",
        f"  {OUT_CORR_PNG}",
        f"  {OUT_DIST_PNG}",
        "",
        f"Spark partitioned parquet (if available): {write_info.get('partitioned_parquet_dir', 'n/a')}",
        "",
        f"Writer details: {write_info}",
    ]
    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "success_positive_rate_source": report["success_positive_rate_source"],
        "success_positive_rate_synthetic": report["success_positive_rate_synthetic"],
        "correlation_comparison": report["correlation_matrix_comparison"],
        "elapsed_seconds_fit_sample_post": report["elapsed_seconds_fit_sample_post"],
    }, indent=2))
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
