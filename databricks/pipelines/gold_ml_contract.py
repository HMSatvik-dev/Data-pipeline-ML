"""
Gold → ML modeling contract.

Use after ``transform_silver_to_gold`` (or when reading ``gold_marketing_ml_features`` Delta).
Defines which columns are **X** (features) vs **y** (targets) for common supervised setups
aligned with ``marketing-and-product-analysis.ipynb``.
"""

from __future__ import annotations

from typing import Final, Literal

# Columns that are not usable as numeric/tabular features without extra processing.
_GOLD_METADATA_STRINGS: Final[frozenset[str]] = frozenset(
    {
        "source_path",
        "pipeline_run_id",
    }
)
_GOLD_METADATA_TIMESTAMPS: Final[frozenset[str]] = frozenset(
    {
        "gateway_eval_ts",
        "ingest_batch_ts",
        "silver_processed_ts",
        "gold_feature_engineering_ts",
    }
)

GOLD_METADATA_COLUMNS: Final[frozenset[str]] = (
    _GOLD_METADATA_STRINGS | _GOLD_METADATA_TIMESTAMPS | frozenset({"ingest_ready_flag"})
)

# All columns produced by ``transform_silver_to_gold`` (for validation / tests).
GOLD_OUTPUT_COLUMNS: Final[tuple[str, ...]] = (
    "Budget",
    "Clicks",
    "Conversions",
    "Revenue_Generated",
    "ROI",
    "Subscription_Length",
    "Discount_Level",
    "Units_Sold",
    "Bundle_Price",
    "Customer_Satisfaction_Post_Refund",
    "Success",
    "threshold_roi_q33",
    "threshold_roi_q67",
    "threshold_revenue_q75",
    "threshold_units_median",
    "conversion_rate",
    "cost_per_conv",
    "clicks_per_budget",
    "rev_per_unit",
    "bundle_efficiency",
    "log_budget",
    "log_clicks",
    "campaign_scale",
    "discount_volume",
    "sub_engagement",
    "Subscription_Tier_Enc",
    "Common_Keywords_Enc",
    "ROI_Tier_Enc",
    "gateway_eval_ts",
    "ingest_ready_flag",
    "ingest_batch_ts",
    "source_path",
    "pipeline_run_id",
    "silver_processed_ts",
    "gold_feature_engineering_ts",
)

SupervisedTarget = Literal[
    "Success",
    "ROI_Tier_Enc",
    "Revenue_Generated",
    "Customer_Satisfaction_Post_Refund",
]

# --- marketing-and-product-analysis.ipynb parity (``df_ml``: 24 cols, no lineage / thresholds) ---

NOTEBOOK_TASK1_DROP: Final[frozenset[str]] = frozenset(
    {
        "ROI",
        "ROI_Tier_Enc",
        "rev_per_unit",
        "bundle_efficiency",
        "Revenue_Generated",
        "Success",
    }
)
NOTEBOOK_TASK2_DROP: Final[frozenset[str]] = frozenset(
    {
        "Success",
        "Revenue_Generated",
        "ROI",
        "ROI_Tier_Enc",
        "rev_per_unit",
        "bundle_efficiency",
    }
)
NOTEBOOK_TASK4_DROP: Final[frozenset[str]] = frozenset(
    {
        "Customer_Satisfaction_Post_Refund",
        "Success",
        "ROI_Tier_Enc",
    }
)

NOTEBOOK_BASE_FEATS: Final[tuple[str, ...]] = ("Budget", "Discount_Level", "Clicks")
NOTEBOOK_FULL_FEATS: Final[tuple[str, ...]] = (
    "Budget",
    "Clicks",
    "Conversions",
    "Discount_Level",
    "Bundle_Price",
    "Subscription_Length",
    "Customer_Satisfaction_Post_Refund",
    "Units_Sold",
    "Subscription_Tier_Enc",
    "Common_Keywords_Enc",
)
NOTEBOOK_ENG_SAFE: Final[tuple[str, ...]] = (
    "conversion_rate",
    "cost_per_conv",
    "clicks_per_budget",
    "log_budget",
    "log_clicks",
    "campaign_scale",
    "discount_volume",
    "sub_engagement",
)
NOTEBOOK_AUG_FEATS: Final[tuple[str, ...]] = NOTEBOOK_FULL_FEATS + NOTEBOOK_ENG_SAFE

NotebookTask = Literal[1, 2, 4]
NotebookRevenueVariant = Literal["base", "full", "aug"]


def notebook_df_ml_columns() -> tuple[str, ...]:
    """
    Column names that match the notebook's ``df_ml`` (Gold minus medallion-only fields).

    Excludes ``threshold_*`` and pipeline metadata — same 24-column ML-ready frame as the notebook printout.
    """
    return tuple(
        c
        for c in GOLD_OUTPUT_COLUMNS
        if c not in GOLD_METADATA_COLUMNS and not c.startswith("threshold_")
    )


def notebook_task_feature_columns(task: NotebookTask) -> tuple[str, ...]:
    """
    **X** column lists exactly as ``t1_feats`` / ``t2_feats`` / ``t4_feats`` in
    ``marketing-and-product-analysis.ipynb`` (filter ``df_ml.columns`` with ``task*_drop``).
    """
    base = notebook_df_ml_columns()
    if task == 1:
        drop = NOTEBOOK_TASK1_DROP
    elif task == 2:
        drop = NOTEBOOK_TASK2_DROP
    else:
        drop = NOTEBOOK_TASK4_DROP
    return tuple(c for c in base if c not in drop)


def notebook_revenue_feature_columns(variant: NotebookRevenueVariant) -> tuple[str, ...]:
    """Task 3 feature bundles: ``base_feats``, ``full_feats``, or ``aug_feats`` from the notebook."""
    if variant == "base":
        return NOTEBOOK_BASE_FEATS
    if variant == "full":
        return NOTEBOOK_FULL_FEATS
    return NOTEBOOK_AUG_FEATS


def gold_feature_columns(*, target: SupervisedTarget) -> tuple[str, ...]:
    """
    **Medallion-wide** feature column names: all Gold columns except target + metadata
    (includes ``threshold_*`` — useful for Delta / governance).

    For **strict notebook parity** (same drops as ``marketing-and-product-analysis.ipynb``),
    use ``notebook_task_feature_columns`` or ``notebook_revenue_feature_columns``.
    """
    exclude = GOLD_METADATA_COLUMNS | {target}
    return tuple(c for c in GOLD_OUTPUT_COLUMNS if c not in exclude)


def assert_gold_schema_matches_contract(actual_columns: frozenset[str]) -> None:
    """Raise ValueError if Gold output does not match the frozen contract (typos / drift guard)."""
    expected = frozenset(GOLD_OUTPUT_COLUMNS)
    if actual_columns != expected:
        missing = sorted(expected - actual_columns)
        extra = sorted(actual_columns - expected)
        msg = []
        if missing:
            msg.append(f"missing={missing}")
        if extra:
            msg.append(f"extra={extra}")
        raise ValueError("Gold schema drift vs gold_ml_contract.GOLD_OUTPUT_COLUMNS: " + "; ".join(msg))


def _validate_notebook_feature_bundles() -> None:
    ml = frozenset(notebook_df_ml_columns())
    for label, feats in (
        ("NOTEBOOK_BASE_FEATS", NOTEBOOK_BASE_FEATS),
        ("NOTEBOOK_FULL_FEATS", NOTEBOOK_FULL_FEATS),
        ("NOTEBOOK_ENG_SAFE", NOTEBOOK_ENG_SAFE),
        ("NOTEBOOK_AUG_FEATS", NOTEBOOK_AUG_FEATS),
    ):
        bad = set(feats) - ml
        if bad:
            raise RuntimeError(f"{label} has columns outside notebook df_ml: {sorted(bad)}")


_validate_notebook_feature_bundles()
