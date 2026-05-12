"""
Gold layer — ML feature engineering (Medallion stage after Silver).

Aligned with marketing-and-product-analysis.ipynb:

1. Engineered numeric features (eps = 1e-6): conversion_rate, cost_per_conv,
   clicks_per_budget, rev_per_unit, bundle_efficiency, log_budget, log_clicks,
   campaign_scale, discount_volume, sub_engagement.

2. Drop ID_COLS (same as notebook ID_COLS).

3. Ordinal encoding for Subscription_Tier, Common_Keywords, ROI_Tier using a **fixed
   sorted label order** per sklearn.LabelEncoder convention (classes in sorted order).

4. Drop raw string columns after encoding (Subscription_Tier, Common_Keywords, ROI_Tier).

5. Drop ``dq_violations`` if present (valid rows carry an empty quarantine column from Layer 1;
   Gold must not expose it to ML feature matrices).

Silver must supply: cleaned base columns + ROI_Tier + Success + thresholds + audit cols.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import LongType

from pipelines.schema import (
    ALLOWED_COMMON_KEYWORDS,
    ALLOWED_SUBSCRIPTION_TIERS,
    EPS_NOTEBOOK,
    ID_COLUMNS,
)


def _sorted_labels(values: frozenset[str]) -> list[str]:
    return sorted(values)


def _label_encoder_expr(col_name: str, sorted_labels: list[str]) -> Column:
    """
    Integer codes 0..n-1 matching sklearn.preprocessing.LabelEncoder on a fixed vocabulary
    (alphabetically sorted unique strings — same as np.unique on string array).
    """
    expr: Column | None = None
    for i, lab in enumerate(sorted_labels):
        cond = F.col(col_name) == F.lit(lab)
        expr = F.when(cond, F.lit(i)) if expr is None else expr.when(cond, F.lit(i))
    return expr.otherwise(F.lit(None).cast(LongType()))


def add_engineered_features(df: DataFrame, eps: float = EPS_NOTEBOOK) -> DataFrame:
    """Same formulas as marketing-and-product-analysis.ipynb (eps = 1e-6)."""
    e = F.lit(eps)
    return (
        df.withColumn("conversion_rate", F.col("Conversions") / (F.col("Clicks") + e))
        .withColumn("cost_per_conv", F.col("Budget") / (F.col("Conversions") + e))
        .withColumn("clicks_per_budget", F.col("Clicks") / (F.col("Budget") + e) * F.lit(1000))
        .withColumn("rev_per_unit", F.col("Revenue_Generated") / (F.col("Units_Sold") + e))
        .withColumn("bundle_efficiency", F.col("Revenue_Generated") / (F.col("Bundle_Price") + e))
        .withColumn("log_budget", F.log1p(F.col("Budget")))
        .withColumn("log_clicks", F.log1p(F.col("Clicks")))
        .withColumn("campaign_scale", F.col("log_budget") * F.col("log_clicks"))
        .withColumn("discount_volume", F.col("Discount_Level") * F.col("Units_Sold"))
        .withColumn("sub_engagement", F.col("Subscription_Length") * F.log1p(F.col("Units_Sold")))
    )


def transform_silver_to_gold(df_silver: DataFrame) -> DataFrame:
    """
    Silver → Gold: engineered features; encode tiers/keywords/ROI tier; drop IDs and raw cats.

    Expects Silver columns including canonical marketing fields, ROI_Tier (string),
    Success, threshold_* audit from Silver, and lineage timestamps.
    """
    missing_roi_tier = "ROI_Tier" not in df_silver.columns
    if missing_roi_tier:
        raise ValueError("Gold layer requires ROI_Tier from Silver — run Silver transform first.")

    engineered = add_engineered_features(df_silver)

    tier_labels = _sorted_labels(ALLOWED_SUBSCRIPTION_TIERS)
    kw_labels = _sorted_labels(ALLOWED_COMMON_KEYWORDS)
    roi_tier_labels = sorted(["High", "Low", "Medium"])

    with_enc = (
        engineered.withColumn(
            "Subscription_Tier_Enc",
            _label_encoder_expr("Subscription_Tier", tier_labels),
        )
        .withColumn(
            "Common_Keywords_Enc",
            _label_encoder_expr("Common_Keywords", kw_labels),
        )
        .withColumn(
            "ROI_Tier_Enc",
            _label_encoder_expr("ROI_Tier", roi_tier_labels),
        )
    )

    drop_str = ["Subscription_Tier", "Common_Keywords", "ROI_Tier"]
    drop_ids = [c for c in ID_COLUMNS if c in with_enc.columns]
    all_drop = [c for c in drop_str + drop_ids if c in with_enc.columns]

    trimmed = with_enc.drop(*all_drop)
    out = trimmed.withColumn("gold_feature_engineering_ts", F.current_timestamp())
    # Valid rows only reach Gold; dq_violations is empty here but must not appear in ML matrices.
    if "dq_violations" in out.columns:
        out = out.drop("dq_violations")
    return out


def write_gold_delta(df: DataFrame, table_name: str, *, mode: str = "append") -> None:
    clean = table_name.replace("`", "").strip()
    df.write.format("delta").mode(mode).option("mergeSchema", "true").saveAsTable(clean)
