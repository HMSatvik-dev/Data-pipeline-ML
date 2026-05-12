"""
Silver layer — cleaned, typed, conformed data + business labels.

This stage is **not** the ML feature-engineering layer. It produces **clean Silver**:
- Strong types on the 17 marketing columns (+ lineage from Bronze)
- Median imputation for rare nulls post-gateway
- **ROI_Tier** and **Success** plus frozen **threshold_*** columns (same definitions as
  `marketing-and-product-analysis.ipynb`)
- **silver_processed_ts**

Engineered ratios (`conversion_rate`, …) and **LabelEncoder-style** columns live in **Gold**
(`gold_feature_engineering.py`) to match the notebook path to `df_ml`.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def cast_ml_types(df: DataFrame) -> DataFrame:
    """Strong typing on canonical marketing columns; passes through audit/lineage columns."""
    out = df
    mapping = {
        "Budget": "double",
        "Clicks": "long",
        "Conversions": "long",
        "Revenue_Generated": "double",
        "ROI": "double",
        "Subscription_Length": "long",
        "Discount_Level": "long",
        "Units_Sold": "long",
        "Bundle_Price": "double",
        "Customer_Satisfaction_Post_Refund": "long",
        "Subscription_Tier": "string",
        "Common_Keywords": "string",
    }
    for col, typ in mapping.items():
        if col not in out.columns:
            continue
        if col in ("Subscription_Tier", "Common_Keywords"):
            out = out.withColumn(col, F.trim(F.col(col)).cast(typ))
        else:
            out = out.withColumn(col, F.col(col).cast(typ))
    return out


def fill_numeric_nulls_with_median(df: DataFrame, numeric_cols: list[str]) -> DataFrame:
    """ML-safe median imputation for nulls (Layer 1 should reject most bad rows)."""
    cols_exist = [c for c in numeric_cols if c in df.columns]
    if not cols_exist:
        return df
    exprs = [F.expr(f"percentile_approx(`{c}`, 0.5)").alias(c) for c in cols_exist]
    med_row = df.select(*exprs).first()
    if med_row is None:
        return df
    medians = med_row.asDict()
    out = df
    for c in numeric_cols:
        if c not in out.columns or c not in medians:
            continue
        m = medians.get(c)
        if m is None:
            continue
        out = out.withColumn(c, F.coalesce(F.col(c), F.lit(m)))
    return out


def add_roi_tier_and_success(
    df: DataFrame,
    *,
    roi_q33: float | None = None,
    roi_q67: float | None = None,
    revenue_q75: float | None = None,
    units_median: float | None = None,
) -> DataFrame:
    """
    ROI_Tier + Success. Pass thresholds from governance for reproducibility (see notebook).
    If None, thresholds are computed from the current dataframe (batch-local).
    """
    work = df
    need_row = (
        roi_q33 is None or roi_q67 is None or revenue_q75 is None or units_median is None
    )
    if need_row:
        row = work.selectExpr(
            "percentile_approx(ROI, 0.33) as q33",
            "percentile_approx(ROI, 0.67) as q67",
            "percentile_approx(Revenue_Generated, 0.75) as r75",
            "percentile_approx(Units_Sold, 0.5) as u50",
        ).first()
        if row is None:
            raise ValueError("Cannot compute thresholds from empty dataframe")
        roi_q33 = float(row["q33"]) if roi_q33 is None else roi_q33
        roi_q67 = float(row["q67"]) if roi_q67 is None else roi_q67
        revenue_q75 = float(row["r75"]) if revenue_q75 is None else revenue_q75
        units_median = float(row["u50"]) if units_median is None else units_median

    tier = (
        F.when(F.col("ROI") <= F.lit(roi_q33), F.lit("Low"))
        .when(F.col("ROI") <= F.lit(roi_q67), F.lit("Medium"))
        .otherwise(F.lit("High"))
    )
    success = (
        (F.col("Revenue_Generated") > F.lit(revenue_q75)) & (F.col("Units_Sold") > F.lit(units_median))
    ).cast("tinyint")

    return (
        work.withColumn("ROI_Tier", tier)
        .withColumn("Success", success)
        .withColumn("threshold_roi_q33", F.lit(roi_q33))
        .withColumn("threshold_roi_q67", F.lit(roi_q67))
        .withColumn("threshold_revenue_q75", F.lit(revenue_q75))
        .withColumn("threshold_units_median", F.lit(units_median))
    )


def enrich_silver_audit(df: DataFrame, audit_col: str = "silver_processed_ts") -> DataFrame:
    return df.withColumn(audit_col, F.current_timestamp())


def transform_bronze_to_silver(
    df_bronze: DataFrame,
    *,
    fixed_roi_q33: float | None = None,
    fixed_roi_q67: float | None = None,
    fixed_revenue_q75: float | None = None,
    fixed_units_median: float | None = None,
) -> DataFrame:
    """Bronze → Silver: typing, median fill, ROI_Tier / Success / thresholds, audit timestamp."""
    typed = cast_ml_types(df_bronze)
    numeric = [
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
    ]
    filled = fill_numeric_nulls_with_median(typed, numeric)
    labeled = add_roi_tier_and_success(
        filled,
        roi_q33=fixed_roi_q33,
        roi_q67=fixed_roi_q67,
        revenue_q75=fixed_revenue_q75,
        units_median=fixed_units_median,
    )
    return enrich_silver_audit(labeled)


def write_silver_delta(df: DataFrame, table_name: str, *, mode: str = "append") -> None:
    """Append cleaned Silver rows to Delta."""
    clean = table_name.replace("`", "").strip()
    df.write.format("delta").mode(mode).option("mergeSchema", "true").saveAsTable(clean)
