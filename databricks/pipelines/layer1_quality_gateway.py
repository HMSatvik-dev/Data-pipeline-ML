"""
Layer 1 — Data quality gateway (Medallion).

Validates each batch before Bronze. Rows split into:
- valid: proceed to Bronze ingest
- invalid: quarantine Delta table with dq_violations (comma-separated rule codes)

Rules align with marketing_and_product_performance.csv + notebook constraints.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

from pipelines.schema import (
    ALLOWED_COMMON_KEYWORDS,
    ALLOWED_SUBSCRIPTION_TIERS,
    MARKETING_RAW_COLUMNS,
)


def _prefix_ok(col: str, prefix: str) -> Column:
    return F.col(col).isNotNull() & F.col(col).startswith(prefix)


def apply_quality_gateway(df: DataFrame, gateway_ts_column: str = "gateway_eval_ts") -> tuple[DataFrame, DataFrame]:
    """
    Expect df columns to match MARKETING_RAW_COLUMNS (use normalize_raw_csv_schema first).

    Returns:
      df_valid: passing rows + gateway_eval_ts + ingest_ready_flag=true
      df_invalid: failing rows + dq_violations + ingest_ready_flag=false
    """
    missing = set(MARKETING_RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for gateway: {sorted(missing)}")

    c_budget = F.col("Budget").cast("double")
    c_clicks = F.col("Clicks").cast("long")
    c_conv = F.col("Conversions").cast("long")
    c_rev = F.col("Revenue_Generated").cast("double")
    c_roi = F.col("ROI").cast("double")
    c_sub_len = F.col("Subscription_Length").cast("long")
    c_disc = F.col("Discount_Level").cast("long")
    c_units = F.col("Units_Sold").cast("long")
    c_bundle = F.col("Bundle_Price").cast("double")
    c_sat = F.col("Customer_Satisfaction_Post_Refund").cast("long")
    tier = F.trim(F.col("Subscription_Tier"))
    kw = F.trim(F.col("Common_Keywords"))

    check_defs: dict[str, Column] = {
        "budget_positive": c_budget.isNotNull() & (c_budget > F.lit(0)),
        "clicks_min": c_clicks.isNotNull() & (c_clicks >= F.lit(1)),
        "conversions_lte_clicks": c_conv.isNotNull()
        & c_clicks.isNotNull()
        & (c_conv >= F.lit(0))
        & (c_conv <= c_clicks),
        "revenue_non_negative": c_rev.isNotNull() & (c_rev >= F.lit(0)),
        "roi_non_negative": c_roi.isNotNull() & (c_roi >= F.lit(0)),
        "subscription_length_min": c_sub_len.isNotNull() & (c_sub_len >= F.lit(1)),
        "discount_range": c_disc.isNotNull() & (c_disc >= F.lit(0)) & (c_disc <= F.lit(100)),
        "units_positive": c_units.isNotNull() & (c_units >= F.lit(1)),
        "bundle_price_positive": c_bundle.isNotNull() & (c_bundle > F.lit(0)),
        "satisfaction_range": c_sat.isNotNull() & (c_sat >= F.lit(1)) & (c_sat <= F.lit(5)),
        "tier_allowed": tier.isNotNull() & tier.isin(list(ALLOWED_SUBSCRIPTION_TIERS)),
        "keywords_allowed": kw.isNotNull() & kw.isin(list(ALLOWED_COMMON_KEYWORDS)),
        "campaign_id_shape": _prefix_ok("Campaign_ID", "CMP_"),
        "product_id_shape": _prefix_ok("Product_ID", "PROD_"),
        "customer_id_shape": _prefix_ok("Customer_ID", "CUST_"),
        "flash_id_shape": _prefix_ok("Flash_Sale_ID", "FLASH_"),
        "bundle_id_shape": _prefix_ok("Bundle_ID", "BNDL_"),
    }

    all_pass = check_defs["budget_positive"]
    for name, pred in check_defs.items():
        if name == "budget_positive":
            continue
        all_pass = all_pass & pred

    # concat_ws skips nulls — lists only failed rule names (Spark 3.x compatible)
    dq_elems = [
        F.when(~pred, F.lit(name)).otherwise(F.lit(None).cast(StringType()))
        for name, pred in check_defs.items()
    ]
    dq_violations = F.concat_ws(",", *dq_elems)

    stamped = df.withColumn(gateway_ts_column, F.current_timestamp())
    df_tagged = stamped.withColumn("_dq_ok", all_pass).withColumn("dq_violations", dq_violations)

    valid = df_tagged.filter(F.col("_dq_ok")).drop("_dq_ok").withColumn("ingest_ready_flag", F.lit(True))
    invalid = (
        df_tagged.filter(~F.col("_dq_ok"))
        .drop("_dq_ok")
        .withColumn("ingest_ready_flag", F.lit(False))
    )
    return valid, invalid


def normalize_raw_csv_schema(df: DataFrame) -> DataFrame:
    """Ensure column names match CSV header (trim spaces)."""
    for old in df.columns:
        stripped = old.strip()
        if old != stripped:
            df = df.withColumnRenamed(old, stripped)
    return df


def assert_expected_columns(df: DataFrame) -> None:
    cols = set(df.columns)
    expected = set(MARKETING_RAW_COLUMNS)
    if cols != expected:
        raise ValueError(f"Column mismatch. Extra: {cols - expected}; Missing: {expected - cols}")
