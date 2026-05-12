"""
Bronze layer — raw-but-validated landing (Delta).

Input: Layer 1 valid dataframe only.
Adds audit columns:
- ingest_batch_ts: current_timestamp() for the batch

Writes append-only Delta for auditability.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def enrich_bronze_metadata(
    df_valid: DataFrame,
    *,
    source_path: str | None = None,
    pipeline_run_id: str | None = None,
    ingest_ts_column: str = "ingest_batch_ts",
) -> DataFrame:
    """Attach batch timestamp and optional lineage fields."""
    out = df_valid.withColumn(ingest_ts_column, F.current_timestamp())
    if source_path is not None:
        out = out.withColumn("source_path", F.lit(source_path))
    if pipeline_run_id is not None:
        out = out.withColumn("pipeline_run_id", F.lit(pipeline_run_id))
    return out


def write_bronze_delta(
    df: DataFrame,
    table_name: str,
    *,
    mode: str = "append",
    partition_cols: list[str] | None = None,
) -> None:
    """
    Persist to Delta (Unity Catalog three-part name without backticks).

    Example table_name: main.marketing_synth.bronze_marketing_raw
    """
    clean = table_name.replace("`", "").strip()
    writer = df.write.format("delta").mode(mode).option("mergeSchema", "true")
    if partition_cols:
        writer = writer.partitionBy(*partition_cols)
    writer.saveAsTable(clean)
