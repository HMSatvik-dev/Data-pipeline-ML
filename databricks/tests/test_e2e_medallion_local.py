#!/usr/bin/env python3
"""
End-to-end local test: CSV → Layer 1 gateway → Bronze enrichment → Silver → Gold.

Default source: **MARKETING_INCOMING_CSV** (Volume/DBFS path if you export a slice for local PySpark),
or **synthetic_marketing_data_500k.csv** at repo root when present (see
``config.pipeline_config.resolve_marketing_incoming_csv_path``).
Optional **MARKETING_E2E_MAX_ROWS**
limits rows for a faster smoke (full 500k run can take several minutes).

Requires: PySpark (pip install pyspark), JDK. Run from repo root:
  python databricks/tests/test_e2e_medallion_local.py

On Windows, PYSPARK_PYTHON is set to this interpreter before Spark starts.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


def _repo_root() -> Path:
    # databricks/tests/<this_file> -> parents[2] = repo root
    return Path(__file__).resolve().parents[2]


def _setup_path() -> Path:
    root = _repo_root()
    db_root = root / "databricks"
    sys.path.insert(0, str(db_root))
    return root


def main() -> int:
    root = _setup_path()
    from config.pipeline_config import resolve_marketing_incoming_csv_path

    csv_path = resolve_marketing_incoming_csv_path()
    if not csv_path.is_file():
        print(f"FAIL: missing canonical ingest CSV at {csv_path}")
        print(
            "  Set MARKETING_INCOMING_CSV to a path this machine can read (e.g. export from Databricks), "
            "or add synthetic_marketing_data_500k.csv at repo root for local-only runs."
        )
        return 2

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    try:
        from pyspark.sql import SparkSession
    except ImportError:
        print("FAIL: pyspark not installed (pip install pyspark)")
        return 3

    spark: SparkSession | None = None
    try:
        spark = (
            SparkSession.builder.master("local[2]")
            .appName("medallion_e2e_test")
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("WARN")

        from pipelines.bronze_ingest import enrich_bronze_metadata
        from pipelines.gold_feature_engineering import transform_silver_to_gold
        from pipelines.layer1_quality_gateway import (
            apply_quality_gateway,
            assert_expected_columns,
            normalize_raw_csv_schema,
        )
        from pipelines.gold_ml_contract import assert_gold_schema_matches_contract, gold_feature_columns
        from pipelines.schema import ID_COLUMNS
        from pipelines.silver_transform import transform_bronze_to_silver

        raw = spark.read.option("header", True).option("inferSchema", True).csv(str(csv_path))
        max_rows = os.environ.get("MARKETING_E2E_MAX_ROWS", "").strip()
        if max_rows:
            raw = raw.limit(int(max_rows))
        raw = normalize_raw_csv_schema(raw)
        assert_expected_columns(raw)
        n_raw = raw.count()

        df_valid, df_invalid = apply_quality_gateway(raw)
        n_valid = df_valid.count()
        n_invalid = df_invalid.count()

        assert n_raw == n_valid + n_invalid, f"split mismatch: {n_raw} != {n_valid}+{n_invalid}"

        bronze_df = enrich_bronze_metadata(
            df_valid,
            source_path=str(csv_path.resolve()),
            pipeline_run_id="e2e-local-test",
        )

        silver_df = transform_bronze_to_silver(bronze_df)
        n_silver = silver_df.count()

        gold_df = transform_silver_to_gold(silver_df)
        n_gold = gold_df.count()

        assert n_silver == n_valid == n_gold, (
            f"row counts: raw_split_valid={n_valid}, silver={n_silver}, gold={n_gold}"
        )

        gcols = set(gold_df.columns)
        assert_gold_schema_matches_contract(frozenset(gcols))
        assert "dq_violations" not in gcols
        x_success = gold_feature_columns(target="Success")
        assert all(c in gcols for c in x_success), "Gold ML feature list must match frame"

        for name in (
            "conversion_rate",
            "Subscription_Tier_Enc",
            "Common_Keywords_Enc",
            "ROI_Tier_Enc",
            "Success",
            "gold_feature_engineering_ts",
        ):
            assert name in gcols, f"Gold missing column: {name}"

        for idc in ID_COLUMNS:
            assert idc not in gcols, f"Gold should not contain ID column {idc}"

        # Smoke: sample values
        sample = gold_df.select("ROI_Tier_Enc", "conversion_rate", "Success").limit(5).collect()
        assert len(sample) > 0

        print("=" * 60)
        print("E2E MEDALLION TEST — PASSED")
        print("=" * 60)
        print(f"  source_rows:        {n_raw}")
        print(f"  gateway_valid:      {n_valid}")
        print(f"  gateway_invalid:    {n_invalid}")
        print(f"  silver_rows:        {n_silver}")
        print(f"  gold_rows:          {n_gold}")
        print(f"  gold_column_count:  {len(gcols)}")
        print(f"  sample ROI_Tier_Enc / conversion_rate / Success: {sample[0]}")
        return 0

    except Exception as e:
        print("E2E MEDALLION TEST — FAILED")
        traceback.print_exc()
        print(f"Error: {e}")
        return 1
    finally:
        if spark is not None:
            spark.stop()


if __name__ == "__main__":
    sys.exit(main())
