# Databricks notebook source
# MAGIC %md
# MAGIC # Medallion pipeline — Marketing (Layer 1 → Bronze → Silver → **Gold**)
# MAGIC
# MAGIC **Jupyter / Databricks UI:** use **`Medallion_Marketing_Pipeline.ipynb`** in this folder (same logic). This file is named **`medallion_marketing_pipeline_driver.py`** (not `Medallion_Marketing_Pipeline.py`) so **Databricks Repos** can clone the repo: Repos disallow a notebook and another file whose names differ only by extension in the same folder.
# MAGIC
# MAGIC **Inputs:** CSV path (17-column marketing schema). Override widget or **`MARKETING_INCOMING_CSV`**.  
# MAGIC **Silver:** cleaned, typed data + **ROI_Tier** / **Success** (see analysis notebook).  
# MAGIC **Gold:** notebook **`df_ml`** features + encodings; **`gold_ml_contract`** defines X/y column lists for training.  
# MAGIC **Repo:** `databricks/` on `sys.path` (see below).

# COMMAND ----------

import os
import sys
import uuid

from pyspark.sql import SparkSession

# --- Repo root: default = parent of CWD when notebook lives under databricks/notebooks/
_db_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if not os.path.isdir(os.path.join(_db_root, "pipelines")):
    _db_root = os.path.abspath(os.path.join(os.getcwd(), "..", "databricks"))
sys.path.insert(0, _db_root)

from config.pipeline_config import resolve_marketing_incoming_csv_string

dbutils.widgets.text("incoming_path", resolve_marketing_incoming_csv_string())
dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "marketing_synth")
dbutils.widgets.text("bronze_table", "bronze_marketing_raw")
dbutils.widgets.text("silver_table", "silver_marketing_clean")
dbutils.widgets.text("gold_table", "gold_marketing_ml_features")
dbutils.widgets.text("dq_table", "dq_marketing_invalid")
dbutils.widgets.text("pipeline_run_id", "")
dbutils.widgets.dropdown("infer_schema", "true", ["true", "false"])
dbutils.widgets.text("fixed_roi_q33", "")
dbutils.widgets.text("fixed_roi_q67", "")
dbutils.widgets.text("fixed_revenue_q75", "")
dbutils.widgets.text("fixed_units_median", "")

incoming = dbutils.widgets.get("incoming_path")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
bronze_name = f"{catalog}.{schema}.{dbutils.widgets.get('bronze_table')}"
silver_name = f"{catalog}.{schema}.{dbutils.widgets.get('silver_table')}"
gold_name = f"{catalog}.{schema}.{dbutils.widgets.get('gold_table')}"
dq_name = f"{catalog}.{schema}.{dbutils.widgets.get('dq_table')}"
run_id = dbutils.widgets.get("pipeline_run_id").strip() or str(uuid.uuid4())
infer_schema = dbutils.widgets.get("infer_schema") == "true"


def _maybe_float(w: str) -> float | None:
    w = w.strip()
    if not w:
        return None
    return float(w)


fq33 = _maybe_float(dbutils.widgets.get("fixed_roi_q33"))
fq67 = _maybe_float(dbutils.widgets.get("fixed_roi_q67"))
fr75 = _maybe_float(dbutils.widgets.get("fixed_revenue_q75"))
fu50 = _maybe_float(dbutils.widgets.get("fixed_units_median"))

# COMMAND ----------

from pipelines.layer1_quality_gateway import (
    apply_quality_gateway,
    assert_expected_columns,
    normalize_raw_csv_schema,
)
from pipelines.bronze_ingest import enrich_bronze_metadata, write_bronze_delta
from pipelines.gold_feature_engineering import transform_silver_to_gold, write_gold_delta
from pipelines.silver_transform import transform_bronze_to_silver, write_silver_delta

spark = SparkSession.builder.getOrCreate()

raw = spark.read.option("header", True).option("inferSchema", infer_schema).csv(incoming)
raw = normalize_raw_csv_schema(raw)
assert_expected_columns(raw)

df_valid, df_invalid = apply_quality_gateway(raw)

df_invalid.write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(dq_name)

bronze_df = enrich_bronze_metadata(
    df_valid,
    source_path=incoming,
    pipeline_run_id=run_id,
)
write_bronze_delta(bronze_df, bronze_name)

silver_df = transform_bronze_to_silver(
    bronze_df,
    fixed_roi_q33=fq33,
    fixed_roi_q67=fq67,
    fixed_revenue_q75=fr75,
    fixed_units_median=fu50,
)
write_silver_delta(silver_df, silver_name)

gold_df = transform_silver_to_gold(silver_df)
write_gold_delta(gold_df, gold_name)

# COMMAND ----------

valid_n = df_valid.count()
invalid_n = df_invalid.count()
silver_n = silver_df.count()
gold_n = gold_df.count()
print(f"pipeline_run_id={run_id}")
print(f"valid={valid_n}, invalid_quarantine={invalid_n}, silver_rows={silver_n}, gold_ml_rows={gold_n}")
