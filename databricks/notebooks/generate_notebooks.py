"""Regenerate pipeline Jupyter notebooks. Run: ``python databricks/notebooks/generate_notebooks.py``."""
from __future__ import annotations

import json
from pathlib import Path

NB_META = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}


def C(lines: list[str]) -> dict:
    src = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1:
            src.append(line if line.endswith("\n") else line + "\n")
        else:
            src.append(line if line.endswith("\n") else line)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    }


def M(text: str) -> dict:
    if not text.endswith("\n"):
        text += "\n"
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def write_nb(path: Path, cells: list[dict]) -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": NB_META,
        "cells": cells,
    }
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent

    # --- Full medallion (same as medallion_marketing_pipeline_driver.py) ---
    medallion_cells = [
        M(
            "# Medallion pipeline — Marketing\n\n"
            "**Layer 1 → Bronze → Silver → Gold** (same logic as `medallion_marketing_pipeline_driver.py`).\n\n"
            "- **Input:** CSV path (17-column marketing schema).\n"
            "- **Implementation:** `pipelines/` modules (unchanged).\n"
            "- **Databricks:** uses `dbutils.widgets` when available; **local Jupyter** falls back to `os.environ`.\n"
        ),
        C(
            [
                "import os",
                "import sys",
                "import uuid",
                "",
                "from pyspark.sql import SparkSession",
                "",
                "_db_root = os.path.abspath(os.path.join(os.getcwd(), '..'))",
                "if not os.path.isdir(os.path.join(_db_root, 'pipelines')):",
                "    _db_root = os.path.abspath(os.path.join(os.getcwd(), '..', 'databricks'))",
                "sys.path.insert(0, _db_root)",
                "",
                "from config.pipeline_config import resolve_marketing_incoming_csv_string",
                "",
                "try:",
                "    dbutils  # noqa: F821",
                "    _HAS_DBUTILS = True",
                "except NameError:",
                "    _HAS_DBUTILS = False",
                "",
                "if _HAS_DBUTILS:",
                "    dbutils.widgets.text('incoming_path', resolve_marketing_incoming_csv_string())",
                "    dbutils.widgets.text('catalog', 'main')",
                "    dbutils.widgets.text('schema', 'marketing_synth')",
                "    dbutils.widgets.text('bronze_table', 'bronze_marketing_raw')",
                "    dbutils.widgets.text('silver_table', 'silver_marketing_clean')",
                "    dbutils.widgets.text('gold_table', 'gold_marketing_ml_features')",
                "    dbutils.widgets.text('dq_table', 'dq_marketing_invalid')",
                "    dbutils.widgets.text('pipeline_run_id', '')",
                "    dbutils.widgets.dropdown('infer_schema', 'true', ['true', 'false'])",
                "    dbutils.widgets.text('fixed_roi_q33', '')",
                "    dbutils.widgets.text('fixed_roi_q67', '')",
                "    dbutils.widgets.text('fixed_revenue_q75', '')",
                "    dbutils.widgets.text('fixed_units_median', '')",
                "    incoming = dbutils.widgets.get('incoming_path')",
                "    catalog = dbutils.widgets.get('catalog')",
                "    schema = dbutils.widgets.get('schema')",
                "    bronze_name = f\"{catalog}.{schema}.{dbutils.widgets.get('bronze_table')}\"",
                "    silver_name = f\"{catalog}.{schema}.{dbutils.widgets.get('silver_table')}\"",
                "    gold_name = f\"{catalog}.{schema}.{dbutils.widgets.get('gold_table')}\"",
                "    dq_name = f\"{catalog}.{schema}.{dbutils.widgets.get('dq_table')}\"",
                "    run_id = dbutils.widgets.get('pipeline_run_id').strip() or str(uuid.uuid4())",
                "    infer_schema = dbutils.widgets.get('infer_schema') == 'true'",
                "    fq33 = float(dbutils.widgets.get('fixed_roi_q33')) if dbutils.widgets.get('fixed_roi_q33').strip() else None",
                "    fq67 = float(dbutils.widgets.get('fixed_roi_q67')) if dbutils.widgets.get('fixed_roi_q67').strip() else None",
                "    fr75 = float(dbutils.widgets.get('fixed_revenue_q75')) if dbutils.widgets.get('fixed_revenue_q75').strip() else None",
                "    fu50 = float(dbutils.widgets.get('fixed_units_median')) if dbutils.widgets.get('fixed_units_median').strip() else None",
                "else:",
                "    incoming = os.environ.get('MARKETING_INCOMING_CSV', resolve_marketing_incoming_csv_string())",
                "    catalog = os.environ.get('MARKETING_CATALOG', 'main')",
                "    schema = os.environ.get('MARKETING_SCHEMA', 'marketing_synth')",
                "    bronze_name = f\"{catalog}.{schema}.{os.environ.get('BRONZE_TABLE', 'bronze_marketing_raw')}\"",
                "    silver_name = f\"{catalog}.{schema}.{os.environ.get('SILVER_TABLE', 'silver_marketing_clean')}\"",
                "    gold_name = f\"{catalog}.{schema}.{os.environ.get('GOLD_TABLE', 'gold_marketing_ml_features')}\"",
                "    dq_name = f\"{catalog}.{schema}.{os.environ.get('DQ_TABLE', 'dq_marketing_invalid')}\"",
                "    run_id = os.environ.get('PIPELINE_RUN_ID', '').strip() or str(uuid.uuid4())",
                "    infer_schema = os.environ.get('INFER_SCHEMA', 'true').lower() == 'true'",
                "    fq33 = float(os.environ['FIXED_ROI_Q33']) if os.environ.get('FIXED_ROI_Q33') else None",
                "    fq67 = float(os.environ['FIXED_ROI_Q67']) if os.environ.get('FIXED_ROI_Q67') else None",
                "    fr75 = float(os.environ['FIXED_REVENUE_Q75']) if os.environ.get('FIXED_REVENUE_Q75') else None",
                "    fu50 = float(os.environ['FIXED_UNITS_MEDIAN']) if os.environ.get('FIXED_UNITS_MEDIAN') else None",
            ]
        ),
        M("## Run pipeline (Bronze → Silver → Gold)\n\nSame calls as `medallion_marketing_pipeline_driver.py`."),
        C(
            [
                "from pipelines.layer1_quality_gateway import (",
                "    apply_quality_gateway,",
                "    assert_expected_columns,",
                "    normalize_raw_csv_schema,",
                ")",
                "from pipelines.bronze_ingest import enrich_bronze_metadata, write_bronze_delta",
                "from pipelines.gold_feature_engineering import transform_silver_to_gold, write_gold_delta",
                "from pipelines.silver_transform import transform_bronze_to_silver, write_silver_delta",
                "",
                "spark = SparkSession.builder.getOrCreate()",
                "",
                "raw = spark.read.option('header', True).option('inferSchema', infer_schema).csv(incoming)",
                "raw = normalize_raw_csv_schema(raw)",
                "assert_expected_columns(raw)",
                "",
                "df_valid, df_invalid = apply_quality_gateway(raw)",
                "",
                "df_invalid.write.format('delta').mode('append').option('mergeSchema', 'true').saveAsTable(dq_name)",
                "",
                "bronze_df = enrich_bronze_metadata(df_valid, source_path=incoming, pipeline_run_id=run_id)",
                "write_bronze_delta(bronze_df, bronze_name)",
                "",
                "silver_df = transform_bronze_to_silver(",
                "    bronze_df,",
                "    fixed_roi_q33=fq33,",
                "    fixed_roi_q67=fq67,",
                "    fixed_revenue_q75=fr75,",
                "    fixed_units_median=fu50,",
                ")",
                "write_silver_delta(silver_df, silver_name)",
                "",
                "gold_df = transform_silver_to_gold(silver_df)",
                "write_gold_delta(gold_df, gold_name)",
            ]
        ),
        M("## Row counts"),
        C(
            [
                "valid_n = df_valid.count()",
                "invalid_n = df_invalid.count()",
                "silver_n = silver_df.count()",
                "gold_n = gold_df.count()",
                "print(f'pipeline_run_id={run_id}')",
                "print(f'valid={valid_n}, invalid_quarantine={invalid_n}, silver_rows={silver_n}, gold_ml_rows={gold_n}')",
            ]
        ),
    ]
    write_nb(root / "Medallion_Marketing_Pipeline.ipynb", medallion_cells)

    # --- 01 Bronze only ---
    bronze_cells = [
        M(
            "# 01 — Layer 1 + Bronze\n\n"
            "Quality gateway → quarantine Delta → **Bronze** append.\n"
            "Same logic as the first half of `medallion_marketing_pipeline_driver.py` (stops before Silver).\n"
        ),
        C(
            [
                "import os, sys, uuid",
                "from pyspark.sql import SparkSession",
                "_db_root = os.path.abspath(os.path.join(os.getcwd(), '..'))",
                "if not os.path.isdir(os.path.join(_db_root, 'pipelines')):",
                "    _db_root = os.path.abspath(os.path.join(os.getcwd(), '..', 'databricks'))",
                "sys.path.insert(0, _db_root)",
                "from config.pipeline_config import resolve_marketing_incoming_csv_string",
                "try:",
                "    dbutils  # noqa: F821",
                "    dbutils.widgets.text('incoming_path', resolve_marketing_incoming_csv_string())",
                "    dbutils.widgets.text('catalog', 'main')",
                "    dbutils.widgets.text('schema', 'marketing_synth')",
                "    dbutils.widgets.text('bronze_table', 'bronze_marketing_raw')",
                "    dbutils.widgets.text('dq_table', 'dq_marketing_invalid')",
                "    dbutils.widgets.text('pipeline_run_id', '')",
                "    dbutils.widgets.dropdown('infer_schema', 'true', ['true', 'false'])",
                "    incoming = dbutils.widgets.get('incoming_path')",
                "    catalog, schema = dbutils.widgets.get('catalog'), dbutils.widgets.get('schema')",
                "    bronze_name = f\"{catalog}.{schema}.{dbutils.widgets.get('bronze_table')}\"",
                "    dq_name = f\"{catalog}.{schema}.{dbutils.widgets.get('dq_table')}\"",
                "    run_id = dbutils.widgets.get('pipeline_run_id').strip() or str(uuid.uuid4())",
                "    infer_schema = dbutils.widgets.get('infer_schema') == 'true'",
                "except NameError:",
                "    incoming = os.environ.get('MARKETING_INCOMING_CSV', resolve_marketing_incoming_csv_string())",
                "    catalog = os.environ.get('MARKETING_CATALOG', 'main')",
                "    schema = os.environ.get('MARKETING_SCHEMA', 'marketing_synth')",
                "    bronze_name = f\"{catalog}.{schema}.{os.environ.get('BRONZE_TABLE', 'bronze_marketing_raw')}\"",
                "    dq_name = f\"{catalog}.{schema}.{os.environ.get('DQ_TABLE', 'dq_marketing_invalid')}\"",
                "    run_id = os.environ.get('PIPELINE_RUN_ID', '').strip() or str(uuid.uuid4())",
                "    infer_schema = os.environ.get('INFER_SCHEMA', 'true').lower() == 'true'",
            ]
        ),
        C(
            [
                "from pipelines.layer1_quality_gateway import apply_quality_gateway, assert_expected_columns, normalize_raw_csv_schema",
                "from pipelines.bronze_ingest import enrich_bronze_metadata, write_bronze_delta",
                "spark = SparkSession.builder.getOrCreate()",
                "raw = spark.read.option('header', True).option('inferSchema', infer_schema).csv(incoming)",
                "raw = normalize_raw_csv_schema(raw)",
                "assert_expected_columns(raw)",
                "df_valid, df_invalid = apply_quality_gateway(raw)",
                "df_invalid.write.format('delta').mode('append').option('mergeSchema', 'true').saveAsTable(dq_name)",
                "bronze_df = enrich_bronze_metadata(df_valid, source_path=incoming, pipeline_run_id=run_id)",
                "write_bronze_delta(bronze_df, bronze_name)",
                "print(f'Bronze written: {bronze_name} rows={bronze_df.count()}')",
            ]
        ),
    ]
    write_nb(root / "01_Bronze_Ingest.ipynb", bronze_cells)

    # --- 02 Silver ---
    silver_cells = [
        M(
            "# 02 — Silver transform\n\n"
            "Read **Bronze** Delta → `transform_bronze_to_silver` → write **Silver**.\n"
            "Run after `01_Bronze_Ingest.ipynb` (or equivalent).\n"
        ),
        C(
            [
                "import os, sys",
                "from pyspark.sql import SparkSession",
                "_db_root = os.path.abspath(os.path.join(os.getcwd(), '..'))",
                "if not os.path.isdir(os.path.join(_db_root, 'pipelines')):",
                "    _db_root = os.path.abspath(os.path.join(os.getcwd(), '..', 'databricks'))",
                "sys.path.insert(0, _db_root)",
                "try:",
                "    dbutils  # noqa: F821",
                "    dbutils.widgets.text('catalog', 'main')",
                "    dbutils.widgets.text('schema', 'marketing_synth')",
                "    dbutils.widgets.text('bronze_table', 'bronze_marketing_raw')",
                "    dbutils.widgets.text('silver_table', 'silver_marketing_clean')",
                "    dbutils.widgets.text('fixed_roi_q33', '')",
                "    dbutils.widgets.text('fixed_roi_q67', '')",
                "    dbutils.widgets.text('fixed_revenue_q75', '')",
                "    dbutils.widgets.text('fixed_units_median', '')",
                "    catalog, schema = dbutils.widgets.get('catalog'), dbutils.widgets.get('schema')",
                "    bronze_name = f\"{catalog}.{schema}.{dbutils.widgets.get('bronze_table')}\"",
                "    silver_name = f\"{catalog}.{schema}.{dbutils.widgets.get('silver_table')}\"",
                "    fq33 = float(dbutils.widgets.get('fixed_roi_q33')) if dbutils.widgets.get('fixed_roi_q33').strip() else None",
                "    fq67 = float(dbutils.widgets.get('fixed_roi_q67')) if dbutils.widgets.get('fixed_roi_q67').strip() else None",
                "    fr75 = float(dbutils.widgets.get('fixed_revenue_q75')) if dbutils.widgets.get('fixed_revenue_q75').strip() else None",
                "    fu50 = float(dbutils.widgets.get('fixed_units_median')) if dbutils.widgets.get('fixed_units_median').strip() else None",
                "except NameError:",
                "    catalog = os.environ.get('MARKETING_CATALOG', 'main')",
                "    schema = os.environ.get('MARKETING_SCHEMA', 'marketing_synth')",
                "    bronze_name = f\"{catalog}.{schema}.{os.environ.get('BRONZE_TABLE', 'bronze_marketing_raw')}\"",
                "    silver_name = f\"{catalog}.{schema}.{os.environ.get('SILVER_TABLE', 'silver_marketing_clean')}\"",
                "    fq33 = float(os.environ['FIXED_ROI_Q33']) if os.environ.get('FIXED_ROI_Q33') else None",
                "    fq67 = float(os.environ['FIXED_ROI_Q67']) if os.environ.get('FIXED_ROI_Q67') else None",
                "    fr75 = float(os.environ['FIXED_REVENUE_Q75']) if os.environ.get('FIXED_REVENUE_Q75') else None",
                "    fu50 = float(os.environ['FIXED_UNITS_MEDIAN']) if os.environ.get('FIXED_UNITS_MEDIAN') else None",
            ]
        ),
        C(
            [
                "from pipelines.silver_transform import transform_bronze_to_silver, write_silver_delta",
                "spark = SparkSession.builder.getOrCreate()",
                "bronze_df = spark.table(bronze_name)",
                "silver_df = transform_bronze_to_silver(bronze_df, fixed_roi_q33=fq33, fixed_roi_q67=fq67, fixed_revenue_q75=fr75, fixed_units_median=fu50)",
                "write_silver_delta(silver_df, silver_name)",
                "print(f'Silver written: {silver_name} rows={silver_df.count()}')",
            ]
        ),
    ]
    write_nb(root / "02_Silver_Transform.ipynb", silver_cells)

    # --- 03 Gold ---
    gold_cells = [
        M(
            "# 03 — Gold feature engineering\n\n"
            "Read **Silver** Delta → `transform_silver_to_gold` → write **Gold**.\n"
            "Run after `02_Silver_Transform.ipynb`.\n"
        ),
        C(
            [
                "import os, sys",
                "from pyspark.sql import SparkSession",
                "_db_root = os.path.abspath(os.path.join(os.getcwd(), '..'))",
                "if not os.path.isdir(os.path.join(_db_root, 'pipelines')):",
                "    _db_root = os.path.abspath(os.path.join(os.getcwd(), '..', 'databricks'))",
                "sys.path.insert(0, _db_root)",
                "try:",
                "    dbutils  # noqa: F821",
                "    dbutils.widgets.text('catalog', 'main')",
                "    dbutils.widgets.text('schema', 'marketing_synth')",
                "    dbutils.widgets.text('silver_table', 'silver_marketing_clean')",
                "    dbutils.widgets.text('gold_table', 'gold_marketing_ml_features')",
                "    catalog, schema = dbutils.widgets.get('catalog'), dbutils.widgets.get('schema')",
                "    silver_name = f\"{catalog}.{schema}.{dbutils.widgets.get('silver_table')}\"",
                "    gold_name = f\"{catalog}.{schema}.{dbutils.widgets.get('gold_table')}\"",
                "except NameError:",
                "    catalog = os.environ.get('MARKETING_CATALOG', 'main')",
                "    schema = os.environ.get('MARKETING_SCHEMA', 'marketing_synth')",
                "    silver_name = f\"{catalog}.{schema}.{os.environ.get('SILVER_TABLE', 'silver_marketing_clean')}\"",
                "    gold_name = f\"{catalog}.{schema}.{os.environ.get('GOLD_TABLE', 'gold_marketing_ml_features')}\"",
            ]
        ),
        C(
            [
                "from pipelines.gold_feature_engineering import transform_silver_to_gold, write_gold_delta",
                "spark = SparkSession.builder.getOrCreate()",
                "silver_df = spark.table(silver_name)",
                "gold_df = transform_silver_to_gold(silver_df)",
                "write_gold_delta(gold_df, gold_name)",
                "print(f'Gold written: {gold_name} rows={gold_df.count()}')",
            ]
        ),
    ]
    write_nb(root / "03_Gold_Feature_Engineering.ipynb", gold_cells)

    # --- 04 ML ---
    ml_cells = [
        M(
            "# 04 — ML modeling (notebook parity)\n\n"
            "Same orchestration as `train_marketing_models.py`: **CSV → `df_ml` → Tasks 1–4** using `pipelines/notebook_ml_training.py`.\n\n"
            "**Databricks / Gold path:** optionally build `df_ml` from Gold with `notebook_df_ml_columns()` (see last cell).\n"
        ),
        C(
            [
                "# --- Parameters (edit or override with widgets / env) ---",
                "CSV_PATH = None  # or r'E:\\\\POC_DATAHUB_SATVIK\\\\synthetic_marketing_data_500k.csv'",
                "MAX_ROWS = 50_000  # use 0 for full file",
                "RUN_LEARNING_CURVE = False",
                "SKIP_HOLDOUT_REPORTS = False",
                "OUTPUT_JSON = ''  # optional path",
                "RUN_EVALUATION_EVIDENCE = False",
                "EVALUATION_PARENT = ''",
            ]
        ),
        C(
            [
                "import json",
                "import os",
                "import sys",
                "from pathlib import Path",
                "",
                "_here = Path.cwd()",
                "if (_here / 'databricks' / 'pipelines').is_dir():",
                "    DBR = _here / 'databricks'",
                "elif (_here / 'pipelines').is_dir():",
                "    DBR = _here",
                "elif (_here.parent / 'pipelines').is_dir():",
                "    DBR = _here.parent",
                "else:",
                "    DBR = _here",
                "REPO_ROOT = DBR.parent if DBR.name == 'databricks' else DBR",
                "sys.path.insert(0, str(DBR))",
                "sys.path.insert(0, str(REPO_ROOT))",
                "",
                "from sklearn.metrics import classification_report, confusion_matrix",
                "import numpy as np",
                "",
                "def _default_csv():",
                "    env = os.environ.get('MARKETING_INCOMING_CSV', '').strip()",
                "    if env:",
                "        return Path(env)",
                "    try:",
                "        from config.pipeline_config import resolve_marketing_incoming_csv_path",
                "        return resolve_marketing_incoming_csv_path()",
                "    except Exception:",
                "        return REPO_ROOT / 'synthetic_marketing_data_500k.csv'",
                "",
                "csv_path = Path(CSV_PATH) if CSV_PATH else _default_csv()",
                "nrows = None if MAX_ROWS in (0, None) or str(MAX_ROWS) == '0' else int(MAX_ROWS)",
                "assert csv_path.is_file(), csv_path",
                "",
                "from pipelines.notebook_df_ml_preparation import build_df_ml_notebook, load_raw_marketing_csv",
                "from pipelines.notebook_ml_training import (",
                "    dummy_baselines_task1, dummy_baselines_task2, dummy_baselines_task3, dummy_baselines_task4,",
                "    get_scaled_splits_task1, get_scaled_splits_task2, get_scaled_splits_task4,",
                "    learning_curve_task1_random_forest, run_task1_tournament, run_task2_binary_success,",
                "    run_task3_revenue_regression, run_task4_satisfaction,",
                ")",
                "",
                "print(f'Loading {csv_path} nrows={nrows or \"ALL\"}')",
                "raw = load_raw_marketing_csv(str(csv_path), nrows=nrows)",
                "df_ml = build_df_ml_notebook(raw)",
                "print(df_ml.shape)",
            ]
        ),
        M("## Task 1 — ROI tier"),
        C(
            [
                "b1 = dummy_baselines_task1(df_ml)",
                "print(b1)",
                "r1, m1 = run_task1_tournament(df_ml)",
                "r1s = r1.sort_values('Test Acc', ascending=False)",
                "print(r1s)",
                "best1 = r1s.index[0]",
                "if not SKIP_HOLDOUT_REPORTS:",
                "    _, X_te1, _, y_te1, _ = get_scaled_splits_task1(df_ml)",
                "    y_hat1 = m1[best1].predict(X_te1)",
                "    print(classification_report(y_te1, y_hat1, digits=4, zero_division=0))",
                "    print('confusion_matrix:', confusion_matrix(y_te1, y_hat1))",
            ]
        ),
        M("## Task 2 — Success (binary)"),
        C(
            [
                "b2 = dummy_baselines_task2(df_ml)",
                "print(b2)",
                "r2, m2 = run_task2_binary_success(df_ml)",
                "r2s = r2.sort_values('AUC', ascending=False)",
                "print(r2s)",
                "best2 = r2s.index[0]",
                "if not SKIP_HOLDOUT_REPORTS:",
                "    _, X_te2, _, y_te2, _ = get_scaled_splits_task2(df_ml)",
                "    y_hat2 = m2[best2].predict(X_te2)",
                "    print(classification_report(y_te2, y_hat2, digits=4, zero_division=0))",
                "    print('confusion_matrix:', confusion_matrix(y_te2, y_hat2))",
            ]
        ),
        M("## Task 3 — Revenue regression"),
        C(
            [
                "for var in ('base', 'full', 'aug'):",
                "    print('---', var, '---')",
                "    print(dummy_baselines_task3(df_ml, var))",
                "    r3, _ = run_task3_revenue_regression(df_ml, var)",
                "    print(r3)",
            ]
        ),
        M("## Task 4 — Satisfaction"),
        C(
            [
                "b4 = dummy_baselines_task4(df_ml)",
                "print(b4)",
                "r4, m4 = run_task4_satisfaction(df_ml)",
                "r4s = r4.sort_values('Test Acc', ascending=False)",
                "print(r4s)",
                "best4 = r4s.index[0]",
                "if not SKIP_HOLDOUT_REPORTS:",
                "    _, X_te4, _, y_te4, _ = get_scaled_splits_task4(df_ml)",
                "    y_hat4 = m4[best4].predict(X_te4)",
                "    print(classification_report(y_te4, y_hat4, digits=4, zero_division=0))",
                "    print('confusion_matrix:', confusion_matrix(y_te4, y_hat4))",
            ]
        ),
        M("## Optional — Learning curve (Task 1 RF)"),
        C(
            [
                "if RUN_LEARNING_CURVE:",
                "    _, _, _, lc = learning_curve_task1_random_forest(df_ml)",
                "    print(json.dumps(lc, indent=2))",
                "else:",
                "    print('Set RUN_LEARNING_CURVE = True to run.')",
            ]
        ),
        M("## Optional — Evaluation evidence bundle"),
        C(
            [
                "if RUN_EVALUATION_EVIDENCE:",
                "    from evaluation_reports.builder import build_evidence_report",
                "    parent = Path(EVALUATION_PARENT) if str(EVALUATION_PARENT).strip() else (REPO_ROOT / 'evaluation_reports')",
                "    out = build_evidence_report(df_ml, csv_path=str(csv_path), nrows_read=nrows, parent_dir=parent, run_learning_curve=RUN_LEARNING_CURVE)",
                "    print(out)",
                "else:",
                "    print('Set RUN_EVALUATION_EVIDENCE = True to write evaluation_reports/run_*')",
            ]
        ),
        M(
            "## Optional — Load `df_ml` from **Gold** Delta (Databricks)\n\n"
            "```python\n"
            "from pyspark.sql import SparkSession\n"
            "from pipelines.gold_ml_contract import notebook_df_ml_columns\n"
            "cols = list(notebook_df_ml_columns())\n"
            "df_ml = spark.table('main.marketing_synth.gold_marketing_ml_features').select(*cols).toPandas()\n"
            "```\n\n"
            "Then skip the CSV load cell and run tasks from **Task 1** onward.\n"
        ),
        C(
            [
                "if OUTPUT_JSON:",
                "    summary = {'task1_best': best1, 'task2_best': best2, 'task4_best': best4, 'csv': str(csv_path), 'nrows': nrows}",
                "    Path(OUTPUT_JSON).write_text(json.dumps(summary, indent=2, default=str))",
                "    print('wrote', OUTPUT_JSON)",
            ]
        ),
    ]
    write_nb(root / "04_ML_Modeling_and_Evidence.ipynb", ml_cells)
    print('Wrote:', root / 'Medallion_Marketing_Pipeline.ipynb', root / '01_Bronze_Ingest.ipynb', root / '02_Silver_Transform.ipynb', root / '03_Gold_Feature_Engineering.ipynb', root / '04_ML_Modeling_and_Evidence.ipynb')


if __name__ == '__main__':
    main()
