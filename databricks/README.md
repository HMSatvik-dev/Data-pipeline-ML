# Databricks Medallion pipeline — Marketing synthetic / campaign data

Git-friendly layout for **Databricks Repos**. Reference notebook: **`marketing-and-product-analysis.ipynb`**.

## Medallion stages (confirmed contracts)

| Stage | Purpose | Output |
|-------|---------|--------|
| **Layer 1 — Quality gateway** | PySpark validation rules; invalid rows → quarantine Delta with `dq_violations`. | Valid / invalid split |
| **Bronze** | Append-only raw-but-validated landing + lineage (`ingest_batch_ts` = `current_timestamp()`). | `bronze_marketing_raw` |
| **Silver** | **Clean data**: strong types, median fill for residual nulls, **`ROI_Tier`** / **`Success`** / **`threshold_*`** (same definitions as the analysis notebook). **`silver_processed_ts`**. No ratio engineering here. | `silver_marketing_clean` (recommended name) |
| **Gold — Feature engineering** | **Next layer after Silver**: notebook **`df_ml`** path — engineered ratios (`conversion_rate`, … with `eps=1e-6`), **`Subscription_Tier_Enc`**, **`Common_Keywords_Enc`**, **`ROI_Tier_Enc`**, drop **`ID_COLS`** and raw string categoricals; **`dq_violations`** removed so Gold is ML-only. **`gold_feature_engineering_ts`**. | `gold_marketing_ml_features` |

### Gold → ML modeling (sklearn / Spark)

After Gold is materialized (driver notebook or `transform_silver_to_gold`):

```python
from pipelines.gold_ml_contract import gold_feature_columns, GOLD_OUTPUT_COLUMNS

# Example: binary classification for Success
feature_cols = list(gold_feature_columns(target="Success"))
pdf = spark.table("main.marketing_synth.gold_marketing_ml_features").select(*feature_cols, "Success").toPandas()
X = pdf[feature_cols]
y = pdf["Success"]
```

Use **`gold_feature_columns(...)`** for medallion-wide **X** (includes ``threshold_*``). For **strict notebook parity** — same ``task*_drop`` / Task 3 bundles as the notebook (**24**-column ``df_ml`` slice, **18 / 18 / 21** task features, Task 3 **base/full/aug**) — use **`notebook_df_ml_columns`**, **`notebook_task_feature_columns(1|2|4)`**, **`notebook_revenue_feature_columns`**, and **`pipelines/notebook_ml_training.py`** (``run_task1_tournament``, ``run_task2_binary_success``, ``run_task3_revenue_regression``, ``run_task4_satisfaction``). See **`pipelines/gold_ml_contract.py`** for leakage notes (e.g. ROI vs ``ROI_Tier_Enc``).

**Yes — Silver is the “clean” layer** (validated, typed, labeled). **Gold is the standard ML feature-engineering layer** aligned with `marketing-and-product-analysis.ipynb` (`df.drop(ID_COLS)`, `LabelEncoder`-style ordinals, engineered columns).

## Canonical ingest (Layer 1 → Silver → Gold driver)

| Source | Role |
|--------|------|
| **`synthetic_marketing_data_500k.csv`** (repo root) | **Default** CSV for gateway → Bronze → Silver (and notebook Gold). Use this for training-aligned outputs. |
| Set **`MARKETING_INCOMING_CSV`** | Absolute path to override (Databricks Volume, DBFS, or local). |

Smaller reference file (same 17-column schema): `marketing_and_product_performance.csv`.

## Files to use together

| Repo file | Role |
|-----------|------|
| **`synthetic_marketing_data_500k.csv`** | **Canonical** batch for medallion / ML training pipeline defaults. |
| `marketing_and_product_performance.csv` | Small reference sample (same schema). |
| **`marketing-and-product-analysis.ipynb`** | Order of operations: engineered features → `ROI_Tier` / `Success`; then `df_ml` encodings. Gold reproduces the **`df_ml`** side; Silver reproduces **typed data + labels**. |
| `databricks/pipelines/silver_transform.py` | Silver transforms only. |
| **`databricks/pipelines/gold_feature_engineering.py`** | **Gold / FE** transforms only. |
| **`databricks/pipelines/gold_ml_contract.py`** | **`gold_feature_columns`** (medallion-wide, includes ``threshold_*``) · **`notebook_*`** (strict **df_ml** parity) · **`GOLD_OUTPUT_COLUMNS`** / drift assert. |
| **`databricks/pipelines/notebook_ml_training.py`** | Notebook sklearn flow: ``train_test_split`` (0.2, seed 42), ``StandardScaler``, Task 1 ``StratifiedKFold`` CV, same model zoos + Task 3 regressors. |
| `databricks/pipelines/schema.py` | Columns, allow-lists, `ID_COLUMNS`, `EPS_NOTEBOOK`. |
| `databricks/sql/ddl_bronze_silver.sql` | DDL templates for Bronze, Quarantine, **Silver (clean)**, **Gold (ML features)**. |
| **`databricks/notebooks/Medallion_Marketing_Pipeline.ipynb`** | **Jupyter / Databricks** — same flow as `medallion_marketing_pipeline_driver.py` (L1 → Bronze → Silver → Gold). |
| **`databricks/notebooks/01_Bronze_Ingest.ipynb`** | Staged: gateway + Bronze only. |
| **`databricks/notebooks/02_Silver_Transform.ipynb`** | Staged: read Bronze Delta → Silver. |
| **`databricks/notebooks/03_Gold_Feature_Engineering.ipynb`** | Staged: read Silver → Gold. |
| **`databricks/notebooks/04_ML_Modeling_and_Evidence.ipynb`** | **ML** — same orchestration as `train_marketing_models.py` (Tasks 1–4 + optional learning curve / evaluation bundle). |
| `databricks/notebooks/generate_notebooks.py` | Regenerates the `.ipynb` files from templates (optional). |
| `databricks/notebooks/medallion_marketing_pipeline_driver.py` | Same as `.ipynb` end-to-end driver (`%run` / notebook source). **Not** named `Medallion_Marketing_Pipeline.py` — Databricks Repos forbid that basename next to the `.ipynb`. |
| **`train_marketing_models.py`** (repo root) | Pandas + sklearn: notebook-aligned **train/test**, baselines, 4 tasks, optional learning curve + JSON report. |
| `databricks/pipelines/notebook_df_ml_preparation.py` | Builds **``df_ml``** from raw 17-col CSV (same FE + targets + encoders as notebook). |

## Python path in Repos

```python
sys.path.insert(0, "/Workspace/Repos/<user>/<repo>/databricks")
from pipelines.gold_feature_engineering import transform_silver_to_gold, write_gold_delta
```

## Thresholds (Silver labels)

Same as notebook: ROI tertiles at 33rd / 67th; Success = revenue > 75th percentile and units > median — unless fixed widgets / governance JSON override.

## Offline training (notebook-aligned, pandas + sklearn)

From **repo root** (same ``df_ml`` construction, ``train_test_split`` / ``StandardScaler``, model zoo, and metrics as ``marketing-and-product-analysis.ipynb`` — see ``train_marketing_models.py`` and ``pipelines/notebook_ml_training.py``):

```bash
python train_marketing_models.py
python train_marketing_models.py --max-rows 50000
python train_marketing_models.py --learning-curve --output-json training_report.json
```

**Data location:** canonical ingest is on **Databricks** (Unity Catalog **Volume** or **DBFS**). Set cluster/job env **MARKETING_INCOMING_CSV** to that path, or use the **incoming_path** widget in the driver notebook. For offline ``train_marketing_models.py`` on your laptop, point **MARKETING_INCOMING_CSV** at an exported CSV (or keep a local copy of the canonical file — large CSVs are gitignored). Default ``--max-rows`` is **0** (read **entire** file). Holdout **classification_report** + **confusion_matrix** print automatically; use ``--skip-holdout-reports`` to omit.

## End-to-end test (local PySpark)

From repo root (requires JDK + `pip install pyspark`):

```bash
python databricks/tests/test_e2e_medallion_local.py
```

Chains: resolved ingest CSV (env **`MARKETING_INCOMING_CSV`** or optional local canonical file) → gateway → Bronze enrichment → Silver → Gold; asserts row-count consistency and Gold schema smoke checks. **Does not** write Delta (Databricks-only).

Optional fast smoke (subset): `MARKETING_E2E_MAX_ROWS=10000` limits rows after CSV read.

Override CSV path: **`MARKETING_INCOMING_CSV`** (same as pipeline driver; use a local export path when running PySpark outside Databricks).

Optional syntax-only check (no Spark):

```bash
python -m py_compile databricks/pipelines/*.py
```

