-- Unity Catalog DDL templates (adjust catalog/schema).
-- Run once per environment after creating catalog/schema.

CREATE TABLE IF NOT EXISTS main.marketing_synth.bronze_marketing_raw (
  Campaign_ID STRING,
  Product_ID STRING,
  Budget DOUBLE,
  Clicks BIGINT,
  Conversions BIGINT,
  Revenue_Generated DOUBLE,
  ROI DOUBLE,
  Customer_ID STRING,
  Subscription_Tier STRING,
  Subscription_Length BIGINT,
  Flash_Sale_ID STRING,
  Discount_Level BIGINT,
  Units_Sold BIGINT,
  Bundle_ID STRING,
  Bundle_Price DOUBLE,
  Customer_Satisfaction_Post_Refund BIGINT,
  Common_Keywords STRING,
  gateway_eval_ts TIMESTAMP,
  ingest_ready_flag BOOLEAN,
  ingest_batch_ts TIMESTAMP,
  source_path STRING,
  pipeline_run_id STRING
)
USING DELTA
TBLPROPERTIES ('delta.feature.allowColumnDefaults' = 'supported');

-- Quarantine
CREATE TABLE IF NOT EXISTS main.marketing_synth.dq_marketing_invalid (
  Campaign_ID STRING,
  Product_ID STRING,
  Budget STRING,
  Clicks STRING,
  Conversions STRING,
  Revenue_Generated STRING,
  ROI STRING,
  Customer_ID STRING,
  Subscription_Tier STRING,
  Subscription_Length STRING,
  Flash_Sale_ID STRING,
  Discount_Level STRING,
  Units_Sold STRING,
  Bundle_ID STRING,
  Bundle_Price STRING,
  Customer_Satisfaction_Post_Refund STRING,
  Common_Keywords STRING,
  gateway_eval_ts TIMESTAMP,
  dq_violations STRING,
  ingest_ready_flag BOOLEAN
)
USING DELTA;

-- Silver: cleaned / typed / conformed + business labels (no engineered ratios — those are Gold)
CREATE TABLE IF NOT EXISTS main.marketing_synth.silver_marketing_clean (
  Campaign_ID STRING,
  Product_ID STRING,
  Budget DOUBLE,
  Clicks BIGINT,
  Conversions BIGINT,
  Revenue_Generated DOUBLE,
  ROI DOUBLE,
  Customer_ID STRING,
  Subscription_Tier STRING,
  Subscription_Length BIGINT,
  Flash_Sale_ID STRING,
  Discount_Level BIGINT,
  Units_Sold BIGINT,
  Bundle_ID STRING,
  Bundle_Price DOUBLE,
  Customer_Satisfaction_Post_Refund BIGINT,
  Common_Keywords STRING,
  ROI_Tier STRING,
  Success TINYINT,
  threshold_roi_q33 DOUBLE,
  threshold_roi_q67 DOUBLE,
  threshold_revenue_q75 DOUBLE,
  threshold_units_median DOUBLE,
  gateway_eval_ts TIMESTAMP,
  ingest_ready_flag BOOLEAN,
  ingest_batch_ts TIMESTAMP,
  source_path STRING,
  pipeline_run_id STRING,
  silver_processed_ts TIMESTAMP
)
USING DELTA;

-- Gold: notebook-aligned ML features (engineered + LabelEncoder-style columns; IDs and raw cats dropped)
CREATE TABLE IF NOT EXISTS main.marketing_synth.gold_marketing_ml_features (
  Budget DOUBLE,
  Clicks BIGINT,
  Conversions BIGINT,
  Revenue_Generated DOUBLE,
  ROI DOUBLE,
  Subscription_Length BIGINT,
  Discount_Level BIGINT,
  Units_Sold BIGINT,
  Bundle_Price DOUBLE,
  Customer_Satisfaction_Post_Refund BIGINT,
  conversion_rate DOUBLE,
  cost_per_conv DOUBLE,
  clicks_per_budget DOUBLE,
  rev_per_unit DOUBLE,
  bundle_efficiency DOUBLE,
  log_budget DOUBLE,
  log_clicks DOUBLE,
  campaign_scale DOUBLE,
  discount_volume DOUBLE,
  sub_engagement DOUBLE,
  Success TINYINT,
  threshold_roi_q33 DOUBLE,
  threshold_roi_q67 DOUBLE,
  threshold_revenue_q75 DOUBLE,
  threshold_units_median DOUBLE,
  Subscription_Tier_Enc BIGINT,
  Common_Keywords_Enc BIGINT,
  ROI_Tier_Enc BIGINT,
  gateway_eval_ts TIMESTAMP,
  ingest_ready_flag BOOLEAN,
  ingest_batch_ts TIMESTAMP,
  source_path STRING,
  pipeline_run_id STRING,
  silver_processed_ts TIMESTAMP,
  gold_feature_engineering_ts TIMESTAMP
)
USING DELTA;
