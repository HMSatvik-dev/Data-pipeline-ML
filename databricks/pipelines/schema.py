"""
Canonical marketing dataset schema aligned with:
- Repo root (canonical batch): **synthetic_marketing_data_500k.csv** (17 columns; same schema as ``marketing_and_product_performance.csv``).
- Feature engineering (ratios, encodings): marketing-and-product-analysis.ipynb → implemented in **Gold**
- Silver: cleaned types + ROI_Tier / Success only

Use these constants in Layer 1 / Bronze / Silver / Gold — do not invent columns.
"""

from __future__ import annotations

# Exact column order as in source CSV header
MARKETING_RAW_COLUMNS: tuple[str, ...] = (
    "Campaign_ID",
    "Product_ID",
    "Budget",
    "Clicks",
    "Conversions",
    "Revenue_Generated",
    "ROI",
    "Customer_ID",
    "Subscription_Tier",
    "Subscription_Length",
    "Flash_Sale_ID",
    "Discount_Level",
    "Units_Sold",
    "Bundle_ID",
    "Bundle_Price",
    "Customer_Satisfaction_Post_Refund",
    "Common_Keywords",
)

# Observed in source data (10k sample) — Layer 1 categorical allow-lists
ALLOWED_SUBSCRIPTION_TIERS: frozenset[str] = frozenset({"Basic", "Premium", "Standard"})
ALLOWED_COMMON_KEYWORDS: frozenset[str] = frozenset(
    {"Affordable", "Durable", "Innovative", "Stylish"}
)

# Notebook uses eps = 1e-6 for engineered features
EPS_NOTEBOOK: float = 1e-6

# ID column patterns (notebook drops these for some ML tasks; still validated at gateway)
ID_COLUMNS: tuple[str, ...] = (
    "Campaign_ID",
    "Product_ID",
    "Customer_ID",
    "Flash_Sale_ID",
    "Bundle_ID",
)
