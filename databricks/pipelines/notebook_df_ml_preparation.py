"""
Build ``df_ml`` exactly as ``marketing-and-product-analysis.ipynb`` (pandas).

Steps: engineered 10 features (``eps=1e-6``) → ROI tertile ``ROI_Tier`` → ``Success`` →
drop ``ID_COLS`` → ``LabelEncoder`` on subscription / keywords / ROI tier → drop raw cats.

Output: same **24 columns** as ``gold_ml_contract.notebook_df_ml_columns()`` (order may differ;
column set is asserted).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from pipelines.gold_ml_contract import notebook_df_ml_columns
from pipelines.schema import EPS_NOTEBOOK, ID_COLUMNS, MARKETING_RAW_COLUMNS


def strip_column_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def assert_raw_marketing_schema(df: pd.DataFrame) -> None:
    missing = [c for c in MARKETING_RAW_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in MARKETING_RAW_COLUMNS]
    if missing or extra:
        raise ValueError(f"CSV schema mismatch. Missing={missing!r} Extra={extra!r}")


def build_df_ml_notebook(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Reproduce notebook Part 2 + Part 3 ``df_ml`` construction on a raw marketing CSV.

    Expects exactly ``MARKETING_RAW_COLUMNS`` (17 columns). Does **not** apply Layer 1 gateway;
    use pre-filtered CSV if you need gateway-only rows.
    """
    df = strip_column_names(df_raw)
    assert_raw_marketing_schema(df)

    for col in (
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
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Subscription_Tier"] = df["Subscription_Tier"].astype(str).str.strip()
    df["Common_Keywords"] = df["Common_Keywords"].astype(str).str.strip()
    df = df.dropna(
        subset=[
            "ROI",
            "Revenue_Generated",
            "Units_Sold",
            "Clicks",
            "Budget",
            "Bundle_Price",
            "Conversions",
        ]
    )
    if len(df) == 0:
        raise ValueError("No rows left after dropping NA in core numeric columns.")

    eps = EPS_NOTEBOOK
    df["conversion_rate"] = df["Conversions"] / (df["Clicks"] + eps)
    df["cost_per_conv"] = df["Budget"] / (df["Conversions"] + eps)
    df["clicks_per_budget"] = df["Clicks"] / (df["Budget"] + eps) * 1000
    df["rev_per_unit"] = df["Revenue_Generated"] / (df["Units_Sold"] + eps)
    df["bundle_efficiency"] = df["Revenue_Generated"] / (df["Bundle_Price"] + eps)
    df["log_budget"] = np.log1p(df["Budget"])
    df["log_clicks"] = np.log1p(df["Clicks"])
    df["campaign_scale"] = df["log_budget"] * df["log_clicks"]
    df["discount_volume"] = df["Discount_Level"] * df["Units_Sold"]
    df["sub_engagement"] = df["Subscription_Length"] * np.log1p(df["Units_Sold"])

    q33, q67 = df["ROI"].quantile([0.33, 0.67])
    df["ROI_Tier"] = pd.cut(
        df["ROI"],
        bins=[-np.inf, q33, q67, np.inf],
        labels=["Low", "Medium", "High"],
    )

    rev_q75 = df["Revenue_Generated"].quantile(0.75)
    units_med = df["Units_Sold"].median()
    df["Success"] = (
        (df["Revenue_Generated"] > rev_q75) & (df["Units_Sold"] > units_med)
    ).astype(int)

    id_list = [c for c in ID_COLUMNS if c in df.columns]
    df_ml = df.drop(columns=id_list).copy()

    le_tier = LabelEncoder()
    le_kw = LabelEncoder()
    df_ml["Subscription_Tier_Enc"] = le_tier.fit_transform(df_ml["Subscription_Tier"].astype(str))
    df_ml["Common_Keywords_Enc"] = le_kw.fit_transform(df_ml["Common_Keywords"].astype(str))
    df_ml = df_ml.drop(columns=["Subscription_Tier", "Common_Keywords"])

    le_roi = LabelEncoder()
    df_ml["ROI_Tier_Enc"] = le_roi.fit_transform(df_ml["ROI_Tier"].astype(str))
    df_ml = df_ml.drop(columns=["ROI_Tier"])

    expected = frozenset(notebook_df_ml_columns())
    actual = frozenset(df_ml.columns)
    if actual != expected:
        raise ValueError(
            "df_ml column set mismatch vs notebook contract. "
            f"missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
        )

    return df_ml


def load_raw_marketing_csv(path: str, *, nrows: int | None = None) -> pd.DataFrame:
    """Load CSV with optional row cap (for large synthetic files)."""
    return pd.read_csv(path, nrows=nrows)
