"""Notebook parity: ``gold_ml_contract`` column bundles match ``marketing-and-product-analysis.ipynb``."""

from __future__ import annotations

import sys
from pathlib import Path


def _setup_path() -> None:
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "databricks"))


def test_notebook_df_ml_is_24_columns() -> None:
    _setup_path()
    from pipelines.gold_ml_contract import notebook_df_ml_columns

    assert len(notebook_df_ml_columns()) == 24


def test_notebook_task_feature_counts() -> None:
    _setup_path()
    from pipelines.gold_ml_contract import notebook_task_feature_columns

    assert len(notebook_task_feature_columns(1)) == 18
    assert len(notebook_task_feature_columns(2)) == 18
    assert len(notebook_task_feature_columns(4)) == 21


def test_notebook_revenue_aug_feats_count() -> None:
    _setup_path()
    from pipelines.gold_ml_contract import notebook_revenue_feature_columns

    assert len(notebook_revenue_feature_columns("base")) == 3
    assert len(notebook_revenue_feature_columns("full")) == 10
    assert len(notebook_revenue_feature_columns("aug")) == 18


if __name__ == "__main__":
    test_notebook_df_ml_is_24_columns()
    test_notebook_task_feature_counts()
    test_notebook_revenue_aug_feats_count()
    print("notebook_ml_contract tests: OK")
