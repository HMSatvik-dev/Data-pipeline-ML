"""
Databricks pipeline configuration.

**Primary data location:** your dataset on Databricks (Unity Catalog **Volume**, **DBFS**, or
any path Spark ``read.csv`` accepts). Set **MARKETING_INCOMING_CSV** to that path, or pass the
same string in the driver notebook **incoming_path** widget.

Optional local dev: if ``MARKETING_INCOMING_CSV`` is unset and
``synthetic_marketing_data_500k.csv`` exists at repo root (same 17-column schema), that file is
used — do **not** commit large CSVs; keep them in Databricks only (see repo ``.gitignore``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

CANONICAL_SYNTHETIC_CSV = "synthetic_marketing_data_500k.csv"
MARKETING_INCOMING_CSV_ENV = "MARKETING_INCOMING_CSV"


def _repo_root_from_file() -> Path:
    """databricks/config/pipeline_config.py → repo root (parents[2])."""
    return Path(__file__).resolve().parents[2]


def find_repo_root_with_package(start: Path | None = None) -> Path | None:
    """Walk parents from *start* for a directory that contains ``databricks/pipelines``."""
    cur = (start or Path.cwd()).resolve()
    for p in [cur, *cur.parents]:
        if (p / "databricks" / "pipelines").is_dir():
            return p
    return None


def marketing_incoming_path_for_widget_default() -> str:
    """
    Default string for ``incoming_path`` widgets (Databricks or local).

    Order: **MARKETING_INCOMING_CSV** → optional local ``CANONICAL_SYNTHETIC_CSV`` at repo root
    → empty string (set widget to your Volume/DBFS path).
    """
    env = os.environ.get(MARKETING_INCOMING_CSV_ENV, "").strip()
    if env:
        return env
    discovered = find_repo_root_with_package()
    pkg_repo = _repo_root_from_file()
    for base in (discovered, pkg_repo):
        if base is None:
            continue
        candidate = base / CANONICAL_SYNTHETIC_CSV
        if candidate.is_file():
            return str(candidate.resolve())
    return ""


def resolve_marketing_incoming_csv_path() -> Path:
    """
    Resolved path for Spark ``csv()`` or pandas reads.

    Order: **MARKETING_INCOMING_CSV** (required if no local canonical file) → optional local
    canonical CSV under repo root discovered from cwd or next to this package.

    Raises:
        FileNotFoundError: If no env path and no local ``CANONICAL_SYNTHETIC_CSV`` file exists.
    """
    env = os.environ.get(MARKETING_INCOMING_CSV_ENV, "").strip()
    if env:
        return Path(env).expanduser().resolve()

    discovered = find_repo_root_with_package()
    pkg_repo = _repo_root_from_file()
    for base in (discovered, pkg_repo):
        if base is None:
            continue
        candidate = base / CANONICAL_SYNTHETIC_CSV
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "No marketing ingest file: set environment variable MARKETING_INCOMING_CSV to your "
        "Databricks path (Volume or DBFS), e.g. "
        "/Volumes/main/marketing_synth/landing/synthetic_marketing_data_500k.csv "
        f"— or place {CANONICAL_SYNTHETIC_CSV} at repo root for local-only runs."
    )


def resolve_marketing_incoming_csv_string() -> str:
    """String path for Spark ``csv()`` and notebook widgets (may be empty — set widget on cluster)."""
    return marketing_incoming_path_for_widget_default()


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


@dataclass(frozen=True)
class PipelineTables:
    """Delta table names (full three-part names recommended in UC)."""

    catalog: str = _env("PIPELINE_CATALOG", "main")
    schema: str = _env("PIPELINE_SCHEMA", "marketing_synth")

    @property
    def bronze_marketing_raw(self) -> str:
        return f"`{self.catalog}`.`{self.schema}`.`bronze_marketing_raw`"

    @property
    def silver_marketing_ml_ready(self) -> str:
        return f"`{self.catalog}`.`{self.schema}`.`silver_marketing_ml_ready`"

    @property
    def quarantine_invalid(self) -> str:
        return f"`{self.catalog}`.`{self.schema}`.`dq_marketing_invalid`"


@dataclass(frozen=True)
class VolumePaths:
    """
    Incoming batch paths (Volumes recommended for multi-file drops).

    Override with **MARKETING_INCOMING_CSV** or the **incoming_path** widget in the driver notebook.
    """

    incoming_csv_glob: str = _env(
        "MARKETING_INCOMING_GLOB",
        "/Volumes/main/marketing_synth/landing/incoming/*.csv",
    )


DEFAULT_TABLES = PipelineTables()
DEFAULT_PATHS = VolumePaths()
