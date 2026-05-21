"""Data loading and preparation for segmentation.

Turns a messy CSV/JSON of users or survey respondents into a clean numeric
matrix that a clustering algorithm can consume. Fully offline, deterministic,
no API calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .models import FeatureType

# Columns that look like identifiers and should never drive segmentation.
_ID_HINTS = ("id", "uuid", "guid", "respondent", "user_id", "userid", "email", "name", "timestamp", "date")


def load_data(path: str | Path) -> pd.DataFrame:
    """Load a CSV or JSON file into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such data file: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in (".json", ".jsonl"):
        return pd.read_json(path, lines=suffix == ".jsonl")
    raise ValueError(f"Unsupported file type '{suffix}'. Use .csv, .tsv, .json or .jsonl.")


def _looks_like_id(col: str, series: pd.Series, n_rows: int) -> bool:
    name = col.lower()
    if any(h in name for h in _ID_HINTS):
        return True
    # Free-text / near-unique object columns are not useful features.
    if series.dtype == object and series.nunique(dropna=True) > max(0.9 * n_rows, 30):
        return True
    return False


def infer_feature_types(
    df: pd.DataFrame,
    drop_columns: Optional[list[str]] = None,
    max_categories: int = 20,
) -> dict[str, FeatureType]:
    """Decide, per column, whether to treat it as numeric or categorical.

    Drops columns that look like identifiers, free text, or constants. Numeric
    columns with very few distinct values (e.g. a 1-5 Likert item) are kept
    numeric so ordering is respected.
    """
    drop = {c.lower() for c in (drop_columns or [])}
    n_rows = len(df)
    types: dict[str, FeatureType] = {}

    for col in df.columns:
        series = df[col]
        if col.lower() in drop:
            continue
        if series.nunique(dropna=True) <= 1:
            continue  # constant column carries no segmentation signal
        if _looks_like_id(col, series, n_rows):
            continue
        if pd.api.types.is_numeric_dtype(series):
            types[col] = FeatureType.NUMERIC
        else:
            if series.nunique(dropna=True) <= max_categories:
                types[col] = FeatureType.CATEGORICAL
            # otherwise: too high cardinality to be a clean categorical feature
    if not types:
        raise ValueError(
            "No usable features found. Provide numeric columns or low-cardinality "
            "categorical columns (try --include to force specific columns)."
        )
    return types


def build_matrix(
    df: pd.DataFrame,
    feature_types: dict[str, FeatureType],
) -> tuple[np.ndarray, list[str]]:
    """Build a standardised numeric matrix for clustering.

    Numeric columns are median-imputed then z-scored. Categorical columns are
    mode-imputed then one-hot encoded (each dummy scaled to unit variance so it
    does not dominate distance purely by having many levels). Returns the matrix
    and the list of expanded design-matrix column names.
    """
    blocks: list[np.ndarray] = []
    names: list[str] = []

    for col, ftype in feature_types.items():
        series = df[col]
        if ftype == FeatureType.NUMERIC:
            vals = pd.to_numeric(series, errors="coerce").astype(float)
            vals = vals.fillna(vals.median())
            std = vals.std(ddof=0)
            z = (vals - vals.mean()) / std if std > 0 else vals * 0.0
            blocks.append(z.to_numpy().reshape(-1, 1))
            names.append(col)
        else:
            filled = series.astype("object").where(series.notna(), other="(missing)")
            mode = filled.mode()
            if len(mode):
                filled = filled.where(filled != "(missing)", other=mode.iloc[0])
            dummies = pd.get_dummies(filled, prefix=col, prefix_sep="=", dtype=float)
            for dcol in dummies.columns:
                v = dummies[dcol]
                std = v.std(ddof=0)
                z = (v - v.mean()) / std if std > 0 else v * 0.0
                blocks.append(z.to_numpy().reshape(-1, 1))
                names.append(dcol)

    matrix = np.hstack(blocks) if blocks else np.empty((len(df), 0))
    return matrix, names
