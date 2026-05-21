"""Core segmentation: clustering plus automatic cluster-count selection.

Rule-based, deterministic (fixed random_state), and fully offline. K-means on a
standardised matrix is the default; if the caller does not fix the number of
segments we sweep a small range and pick the count with the strongest silhouette.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .models import SegmentationResult
from .preprocessing import build_matrix, infer_feature_types
from .profiling import profile_segments

_RANDOM_STATE = 42


def _fit_kmeans(matrix: np.ndarray, k: int) -> np.ndarray:
    km = KMeans(n_clusters=k, random_state=_RANDOM_STATE, n_init=10)
    return km.fit_predict(matrix)


def _select_k(matrix: np.ndarray, k_min: int, k_max: int) -> tuple[int, dict[int, float]]:
    """Sweep k and pick the value with the best silhouette score."""
    n = matrix.shape[0]
    k_max = min(k_max, n - 1)
    scores: dict[int, float] = {}
    for k in range(k_min, k_max + 1):
        labels = _fit_kmeans(matrix, k)
        if len(set(labels)) < 2:
            continue
        scores[k] = float(silhouette_score(matrix, labels))
    if not scores:
        return min(k_min, max(2, n - 1)), scores
    best_k = max(scores, key=scores.get)
    return best_k, scores


def find_segments(
    df,
    n_clusters: Optional[int] = None,
    include: Optional[list[str]] = None,
    drop_columns: Optional[list[str]] = None,
    k_min: int = 2,
    k_max: int = 8,
    max_categories: int = 20,
) -> SegmentationResult:
    """Discover behavioural segments in a DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Usage and/or survey data, one row per user/respondent.
    n_clusters : int, optional
        Fix the number of segments. If omitted, it is chosen automatically.
    include : list[str], optional
        If given, restrict segmentation to exactly these columns.
    drop_columns : list[str], optional
        Columns to exclude (on top of the automatic ID/free-text drops).
    """
    if include:
        keep = [c for c in df.columns if c in set(include)]
        if not keep:
            raise ValueError(f"None of the --include columns are present: {include}")
        work = df[keep]
        feature_types = infer_feature_types(work, max_categories=max_categories)
    else:
        feature_types = infer_feature_types(df, drop_columns=drop_columns, max_categories=max_categories)
        work = df

    matrix, design_names = build_matrix(work, feature_types)
    n = matrix.shape[0]
    notes: list[str] = []

    if n < 4:
        raise ValueError(f"Need at least 4 records to segment; got {n}.")

    k_was_auto = n_clusters is None
    k_candidates: dict[int, float] = {}
    if k_was_auto:
        n_clusters, k_candidates = _select_k(matrix, k_min, min(k_max, n - 1))
        notes.append(f"Cluster count chosen automatically from k={k_min}..{min(k_max, n - 1)} by silhouette.")
    else:
        n_clusters = max(2, min(int(n_clusters), n - 1))

    labels = _fit_kmeans(matrix, n_clusters)
    unique = sorted(set(labels))
    sil = float(silhouette_score(matrix, labels)) if len(unique) > 1 else None
    if k_was_auto:
        k_candidates[n_clusters] = sil if sil is not None else k_candidates.get(n_clusters, 0.0)

    segments = profile_segments(work, np.asarray(labels), feature_types)

    return SegmentationResult(
        segments=segments,
        n_segments=len(segments),
        algorithm="kmeans (standardised features)",
        feature_names=list(feature_types.keys()),
        total_records=n,
        silhouette=sil,
        k_was_auto=k_was_auto,
        k_candidates=k_candidates,
        llm_backend=None,
        notes=notes,
    )
