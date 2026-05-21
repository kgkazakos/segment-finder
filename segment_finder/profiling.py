"""Rule-based characterisation of segments.

Given cluster assignments, work out what makes each segment distinct: which
numeric features run high or low, which categories over-index, and a short
auto-generated label. This is what feeds both the terminal output and the LLM
enrichment prompt. No API calls here.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .models import FeatureProfile, FeatureType, Segment

# Standardised mean difference above which a numeric feature is "distinctive".
_NUMERIC_THRESHOLD = 0.4
# Log-lift above which a category is treated as over-indexing.
_CATEGORICAL_THRESHOLD = 0.4


def _numeric_profile(col: str, seg_vals: pd.Series, all_vals: pd.Series) -> FeatureProfile:
    overall_mean = float(all_vals.mean())
    overall_std = float(all_vals.std(ddof=0)) or 1.0
    seg_mean = float(seg_vals.mean())
    smd = (seg_mean - overall_mean) / overall_std
    direction = "higher" if smd > 0 else "lower" if smd < 0 else "flat"
    detail = f"{seg_mean:.2f} vs {overall_mean:.2f} overall"
    return FeatureProfile(
        name=col,
        feature_type=FeatureType.NUMERIC,
        segment_value=round(seg_mean, 3),
        overall_value=round(overall_mean, 3),
        direction=direction,
        importance=abs(smd),
        detail=detail,
    )


def _categorical_profile(col: str, seg_vals: pd.Series, all_vals: pd.Series) -> FeatureProfile:
    seg_counts = seg_vals.value_counts(normalize=True, dropna=True)
    all_counts = all_vals.value_counts(normalize=True, dropna=True)
    if seg_counts.empty:
        return FeatureProfile(
            name=col, feature_type=FeatureType.CATEGORICAL,
            segment_value="(none)", overall_value="(none)", direction="flat",
        )
    top_cat = seg_counts.index[0]
    seg_share = float(seg_counts.iloc[0])
    base_share = float(all_counts.get(top_cat, 1e-6)) or 1e-6
    lift = math.log(seg_share / base_share) if base_share > 0 else 0.0
    direction = "over-indexed" if lift > 0 else "under-indexed" if lift < 0 else "flat"
    detail = f"'{top_cat}' {seg_share * 100:.0f}% (base {base_share * 100:.0f}%)"
    return FeatureProfile(
        name=col,
        feature_type=FeatureType.CATEGORICAL,
        segment_value=str(top_cat),
        overall_value=f"{seg_share * 100:.0f}% vs {base_share * 100:.0f}%",
        direction=direction,
        importance=abs(lift),
        detail=detail,
    )


def _auto_label(distinctive: list[FeatureProfile]) -> str:
    """Build a short, readable label from the top distinctive features."""
    if not distinctive:
        return "Mixed / undifferentiated"
    parts: list[str] = []
    for fp in distinctive[:2]:
        if fp.feature_type == FeatureType.NUMERIC:
            word = "high" if fp.direction == "higher" else "low"
            parts.append(f"{word} {fp.name}")
        else:
            parts.append(f"{fp.name}: {fp.segment_value}")
    return " · ".join(parts)


def profile_segments(
    df: pd.DataFrame,
    labels: np.ndarray,
    feature_types: dict[str, FeatureType],
) -> list[Segment]:
    """Characterise every segment defined by `labels`."""
    total = len(df)
    segments: list[Segment] = []

    for raw_id in sorted(set(labels.tolist())):
        mask = labels == raw_id
        seg_df = df[mask]
        size = int(mask.sum())

        all_profiles: list[FeatureProfile] = []
        for col, ftype in feature_types.items():
            if ftype == FeatureType.NUMERIC:
                seg_vals = pd.to_numeric(seg_df[col], errors="coerce").dropna()
                all_vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if seg_vals.empty or all_vals.empty:
                    continue
                all_profiles.append(_numeric_profile(col, seg_vals, all_vals))
            else:
                all_profiles.append(_categorical_profile(col, seg_df[col], df[col]))

        all_profiles.sort(key=lambda fp: fp.importance, reverse=True)
        threshold = lambda fp: (  # noqa: E731 - small inline helper
            fp.importance >= _NUMERIC_THRESHOLD
            if fp.feature_type == FeatureType.NUMERIC
            else fp.importance >= _CATEGORICAL_THRESHOLD
        )
        distinctive = [fp for fp in all_profiles if threshold(fp)][:5]
        if not distinctive:
            distinctive = all_profiles[:3]

        segments.append(
            Segment(
                id=int(raw_id),
                label=_auto_label(distinctive),
                size=size,
                share=size / total if total else 0.0,
                distinctive_features=distinctive,
                all_features=all_profiles,
            )
        )

    # Re-id segments largest-first so "Segment 1" is the biggest group.
    segments.sort(key=lambda s: s.size, reverse=True)
    for new_id, seg in enumerate(segments, start=1):
        seg.id = new_id
    return segments
