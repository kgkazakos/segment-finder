"""Core data structures for segment-finder.

Everything here is plain-Python (dataclasses + enums) so the models layer has
zero heavy dependencies and can be imported anywhere, including in CI without
numpy/pandas/sklearn loaded.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class FeatureType(str, Enum):
    """How a column is treated during segmentation."""

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"


@dataclass
class FeatureProfile:
    """How a single feature behaves inside one segment versus the whole dataset.

    `importance` is a unitless distinctiveness signal: for numeric features it is
    the absolute standardised mean difference (segment mean minus overall mean,
    divided by the overall standard deviation); for categorical features it is the
    absolute log-lift of the segment's dominant category. It is a *probe signal*
    for ranking what makes a segment different, not a statistical test result.
    """

    name: str
    feature_type: FeatureType
    segment_value: Any
    overall_value: Any
    direction: str = "flat"  # "higher" | "lower" | "flat" | "over-indexed"
    importance: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["feature_type"] = self.feature_type.value
        return d


@dataclass
class LLMProfile:
    """LLM-generated, human-readable narrative for a segment.

    These fields are a rehearsal-stage interpretation aid. They are hypotheses an
    analyst can react to, never validated descriptions of real people.
    """

    name: str
    summary: str
    characteristics: list[str] = field(default_factory=list)
    likely_needs: list[str] = field(default_factory=list)
    recommended_actions: list[str] = field(default_factory=list)
    backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Segment:
    """One discovered segment and its rule-based characterisation."""

    id: int
    label: str
    size: int
    share: float
    distinctive_features: list[FeatureProfile] = field(default_factory=list)
    all_features: list[FeatureProfile] = field(default_factory=list)
    llm_profile: Optional[LLMProfile] = None

    @property
    def share_pct(self) -> float:
        return round(self.share * 100, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "size": self.size,
            "share": round(self.share, 4),
            "share_pct": self.share_pct,
            "distinctive_features": [f.to_dict() for f in self.distinctive_features],
            "all_features": [f.to_dict() for f in self.all_features],
            "llm_profile": self.llm_profile.to_dict() if self.llm_profile else None,
        }


@dataclass
class SegmentationResult:
    """The full output of a segmentation run."""

    segments: list[Segment]
    n_segments: int
    algorithm: str
    feature_names: list[str]
    total_records: int
    silhouette: Optional[float] = None
    k_was_auto: bool = False
    k_candidates: dict[int, float] = field(default_factory=dict)
    llm_backend: Optional[str] = None
    notes: list[str] = field(default_factory=list)

    @property
    def quality_band(self) -> str:
        """A plain-language read on cluster separation. A signal, not a verdict."""
        if self.silhouette is None:
            return "unknown"
        s = self.silhouette
        if s >= 0.5:
            return "well separated"
        if s >= 0.35:
            return "moderately separated"
        if s >= 0.2:
            return "weakly separated"
        return "overlapping"

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_segments": self.n_segments,
            "algorithm": self.algorithm,
            "feature_names": self.feature_names,
            "total_records": self.total_records,
            "silhouette": round(self.silhouette, 4) if self.silhouette is not None else None,
            "quality_band": self.quality_band,
            "k_was_auto": self.k_was_auto,
            "k_candidates": {int(k): round(v, 4) for k, v in self.k_candidates.items()},
            "llm_backend": self.llm_backend,
            "notes": self.notes,
            "segments": [s.to_dict() for s in self.segments],
        }
