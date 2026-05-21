"""segment-finder — automated behavioural segmentation with LLM-generated profiles.

Part of the CPR Orbital Series by Kostas Kazakos.
"""

from __future__ import annotations

from .models import (
    FeatureProfile,
    FeatureType,
    LLMProfile,
    Segment,
    SegmentationResult,
)
from .profiling import profile_segments
from .segmentation import find_segments

__version__ = "0.1.0"

__all__ = [
    "FeatureProfile",
    "FeatureType",
    "LLMProfile",
    "Segment",
    "SegmentationResult",
    "find_segments",
    "profile_segments",
    "__version__",
]
