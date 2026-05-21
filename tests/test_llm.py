"""LLM-layer tests that never touch a network or require dspy.

The enrichment function accepts an injected `generator`, so we exercise the full
profile-attachment path with a fake. The graceful-degradation path is covered by
letting the default DSPy path fail (dspy absent in CI) and asserting no crash.
"""

from segment_finder.llm import (
    BACKEND_MODELS,
    enrich_segments,
    resolve_backend,
)
from segment_finder.models import (
    FeatureProfile,
    FeatureType,
    Segment,
    SegmentationResult,
)


def _result():
    fp = FeatureProfile("weekly_active_days", FeatureType.NUMERIC, 6.0, 3.0, "higher", 1.2, "6.0 vs 3.0")
    seg = Segment(id=1, label="high activity", size=70, share=0.35,
                  distinctive_features=[fp], all_features=[fp])
    return SegmentationResult([seg], 1, "kmeans", ["weekly_active_days"], 70, silhouette=0.5)


def _fake_generator(brief: str) -> dict:
    assert "Segment size" in brief
    return {
        "name": "Power Users",
        "summary": "Highly engaged cohort.",
        "characteristics": "- logs in daily\n- explores advanced features",
        "likely_needs": "- power tooling\n- keyboard shortcuts",
        "recommended_actions": "- run depth interviews\n- test pro features",
    }


def test_resolve_backend_alias():
    assert resolve_backend("claude") == BACKEND_MODELS["claude"]
    assert resolve_backend("gemini") == BACKEND_MODELS["gemini"]
    assert resolve_backend("gpt") == BACKEND_MODELS["gpt"]


def test_resolve_backend_passthrough():
    assert resolve_backend("openai/some-future-model") == "openai/some-future-model"


def test_enrich_with_injected_generator():
    result = enrich_segments(_result(), backend="claude", generator=_fake_generator)
    seg = result.segments[0]
    assert seg.llm_profile is not None
    assert seg.llm_profile.name == "Power Users"
    assert seg.llm_profile.characteristics == ["logs in daily", "explores advanced features"]
    assert len(seg.llm_profile.likely_needs) == 2
    assert result.llm_backend == BACKEND_MODELS["claude"]


def test_enrich_records_backend_in_profile():
    result = enrich_segments(_result(), backend="gpt", generator=_fake_generator)
    assert result.segments[0].llm_profile.backend == BACKEND_MODELS["gpt"]


def test_enrich_graceful_when_generator_raises_on_build():
    # No dspy installed in CI -> _default_generator raises -> enrichment skipped, no crash.
    result = enrich_segments(_result(), backend="claude")
    seg = result.segments[0]
    if seg.llm_profile is None:
        assert result.llm_backend is None
        assert any("skipped" in n.lower() for n in result.notes)


def test_enrich_handles_per_segment_failure():
    def boom(_brief: str) -> dict:
        raise RuntimeError("provider down")

    result = enrich_segments(_result(), backend="claude", generator=boom)
    assert result.segments[0].llm_profile is None
    assert result.llm_backend is None
