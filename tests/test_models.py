from segment_finder.models import (
    FeatureProfile,
    FeatureType,
    LLMProfile,
    Segment,
    SegmentationResult,
)


def _seg():
    fp = FeatureProfile(
        name="weekly_active_days",
        feature_type=FeatureType.NUMERIC,
        segment_value=6.0,
        overall_value=3.0,
        direction="higher",
        importance=1.2,
        detail="6.00 vs 3.00 overall",
    )
    return Segment(id=1, label="high weekly_active_days", size=70, share=0.35,
                   distinctive_features=[fp], all_features=[fp])


def test_segment_share_pct():
    assert _seg().share_pct == 35.0


def test_segment_to_dict_serialises_enum():
    d = _seg().to_dict()
    assert d["distinctive_features"][0]["feature_type"] == "numeric"
    assert d["llm_profile"] is None


def test_llm_profile_attaches():
    seg = _seg()
    seg.llm_profile = LLMProfile(name="Power users", summary="x", backend="anthropic/claude-opus-4-7")
    d = seg.to_dict()
    assert d["llm_profile"]["name"] == "Power users"
    assert d["llm_profile"]["backend"].startswith("anthropic/")


def test_quality_band_thresholds():
    assert SegmentationResult([], 0, "kmeans", [], 0, silhouette=0.6).quality_band == "well separated"
    assert SegmentationResult([], 0, "kmeans", [], 0, silhouette=0.4).quality_band == "moderately separated"
    assert SegmentationResult([], 0, "kmeans", [], 0, silhouette=0.25).quality_band == "weakly separated"
    assert SegmentationResult([], 0, "kmeans", [], 0, silhouette=0.1).quality_band == "overlapping"
    assert SegmentationResult([], 0, "kmeans", [], 0, silhouette=None).quality_band == "unknown"


def test_result_to_dict_rounds_silhouette():
    res = SegmentationResult([_seg()], 1, "kmeans", ["weekly_active_days"], 70, silhouette=0.512345)
    d = res.to_dict()
    assert d["silhouette"] == 0.5123
    assert d["segments"][0]["size"] == 70
