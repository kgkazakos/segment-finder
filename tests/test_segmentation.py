import pandas as pd
import pytest

from segment_finder.preprocessing import load_data
from segment_finder.segmentation import find_segments

FIX = "tests/fixtures/sample_users.csv"


def test_find_segments_fixed_k():
    df = load_data(FIX)
    result = find_segments(df, n_clusters=2)
    assert result.n_segments == 2
    assert result.total_records == 24
    assert not result.k_was_auto
    assert sum(s.size for s in result.segments) == 24


def test_find_segments_auto_k():
    df = load_data(FIX)
    result = find_segments(df)
    assert result.k_was_auto
    assert 2 <= result.n_segments <= 8
    assert result.k_candidates  # silhouette sweep recorded


def test_segments_sorted_largest_first():
    df = load_data(FIX)
    result = find_segments(df, n_clusters=3)
    sizes = [s.size for s in result.segments]
    assert sizes == sorted(sizes, reverse=True)
    assert [s.id for s in result.segments] == [1, 2, 3]


def test_distinctive_features_present():
    df = load_data(FIX)
    result = find_segments(df, n_clusters=2)
    for seg in result.segments:
        assert seg.distinctive_features
        assert seg.label


def test_include_restricts_features():
    df = load_data(FIX)
    result = find_segments(df, include=["weekly_active_days", "nps"], n_clusters=2)
    assert set(result.feature_names) == {"weekly_active_days", "nps"}


def test_too_few_records_raises():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    with pytest.raises(ValueError):
        find_segments(df)


def test_bad_include_raises():
    df = load_data(FIX)
    with pytest.raises(ValueError):
        find_segments(df, include=["nope"])


def test_silhouette_recorded():
    df = load_data(FIX)
    result = find_segments(df, n_clusters=2)
    assert result.silhouette is not None
    assert result.quality_band != "unknown"
