import numpy as np
import pandas as pd

from segment_finder.models import FeatureType
from segment_finder.profiling import profile_segments


def _frame():
    high = pd.DataFrame({
        "activity": [9.0, 8.5, 9.5, 8.0, 9.0],
        "plan": ["pro", "pro", "team", "pro", "team"],
    })
    low = pd.DataFrame({
        "activity": [1.0, 0.5, 1.5, 1.0, 0.0],
        "plan": ["free", "free", "free", "free", "pro"],
    })
    df = pd.concat([high, low], ignore_index=True)
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    types = {"activity": FeatureType.NUMERIC, "plan": FeatureType.CATEGORICAL}
    return df, labels, types


def test_two_segments_built():
    df, labels, types = _frame()
    segs = profile_segments(df, labels, types)
    assert len(segs) == 2
    assert sum(s.size for s in segs) == 10


def test_numeric_direction_detected():
    df, labels, types = _frame()
    segs = profile_segments(df, labels, types)
    # Largest-first reorder: both segments are size 5; find the high-activity one
    activity_dirs = {}
    for seg in segs:
        for fp in seg.all_features:
            if fp.name == "activity":
                activity_dirs[seg.id] = (fp.segment_value, fp.direction)
    directions = {v[1] for v in activity_dirs.values()}
    assert "higher" in directions and "lower" in directions


def test_categorical_over_indexing():
    df, labels, types = _frame()
    segs = profile_segments(df, labels, types)
    seen = []
    for seg in segs:
        for fp in seg.distinctive_features:
            if fp.feature_type == FeatureType.CATEGORICAL:
                seen.append(fp.segment_value)
    assert "free" in seen or "pro" in seen


def test_labels_are_human_readable():
    df, labels, types = _frame()
    segs = profile_segments(df, labels, types)
    for seg in segs:
        assert isinstance(seg.label, str) and seg.label
