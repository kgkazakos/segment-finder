import numpy as np
import pandas as pd
import pytest

from segment_finder.models import FeatureType
from segment_finder.preprocessing import build_matrix, infer_feature_types, load_data

FIX = "tests/fixtures/sample_users.csv"


def test_load_csv():
    df = load_data(FIX)
    assert len(df) == 24
    assert "weekly_active_days" in df.columns


def test_load_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("tests/fixtures/does_not_exist.csv")


def test_load_unsupported_type(tmp_path):
    p = tmp_path / "data.parquet"
    p.write_text("x")
    with pytest.raises(ValueError):
        load_data(p)


def test_infer_drops_id_column():
    df = load_data(FIX)
    types = infer_feature_types(df)
    assert "user_id" not in types  # looks like an identifier
    assert types["weekly_active_days"] == FeatureType.NUMERIC
    assert types["plan"] == FeatureType.CATEGORICAL


def test_infer_drops_constant_column():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "const": [5, 5, 5, 5]})
    types = infer_feature_types(df)
    assert "const" not in types


def test_infer_raises_when_no_features():
    df = pd.DataFrame({"user_id": ["a", "b", "c"]})
    with pytest.raises(ValueError):
        infer_feature_types(df)


def test_build_matrix_shape_and_scaling():
    df = load_data(FIX)
    types = infer_feature_types(df)
    matrix, names = build_matrix(df, types)
    assert matrix.shape[0] == len(df)
    assert matrix.shape[1] == len(names)
    # one-hot expansion means more design columns than logical features
    assert len(names) >= len(types)
    # numeric columns are z-scored: roughly zero mean
    assert abs(float(np.nanmean(matrix[:, 0]))) < 1e-6


def test_build_matrix_handles_missing_values():
    df = pd.DataFrame({
        "score": [1.0, None, 3.0, 4.0, 5.0, None],
        "grp": ["a", "b", None, "a", "b", "a"],
    })
    types = infer_feature_types(df)
    matrix, _ = build_matrix(df, types)
    assert not np.isnan(matrix).any()
