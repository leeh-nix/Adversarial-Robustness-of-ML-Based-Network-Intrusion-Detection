import numpy as np
import pandas as pd

from idsbase.data.clean import clean
from idsbase.data.report import StepLog
from idsbase.data.schema import feature_columns


def test_clean_drops_non_finite(original_df):
    out, logs = clean(original_df, feature_columns(original_df))
    assert len(original_df) - len(out) == 2
    assert logs[0].step == "non_finite"
    assert (logs[0].rows_in, logs[0].rows_out) == (len(original_df), len(out))
    assert np.isfinite(out[feature_columns(out)].to_numpy(dtype=float)).all()


def test_clean_leaves_non_feature_columns_alone(original_df):
    out, _ = clean(original_df, feature_columns(original_df))
    assert list(out.columns) == list(original_df.columns)
    assert out["label"].dtype == original_df["label"].dtype


def test_clean_non_numeric_string_becomes_nan_and_is_dropped():
    df = pd.DataFrame({"a": ["1", "x", "3"], "label": ["BENIGN"] * 3})
    out, logs = clean(df, ["a"])
    assert len(out) == 2 and logs[0].rows_in - logs[0].rows_out == 1
    assert out["a"].tolist() == [1.0, 3.0]


def test_steplog_fields():
    s = StepLog("x", 3, 2, "why")
    assert (s.step, s.rows_in, s.rows_out, s.reason) == ("x", 3, 2, "why")
