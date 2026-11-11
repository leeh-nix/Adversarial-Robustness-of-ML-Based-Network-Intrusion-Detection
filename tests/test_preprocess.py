import numpy as np
import pytest

from idsbase.models.preprocess import LogStandardiser


def test_fit_uses_train_only():
    tr, te = np.array([[0.0], [2.0]]), np.array([[1000.0]])
    t = LogStandardiser().fit(tr)
    assert t.n_fit_rows == 2 and t.mean_[0] == pytest.approx(np.mean(np.log1p([0, 2])))
    t.transform(te)
    assert t.mean_[0] == pytest.approx(np.mean(np.log1p([0, 2])))


def test_zero_variance_column_is_zero_not_nan():
    out = LogStandardiser().fit(np.zeros((5, 1))).transform(np.zeros((3, 1)))
    assert np.isfinite(out).all() and (out == 0).all()


def test_negative_column_not_logged():
    t = LogStandardiser().fit(np.array([[-1.0], [5.0], [10.0]]))
    assert not t.log_cols[0] and np.isfinite(t.transform(np.array([[-1.0], [3.0]]))).all()


def test_negative_in_log_column_at_transform_is_clipped():
    t = LogStandardiser().fit(np.array([[0.0], [4.0]]))
    assert np.isfinite(t.transform(np.array([[-3.0]]))).all() and t.clipped_last == 1


def test_clipped_last_is_per_call_and_output_float32():
    t = LogStandardiser().fit(np.array([[0.0], [4.0]]))
    t.transform(np.array([[-3.0], [-1.0]]))
    assert t.clipped_last == 2
    out = t.transform(np.array([[1.0]]))
    assert t.clipped_last == 0 and out.dtype == np.float32


def test_dict_round_trip():
    X = np.array([[0.0, -1.0], [4.0, 3.0], [9.0, 5.0]])
    t = LogStandardiser().fit(X)
    t2 = LogStandardiser.from_dict(t.to_dict())
    assert np.array_equal(t.transform(X), t2.transform(X))
    assert t2.n_fit_rows == 3 and np.array_equal(t2.log_cols, t.log_cols)
