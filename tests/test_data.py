import pandas as pd
import pytest

from intent_efficiency.data import subsample


@pytest.fixture
def frame() -> pd.DataFrame:
    # 5 classes with deliberately unequal sizes (10, 20, ..., 50 rows).
    rows = [{"text": f"q{c}-{i}", "label": c} for c in range(5) for i in range(10 * (c + 1))]
    return pd.DataFrame(rows)


def test_full_fraction_keeps_every_row(frame):
    out = subsample(frame, 1.0, seed=0)
    assert len(out) == len(frame)
    assert set(out["text"]) == set(frame["text"])


def test_subsample_is_stratified(frame):
    out = subsample(frame, 0.2, seed=0)
    assert out["label"].value_counts().sort_index().tolist() == [2, 4, 6, 8, 10]


def test_every_class_survives_tiny_budgets(frame):
    out = subsample(frame, 0.01, seed=0)
    assert set(out["label"]) == set(frame["label"])


def test_subsample_is_deterministic_per_seed(frame):
    first, second = subsample(frame, 0.3, seed=7), subsample(frame, 0.3, seed=7)
    assert first["text"].tolist() == second["text"].tolist()
    assert set(subsample(frame, 0.3, seed=8)["text"]) != set(first["text"])


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_invalid_fraction_raises(frame, fraction):
    with pytest.raises(ValueError):
        subsample(frame, fraction, seed=0)
