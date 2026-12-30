import numpy as np

from intent_efficiency.metrics import (
    classification_metrics,
    expected_calibration_error,
    fit_temperature,
    softmax,
)


def test_softmax_rows_sum_to_one():
    probs = softmax(np.random.default_rng(0).normal(size=(16, 5)), temperature=2.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_confident_and_correct_predictions_have_zero_ece():
    probs = np.eye(4)[[0, 1, 2, 3, 0, 1]]
    labels = np.array([0, 1, 2, 3, 0, 1])
    assert expected_calibration_error(probs, labels) == 0.0


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(scale=2.0, size=(20_000, 10))
    true_probs = softmax(true_logits)
    labels = np.array([rng.choice(10, p=p) for p in true_probs])
    # A model that is 2.5x overconfident should be corrected by T close to 2.5.
    temperature = fit_temperature(2.5 * true_logits, labels)
    assert abs(temperature - 2.5) < 0.1
    raw = expected_calibration_error(softmax(2.5 * true_logits), labels)
    calibrated = expected_calibration_error(softmax(2.5 * true_logits, temperature), labels)
    assert calibrated < raw / 3


def test_classification_metrics_keys_and_ranges():
    probs = softmax(np.random.default_rng(1).normal(size=(50, 3)))
    metrics = classification_metrics(probs, np.random.default_rng(2).integers(0, 3, size=50))
    assert set(metrics) == {"accuracy", "macro_f1", "nll", "ece"}
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
