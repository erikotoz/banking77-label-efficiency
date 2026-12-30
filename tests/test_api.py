import numpy as np
from fastapi.testclient import TestClient

from intent_efficiency.serve import app, get_classifier


class FakeClassifier:
    labels = ["card_arrival", "lost_or_stolen_card", "top_up_failed"]
    temperature = 1.0

    def logits(self, text: str) -> np.ndarray:
        return np.array([3.0, 1.0, 0.0]) if "card" in text else np.array([0.0, 0.5, 4.0])


app.dependency_overrides[get_classifier] = FakeClassifier
client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_sorted_top_k():
    body = client.post("/predict", json={"text": "Where is my card?", "top_k": 2}).json()
    assert body["intent"] == "card_arrival"
    assert [s["intent"] for s in body["top_k"]] == ["card_arrival", "lost_or_stolen_card"]
    assert body["top_k"][0]["confidence"] >= body["top_k"][1]["confidence"]


def test_confidences_are_probabilities():
    body = client.post("/predict", json={"text": "my top up failed", "top_k": 3}).json()
    assert body["intent"] == "top_up_failed"
    assert abs(sum(s["confidence"] for s in body["top_k"]) - 1.0) < 1e-3


def test_rejects_empty_text():
    assert client.post("/predict", json={"text": ""}).status_code == 422
