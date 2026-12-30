"""FastAPI service for the calibrated INT8 ONNX intent classifier.

Depends only on onnxruntime, tokenizers and numpy, so the container stays small and has no
PyTorch dependency.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from . import __version__

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "artifacts/onnx"))
MODEL_FILE = os.environ.get("MODEL_FILE", "model.int8.onnx")


class Query(BaseModel):
    text: str = Field(..., min_length=1, max_length=512, examples=["I still haven't received my new card"])
    top_k: int = Field(3, ge=1, le=10)


class IntentScore(BaseModel):
    intent: str
    confidence: float


class Prediction(BaseModel):
    intent: str
    confidence: float
    top_k: list[IntentScore]


class OnnxIntentClassifier:
    """Tokenizer + ONNX Runtime session + label map + calibration temperature."""

    def __init__(self, model_dir: Path, model_file: str = MODEL_FILE, threads: int = 2, max_len: int = 96):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=max_len)
        self.labels: list[str] = json.loads((model_dir / "labels.json").read_text())
        self.temperature: float = json.loads((model_dir / "calibration.json").read_text())["temperature"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / model_file), options, providers=["CPUExecutionProvider"])

    def logits(self, text: str) -> np.ndarray:
        encoding = self.tokenizer.encode(text)
        feeds = {
            "input_ids": np.array([encoding.ids], dtype=np.int64),
            "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
        }
        return self.session.run(None, feeds)[0][0]


def predict(classifier, text: str, top_k: int = 3) -> Prediction:
    logits = np.asarray(classifier.logits(text), dtype=np.float64) / classifier.temperature
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    order = np.argsort(probs)[::-1][:top_k]
    scores = [IntentScore(intent=classifier.labels[i], confidence=round(float(probs[i]), 4)) for i in order]
    return Prediction(intent=scores[0].intent, confidence=scores[0].confidence, top_k=scores)


@lru_cache(maxsize=1)
def get_classifier() -> OnnxIntentClassifier:
    return OnnxIntentClassifier(MODEL_DIR)


app = FastAPI(
    title="Banking77 intent classifier",
    description="ModernBERT-base fine-tuned on Banking77, exported to INT8 ONNX, temperature-calibrated.",
    version=__version__,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict_endpoint(query: Query, classifier=Depends(get_classifier)) -> Prediction:
    return predict(classifier, query.text, query.top_k)
