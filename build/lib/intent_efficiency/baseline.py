"""TF-IDF + logistic regression baseline on the same label budgets as the transformer."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .data import load_splits, subsample
from .metrics import classification_metrics, fit_temperature, softmax

# Inverse regularisation strength C = 1 / alpha, selected on the validation split.
ALPHA_GRID = (1.0, 0.1, 0.01)


def build_pipeline(alpha: float):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True),
        LogisticRegression(alpha=alpha, max_iter=3000),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fractions", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.1, 0.05, 0.02])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    splits = load_splits()
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "baseline_runs.jsonl"
    log_path.unlink(missing_ok=True)
    y_val, y_test = splits.val["label"].to_numpy(), splits.test["label"].to_numpy()

    for seed in args.seeds:
        for fraction in args.fractions:
            train = subsample(splits.train, fraction, seed)
            start = time.perf_counter()
            # The regularisation strength is selected on the validation split only.
            best_alpha, best_acc, best_model = None, -1.0, None
            for alpha in ALPHA_GRID:
                model = build_pipeline(alpha).fit(train["text"], train["label"])
                acc = float((model.predict(splits.val["text"]) == y_val).mean())
                if acc > best_acc:
                    best_alpha, best_acc, best_model = alpha, acc, model
            # Log-probabilities act as logits, so the same temperature scaling applies.
            val_logits = np.log(np.clip(best_model.predict_proba(splits.val["text"]), 1e-12, None))
            test_logits = np.log(np.clip(best_model.predict_proba(splits.test["text"]), 1e-12, None))
            temperature = fit_temperature(val_logits, y_val)
            record = {
                "model": "tfidf-logreg",
                "fraction": fraction,
                "seed": seed,
                "n_train": len(train),
                "alpha": best_alpha,
                "val_accuracy": best_acc,
                "temperature": temperature,
                "train_time_s": time.perf_counter() - start,
                "test": classification_metrics(softmax(test_logits), y_test),
                "test_calibrated": classification_metrics(softmax(test_logits, temperature), y_test),
            }
            with log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(
                f"[baseline] seed={seed} fraction={fraction:.2f} n={len(train)} alpha={best_alpha} "
                f"test_acc={record['test']['accuracy']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
