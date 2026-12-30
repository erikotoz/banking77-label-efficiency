# How many labels does an intent classifier need?

**A label-efficiency study on Banking77: fine-tuned ModernBERT vs. a tuned TF-IDF baseline across six labeling budgets, with calibration, error analysis and a 4.6 ms INT8 ONNX service.**

[![CI](https://github.com/erikotoz/banking77-label-efficiency/actions/workflows/ci.yml/badge.svg)](https://github.com/erikotoz/banking77-label-efficiency/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Labeling is usually the most expensive part of shipping an intent classifier for a support chatbot. This project asks how many labeled examples per intent you need before a fine-tuned transformer pays off over a linear model, and what it takes to deploy the result.

![Accuracy vs. labeling budget](figures/label_efficiency.png)

## Key findings

| | |
|---|---|
| **Best accuracy** | Fine-tuned ModernBERT-base reaches **93.4% ± 0.2** test accuracy with all labels (117 per intent). TF-IDF + logistic regression reaches 88.8%. |
| **Labeling cost** | ModernBERT matches full-data TF-IDF accuracy with **~43 labels per intent, i.e. 63% fewer labels**. |
| **Crossover** | With **≤ 6 labels per intent the linear baseline is as good or better** (37.9% vs. 31.5% at ~2 per intent). Below that budget, standard fine-tuning is the wrong tool. |
| **Deployment** | The INT8 ONNX model is **4× smaller (144 MB) and 11.5× faster than PyTorch on CPU (4.6 ms p50)**. It loses 0.55 pp of accuracy and keeps 98.2% prediction agreement. |
| **Trustworthy confidence** | Temperature scaling fitted on validation data **halves calibration error (ECE 2.5% → 1.2%)**, so the confidence score can safely drive a "hand over to a human agent" threshold. |

## Results

All numbers are on the untouched official test set (3,080 queries), mean ± std over 2 seeds. Every run's raw record is in [`results/`](results).

### Accuracy vs. labeling budget

| Labels per intent | Training examples | TF-IDF + LogReg | ModernBERT-base | Δ (pp) |
|---:|---:|---:|---:|---:|
| 2.3 | 178 | **37.9 ± 1.2** | 31.5 ± 2.1 | −6.4 |
| 5.9 | 451 | **54.6 ± 0.1** | 53.9 ± 1.4 | −0.7 |
| 11.7 | 900 | 68.1 ± 1.4 | **75.5 ± 0.9** | +7.4 |
| 29.2 | 2,248 | 79.9 ± 1.1 | **85.2 ± 1.4** | +5.3 |
| 58.4 | 4,498 | 85.4 ± 0.2 | **91.5 ± 0.3** | +6.1 |
| 116.9 | 9,002 | 88.8 ± 0.0 | **93.4 ± 0.2** | +4.6 |

Macro-F1 tracks accuracy within 1.1 pp in every cell (the test set is balanced, 40 queries per intent); see [`results/summary.csv`](results/summary.csv).

### Deployment: PyTorch vs. ONNX vs. INT8

Full-data model (seed 0), single-query latency on an Apple M4 Pro CPU with 4 threads. The variants are timed interleaved over the same 300 queries, so they share machine conditions.

| Variant | Size | Latency p50 | Latency p95 | Accuracy | Agreement with PyTorch |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 (eager) | 571 MB | 53.0 ms | 70.8 ms | 93.34% | 100% |
| ONNX Runtime FP32 | 571 MB | 7.5 ms | 9.1 ms | 93.34% | 100% |
| **ONNX Runtime INT8** (dynamic quantization) | **144 MB** | **4.6 ms** | **7.0 ms** | **92.79%** | **98.2%** |

ONNX FP32 reproduces PyTorch exactly, so the export is lossless. INT8 trades 0.55 pp of accuracy for a 4× smaller artifact and another 1.6× speed-up. That is the variant the API serves.

### Calibration

![Reliability diagrams](figures/calibration.png)

The fine-tuned model is slightly over-confident. A single temperature (T = 1.26–1.29 across seeds, fitted on the validation split) brings top-label ECE from 2.5% to 1.2% without changing any prediction. For TF-IDF the effect is even larger: ECE drops from 3.8% to 2.3% at full data, and from 29% to 5% at 12 labels per intent.

### Where the model still fails

![Most frequent confusions](figures/confusions.png)

Three of the four most frequent errors land in `balance_not_updated_after_bank_transfer`. It is also the intent with the lowest F1 (0.74), followed by `pending_transfer` (0.80). These intents describe the same customer situation ("my transfer has not arrived") from slightly different angles. That is ambiguity in the label taxonomy, not a lack of model capacity. More data will not fix it. A hierarchical intent ("transfer status") or a clarifying question in the bot will. The full list is in [`results/error_analysis.json`](results/error_analysis.json).

## Experimental protocol

- **Data.** Official Banking77 release (Casanueva et al., 2020): 10,003 training and 3,080 test queries, 77 intents. A stratified 10% validation split is carved out of the training set. It is the only data used for checkpoint selection, baseline regularization and temperature fitting. The test set is never used for any decision.
- **Labeling budgets.** Stratified subsamples of 2, 5, 10, 25, 50 and 100% of the remaining 9,002 training queries, with at least one example per intent. Each budget is run with 2 seeds; the seed controls the subsample, the initialization and the data order.
- **ModernBERT-base** (`answerdotai/ModernBERT-base`, 149M parameters): AdamW (lr 5e-5, weight decay 0.01), batch size 32, linear schedule with 10% warmup, gradient clipping at 1.0, bf16 autocast, max length 96 tokens, max(4 epochs, 300 steps). Validation accuracy is evaluated 8 times per run and the best checkpoint is kept.
- **Baseline.** TF-IDF on word 1–2-grams with sublinear term frequency, multinomial logistic regression. Regularization α ∈ {1, 0.1, 0.01} is selected on validation for every run.
- **Metrics.** Accuracy, macro-F1, negative log-likelihood and top-label expected calibration error (15 equal-width bins).
- **Compute.** Training ran on a single RTX 3090 that was shared with other jobs (PyTorch 2.11, CUDA 13.0, Transformers 4.57). All 12 ModernBERT runs took 11.4 minutes of training time (2.1 minutes for a full-data run). Export and latency were measured on an Apple M4 Pro.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[research,train,serve,dev]"

make baseline   # TF-IDF + LogReg on every budget, ~1 min on CPU
make train      # ModernBERT on every budget, ~12 min on an RTX 3090
make export     # ONNX export, INT8 quantization, CPU benchmark
make analysis   # figures/ and results/summary.csv
make test       # unit and API tests (no GPU needed)
```

The dataset is downloaded automatically on first use. Model weights and logits are not tracked in git (`artifacts/`, `results/logits/`); `make train export` recreates them.

## Serving

The API depends only on ONNX Runtime, `tokenizers` and NumPy (no PyTorch), so the image stays small.

```bash
make serve                                         # http://localhost:8000/docs
# or
docker build -t banking77-intent . && docker run --rm -p 8000:8000 banking77-intent
```

```bash
curl -s localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text": "I still have not received my new card", "top_k": 3}'
```

```json
{
  "intent": "card_arrival",
  "confidence": 0.9895,
  "top_k": [
    {"intent": "card_arrival", "confidence": 0.9895},
    {"intent": "get_physical_card", "confidence": 0.0016},
    {"intent": "activate_my_card", "confidence": 0.0013}
  ]
}
```

Confidences are temperature-calibrated probabilities, so a threshold on `confidence` behaves as advertised.

## Repository layout

```
├── src/intent_efficiency/
│   ├── data.py        # Banking77 download, stratified splits, label-budget subsampling
│   ├── metrics.py     # accuracy, macro-F1, NLL, ECE, temperature scaling
│   ├── baseline.py    # TF-IDF + logistic regression sweep
│   ├── train.py       # ModernBERT fine-tuning sweep (CUDA / MPS / CPU)
│   ├── export.py      # ONNX export, INT8 quantization, latency benchmark
│   ├── analysis.py    # figures, summary tables, error analysis
│   └── serve.py       # FastAPI service on ONNX Runtime
├── tests/             # data, metrics and API tests (run in CI without PyTorch)
├── results/           # per-run JSONL records, summary.csv, export.json, train_log.txt
├── figures/           # figures used in this README
├── Dockerfile         # serving image
├── Makefile           # one command per pipeline stage
└── .github/workflows/ci.yml
```

## Limitations and next steps

- **Two seeds per budget.** The standard deviations are reported, but intervals at the smallest budgets are wide.
- **Small-budget runs may be under-trained.** They share a 300-step floor, and half of the eight runs with ≤ 29 labels per intent picked a checkpoint from the very end of training (step ≥ 296 of 300). The left end of the ModernBERT curve is therefore probably a slight underestimate. For the ≤ 6 labels-per-intent regime, the next experiment is SetFit-style contrastive fine-tuning or LLM-assisted labeling.
- **Random sampling simulates the budget.** Active learning (uncertainty sampling) would likely shift the ModernBERT curve further left and is a natural follow-up.
- **One CPU.** Latency was measured on an Apple M4 Pro; absolute numbers on x86 servers will differ, but the ordering of the variants should hold.

## References

- I. Casanueva, T. Temčinas, D. Gerz, M. Henderson, I. Vulić. *Efficient Intent Detection with Dual Sentence Encoders.* NLP4ConvAI, 2020. (Banking77, CC BY 4.0)
- B. Warner et al. *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference.* arXiv:2412.13663, 2024. (ModernBERT)
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML, 2017.

## License

Code: [MIT](LICENSE). The Banking77 dataset is distributed by PolyAI under CC BY 4.0.
