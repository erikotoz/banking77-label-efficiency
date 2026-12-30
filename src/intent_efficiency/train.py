"""Fine-tune a transformer encoder (ModernBERT by default) on label-budget subsets of Banking77.

Every run selects its checkpoint on the validation split, fits a softmax temperature on the
same split and reports metrics on the untouched official test set.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data import load_splits, subsample
from .metrics import classification_metrics, fit_temperature, softmax


def make_loader(tokenizer, texts, labels, batch_size: int, shuffle: bool, seed: int, max_len: int):
    encoded = tokenizer(list(texts), truncation=True, max_length=max_len)["input_ids"]
    items = [(ids, int(label)) for ids, label in zip(encoded, labels)]

    def collate(batch):
        out = tokenizer.pad([{"input_ids": ids} for ids, _ in batch], return_tensors="pt")
        out["labels"] = torch.tensor([label for _, label in batch])
        return out

    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=generator)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def predict_logits(model, loader, device, bf16: bool) -> np.ndarray:
    model.eval()
    outputs = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with autocast(device, bf16):
            outputs.append(model(**inputs).logits.float().cpu())
    model.train()
    return torch.cat(outputs).numpy()


def train_one(args, splits, tokenizer, fraction: float, seed: int, device) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    train = subsample(splits.train, fraction, seed)
    train_loader = make_loader(tokenizer, train["text"], train["label"], args.batch_size, True, seed, args.max_len)
    val_loader = make_loader(tokenizer, splits.val["text"], splits.val["label"], 256, False, seed, args.max_len)
    test_loader = make_loader(tokenizer, splits.test["text"], splits.test["label"], 256, False, seed, args.max_len)
    y_val, y_test = splits.val["label"].to_numpy(), splits.test["label"].to_numpy()

    # Small budgets get a floor on optimisation steps so every run is trained to convergence.
    total_steps = max(args.min_steps, args.epochs * len(train_loader))
    eval_every = max(1, total_steps // args.evals_per_run)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(splits.labels),
        id2label=dict(enumerate(splits.labels)),
        label2id={name: i for i, name in enumerate(splits.labels)},
        reference_compile=False,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=device.type == "cuda")
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best = {"val_accuracy": -1.0, "step": 0, "state": None}
    start = time.perf_counter()
    model.train()
    for step, batch in enumerate(cycle(train_loader), start=1):
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast(device, args.bf16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if step % eval_every == 0 or step == total_steps:
            val_acc = float((predict_logits(model, val_loader, device, args.bf16).argmax(1) == y_val).mean())
            print(f"  step {step}/{total_steps} loss={loss.item():.4f} val_acc={val_acc:.4f}", flush=True)
            if val_acc > best["val_accuracy"]:
                best = {
                    "val_accuracy": val_acc,
                    "step": step,
                    "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()},
                }
        if step == total_steps:
            break
    train_time = time.perf_counter() - start

    model.load_state_dict(best["state"])
    val_logits = predict_logits(model, val_loader, device, args.bf16)
    test_logits = predict_logits(model, test_loader, device, args.bf16)
    temperature = fit_temperature(val_logits, y_val)

    logits_dir = args.out / "logits"
    logits_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        logits_dir / f"modernbert_f{fraction}_s{seed}.npz", test_logits=test_logits, val_logits=val_logits
    )

    if fraction == 1.0 and seed == args.save_seed:
        model_dir = args.artifacts / "model"
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        (model_dir / "calibration.json").write_text(json.dumps({"temperature": temperature}, indent=2))

    return {
        "model": args.model.split("/")[-1],
        "fraction": fraction,
        "seed": seed,
        "n_train": len(train),
        "total_steps": total_steps,
        "best_step": best["step"],
        "val_accuracy": best["val_accuracy"],
        "temperature": temperature,
        "train_time_s": train_time,
        "device": device.type,
        "test": classification_metrics(softmax(test_logits), y_test),
        "test_calibrated": classification_metrics(softmax(test_logits, temperature), y_test),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="answerdotai/ModernBERT-base")
    parser.add_argument("--fractions", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.1, 0.05, 0.02])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--save-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--min-steps", type=int, default=300)
    parser.add_argument("--evals-per-run", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-len", type=int, default=96)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    device = pick_device()
    args.bf16 = args.precision == "bf16" and device.type in {"cuda", "mps"}
    print(f"[train] device={device} bf16={args.bf16}", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    splits = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "labels.json").write_text(json.dumps(splits.labels, indent=2))
    log_path = args.out / "transformer_runs.jsonl"
    log_path.unlink(missing_ok=True)

    for seed in args.seeds:
        for fraction in args.fractions:
            print(f"[train] seed={seed} fraction={fraction}", flush=True)
            record = train_one(args, splits, tokenizer, fraction, seed, device)
            with log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(
                f"[train] done n={record['n_train']} test_acc={record['test']['accuracy']:.4f} "
                f"macro_f1={record['test']['macro_f1']:.4f} time={record['train_time_s']:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
