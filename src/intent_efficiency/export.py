"""Export the full-data model to ONNX, quantise it to INT8 and benchmark CPU inference.

All three variants (PyTorch FP32, ONNX FP32, ONNX INT8) are evaluated on the full test set and
timed on single queries, interleaved, so that they share the same machine conditions.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import load_splits
from .metrics import classification_metrics, softmax


class LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def cpu_name() -> str:
    if platform.system() == "Darwin":
        import subprocess

        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def size_mb(path: Path) -> float:
    files = [path] if path.is_file() else list(path.glob("*.safetensors")) + list(path.glob("*.bin"))
    return sum(f.stat().st_size for f in files) / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("artifacts/onnx"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--latency-queries", type=int, default=300)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    args.onnx_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    texts, y_test = splits.test["text"].tolist(), splits.test["label"].to_numpy()
    temperature = json.loads((args.model_dir / "calibration.json").read_text())["temperature"]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, attn_implementation="eager", reference_compile=False
    ).eval()
    wrapped = LogitsOnly(model)

    fp32_path, int8_path = args.onnx_dir / "model.onnx", args.onnx_dir / "model.int8.onnx"
    dummy = tokenizer(["how do i top up my card?"], return_tensors="pt")
    torch.onnx.export(
        wrapped,
        (dummy["input_ids"], dummy["attention_mask"]),
        fp32_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
    tokenizer.save_pretrained(args.onnx_dir)
    (args.onnx_dir / "labels.json").write_text(json.dumps(splits.labels, indent=2))
    (args.onnx_dir / "calibration.json").write_text(json.dumps({"temperature": temperature}, indent=2))

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sessions = {
        "onnx-fp32": ort.InferenceSession(str(fp32_path), options, providers=["CPUExecutionProvider"]),
        "onnx-int8": ort.InferenceSession(str(int8_path), options, providers=["CPUExecutionProvider"]),
    }

    def run_torch(enc):
        with torch.inference_mode():
            return wrapped(torch.as_tensor(enc["input_ids"]), torch.as_tensor(enc["attention_mask"])).numpy()

    def runner(name):
        if name == "pytorch-fp32":
            return run_torch
        session = sessions[name]
        return lambda enc: session.run(
            None,
            {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)},
        )[0]

    variants = ["pytorch-fp32", "onnx-fp32", "onnx-int8"]

    # Accuracy on the full test set (batched).
    logits = {name: [] for name in variants}
    for i in range(0, len(texts), 64):
        enc = tokenizer(texts[i : i + 64], padding=True, return_tensors="np")
        for name in variants:
            logits[name].append(runner(name)(enc))
    logits = {name: np.concatenate(chunks) for name, chunks in logits.items()}
    reference = logits["pytorch-fp32"].argmax(1)

    # Single-query latency, variants interleaved per query to share machine conditions.
    timings = {name: [] for name in variants}
    queries = [tokenizer([t], return_tensors="np") for t in texts[: args.latency_queries]]
    for enc in queries[:20]:
        for name in variants:
            runner(name)(enc)
    for enc in queries:
        for name in variants:
            start = time.perf_counter()
            runner(name)(enc)
            timings[name].append((time.perf_counter() - start) * 1000)

    report = {
        "cpu": cpu_name(),
        "threads": args.threads,
        "latency_queries": len(queries),
        "variants": {},
    }
    sizes = {"pytorch-fp32": size_mb(args.model_dir), "onnx-fp32": size_mb(fp32_path), "onnx-int8": size_mb(int8_path)}
    for name in variants:
        t = np.array(timings[name])
        report["variants"][name] = {
            "size_mb": sizes[name],
            "latency_ms_p50": float(np.percentile(t, 50)),
            "latency_ms_p95": float(np.percentile(t, 95)),
            "agreement_with_pytorch": float((logits[name].argmax(1) == reference).mean()),
            **classification_metrics(softmax(logits[name], temperature), y_test),
        }
        print(name, json.dumps(report["variants"][name]), flush=True)
    (args.out / "logits").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "logits" / "export_logits.npz", **{k.replace("-", "_"): v for k, v in logits.items()}
    )
    (args.out / "export.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
