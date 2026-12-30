# Serving image: ONNX Runtime + tokenizers only, no PyTorch.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/app/artifacts/onnx
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"

COPY artifacts/onnx/model.int8.onnx artifacts/onnx/tokenizer.json artifacts/onnx/labels.json artifacts/onnx/calibration.json ./artifacts/onnx/

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "intent_efficiency.serve:app", "--host", "0.0.0.0", "--port", "8000"]
