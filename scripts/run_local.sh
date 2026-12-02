#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
fi
if [[ ! -f artifacts/intent.joblib ]]; then
  echo "No intent artifact. Install requirements-training.txt and run python -m ml.train_classical first."
  exit 1
fi
if [[ ! -d frontend/node_modules ]]; then (cd frontend && npm ci); fi
(cd frontend && npm run build)
if [[ "${1:-}" == "--advanced" ]]; then
  .venv/bin/python -m pip install -r requirements-training.txt
  if [[ ! -f artifacts/generator/model.safetensors || ! -d artifacts/retrieval/encoder ]]; then
    .venv/bin/python scripts/download_models.py
  fi
  export SUPPORTIQ_GENERATOR=transformers
  export SUPPORTIQ_GENERATIVE_MODEL=artifacts/generator
  export SUPPORTIQ_DENSE_MODEL=artifacts/retrieval/encoder
  export SUPPORTIQ_RERANK_MODEL=artifacts/retrieval/reranker
  export OMP_NUM_THREADS=4
fi
exec .venv/bin/python -m uvicorn supportiq.api:app --app-dir backend --host 127.0.0.1 --port 8000
