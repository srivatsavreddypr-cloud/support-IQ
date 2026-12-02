# SupportIQ

**An inspectable ML, deep learning, and grounded-generation research platform.**

SupportIQ classifies customer queries, retrieves policy evidence, routes uncertain requests, and produces a cited answer or a review handoff. The React console exposes the model decision, retrieved documents, graph execution, experiments, and error analysis.

This repository includes actual BANKING77 training runs, a FastAPI backend, a responsive frontend, and reproducible experiment entry points. It is a research/portfolio system, not a production banking service. The fictional knowledge base is deliberately separate from the public intent dataset.

## Quick start

Python 3.11 and Node 22+ recommended. Start in the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
python -m uvicorn supportiq.api:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. API documentation: **http://127.0.0.1:8000/docs**.

The delivered local folder includes `artifacts/intent.joblib`. A fresh source checkout must train it first (`pip install -r requirements-training.txt; python -m ml.train_classical --trials 3`). Only load trusted joblib/PyTorch files: these formats can execute code.

Default mode uses BM25 + TF-IDF retrieval and extracts the top policy passage. It needs no API key and is explicitly labeled **Evidence extraction · no LLM**. This mode is not a generative-AI claim.

### Full local generative mode

Install the training/model dependencies and download the public model weights:

```bash
pip install -r requirements-training.txt
python scripts/download_models.py
SUPPORTIQ_GENERATOR=transformers \
SUPPORTIQ_GENERATIVE_MODEL=artifacts/generator \
SUPPORTIQ_DENSE_MODEL=artifacts/retrieval/encoder \
SUPPORTIQ_RERANK_MODEL=artifacts/retrieval/reranker \
python -m uvicorn supportiq.api:app --app-dir backend --host 127.0.0.1 --port 8000
```

This uses Qwen2.5-0.5B-Instruct, MiniLM embeddings, and a TinyBERT cross-encoder. A 0.5B model is a modest local demonstration, not a guarantee of reliable policy reasoning. Generation can be slow on CPU. Inspect `reports/generation-smoke.json` if present for the executed generation check.

Alternatively, use an existing Ollama installation:

```bash
ollama pull qwen2.5:3b
SUPPORTIQ_GENERATOR=ollama SUPPORTIQ_OLLAMA_MODEL=qwen2.5:3b \
python -m uvicorn supportiq.api:app --app-dir backend --host 127.0.0.1 --port 8000
```

No paid API or user credential is required. A failed model service produces a review handoff rather than a fabricated response.

## What is implemented

| Component | Implementation |
|---|---|
| Classical ML | Naive Bayes, logistic regression, Linear SVM, KNN, decision tree, random forest, XGBoost, LightGBM |
| Representation | Word/bigram TF-IDF; 96-dimensional SVD for boosted trees |
| Selection | Seeded Optuna search, validation macro-F1, separate probability calibration and abstention-threshold data |
| Deep learning | Mean-pooled embedding MLP, TextCNN, padding-aware BiLSTM with attention, pretrained compact Transformer |
| Distillation | Teacher probability supervision for the compact MLP, mixed with hard-label loss |
| Optional adaptation | LoRA classifier and causal-LM SFT entry points; no invented fine-tuning results |
| Retrieval | BM25, dense embeddings when configured, reciprocal-rank fusion, optional cross-encoder reranking |
| Workflow | Actual LangGraph state machine with classify/retrieve/route/generate/verify nodes and clarification/review exits |
| Generation | Local Transformers and Ollama adapters, structured output, evidence-constrained decoding, strict passage validation |
| Application | React/TypeScript, FastAPI, SQLite sessions, feedback, review queue, JSON export |
| Quality | Backend/graph/model tests, frontend type checking and build, retrieval ablations, perturbation audit |

## Reproduce the experiments

```bash
pip install -r requirements-training.txt pytest
python -m ml.data
python -m ml.train_classical --trials 3
python -m ml.train_neural --architecture mlp --epochs 15
python -m ml.train_neural --architecture textcnn --epochs 15
python -m ml.train_neural --architecture bilstm --epochs 15
python -m ml.train_neural --architecture mlp --epochs 15 --distill-from artifacts/textcnn.pt
python -m ml.train_transformer --epochs 35
python scripts/evaluate_robustness.py
python scripts/export_snapshot.py
python -m pytest tests -q
```

The delivered classical run used **two Optuna trials per model**, not an exhaustive search. See the saved report for exact sample counts and hyperparameters. Increasing the search budget is an experiment, not a free guaranteed improvement.

On macOS, XGBoost/LightGBM may require OpenMP. Install `libomp` through your package manager, or set `DYLD_LIBRARY_PATH` to the trusted PyTorch `lib` directory if it contains `libomp.dylib`. The provided Docker image installs Linux `libgomp1`.

### Optional LoRA experiments

```bash
python -m ml.train_transformer --model prajjwal1/bert-tiny --lora --epochs 12
python -m ml.finetune_generator --data path/to/reviewed-training.jsonl
```

Causal-LM input is JSONL with `prompt` and `response` keys. Split by source scenario/document before writing training data. Keep held-out evaluation examples out of prompts and synthetic training generation. The trainer masks prompt tokens so only response tokens contribute to the SFT loss. It does not create an independently reviewed dataset for you.

## Understand the numbers

`reports/classical.json` is the authoritative record of the classical study. Each row reports an uncalibrated model's test result; `calibrated_winner` is the deployed calibrated classifier. Thus the dashboard's selected-model F1 need not equal its table-row F1.

The official BANKING77 test set contains **3,080 queries**. The dataset provides intent labels, not support policy answers, priority labels, churn targets, or resolution-time outcomes. No such labels have been fabricated.

Neural models use a separate 80/20 training/validation split. Their test metrics are descriptive comparisons; they do not share the classical model-selection procedure. The initial compact Transformer run underfit; extended training was motivated by its rising validation curve. Both runs are retained. Do not present this as a blind, single-attempt competition result.

The RAG suite is **15 author-written smoke fixtures** over **12 fictional policy documents**. It measures retrieval behavior; it is not a 300–500-question independent benchmark and does not establish answer truthfulness. The workflow checks citation IDs and requires an exact cited passage for automatic release. It does not claim learned semantic entailment.

## Frontend modes

- **Live:** requests go to the Python backend; new queries, conversations, feedback, reviews, and evaluations work.
- **Recorded preview:** the hosted static frontend shows measured reports and saved pipeline replays. Arbitrary inference is disabled until a backend is connected. It never invents model outputs in the browser.

The connection dialog accepts an API origin and optional bearer token for the current browser session. An HTTPS-hosted preview cannot generally reach an HTTP localhost backend due to browser mixed-content restrictions. For a remote live demo, deploy the backend behind HTTPS, set an API token and allowed CORS origin, and connect that HTTPS origin. The simplest complete deployment is the single same-origin container.

## Docker

```bash
docker compose up --build
```

The container serves the frontend and API on port 8000, binds to localhost by default, and persists SQLite state in a volume. It uses lightweight extraction mode. Mount/download neural models and add the heavier runtime dependencies for local generation. Docker configuration is included; see `docs/VERIFICATION.md` for whether Docker was actually available in this environment.

## Repository map

```text
backend/supportiq/     API, intent serving, retrieval, generation, graph, persistence
frontend/src/          React console, typed API client, responsive design
ml/                    Data download, metrics, classical/DL training, LoRA
scripts/               Knowledge seed, model download, evaluation, snapshot export
tests/                 Graph failure paths, API persistence/auth, neural gradients
data/                  Fictional knowledge + retrieval evaluation fixtures
reports/               Actual experiment results and verification record
artifacts/             Local weights (excluded from Git)
docs/                  Architecture, model card, interview guide, verification
```

## Deployment boundaries

This is a local single-user research service. Optional bearer authentication is available, but tenant isolation, user accounts, per-user authorization, request quotas, durable LangGraph checkpoints, streaming generation, production PII handling, and infrastructure load testing are not implemented. SQLite persists conversation and review records; it is not a LangGraph checkpoint store. Requests are bounded and do not execute financial/account actions. The prompt-injection fixture and heuristic gate are not a complete injection defense.

## Data and model attribution

- BANKING77: [PolyAI task-specific datasets](https://github.com/PolyAI-LDN/task-specific-datasets), CC BY 4.0; original files and SHA-256 hashes are recorded in `data/banking77/provenance.json`.
- Compact BERT: [prajjwal1/bert-tiny](https://huggingface.co/prajjwal1/bert-tiny).
- Dense encoder: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- Reranker: [cross-encoder/ms-marco-TinyBERT-L-2-v2](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L-2-v2).
- Local generator: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).

Downloaded datasets and model weights retain their upstream licenses. This project's fictional policies are demonstration material, not guidance from a real bank.


## Grounding update after observed model failure

An actual Qwen 0.5B smoke run produced an unsupported causal explanation with a valid document ID (retained in `reports/generation-initial-failure.json`). The workflow now requires the automatically released answer to match an exact cited policy passage. Paraphrased or invented drafts are retained for review and withheld from the customer answer. This strict provenance gate reduces flexibility; it is not a learned semantic-entailment model. Local generation currently selects a policy passage in structured JSON. Free-form answer generation needs human approval or a separately validated entailment system. Earlier references to citation-ID-only verification describe the underlying check; the final workflow additionally applies this exact-passage gate.

The final local Transformers adapter also uses a token-trie constraint: the language model can select only schema-valid responses containing an exact supplied policy passage. This is evidence-constrained generation, not free-form summarization. Set `SUPPORTIQ_CONSTRAIN_GENERATION=0` for experimental free-form drafts; the strict provenance gate will withhold any draft that does not exactly match a cited passage. Ollama drafts use the same release gate.

## MySQL payment records

The local support desk can check simulated orders against a read-only MySQL database. Setup and Workbench queries are in [the payment guide](docs/PAYMENTS.md). Try “Was I charged twice for ORD-1001?”

### Modular ML training pipeline

The classical intent classifier uses pharmacy-style stages: ingestion → validation → transformation → training, with configuration/artifact entities, constants, logging, exceptions, utilities and an offline prediction pipeline. Existing training commands and backend model paths remain compatible. See [ML package guide](ml/README.md) for the folder structure, execution and isolated experiment options.

### Separate generative AI package

Generation, hybrid retrieval, prompts, grounding checks, the LangGraph support pipeline and retrieval evaluation now live in `backend/generative_ai/`. The original backend modules preserve compatibility. New features include strict response schemas, bounded evidence context, knowledge validation and authenticated `GET /api/genai/diagnostics`. See [Generative AI guide](backend/generative_ai/README.md) for the folder structure and settings. Existing launch commands are unchanged.
