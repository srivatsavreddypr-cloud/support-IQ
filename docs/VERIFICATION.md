# Verification record

Executed in the local macOS arm64 environment, November 6, 2026.

- Downloaded original BANKING77 train/test files, retained source URLs and SHA-256 hashes.
- Trained eight classical model families with two Optuna trials each.
- Trained MLP, TextCNN, BiLSTM, a distilled MLP, and a pretrained tiny Transformer. Retained the underfit initial Transformer report and the extended run.
- Evaluated the calibrated winner on 3,080 official test queries.
- Ran a three-fold post-selection CV audit, training-size learning curve, and 300-resample test-query bootstrap interval.
- Ran uppercase, polite-prefix, and truncation perturbation checks.
- Downloaded and exercised MiniLM dense retrieval and TinyBERT cross-encoder reranking.
- Downloaded and executed Qwen2.5-0.5B-Instruct locally; observed an unsupported answer with valid citation IDs, added a strict exact-policy-passage release gate, and reran the smoke checks.
- Executed backend, graph, persistence, authentication, and neural gradient/padding tests. See `reports/verification.json` for final test count.
- Type-checked and production-built the React frontend.
- Browser-checked the dashboard, a live duplicate-charge resolution, the source citation modal, and neural model filtering. Saved `docs/dashboard.png` during that check. The screenshot predates the final additional Transformer report.

## Explicit limits

- Docker CLI exists, but the Docker daemon was not running. Image build and container runtime were not verified.
- No paid hosted LLM API was used.
- LoRA entry points are implemented but not trained/evaluated in this run.
- No independent 300–500-question grounded-answer benchmark was created. The RAG suite is author-written smoke coverage.
- No multi-user load test, mobile-device browser test, production penetration test, or cloud Python backend deployment was performed.
- The private published frontend is a static research preview with recorded runs; local Python serves actual inference.
