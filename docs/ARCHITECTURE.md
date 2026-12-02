# Architecture and tradeoffs

```mermaid
flowchart TD
    UI[React research console] --> API[FastAPI]
    API --> C[Calibrated intent classifier]
    C --> R[BM25 + optional MiniLM retrieval]
    R --> RR[Reciprocal-rank fusion + optional cross-encoder]
    RR --> Gate{Evidence and confidence gate}
    Gate -->|uncertain intent| Ask[Clarifying question]
    Gate -->|out of scope| Review[Human review queue]
    Gate -->|supported| LLM[Local LLM or labeled extraction mode]
    LLM --> Check{Citation IDs valid?}
    Check -->|yes| Answer[Answer + sources + trace]
    Check -->|no| Review
    API --> DB[(SQLite sessions and feedback)]
    Training[Offline model experiments] --> Reports[Measured JSON reports]
    Reports --> UI
```

## Why this separation?

The intent model answers “what type of issue is this?” The retriever answers “which policies discuss it?” The generator answers “how can the supplied information be expressed for this question?” They have different ground truths and must be evaluated separately.

The generator is not an account database. It cannot infer a real transaction status, access a balance, freeze a card, or initiate a refund. Its only factual policy context is retrieved fictional documentation.

## Model selection

The classical training split is partitioned into fitting, hyperparameter validation, probability calibration, and threshold-selection subsets. The best family is selected on validation macro-F1. The public test set is used for reporting, not selection. Pipelines fit TF-IDF and SVD on the fitting partition. A final fit combines the fitting and validation subsets, leaving calibration and threshold subsets untouched.

Neural models use a different 80/20 training/validation protocol. The MLP averages non-padding learned embeddings. TextCNN max-pools convolutions with padding masking. BiLSTM packs sequences before attention pooling. Early stopping and checkpoint selection use validation macro-F1. The tiny Transformer uses a pretrained two-layer BERT backbone; its initial underfit run is preserved alongside the extended run.

Distillation uses a trained TextCNN's probabilities on training examples. The student loss mixes hard-label cross entropy and KL divergence at temperature 1. This implementation does not claim that distillation always improves accuracy or latency.

## Retrieval

The corpus is short enough that each versioned policy is a retrieval unit; a chunking ablation over long documents is not claimed. BM25 and either dense cosine similarity or TF-IDF cosine similarity produce candidate lists. Reciprocal-rank fusion combines rank positions. When configured, the cross-encoder reranks up to eight candidates. The runtime reports exactly which configuration is active.

The minimum lexical evidence threshold is a transparent heuristic. It can miss valid paraphrases or accept coincidental overlaps. It needs an independent answerability benchmark before production use.

## Persistence and concurrency

Sessions, messages, feedback, and review decisions use SQLite with WAL and parameterized SQL. Each operation opens a scoped connection. SQLite persists application state; LangGraph itself currently executes a bounded synchronous graph without durable checkpoints or an autonomous multi-agent loop. Generation errors and invalid citations route to review.

Local model inference uses a lock to avoid simultaneous calls sharing a mutable generation instance. This favors a reliable single-user demo over throughput. For scale: use a model-serving process with admission control, isolate retrieval indexes, move persistence to PostgreSQL, add authenticated tenants, and measure load before claiming capacity.

## Trust boundaries

The browser renders strings through React rather than HTML injection. Request lengths and enum values are validated by Pydantic. Conversation IDs are validated and checked before use. Optional bearer authentication protects API endpoints; health remains public. CORS uses an explicit list. The default service binds to loopback.

A simple injection-pattern gate and constrained prompt improve the demonstration but do not solve prompt injection. Citations are checked for membership in supplied evidence, and automatic answers must exactly match a cited policy passage. This is provenance verification, not learned semantic entailment. An independent human-reviewed evaluation must assess unsupported factual claims. Do not store real customer information in this research deployment.

## Production gaps

No tenant authorization, secrets manager, high-availability datastore, model drift scheduler, remote GPU serving, task queue, rate limiting, durable graph checkpoints, formal red-team coverage, or independently reviewed answer-quality benchmark is included. These are explicit future engineering work, not hidden behind mock counters.


## Grounding update after observed model failure

An actual Qwen 0.5B smoke run produced an unsupported causal explanation with a valid document ID (retained in `reports/generation-initial-failure.json`). The workflow now requires the automatically released answer to match an exact cited policy passage. Paraphrased or invented drafts are retained for review and withheld from the customer answer. This strict provenance gate reduces flexibility; it is not a learned semantic-entailment model. Local generation currently selects a policy passage in structured JSON. Free-form answer generation needs human approval or a separately validated entailment system. Earlier references to citation-ID-only verification describe the underlying check; the final workflow additionally applies this exact-passage gate.

The final local Transformers adapter also uses a token-trie constraint: the language model can select only schema-valid responses containing an exact supplied policy passage. This is evidence-constrained generation, not free-form summarization. Set `SUPPORTIQ_CONSTRAIN_GENERATION=0` for experimental free-form drafts; the strict provenance gate will withhold any draft that does not exactly match a cited passage. Ollama drafts use the same release gate.
