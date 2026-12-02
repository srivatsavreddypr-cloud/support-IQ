# SupportIQ generative AI

This package owns the support RAG workflow. It is separate from `ml/` (intent classification and research training) and `backend/supportiq/` (HTTP API, database, intent serving and payment lookup).

```text
generative_ai/
├── config.py                    # Validated service configuration
├── generation/
│   ├── service.py               # Ollama, Transformers and extractive adapters
│   └── constraints.py           # Evidence token trie for local Transformers
├── prompts/support.py           # Central system prompt
├── retrieval/hybrid.py           # BM25, TF-IDF/dense fusion, optional reranking
├── guardrails/
│   ├── validation.py            # Output schema, knowledge schema, evidence limits
│   └── grounding.py             # Citation IDs and exact-passage verification
├── pipeline/support.py          # Classify → retrieve → route → generate → verify
└── evaluation/retrieval.py       # Existing retrieval smoke evaluation
```

## Start the app

The launch command is unchanged. Run from the project root with Ollama running and your chosen model downloaded:

```sh
SUPPORTIQ_GENERATOR=ollama SUPPORTIQ_OLLAMA_MODEL=llama3.1:latest bash scripts/run_local.sh
```

Open http://127.0.0.1:8000. No paid API key is needed for local Ollama. Default mode without these environment settings remains evidence extraction (not LLM generation). Local Transformers remains available through the existing `--advanced` startup option. The startup script does not automatically load `.env`; export environment variables or pass them before the command.

## Added features

- **Strict AI output validation:** requires a nonempty answer, string citation IDs and a real boolean `needs_human`. Rejects missing flags, string booleans, duplicate citations and unreferenced automatic answers. Unknown fields are discarded. Invalid outputs flow into the existing human-review path.
- **Bounded evidence context:** sends at most four documents and 16,000 characters of document content plus IDs by default. Oversized documents are skipped whole; passages are never truncated and presented as complete sources. If no document fits, generation returns a review handoff. This is a character budget, not a tokenizer-based token limit.
- **Knowledge-base validation:** startup rejects missing fields, duplicate IDs, blank content and invalid intent/question lists before indexing.
- **Diagnostics:** `GET /api/genai/diagnostics` shows the selected provider, retrieval mode, document count, context limits and safeguards. It uses the existing API authentication. It does not call the model or claim provider connectivity has been checked; no internal endpoint URLs or secrets are returned.
- **Runtime configuration:** provider settings are read when the service is constructed, with validated timeout and context limits. Restart the app after changing environment variables.

Settings:

| Variable | Default |
| --- | --- |
| `SUPPORTIQ_GENERATOR` | `extractive` (`ollama` and `transformers` also supported) |
| `SUPPORTIQ_OLLAMA_URL` | `http://127.0.0.1:11434` |
| `SUPPORTIQ_OLLAMA_MODEL` | `qwen2.5:3b` |
| `SUPPORTIQ_GENERATION_TIMEOUT` | `90` seconds, Ollama HTTP request timeout |
| `SUPPORTIQ_MAX_EVIDENCE_DOCUMENTS` | `4` |
| `SUPPORTIQ_MAX_EVIDENCE_CHARS` | `16000` |

The timeout does not forcibly interrupt local Transformers generation. Existing dense retrieval, reranking and constrained-generation variables still work.

## Integration and boundaries

The original `supportiq.generation`, `supportiq.retrieval`, `supportiq.workflow` and `supportiq.evaluation` modules are compatibility imports. The API, tests, research scripts and Docker launch keep working without changed import paths. Docker already copies the complete backend, including this package.

The application continues to require an exact cited policy passage for automatic release. It does not automatically release free-form summaries or paraphrases. Model errors produce review handoffs. These checks establish passage provenance, not the truth, relevance or currency of the source policy. Knowledge documents remain in `data/knowledge.json`; no unreviewed document uploads or external web browsing were added. Payment lookup stays in the backend and the generator cannot execute financial actions.

The optional causal-LM training experiment remains at `ml/finetune_generator.py`; it is not used when serving normal RAG requests. Existing trained artifacts, policy data, reports and persisted sessions are unchanged by this refactor.

## Verify

```sh
.venv/bin/python -m pytest tests -q
```

`tests/test_genai.py` covers response schemas, evidence budgets, knowledge validation, current environment settings, mocked Ollama requests and diagnostics authentication. Existing workflow tests cover unsupported claims, fabricated citations, low confidence, injection fixtures and unavailable providers. Mocked provider tests are not live model-quality evaluation.
