# Model and dataset card

**Task:** 77-way support intent classification.

**Training source:** BANKING77, PolyAI, CC BY 4.0. Original train/test files are downloaded without modifying the official test split. Source URLs and SHA-256 checksums are retained locally.

**Intended use:** Research, portfolio demonstrations, classifier and retrieval experiments on non-sensitive example text.

**Out of scope:** Real financial decisions, autonomous account actions, real identity verification, operational customer support without independent validation.

**Labels:** Intent categories only. The dataset does not provide answer-quality labels, actual policies, user satisfaction, priority, churn, or cost outcomes.

**Serving model:** Validation-selected classical classifier, fitted before disjoint sigmoid calibration. The artifact stores label order, model name, threshold, and dataset name. Reports distinguish raw and calibrated model metrics.

**Primary metric:** Macro-F1 on the official 3,080-example test set. Secondary metrics: accuracy, calibration error, validation threshold precision/coverage, and single-query latency. Latency is a host-specific local measurement, not a load-test result.

**Uncertainty:** See `classifier-audit.json` for bootstrap test-query intervals and descriptive post-selection CV. These intervals do not represent random training-seed variability. The threshold calibration subset is small relative to 77 classes.

**Known limitations:** Fine-grained intents can overlap. Short and truncated queries reduce performance. Closed-set probabilities are not reliable OOD detection. Neural experiments have a limited compute budget and a separate validation split. Small local language models can generate unsupported facts despite citations.

**Policy corpus:** Twelve fictional Northstar policy entries, authored for this project. They are not sourced from BANKING77 and must never be represented as real bank policies. Every answer exposes this context.

**Evaluation corpus:** Fifteen author-written retrieval fixtures. This is a smoke suite, not independent human evaluation. Review data and broad answer-quality assessment remain future work.


## Grounding update after observed model failure

An actual Qwen 0.5B smoke run produced an unsupported causal explanation with a valid document ID (retained in `reports/generation-initial-failure.json`). The workflow now requires the automatically released answer to match an exact cited policy passage. Paraphrased or invented drafts are retained for review and withheld from the customer answer. This strict provenance gate reduces flexibility; it is not a learned semantic-entailment model. Local generation currently selects a policy passage in structured JSON. Free-form answer generation needs human approval or a separately validated entailment system. Earlier references to citation-ID-only verification describe the underlying check; the final workflow additionally applies this exact-passage gate.

The final local Transformers adapter also uses a token-trie constraint: the language model can select only schema-valid responses containing an exact supplied policy passage. This is evidence-constrained generation, not free-form summarization. Set `SUPPORTIQ_CONSTRAIN_GENERATION=0` for experimental free-form drafts; the strict provenance gate will withhold any draft that does not exactly match a cited passage. Ollama drafts use the same release gate.
