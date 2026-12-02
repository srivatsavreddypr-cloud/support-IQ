# How to present SupportIQ honestly

## A 60-second explanation

“I built a research platform for support-query understanding and grounded response generation. I benchmarked classical classifiers and neural networks on BANKING77, selected a classifier on validation data, calibrated its confidence, and separated low-confidence requests from supported answers. The RAG workflow combines retrieval, optional neural reranking, local generation, and citation-reference checks. The frontend exposes evidence and execution traces rather than hiding the decision. I evaluated classification on the official test set; the policy-response suite is explicitly a small fictional smoke test.”

Use `reports/` for exact results. Never claim real customer savings, sales improvements, production traffic, or verified resolution rates from these offline experiments.

## Questions to be ready for

1. Why macro-F1 instead of accuracy? Explain per-class averaging and how confused adjacent intents matter.
2. Why did a linear model beat some neural models? Discuss sparse lexical signals, small data, pretraining capacity, training budget, and validation curves.
3. Why does the calibrated winner differ from the table row? Calibration can change argmax; the table shows raw models and the headline shows the served artifact.
4. What leaks information? Fitting TF-IDF/SVD on test text, splitting paraphrases across partitions, tuning on test scores, or generating training examples from test questions.
5. How is the abstention threshold chosen? It is estimated on separate data to meet a precision target; that target is not guaranteed under distribution shift.
6. What does confidence mean outside the known intents? A closed-set probability can be high for out-of-domain text. The evidence gate helps but is not a full OOD solution.
7. Why RRF? It combines rank orders without assuming BM25 and cosine scores share a calibrated scale.
8. Why a cross-encoder? It scores query–document interactions jointly, at a higher per-candidate cost than independently encoded retrieval.
9. What does the citation verifier prove? Only that returned IDs refer to supplied evidence. It does not prove each claim follows from that evidence.
10. What did distillation do here? Read the teacher/student reports, including cases where validation did not improve. Explain the KL + cross-entropy objective.
11. Why LangGraph? Explicit, testable branches and state transitions. Do not claim durable checkpointing just because the library supports it.
12. What would you change for production? Authentication/tenant isolation, realistic corpora, independent evaluations, model-serving queues, privacy controls, load tests, monitoring, and rollback.

## Suggested demo

1. Open Overview and explain that numbers come from completed runs.
2. Open Model lab; compare the validation-selected SVM, TextCNN, and compact Transformer.
3. Open a model record and explain its learning curve or hyperparameters.
4. Analyze a duplicate-charge query. Open its cited policy and inspect the execution trace.
5. Ask an unrelated question; show the review path.
6. Run retrieval evaluation and explicitly explain the fixture limitation.
7. Show a failing test or failure case you fixed, then the reproducible command.

## Resume wording

Use a concrete, measured statement, for example:

“Built a full-stack support intelligence platform benchmarking eight classical classifiers and multiple PyTorch architectures on BANKING77; deployed a validation-selected, calibrated classifier with approximately 88.0% test macro-F1 across 3,080 queries, alongside hybrid retrieval, local generation, and an inspectable LangGraph workflow.”

Add distillation or latency numbers only after reading the exact reports and stating the device/protocol. The project demonstrates relevant work; it does not establish eligibility for a particular salary or guarantee interview selection.


## Grounding update after observed model failure

An actual Qwen 0.5B smoke run produced an unsupported causal explanation with a valid document ID (retained in `reports/generation-initial-failure.json`). The workflow now requires the automatically released answer to match an exact cited policy passage. Paraphrased or invented drafts are retained for review and withheld from the customer answer. This strict provenance gate reduces flexibility; it is not a learned semantic-entailment model. Local generation currently selects a policy passage in structured JSON. Free-form answer generation needs human approval or a separately validated entailment system. Earlier references to citation-ID-only verification describe the underlying check; the final workflow additionally applies this exact-passage gate.

The final local Transformers adapter also uses a token-trie constraint: the language model can select only schema-valid responses containing an exact supplied policy passage. This is evidence-constrained generation, not free-form summarization. Set `SUPPORTIQ_CONSTRAIN_GENERATION=0` for experimental free-form drafts; the strict provenance gate will withhold any draft that does not exactly match a cited passage. Ollama drafts use the same release gate.
