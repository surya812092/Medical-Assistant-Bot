# Medical Assistant Bot - Detailed README

**Author:** Surya Shasank

**Project overview**

This repository implements a compact, pragmatic Retrieval-Augmented Generation (RAG) pipeline for medical question answering with an *extractive-first* strategy: surface symptom- or fact-bearing sentences from retrieved documents (with citations) and only fall back to a constrained generator (Flan‑T5) when extractive evidence is insufficient.

The codebase is intentionally modular so components can be swapped, upgraded, or fine-tuned independently.

---

## What's included (code map)

All the important project files are in `src/`:

* `src/rag_pipeline.py` - **Core**: `SimpleRAG` class implementing hybrid retrieval (BM25 + FAISS dense), optional CrossEncoder reranking, extractive symptom detection, and generator fallback. Key functions:

  * `hybrid_retrieve(query, top_k, bm25_weight)` - fuses dense + BM25 candidates.
  * `rerank(query, candidate_indices, top_k)` - uses CrossEncoder when available; BM25 proxy otherwise.
  * `extract_symptoms_from_docs(query, top_doc_indices, disease_terms)` - returns sentences likely to be symptoms.
  * `generate_answer(query, top_doc_indices, disease_terms)` - calls Flan‑T5 with a constrained prompt.
  * `answer(query, ...)` - orchestration: retrieve -> rerank -> extract -> fallback generate; returns `answer`, `citations`, and `confidence`.

* `src/evaluate.py` - evaluation harness: runs the pipeline on a JSONL dataset and saves outputs:

  * `evaluate_with_detailed_output(rag, dataset, ...)` computes Recall\@k, MRR, EM, F1, BLEU, ROUGE-1, BERTScore, and saves CSV/JSONL and DOCX/HTML reports.

* `src/build_index.py` - helper (expected) to build `bm25_tokenized.pkl` and `faiss.index` from preprocessed data.

* `src/data_preprocess.py` - data cleaning and simple tokenization.

* `src/utils.py` - utilities like `read_jsonl()` and `simple_tokenize()`.

* `indices/` (expected) - contains `mapping.json`, `bm25_tokenized.pkl`, `faiss.index` produced by `build_index.py`.

* `data/` - example datasets, e.g., `eval_sample.jsonl` (question/answer pairs) used by `evaluate.py`.

---

## Design & data flow

1. **Preprocessing**: `data_preprocess.py` cleans raw JSONL, normalizes text, optionally splits long docs into chunks. The output is used to build indexes.
2. **Indexing**: `build_index.py` (or your custom script) creates:

   * `mapping.json` - document records (title/context/answer) keyed by string doc id.
   * `bm25_tokenized.pkl` - list-of-token-lists for BM25.
   * `faiss.index` - FAISS index of normalized dense embeddings.
3. **Query**: `SimpleRAG.answer(query)` does:

   * Hybrid retrieval to collect candidates.
   * Optional CrossEncoder rerank for better precision.
   * Extractive pass: scan top docs for sentences that contain disease term or symptom keywords.
   * If extraction yields items, return them with doc citations. Else, if confidence is sufficient, call `generate_answer` (Flan‑T5) with a strict prompt.

This flow deliberately favors traceability: when symptoms are extracted, they map directly to source sentences and doc ids.

---

## How to run (quick)

1. Setup env:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Preprocess and build index (example):

```bash
python src/data_preprocess.py --input data/raw.jsonl --output data/processed.jsonl
python src/build_index.py --input data/processed.jsonl --output_dir indices
```

3. Quick test query:

```bash
python -c "from src.rag_pipeline import SimpleRAG; rag=SimpleRAG(index_dir='indices'); print(rag.answer('What are the symptoms of Pseudopelade of Brocq?', auto_print_docs=True))"
```

4. Evaluate:

```bash
python src/evaluate.py --input data/eval_sample.jsonl --index_dir indices --save_results
```

---

## Configuration and tuning

* **Embedding model**: default is `sentence-transformers/all-MiniLM-L6-v2`. Swap to `all-mpnet-base-v2` for better retrieval (slow/more memory).
* **Generator**: default `google/flan-t5-base`; swap to larger LMs if GPU available.
* **BM25 vs dense weighting**: control `bm25_weight` in `hybrid_retrieve()`.
* **CrossEncoder**: optional - install `sentence-transformers` CrossEncoder and provide `cross-encoder/ms-marco-MiniLM-L-6-v2` to improve rerank.
* **Confidence threshold**: `compute_confidence_from_scores()` is used in `answer()` - tune threshold (e.g., 0.2) to control abstention.

---

## Evaluation summary (what to look for)

* **Retrieval**: Recall\@k (k=1,5,10) and MRR. These indicate whether evidence is retrievable. If Recall\@5 is low, generator will likely hallucinate.
* **Generation**: EM, token-F1, BLEU/ROUGE/BERTScore are complementary. For medical correctness, add human review: automated metrics are noisy.

---

## Suggested refactors & engineering improvements

I've reviewed the code and recommend the following concrete refactors to improve maintainability, testability, and production-readiness:

1. **Configuration file**: move hyperparameters (model names, `top_k` values, BM25 weight, thresholds) to a `config.yaml` or `pyproject.cfg` and inject via constructor; avoid hardcoding in `SimpleRAG.__init__`.

2. **Type hints and docstrings**: add `typing` hints consistently and expand docstrings for public methods - this aids IDEs and static analyzers.

3. **Small modular functions**: split `generate_answer()` prompt construction into its own function (e.g., `build_generator_prompt(query, docs, disease_terms)`) to make prompt testing / A/B easier.

4. **Index abstraction**: wrap FAISS and BM25 operations behind a small `IndexStore` class to centralize index I/O and make mocking easier for tests.

5. **Unit tests & CI**: add pytest unit tests for `simple_tokenize`, `extract_symptoms_from_docs` (with synthetic mapping), and a mocked `SimpleRAG` pipeline using small in-memory indices. Add GitHub Actions to run tests.

6. **Logging**: ensure structured logging (e.g., JSON) with different log levels; remove `print()` in favor of `logger.debug/info/warn` so outputs can be captured in logs.

7. **Error handling**: centralize try/except for model loading and fallbacks; return structured errors in `answer()` instead of strings for easier downstream handling.

8. **Prompt safety layer**: sanitize doc snippets before injecting them into the prompt to avoid control tokens or accidental injection.

9. **Packaging**: add a `setup.py` or `pyproject.toml` and entry points to allow `pip install -e .` and run CLI as `medical-assistant`.

10. **Performance**: for production, persist sentence-transformer encoder and generator models using caching; consider quantized models for CPU inference.

---

## Future work & improvements

* **Domain fine-tuning**: fine-tune bi-encoder/cross-encoder on labeled (query, passage) pairs; fine-tune generator on paired (context, concise answer) datasets.
* **NER & structured extraction**: integrate an NER pipeline for disease/term extraction to replace naive heuristics.
* **Calibration & abstention**: implement a calibrated classifier for answerability; abstain when the pipeline is low-confidence and instruct user to consult a clinician.
* **Human-in-the-loop**: add an annotation UI for rapid human verification and dataset expansion.
* **Scale & infra**: migrate FAISS to IVF/HNSW and add a lightweight microservice interface (FastAPI) with request logging, rate limiting, and monitoring.

---

