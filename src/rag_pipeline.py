#!/usr/bin/env python3
"""
Improved SimpleRAG with extractive-first symptom extraction.

This file contains:
- A small hybrid retrieval stack (BM25 + FAISS dense retrieval via sentence-transformers).
- Optional re-ranking with a CrossEncoder (if available).
- An "extractive-first" symptom extractor that returns symptom-like sentences with citations.
- A generator fallback that uses a seq2seq model (Flan-T5) to produce a concise answer when extraction fails.

Usage example:
    python src/rag_pipeline.py --index_dir indices --query "What are the symptoms of Pseudopelade of Brocq?" --auto_print_docs

Notes:
- This script assumes prebuilt indices and mapping files exist in `index_dir`.
- I kept the operational behaviour unchanged — I only added comments and docstrings for clarity / maintainability.
"""

import os
import json
import numpy as np
import pickle
import logging
import re
from typing import List, Tuple

import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# CrossEncoder import is optional; keep graceful fallback if it's not installed.
try:
    from sentence_transformers import CrossEncoder
    _HAS_CROSS = True
except Exception:
    _HAS_CROSS = False

from rank_bm25 import BM25Okapi

# ----------------------------
# Logging configuration
# ----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------
# Small utility helpers
# ----------------------------
def simple_tokenize(text: str):
    """
    Minimal tokenizer used for BM25 queries: lowercases and splits on whitespace.
    Kept intentionally simple because BM25 tokenization used at index time was simple.
    """
    return text.lower().split()

def normalize_scores(scores):
    """
    Min-max normalize a numpy array of scores to [0, 1]. Returns zeros if range is degenerate.
    Useful for fusing dense and sparse scores that have different scales.
    """
    scores = np.array(scores, dtype=float)
    if scores.size == 0:
        return scores
    min_val = np.min(scores)
    max_val = np.max(scores)
    if max_val - min_val == 0:
        return np.zeros_like(scores)
    return (scores - min_val) / (max_val - min_val)

def compute_confidence_from_scores(scores: List[float]) -> float:
    """
    Heuristic confidence estimate based on the top few rerank scores.
    - If no scores provided -> confidence 0
    - Take top 3 scores (or fewer if not available), apply a logistic transform if scores
      are in an unfamiliar range, then average and clamp to [0,1].
    Return a rounded float with 3 decimals.
    """
    if not scores:
        return 0.0
    arr = np.array(scores, dtype=float)
    sorted_desc = np.sort(arr)[::-1]
    topk = sorted_desc[:3]
    # If the values look unbounded / outside expected range, squash with sigmoid
    if np.nanmin(sorted_desc) < -1 or np.nanmax(sorted_desc) > 2:
        topk = 1.0 / (1.0 + np.exp(-topk))
    mean_topk = float(np.nanmean(topk))
    # ensure in [0, 1]
    return round(float(max(0.0, min(mean_topk, 1.0))), 3)

# ----------------------------
# Sentence splitting and symptom keywords
# ----------------------------
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[\.\?\!])\s+')

# Domain-specific symptom keywords (small lexicon). Expand as needed.
SYMPTOM_KEYWORDS = [
    "hair", "alopecia", "scarring", "scar", "patch", "patchy", "scalp",
    "itch", "itching", "pruritus", "pain", "erythema", "inflammation",
    "atrophy", "perifollicular", "follicular", "loss", "shedding", "bald",
    "reced", "thinning", "breakage", "tender"
]

def sentence_contains_symptom_terms(sentence: str, disease_terms: List[str]) -> bool:
    """
    Decide whether a sentence is likely symptom-bearing.
    - Return True if any disease term is present or any symptom keyword is present.
    - Use lowercase matching; this is intentionally permissive because we want recall.
    """
    s = sentence.lower()
    # If sentence mentions the disease explicitly, treat it as relevant.
    for d in disease_terms:
        if d.lower() in s:
            return True
    # If sentence contains any of our symptom keywords, mark it as relevant.
    for kw in SYMPTOM_KEYWORDS:
        if kw in s:
            return True
    return False

# ----------------------------
# Core SimpleRAG class
# ----------------------------
class SimpleRAG:
    """
    SimpleRAG encapsulates:
      - loading index assets (mapping, BM25 tokenized texts, FAISS index)
      - hybrid retrieval (BM25 + dense)
      - optional cross-encoder reranking
      - extractive-first symptom detection
      - generator fallback when extraction fails
    """

    def __init__(
        self,
        index_dir: str = "indices",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        generator_model: str = "google/flan-t5-base",
        top_k: int = 5,
    ):
        # Store config
        self.index_dir = index_dir
        self.top_k = top_k

        # Load mapping.json (document metadata and text fields)
        mapping_path = os.path.join(index_dir, "mapping.json")
        logger.info("Loading mapping from %s", mapping_path)
        with open(mapping_path, "r", encoding="utf-8") as f:
            self.mapping = json.load(f)

        # Load BM25 tokenized corpus (this was pre-tokenized at index time)
        bm25_path = os.path.join(index_dir, "bm25_tokenized.pkl")
        logger.info("Loading BM25 tokenized data from %s", bm25_path)
        with open(bm25_path, "rb") as f:
            self.bm25_tokenized = pickle.load(f)

        # Initialize rank_bm25 object for quick BM25 scoring
        self.bm25 = BM25Okapi(self.bm25_tokenized)

        # Load FAISS index (dense vector index)
        faiss_path = os.path.join(index_dir, "faiss.index")
        logger.info("Loading FAISS index from %s", faiss_path)
        self.faiss_index = faiss.read_index(faiss_path)

        # SentenceTransformer embedder for dense retrieval queries
        logger.info("Loading embedding model: %s", embedding_model)
        self.embedder = SentenceTransformer(embedding_model)

        # Optionally load CrossEncoder for stronger reranking
        self.cross = None
        if _HAS_CROSS:
            try:
                logger.info("Loading CrossEncoder model: %s", cross_encoder_model)
                self.cross = CrossEncoder(cross_encoder_model)
            except Exception as e:
                # If it fails, simply continue without cross encoder
                logger.warning("Failed to load CrossEncoder (%s) — continuing without it. Error: %s", cross_encoder_model, e)
                self.cross = None

        # Generator (seq2seq) used as fallback to generate structured symptom bullets.
        logger.info("Loading Generator model: %s", generator_model)
        self.gen_tokenizer = AutoTokenizer.from_pretrained(generator_model)
        self.generator = AutoModelForSeq2SeqLM.from_pretrained(generator_model)

        # Device handling — if torch and CUDA available, move generator to GPU
        try:
            import torch
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                self.generator.to(self.device)
                logger.info("Moved generator to GPU.")
            else:
                self.device = torch.device("cpu")
                logger.info("Generator on CPU.")
        except Exception:
            # If PyTorch import / check fails, default to CPU device placeholder
            self.device = "cpu"
            logger.info("PyTorch not available or GPU check failed; generator left on CPU.")

    # ----------------------------
    # Retrieval: hybrid dense + BM25
    # ----------------------------
    def hybrid_retrieve(self, query: str, top_k: int = 50, bm25_weight: float = 0.5) -> List[int]:
        """
        Hybrid retrieval:
          1) BM25 scores from pre-tokenized corpus
          2) FAISS dense search using sentence-transformers
          3) Fuse candidate set and score them using a weighted sum (bm25_weight)
          4) Return top_k candidate document ids

        We return the document indices as ints (these correspond to keys in mapping).
        """
        # BM25 scores for the tokenized query
        q_tok = simple_tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tok)
        bm25_scores = np.array(bm25_scores, dtype=float)
        bm25_norm = normalize_scores(bm25_scores)  # not used directly, kept for possible future fusion

        # Dense embedding search
        q_emb = self.embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        D, I = self.faiss_index.search(q_emb, top_k)
        # D: distances/scores, I: indices; both are batched (batch size 1 here)
        D = np.array(D)[0]
        I = np.array(I)[0].tolist()

        # Convert dense results into pairs (doc_id, score)
        dense_pairs = []
        for idx_pos, idx in enumerate(I):
            if int(idx) == -1:
                # FAISS returns -1 for empty results
                continue
            dense_pairs.append((int(idx), float(D[idx_pos])))

        dense_ids = [p[0] for p in dense_pairs]
        dense_scores = {p[0]: p[1] for p in dense_pairs}

        # Get top BM25 document ids (by score)
        bm25_top = np.argsort(bm25_scores)[-top_k:][::-1].tolist()

        # Create candidate union set and fuse scores
        candidate_set = set(dense_ids) | set(bm25_top)
        fused = []
        for cid in candidate_set:
            bm25_score = float(bm25_scores[cid]) if 0 <= cid < len(bm25_scores) else 0.0
            dense_score = float(dense_scores.get(cid, 0.0))
            fused_score = bm25_weight * bm25_score + (1.0 - bm25_weight) * dense_score
            fused.append((cid, fused_score))

        # Sort by fused score descending and return top_k ids
        sorted_candidates = sorted(fused, key=lambda x: x[1], reverse=True)
        top_candidates = [int(cid) for cid, _ in sorted_candidates[:top_k]]
        logger.info("Hybrid retrieval top candidates: %s", top_candidates[:min(20, len(top_candidates))])
        return top_candidates

    # ----------------------------
    # Reranking: optional cross encoder or BM25 proxy
    # ----------------------------
    def rerank(self, query: str, candidate_indices: List[int], top_k: int = 5) -> Tuple[List[int], List[float]]:
        """
        Rerank candidate documents:
          - If CrossEncoder is available, use it to score (query, doc_text) pairs.
          - Otherwise fall back to a BM25-based proxy ranking for speed / simplicity.

        Returns:
          - top_ids: list of document ids after reranking (length <= top_k)
          - top_scores: corresponding scores
        """
        if not candidate_indices:
            return [], []

        # If cross encoder is not available, use BM25 as a lightweight proxy
        if self.cross is None:
            logger.info("CrossEncoder not available — using BM25 proxy for reranking.")
            q_tok = simple_tokenize(query)
            bm_scores = self.bm25.get_scores(q_tok)
            pairs = []
            for cid in candidate_indices:
                score = float(bm_scores[cid]) if 0 <= cid < len(bm_scores) else 0.0
                pairs.append((cid, score))
            pairs = sorted(pairs, key=lambda x: x[1], reverse=True)[:top_k]
            top_ids = [int(x[0]) for x in pairs]
            top_scores = [float(x[1]) for x in pairs]
            logger.info("Rerank (BM25 proxy) top candidates: %s", top_ids)
            return top_ids, top_scores

        # Build pairs for cross encoder: (query, doc_text)
        pairs = []
        for cid in candidate_indices:
            entry = self.mapping.get(str(int(cid)), {})
            # Use context + answer fields (trim to avoid very long texts)
            text = (entry.get("context", "") or "") + "\n" + (entry.get("answer", "") or "")
            if len(text) > 4000:
                text = text[:4000]
            pairs.append([query, text])

        try:
            scores = self.cross.predict(pairs)
        except Exception as e:
            # If cross encoder fails for any reason, fall back to the BM25 proxy path
            logger.warning("CrossEncoder.predict failed: %s. Falling back to BM25 proxy.", e)
            return self.rerank(query, candidate_indices, top_k=top_k)

        idx_score_pairs = list(zip(candidate_indices, scores))
        idx_score_pairs = sorted(idx_score_pairs, key=lambda x: x[1], reverse=True)
        top_pairs = idx_score_pairs[:top_k]
        top_ids = [int(x[0]) for x in top_pairs]
        top_scores = [float(x[1]) for x in top_pairs]

        logger.info("Rerank top candidates: %s", top_ids)
        return top_ids, top_scores

    # ----------------------------
    # Extractive symptom detection
    # ----------------------------
    def extract_symptoms_from_docs(self, query: str, top_doc_indices: List[int], disease_terms: List[str]) -> List[Tuple[str, int]]:
        """
        Scan top documents and pick sentences that look like symptom descriptions.

        Process:
          - For each doc in top_doc_indices (up to the first 10), combine title/context/answer into text.
          - Split into sentences with a simple regex.
          - Keep sentences with length >= 20 characters and that match disease or symptom keywords.
          - Deduplicate similar sentences (using a short prefix key) so we don't repeat near-duplicates.

        Returns:
          List of tuples (sentence_text, doc_id).
        """
        found = []
        seen = set()
        for cid in top_doc_indices[:10]:
            entry = self.mapping.get(str(int(cid)), {})
            # Aggregate main text fields; some entries may omit fields so use safe .get defaults
            text = " ".join([
                entry.get("title", "") or "",
                entry.get("context", "") or "",
                entry.get("answer", "") or ""
            ]).strip()
            if not text:
                continue
            # Sentence splitting (naive but effective for clinical text paragraphs)
            sentences = _SENTENCE_SPLIT_RE.split(text)
            for s in sentences:
                s_clean = s.strip()
                # skip very short sentences and trivial lines
                if len(s_clean) < 20:
                    continue
                if sentence_contains_symptom_terms(s_clean, disease_terms):
                    # Use a short prefix + doc id as deduplication key
                    key = (s_clean[:200].lower(), cid)
                    if key in seen:
                        continue
                    seen.add(key)
                    found.append((s_clean, int(cid)))
        # Return collected sentence-doc pairs
        return found

    # ----------------------------
    # Generator fallback
    # ----------------------------
    def generate_answer(self, query: str, top_doc_indices: List[int], disease_terms: List[str]) -> str:
        """
        If extraction fails or user expects a synthesized answer, build a compact context
        and ask the generator to produce symptom bullets.

        Important:
        - We log a trimmed context for debugging so we can inspect what the generator saw.
        - The prompt is purposely strict: ask for ONLY symptoms and for an exact string when
          no reliable information is present. This reduces hallucination risk.
        """
        docs = []
        for rank, cid in enumerate(top_doc_indices[:5], start=1):
            entry = self.mapping.get(str(int(cid)), {})
            ctx = (entry.get("context", "") or "").strip()
            ans = (entry.get("answer", "") or "").strip()
            # Format each snippet so generator output can contain citation tags like [DOC1=id:6201]
            snippet_text = f"[DOC{rank}=id:{cid}] {ctx[:600]} {ans[:600]}"
            docs.append(snippet_text)

        context = "\n\n".join(docs)
        # Debug: log the context so operators can see what was fed to the generator (trimmed)
        logger.info("Generator context (trimmed):\n%s", context[:2000])

        # A constrained prompt to reduce hallucination and to force "No reliable information..." when appropriate.
        prompt = (
            f"Question: {query}\n\n"
            f"Context:\n{context}\n\n"
            "Instructions: Provide ONLY the symptoms directly associated with the condition named in the question. "
            "Respond with short bullet points. For each symptom, include the source citation tag (e.g., [DOC1=id:6201]). "
            "If the context does not provide reliable information about the condition, respond exactly: "
            "'No reliable information in retrieved documents.'"
        )

        # Tokenize prompt and move tensors to device if available
        inputs = self.gen_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        try:
            import torch
            if isinstance(self.device, torch.device):
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
        except Exception:
            # If any tensor/device handling fails, proceed on CPU tensors
            pass

        # Generate with beam search and simple anti-repetition heuristics
        outputs = self.generator.generate(
            **inputs,
            max_length=256,
            num_beams=6,
            no_repeat_ngram_size=3,
            early_stopping=True,
            do_sample=False
        )

        # Decode and do a simple sanity check on the content
        answer = self.gen_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        lower_answer = answer.lower()
        # If generator explicitly indicates "no reliable information" or produced something tiny and unrelated,
        # return the exact sentinel string (to stay consistent with instructions).
        if ("no reliable information" in lower_answer) or (len(answer) < 20 and "pseudopelade" not in lower_answer):
            return "No reliable information in retrieved documents."
        return answer

    # ----------------------------
    # Helper to print docs (debug / transparency)
    # ----------------------------
    def print_top_docs(self, doc_ids: List[int]):
        """
        Nicely print snippets from top documents (title/context/answer) for debugging or human inspection.
        This is intended to be called only when `auto_print_docs` is True.
        """
        for idx in doc_ids:
            entry = self.mapping.get(str(int(idx)), {})
            title = entry.get("title", "<no title>")
            ctx_snip = (entry.get("context", "") or "")[:1500]
            ans_snip = (entry.get("answer", "") or "")[:1500]
            print(f"\n--- DOC id:{idx} title: {title} ---")
            print("Context snippet:\n", ctx_snip)
            print("Answer snippet:\n", ans_snip)
            print("--- end ---\n")

    # ----------------------------
    # Main answer orchestration
    # ----------------------------
    def answer(self, query: str, top_k_hybrid: int = 50, top_k_rerank: int = 5, auto_print_docs: bool = False):
        """
        Orchestrate retrieval, extraction, and (if necessary) generation.

        Flow:
          1) Build disease search terms heuristically (we add "pseudopelade" variants because
             this script is commonly used for that disease). In practice, you may extract from
             the query or a named-entity recognizer.
          2) Hybrid retrieve candidate docs.
          3) Rerank candidates.
          4) Try extractive-first symptom extraction.
             - If we find useful sentences, return them with doc citations and a confidence score.
          5) If nothing found and confidence is below a threshold, return an uncertainty message.
          6) Otherwise, call generator fallback and return its output.
        """
        logger.info("Answering query: %s", query)

        # Heuristic disease term list: include common variants and the original query text
        disease_terms = []
        # The code previously targeted Pseudopelade specifically; keep those hints while also adding the query.
        disease_terms.append("pseudopelade of brocq")
        disease_terms.append("pseudopelade")
        disease_terms.append(query.lower())

        # Hybrid retrieval (BM25 + dense)
        candidate_ids = self.hybrid_retrieve(query, top_k=top_k_hybrid)
        # Rerank and take top N
        top_ids, top_scores = self.rerank(query, candidate_ids, top_k=top_k_rerank)

        # Compute a small heuristic confidence metric from the reranker scores
        confidence = compute_confidence_from_scores(top_scores)
        logger.info("Confidence score: %.3f", confidence)

        # Extractive-first: look for symptom-bearing sentences in the top docs
        extracted = self.extract_symptoms_from_docs(query, top_ids, disease_terms)
        if extracted:
            # Build bullets and deduplicate
            bullets = []
            seen_text = set()
            for sent, cid in extracted:
                s_clean = sent.strip()
                if s_clean in seen_text:
                    continue
                seen_text.add(s_clean)
                # Provide a simple inline citation with the doc id
                bullets.append(f"- {s_clean}  [{cid}]")
            answer_text = "Extracted symptoms from retrieved docs:\n" + "\n".join(bullets)
            # Optionally print docs for debugging (useful when developing index / corpus)
            if auto_print_docs:
                print("\n--- Top documents used for extraction ---")
                self.print_top_docs(top_ids)
            return {"answer": answer_text, "citations": [str(i) for i in top_ids], "confidence": confidence}

        # If we couldn't extract anything and confidence is low, return early to avoid hallucination
        if confidence < 0.20:
            return {
                "answer": "I'm not confident in the information retrieved. Please clarify or try a different query.",
                "citations": [],
                "confidence": confidence,
            }

        # Otherwise, fall back to generator to synthesize an answer from context
        if auto_print_docs:
            print("\n--- Top documents used for generation ---")
            self.print_top_docs(top_ids)

        gen_answer = self.generate_answer(query, top_ids, disease_terms)
        return {"answer": gen_answer, "citations": [str(i) for i in top_ids], "confidence": confidence}


# ----------------------------
# CLI entrypoint
# ----------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_dir", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top_k_hybrid", type=int, default=50)
    parser.add_argument("--top_k_rerank", type=int, default=5)
    parser.add_argument("--auto_print_docs", action="store_true", help="Print top reranked docs for debugging / transparency")
    args = parser.parse_args()

    # Instantiate the pipeline and answer the query
    rag = SimpleRAG(index_dir=args.index_dir)
    result = rag.answer(args.query, top_k_hybrid=args.top_k_hybrid, top_k_rerank=args.top_k_rerank, auto_print_docs=args.auto_print_docs)

    # Print results in a readable way for CLI
    print("\nAnswer:\n", result["answer"])
    print("\nCitations:", result["citations"])
    print("Confidence:", result["confidence"])

if __name__ == "__main__":
    main()
