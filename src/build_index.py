"""
- Builds BM25 index (rank_bm25) and dense embedding index (FAISS) using sentence-transformers.
- Saves indices and mapping files to output_dir
"""

import argparse
import os
import json
from utils import read_jsonl, simple_tokenize, write_jsonl
from rank_bm25 import BM25Okapi
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from typing import List

def build_bm25(passages):
    # Combine relevant fields for tokenization
    tokenized = [simple_tokenize(p["question"] + " " + p["answer"] + " " + p.get("context", "")) for p in passages]
    bm25 = BM25Okapi(tokenized)
    return bm25, tokenized

def build_faiss(passages, model_name="sentence-transformers/all-MiniLM-L6-v2", index_path=None):
    texts = [p["question"] + " " + p["answer"] + " " + p.get("context", "") for p in passages]
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner-product; we'll normalize
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index, embeddings, model

def save_mapping(passages, output_dir):
    # Save useful metadata
    mapping = {
        i: {
            "id": passages[i].get("id", str(i)),
            "question": passages[i]["question"],
            "answer": passages[i]["answer"],
            "context": passages[i].get("context", "")
        }
        for i in range(len(passages))
    }
    with open(os.path.join(output_dir, "mapping.json"), "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

def save_bm25(tokenized, output_dir):
    import pickle
    with open(os.path.join(output_dir, "bm25_tokenized.pkl"), "wb") as f:
        pickle.dump(tokenized, f)

def save_faiss(index, output_dir):
    faiss.write_index(index, os.path.join(output_dir, "faiss.index"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="processed jsonl of passages")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    passages = list(read_jsonl(args.input))
    print(f"Loaded {len(passages)} passages")
    print("Example entry:", passages[0])  # Sanity check

    # BM25
    bm25, tokenized = build_bm25(passages)
    save_bm25(tokenized, args.output_dir)

    # FAISS
    index, embeddings, model = build_faiss(passages, model_name=args.embedding_model)
    save_faiss(index, args.output_dir)
    save_mapping(passages, args.output_dir)

    print("Indices saved to", args.output_dir)
