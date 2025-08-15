"""
utils.py
Helper utilities for reading/writing JSONL, tokenization, simple scoring helpers.
"""

import json
import re
from typing import List, Dict

def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def write_jsonl(items, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

_TOKEN_RE = re.compile(r"\w+")

def simple_tokenize(text: str) -> List[str]:
    if text is None:
        return []
    text = text.lower()
    return _TOKEN_RE.findall(text)

def normalize_scores(scores):
    import numpy as np
    arr = np.array(scores, dtype=float)
    if arr.max() - arr.min() < 1e-12:
        return [0.0 for _ in arr]
    arr = (arr - arr.min()) / (arr.max() - arr.min())
    return arr.tolist()

def chunk_text(text, max_words=200, stride=50):
    """
    Splits a text into overlapping chunks of max_words, with a stride overlap.
    Example: max_words=200, stride=50 means each chunk will be up to 200 words
    and overlap with the previous by 50 words.
    """
    words = re.findall(r'\S+', text)
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + max_words, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end == len(words):
            break  # no more words left
        start += max_words - stride  # move forward but keep overlap

    return chunks
