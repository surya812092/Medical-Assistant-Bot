import csv
import json
import argparse
from utils import chunk_text

def csv_to_passages(input_csv, output_jsonl, encoding="utf-8", max_words=200, stride=50):
    """
    Convert CSV data into JSONL passages for RAG training.
    Supports:
        - question, context, answer
        - question, answer (uses answer as context)
    """
    with open(input_csv, "r", encoding=encoding) as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames)

        # Detect format
        if {"question", "context", "answer"}.issubset(fields):
            mode = "qca"  # Has context
        elif {"question", "answer"}.issubset(fields):
            mode = "qa"   # No context, use answer as context
        else:
            raise ValueError(f"Could not detect expected columns. Found: {reader.fieldnames}")

        out_records = []
        record_id = 1

        for row in reader:
            question = row["question"].strip()
            answer = row["answer"].strip()
            context = row["context"].strip() if mode == "qca" else answer  # fallback

            # Break context into overlapping passages
            for chunk in chunk_text(context, max_words, stride):
                out_records.append({
                    "id": str(record_id),
                    "question": question,
                    "answer": answer,
                    "context": chunk,
                    "text": question + " " + chunk  # REQUIRED for RAG pipeline
                })
                record_id += 1

    # Save as JSONL
    with open(output_jsonl, "w", encoding="utf-8") as out_f:
        for rec in out_records:
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[INFO] Processed {len(out_records)} passages and saved to {output_jsonl}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess CSV into JSONL passages")
    parser.add_argument("--input", type=str, required=True, help="Path to input CSV file")
    parser.add_argument("--output", type=str, required=True, help="Path to output JSONL file")
    parser.add_argument("--encoding", type=str, default="utf-8", help="File encoding (default: utf-8)")
    parser.add_argument("--max_words", type=int, default=200, help="Max words per passage")
    parser.add_argument("--stride", type=int, default=50, help="Word overlap between passages")
    args = parser.parse_args()

    csv_to_passages(
        args.input,
        args.output,
        encoding=args.encoding,
        max_words=args.max_words,
        stride=args.stride
    )

