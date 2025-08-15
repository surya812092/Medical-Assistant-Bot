#!/usr/bin/env python3
"""
Evaluation script for SimpleRAG that writes human-readable outputs.

Outputs when --save_results is provided:
 - evaluation_results.csv                 (summary for spreadsheet)
 - evaluation_results_detailed.jsonl      (per-example JSON for debugging)
 - evaluation_results.docx                (human-readable Word document) OR
 - evaluation_report.html                 (fallback if python-docx not installed)

Usage:
 python src/evaluate.py --input data/eval_sample.jsonl --index_dir indices --save_results
"""
import argparse
import csv
import json
import os
import textwrap
from utils import read_jsonl, simple_tokenize
from rag_pipeline import SimpleRAG
import numpy as np
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
from bert_score import score as bert_score

# Optional: python-docx for Word output; fallback to HTML if missing
try:
    from docx import Document
    from docx.shared import Pt
    DOCX_AVAILABLE = True
except Exception:
    DOCX_AVAILABLE = False

# ----------------- Metrics utilities -----------------
def exact_match(pred: str, gold: str) -> int:
    return int((pred or "").strip().lower() == (gold or "").strip().lower())

def f1_score(pred: str, gold: str) -> float:
    p_tokens = simple_tokenize(pred or "")
    g_tokens = simple_tokenize(gold or "")
    if not p_tokens or not g_tokens:
        return 1.0 if p_tokens == g_tokens else 0.0
    common = set(p_tokens) & set(g_tokens)
    num_same = sum(min(p_tokens.count(t), g_tokens.count(t)) for t in common)
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_tokens)
    recall = num_same / len(g_tokens)
    return 2 * precision * recall / (precision + recall)

def bleu_score(pred: str, gold: str) -> float:
    pred_tokens = (pred or "").split()
    gold_tokens = [(gold or "").split()]
    try:
        return sentence_bleu(gold_tokens, pred_tokens)
    except Exception:
        return 0.0

def rouge_score(pred: str, gold: str):
    scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
    try:
        return scorer.score(gold or "", pred or "")
    except Exception:
        return {"rouge1": type("o", (), {"fmeasure": 0.0})()}

def bert_score_func(pred: str, gold: str) -> float:
    try:
        P, R, F1 = bert_score([pred or ""], [gold or ""], lang='en')
        return float(F1.mean().item())
    except Exception:
        return 0.0

# ----------------- I/O helpers -----------------
def _shorten(text: str, limit=800):
    if text is None:
        return ""
    t = str(text).strip()
    if len(t) <= limit:
        return t
    return t[:limit].rstrip() + " ...[truncated]"

def save_summary_csv(records, filename="evaluation_results.csv"):
    fieldnames = [
        "Question", "Gold Answer", "Generated Answer",
        "Recall@1", "Recall@5", "Recall@10", "MRR",
        "EM", "F1", "BLEU", "ROUGE-1", "BERTScore",
        "Retrieved_Doc_IDs", "Top_Reranked_Ids", "Top_Rerank_Scores", "TopDocSnippets"
    ]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for rec in records:
            out = {
                "Question": rec["Question"],
                "Gold Answer": _shorten(rec["Gold Answer"], 1000),
                "Generated Answer": _shorten(rec["Generated Answer"], 2000),
                "Recall@1": rec["Recall@1"],
                "Recall@5": rec["Recall@5"],
                "Recall@10": rec["Recall@10"],
                "MRR": rec["MRR"],
                "EM": rec["EM"],
                "F1": rec["F1"],
                "BLEU": rec["BLEU"],
                "ROUGE-1": rec["ROUGE-1"],
                "BERTScore": rec["BERTScore"],
                "Retrieved_Doc_IDs": ",".join(str(x) for x in rec.get("Retrieved_Doc_IDs", [])),
                "Top_Reranked_Ids": ",".join(str(x) for x in rec.get("Top_Reranked_Ids", [])),
                "Top_Rerank_Scores": ",".join(str(round(float(s),6)) for s in (rec.get("Top_Rerank_Scores") or [])),
                "TopDocSnippets": " ||| ".join([_shorten(s, 600).replace("\n"," ") for s in rec.get("TopDocSnippets", [])])[:3000]
            }
            writer.writerow(out)
    print(f"Saved CSV -> {filename}")

def save_detailed_jsonl(records, filename="evaluation_results_detailed.jsonl"):
    with open(filename, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved JSONL -> {filename}")

def save_docx(detailed_records, filename="evaluation_results.docx"):
    if not DOCX_AVAILABLE:
        raise RuntimeError("python-docx is not installed")
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Calibri'
    style.font.size = Pt(11)

    doc.add_heading("RAG Evaluation Report", level=1)
    doc.add_paragraph("This report lists each evaluated question with metrics, the gold answer, generated answer, and top retrieved doc snippets.\n")

    for i, rec in enumerate(detailed_records, start=1):
        doc.add_heading(f"Q{i}: {rec.get('question', '')}", level=2)

        # Safely get metrics (use defaults when missing)
        r1 = float(rec.get("Recall@1") or 0.0)
        r5 = float(rec.get("Recall@5") or 0.0)
        r10 = float(rec.get("Recall@10") or 0.0)
        mrr = float(rec.get("MRR") or 0.0)
        em = rec.get("EM") or 0
        f1 = float(rec.get("F1") or 0.0)
        bleu = float(rec.get("BLEU") or 0.0)
        rouge = float(rec.get("ROUGE-1") or 0.0)
        bert = float(rec.get("BERTScore") or 0.0)

        # metrics line
        metrics = f"Recall@1: {r1:.3f} | Recall@5: {r5:.3f} | Recall@10: {r10:.3f} | MRR: {mrr:.3f}"
        doc.add_paragraph(metrics)

        # table with key metrics
        table = doc.add_table(rows=1, cols=6)
        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = 'EM'
        hdr_cells[1].text = 'F1'
        hdr_cells[2].text = 'BLEU'
        hdr_cells[3].text = 'ROUGE-1'
        hdr_cells[4].text = 'BERTScore'
        hdr_cells[5].text = 'Top Reranked IDs'
        row_cells = table.add_row().cells
        row_cells[0].text = str(em)
        row_cells[1].text = f"{f1:.3f}"
        row_cells[2].text = f"{bleu:.3f}"
        row_cells[3].text = f"{rouge:.3f}"
        row_cells[4].text = f"{bert:.3f}"
        row_cells[5].text = ",".join(str(x) for x in rec.get('top_reranked_ids', []))

        doc.add_paragraph("Gold answer:", style='Normal')
        doc.add_paragraph(_shorten(rec.get('gold_answer', ''), 4000), style='Normal')

        doc.add_paragraph("Generated answer:", style='Normal')
        doc.add_paragraph(_shorten(rec.get('generated_answer', ''), 4000), style='Normal')

        doc.add_paragraph("Top doc snippets:", style='Normal')
        for j, s in enumerate(rec.get('top_doc_snippets', [])[:5], start=1):
            doc.add_paragraph(f"[Doc {j}] " + _shorten(s, 1200), style='Normal')

        # spacer
        doc.add_paragraph()

    doc.save(filename)
    print(f"Saved Word document -> {filename}")

def save_html_report(detailed_records, filename="evaluation_report.html"):
    parts = []
    parts.append("<html><head><meta charset='utf-8'><title>Evaluation Report</title></head><body>")
    parts.append("<h1>RAG Evaluation Report</h1>")
    for i, rec in enumerate(detailed_records, start=1):
        q = html_escape(rec.get('question',''))
        gold = html_escape(rec.get('gold_answer',''))
        gen = html_escape(rec.get('generated_answer',''))

        # safe metric extraction
        r1 = float(rec.get("Recall@1") or 0.0)
        r5 = float(rec.get("Recall@5") or 0.0)
        r10 = float(rec.get("Recall@10") or 0.0)
        mrr = float(rec.get("MRR") or 0.0)
        em = rec.get("EM") or 0
        f1 = float(rec.get("F1") or 0.0)
        bleu = float(rec.get("BLEU") or 0.0)
        rouge = float(rec.get("ROUGE-1") or 0.0)
        bert = float(rec.get("BERTScore") or 0.0)

        parts.append(f"<h2>Q{i}: {q}</h2>")
        parts.append("<p><strong>Metrics:</strong> " +
                     f"Recall@1: {r1:.3f} | Recall@5: {r5:.3f} | Recall@10: {r10:.3f} | MRR: {mrr:.3f}</p>")
        parts.append("<p><strong>EM</strong>: " + str(em) + " &nbsp; <strong>F1</strong>: " + f"{f1:.3f}" + " &nbsp; <strong>BERT</strong>: " + f"{bert:.3f}" + "</p>")
        parts.append("<h3>Gold answer</h3>")
        parts.append("<pre>" + html_escape(_shorten(gold, 2000)) + "</pre>")
        parts.append("<h3>Generated answer</h3>")
        parts.append("<pre>" + html_escape(_shorten(gen, 2000)) + "</pre>")
        parts.append("<h3>Top doc snippets</h3>")
        for j, s in enumerate(rec.get('top_doc_snippets', [])[:5], start=1):
            parts.append(f"<div><strong>Doc {j}:</strong><pre>{html_escape(_shorten(s,1200))}</pre></div>")
        parts.append("<hr/>")
    parts.append("</body></html>")
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"Saved HTML report -> {filename}")

def html_escape(s):
    return (s or "").replace("&", "&amp;").replace("<","&lt;").replace(">","&gt;")

# ----------------- Main evaluation -----------------
def evaluate_with_detailed_output(rag, dataset, top_k_rerank=5, save_results=False, use_full_pipeline=False):
    total = len(dataset)
    recall_at_1 = recall_at_5 = recall_at_10 = 0
    mrr = 0.0
    em_sum = 0
    f1_sum = bleu_sum = rouge_sum = bert_sum = 0.0

    summary_records = []
    detailed_records = []

    for idx, rec in enumerate(dataset):
        query = rec["question"]
        gold_answer = rec.get("answer", "")
        gold_id = str(rec.get("id", ""))

        candidate_ids = rag.hybrid_retrieve(query, top_k=50)
        top_ids, rerank_scores = rag.rerank(query, candidate_ids, top_k=top_k_rerank)

        # normalize candidate ids
        norm_candidates = []
        for cid in candidate_ids:
            if isinstance(cid, (list, tuple, np.ndarray)):
                try:
                    cid_val = int(np.array(cid).flatten()[0])
                except Exception:
                    cid_val = int(cid[0]) if cid else -1
            else:
                cid_val = int(cid)
            norm_candidates.append(cid_val)

        # recall & mrr
        hit_rank = None
        for rank, cid_val in enumerate(norm_candidates):
            if str(cid_val) == gold_id:
                hit_rank = rank + 1
                break
        if hit_rank is not None:
            if hit_rank <= 1: recall_at_1 += 1
            if hit_rank <= 5: recall_at_5 += 1
            if hit_rank <= 10: recall_at_10 += 1
            mrr += 1.0 / hit_rank

        # generate answer (full pipeline or direct generate)
        if use_full_pipeline:
            resp = rag.answer(query, top_k_hybrid=50, top_k_rerank=top_k_rerank)
            answer = resp.get("answer", "")
        else:
            disease_terms = [query.lower()]
            try:
                answer = rag.generate_answer(query, top_ids, disease_terms)
            except TypeError:
                answer = rag.generate_answer(query, top_ids)

        # metrics
        em = exact_match(answer, gold_answer)
        f1 = f1_score(answer, gold_answer)
        bleu = bleu_score(answer, gold_answer)
        rouge = rouge_score(answer, gold_answer)['rouge1'].fmeasure if (gold_answer and answer) else 0.0
        bert = bert_score_func(answer, gold_answer)

        em_sum += em
        f1_sum += f1
        bleu_sum += bleu
        rouge_sum += rouge
        bert_sum += bert

        # top snippets
        top_snippets = []
        for tid in top_ids:
            entry = rag.mapping.get(str(int(tid)), {})
            text = " ".join([entry.get("title","") or "", entry.get("context","") or "", entry.get("answer","") or ""]).strip()
            if text:
                top_snippets.append(text.replace("\n"," "))

        # build records (include metric fields in both)
        summary_record = {
            "Question": query,
            "Gold Answer": gold_answer,
            "Generated Answer": answer,
            "Recall@1": recall_at_1/(idx+1),
            "Recall@5": recall_at_5/(idx+1),
            "Recall@10": recall_at_10/(idx+1),
            "MRR": mrr/(idx+1),
            "EM": em,
            "F1": f1,
            "BLEU": bleu,
            "ROUGE-1": rouge,
            "BERTScore": bert,
            "Retrieved_Doc_IDs": norm_candidates,
            "Top_Reranked_Ids": top_ids,
            "Top_Rerank_Scores": rerank_scores,
            "TopDocSnippets": top_snippets
        }

        detailed_record = {
            "question": query,
            "gold_answer": gold_answer,
            "gold_id": gold_id,
            "generated_answer": answer,
            "candidate_ids": norm_candidates,
            "top_reranked_ids": top_ids,
            "top_rerank_scores": rerank_scores,
            "top_doc_snippets": top_snippets,
            "top_docs_full": { str(int(tid)): rag.mapping.get(str(int(tid)), {}) for tid in top_ids },
            # Metrics included so downstream exporters can rely on them
            "Recall@1": summary_record["Recall@1"],
            "Recall@5": summary_record["Recall@5"],
            "Recall@10": summary_record["Recall@10"],
            "MRR": summary_record["MRR"],
            "EM": summary_record["EM"],
            "F1": summary_record["F1"],
            "BLEU": summary_record["BLEU"],
            "ROUGE-1": summary_record["ROUGE-1"],
            "BERTScore": summary_record["BERTScore"]
        }

        summary_records.append(summary_record)
        detailed_records.append(detailed_record)

        # console progress
        print(f"[{idx+1}/{total}] Q: {query}")
        print(f"Generated: {_shorten(answer,250)}")
        print(f"Recall@1: {recall_at_1/(idx+1):.3f} | Recall@5: {recall_at_5/(idx+1):.3f} | MRR: {mrr/(idx+1):.3f}")
        print("-"*72)

    # overall
    print("\n=== Overall metrics ===")
    print(f"Recall@1: {recall_at_1/total:.3f}")
    print(f"Recall@5: {recall_at_5/total:.3f}")
    print(f"Recall@10: {recall_at_10/total:.3f}")
    print(f"MRR: {mrr/total:.3f}")
    print(f"Exact Match: {em_sum/total:.3f}")
    print(f"F1 Score: {f1_sum/total:.3f}")
    print(f"BLEU Score: {bleu_sum/total:.3f}")
    print(f"ROUGE-1 Score: {rouge_sum/total:.3f}")
    print(f"BERTScore: {bert_sum/total:.3f}")

    # Save files if requested
    if save_results:
        cwd = os.getcwd()
        csv_path = os.path.join(cwd, "evaluation_results.csv")
        jsonl_path = os.path.join(cwd, "evaluation_results_detailed.jsonl")
        save_summary_csv(summary_records, filename=csv_path)
        save_detailed_jsonl(detailed_records, filename=jsonl_path)

        # Try saving Word doc, else HTML fallback
        if DOCX_AVAILABLE:
            try:
                save_docx(detailed_records, filename=os.path.join(cwd, "evaluation_results.docx"))
            except Exception as e:
                print("Failed to save DOCX:", e)
                save_html_report(detailed_records, filename=os.path.join(cwd, "evaluation_report.html"))
        else:
            print("python-docx not installed; saving HTML fallback. To get Word output, run: pip install python-docx")
            save_html_report(detailed_records, filename=os.path.join(cwd, "evaluation_report.html"))

# ----------------- Entrypoint -----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to dataset jsonl file")
    parser.add_argument("--index_dir", required=True, help="Path to index directory")
    parser.add_argument("--save_results", action="store_true", help="Save CSV, JSONL and DOCX/HTML")
    parser.add_argument("--use_full_pipeline", action="store_true", help="Use rag.answer() (extractive-first) instead of rag.generate_answer()")
    parser.add_argument("--top_k_rerank", type=int, default=5)
    args = parser.parse_args()

    dataset = list(read_jsonl(args.input))
    rag = SimpleRAG(index_dir=args.index_dir)
    evaluate_with_detailed_output(
        rag,
        dataset,
        top_k_rerank=args.top_k_rerank,
        save_results=args.save_results,
        use_full_pipeline=args.use_full_pipeline
    )
