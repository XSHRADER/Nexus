"""
evaluate_corpus.py
Retrieval measured on a library big enough for the numbers to mean something.

The demo set (eval/golden_set.json) has 18 questions over a handful of files,
so most configurations score near 100% and can't be told apart. This runs the
same pipeline on SciFact from the public BEIR benchmark: 5,183 scientific
abstracts and 300 test questions, each labelled with the abstracts that answer
it. Every abstract becomes one file, indexed by the normal ingest code, so the
indexing time is NEXUS's own.

The data (about 4 MB) is downloaded once from Hugging Face into
data/beir/scifact/ and the index is built in data/beir/scifact_index/; neither
touches your documents or your index.

Metrics are per question, judged by file: recall@k (a right abstract in the
top k), MRR, and nDCG@10, the score BEIR itself reports, so the result can be
compared with published numbers.

    python -m nexus.evaluate_corpus             # download, index, score
    python -m nexus.evaluate_corpus --limit 50  # quicker: first 50 questions
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

from nexus import config, ingest
from nexus.evaluate import CONFIGS
from nexus.retrieve import Retriever

ROOT = config.DATA_DIR / "beir" / "scifact"
INDEX = config.DATA_DIR / "beir" / "scifact_index"
RESULTS = Path(__file__).resolve().parent.parent / "eval" / "corpus_results.json"
K = 10
# Each step of the pipeline against the one before it, and the whole pipeline against dense search.
STEPS = [("dense only (vector)", "hybrid, RRF fusion"),
         ("hybrid, RRF fusion", "hybrid + cross-encoder"),
         ("dense only (vector)", "hybrid + cross-encoder")]


def download() -> tuple[Path, list[dict]]:
    """Write one file per abstract into ROOT/docs; return it and the test questions."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def fetch(repo: str, name: str) -> str:
        return hf_hub_download(repo, name, repo_type="dataset", cache_dir=ROOT / "hf")

    docs = ROOT / "docs"
    corpus = pq.read_table(fetch("BeIR/scifact", "corpus/corpus-00000-of-00001.parquet")).to_pylist()
    if not docs.exists() or len(list(docs.iterdir())) != len(corpus):
        docs.mkdir(parents=True, exist_ok=True)
        for row in corpus:
            (docs / f"{row['_id']}.txt").write_text(f"{row['title']}\n\n{row['text']}", encoding="utf-8")

    queries = {r["_id"]: r["text"] for r in
               pq.read_table(fetch("BeIR/scifact", "queries/queries-00000-of-00001.parquet")).to_pylist()}
    relevant: dict[str, set[str]] = {}
    with open(fetch("BeIR/scifact-qrels", "test.tsv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["score"]) > 0:
                relevant.setdefault(row["query-id"], set()).add(f"{row['corpus-id']}.txt")
    questions = [{"id": q, "question": queries[q], "sources": sorted(s)} for q, s in relevant.items()]
    return docs, questions


def score(retriever: Retriever, questions: list[dict], **query_kwargs) -> dict:
    """recall@1/5/10, MRR and nDCG@10 by file, mean seconds per question, and
    each question's nDCG@10 (for paired_bootstrap)."""
    recall = {1: 0.0, 5: 0.0, 10: 0.0}
    mrr = 0.0
    per_question: list[float] = []
    start = time.perf_counter()
    for item in questions:
        relevant = set(item["sources"])
        ranked: list[str] = []
        for r in retriever.query(item["question"], top_k=K, **query_kwargs):
            source = r["meta"].get("source")
            if source not in ranked:  # several chunks of one abstract count once
                ranked.append(source)
        hits = [i for i, s in enumerate(ranked) if s in relevant]
        for k in recall:
            recall[k] += len([i for i in hits if i < k]) / len(relevant)
        mrr += 1 / (hits[0] + 1) if hits else 0.0
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), K)))
        per_question.append(sum(1 / math.log2(i + 2) for i in hits) / ideal)
    n = len(questions)
    return {**{f"recall@{k}": round(v / n, 4) for k, v in recall.items()},
            "mrr": round(mrr / n, 4), "ndcg@10": round(sum(per_question) / n, 4),
            "seconds_per_question": round((time.perf_counter() - start) / n, 3),
            "ndcg@10 per question": per_question}


def paired_bootstrap(before: list[float], after: list[float], resamples: int = 10_000, seed: int = 0) -> dict:
    """Mean gain of `after` over `before` on the same questions, with a 95% bootstrap interval.

    Resampling whole questions keeps each question's two scores together, so a
    question that is hard for every configuration does not widen the interval.
    """
    diffs = [b - a for a, b in zip(before, after, strict=True)]
    n = len(diffs)
    rng = random.Random(seed)  # fixed, so the saved interval is reproducible
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    return {"ndcg@10 gain": round(sum(diffs) / n, 4),
            "ci95": [round(means[int(0.025 * resamples)], 4), round(means[int(0.975 * resamples) - 1], 4)]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score NEXUS retrieval on the BEIR SciFact corpus.")
    parser.add_argument("--limit", type=int, help="score only the first N questions")
    parser.add_argument("--rebuild", action="store_true", help="re-index from scratch")
    args = parser.parse_args(argv)

    docs, questions = download()
    questions = questions[: args.limit] if args.limit else questions
    print(f"SciFact: {len(list(docs.iterdir()))} abstracts, {len(questions)} questions")

    start = time.perf_counter()
    report = ingest.run(force_rebuild=args.rebuild, docs_dir=docs, index_dir=INDEX, echo=lambda _l: None)
    seconds = time.perf_counter() - start
    indexing = {"files": report.total_files, "chunks": report.total_chunks,
                "files_indexed_this_run": len(report.added), "seconds": round(seconds, 1)}
    if report.added:
        indexing["files_per_second"] = round(len(report.added) / seconds, 1)
    elif RESULTS.exists():  # index already built: keep the timing from the run that built it
        indexing = json.loads(RESULTS.read_text(encoding="utf-8")).get("indexing", indexing)
    print(f"Index: {report.total_files} files, {report.total_chunks} chunks; "
          f"{len(report.added)} indexed in {seconds:.0f} s")

    retriever = Retriever(db_dir=INDEX)
    rows = []
    per_question = {}
    for name, kwargs in CONFIGS:
        result = score(retriever, questions, **kwargs)
        per_question[name] = result.pop("ndcg@10 per question")
        rows.append({"config": name, **result})
        print(f"  {name:<24} nDCG@10 {result['ndcg@10']:.3f}  recall@10 {result['recall@10']:.3f}  "
              f"MRR {result['mrr']:.3f}  {result['seconds_per_question']:.2f} s/question")

    gains = [{"from": a, "to": b, **paired_bootstrap(per_question[a], per_question[b])} for a, b in STEPS]
    for g in gains:
        low, high = g["ci95"]
        print(f"  {g['to']} vs {g['from']}: nDCG@10 {g['ndcg@10 gain']:+.3f}, 95% CI [{low:+.3f}, {high:+.3f}]")

    if not args.limit:
        RESULTS.write_text(json.dumps({"corpus": "BEIR SciFact (test)", "questions": len(questions),
                                       "indexing": indexing, "results": rows, "gains": gains}, indent=2) + "\n",
                           encoding="utf-8")
        print(f"Saved {RESULTS.relative_to(RESULTS.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
