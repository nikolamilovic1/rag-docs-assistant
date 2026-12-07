"""Run the evaluation set through the RAG pipeline and report how many answers are correct.

    python -m eval.run_eval                    # answers + retrieval, needs Ollama and a built index
    python -m eval.run_eval --retrieval-only   # retrieval metrics for all three modes, no LLM (fast)
    python -m eval.run_eval --limit 5          # only the first five questions

Settings such as the models, RETRIEVAL_MODE and TOP_K come from the environment, as for the API.
Results go to eval/results/: a JSON file with every answer, and a Markdown summary.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from eval.scoring import Item, Score, load_questions, retrieval_metrics, score_answer
from ragdocs.config import Settings, get_settings
from ragdocs.ingest import expected_fingerprint
from ragdocs.llm import Embedder, OllamaClient, OllamaError
from ragdocs.rag import OllamaChat, RagPipeline
from ragdocs.retrieval import Retriever
from ragdocs.store import VectorStore

RESULTS_DIR = Path(__file__).with_name("results")


def pct(values: list[bool]) -> float:
    return round(100 * sum(values) / len(values), 1) if values else 0.0


def evaluate_retrieval(items: list[Item], store: VectorStore, embedder: Embedder, settings: Settings, k: int) -> dict:
    answerable = [item for item in items if item.answerable]
    results = {}
    for mode in ("dense", "bm25", "hybrid"):
        retriever = Retriever(store, embedder.embed_query, mode, settings.candidates)
        hits, ranks = [], []
        for item in answerable:
            found = retriever.search(item.question, k)
            hit, rr = retrieval_metrics([(h.chunk.page_start, h.chunk.page_end) for h in found], item.pages)
            hits.append(hit)
            ranks.append(rr)
        results[mode] = {f"hit@{k}": pct(hits), "mrr": round(statistics.mean(ranks), 3)}
    return results


def summarize(scores: list[Score], latencies: list[float]) -> dict:
    answerable = [s for s in scores if s.answerable]
    unanswerable = [s for s in scores if not s.answerable]
    answered = [s for s in answerable if not s.refused]
    return {
        "questions": len(scores),
        "accuracy": pct([s.correct for s in scores]),
        "answerable_accuracy": pct([s.correct for s in answerable]),
        "refusal_accuracy": pct([s.correct for s in unanswerable]),
        "answers_with_citation": pct([s.cited for s in answered]),
        "citation_on_gold_page": pct([bool(s.citation_correct) for s in answered]),
        "retrieval_hit": pct([bool(s.hit) for s in answerable]),
        "mrr": round(statistics.mean(s.reciprocal_rank or 0.0 for s in answerable), 3) if answerable else 0.0,
        "median_latency_s": round(statistics.median(latencies), 1) if latencies else 0.0,
    }


def markdown_summary(summary: dict, config: dict) -> str:
    rows = [
        ("Correct answers (all questions)", f"{summary['accuracy']}%"),
        ("Correct answers to answerable questions", f"{summary['answerable_accuracy']}%"),
        ("Correct refusals of unanswerable questions", f"{summary['refusal_accuracy']}%"),
        ("Answers that cite a source", f"{summary['answers_with_citation']}%"),
        ("Answers citing a gold page", f"{summary['citation_on_gold_page']}%"),
        (f"Retrieval hit@{config['top_k']} (a gold page among the sources)", f"{summary['retrieval_hit']}%"),
        ("Retrieval MRR", f"{summary['mrr']}"),
        ("Median time per answer", f"{summary['median_latency_s']} s"),
    ]
    lines = [
        f"Evaluation of {summary['questions']} questions, {config['date']}",
        "",
        f"LLM `{config['llm_model']}`, embeddings `{config['embed_model']}`, retrieval `{config['retrieval_mode']}`, "
        f"top {config['top_k']} of {config['chunks']} chunks ({config['chunk_max_words']} words max).",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {name} | {value} |" for name, value in rows],
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true", help="compare retrieval modes without the LLM")
    parser.add_argument("--limit", type=int, help="evaluate only the first N questions")
    parser.add_argument("--ids", nargs="+", help="evaluate only these question ids")
    parser.add_argument("--name", default="latest", help="file name for the results (default: latest)")
    args = parser.parse_args(argv)

    settings = get_settings()
    client = OllamaClient(settings.ollama_url, settings.llm_timeout)
    embedder = Embedder(client, settings.embed_model, settings.keep_alive, num_thread=settings.num_thread)
    store = VectorStore(settings.index_dir, settings.collection)
    if store.fingerprint() is None:
        print("No index found. Build it first: python -m ragdocs.ingest", file=sys.stderr)
        return 1
    if store.fingerprint() != expected_fingerprint(settings):
        print("The index was built from other documents or settings. Rebuild it: python -m ragdocs.ingest", file=sys.stderr)
        return 1

    items = load_questions()
    if args.ids:
        items = [item for item in items if item.id in set(args.ids)]
    items = items[: args.limit] if args.limit else items

    try:
        if args.retrieval_only:
            results = evaluate_retrieval(items, store, embedder, settings, settings.top_k)
            print(f"Retrieval over {sum(i.answerable for i in items)} answerable questions, {store.count()} chunks, embeddings {settings.embed_model}")
            for mode, metrics in results.items():
                print(f"  {mode:7s} " + "  ".join(f"{name} {value}" for name, value in metrics.items()))
            return 0

        retriever = Retriever(store, embedder.embed_query, settings.retrieval_mode, settings.candidates)
        chat = OllamaChat.from_settings(client, settings)
        pipeline = RagPipeline(retriever, chat, settings.top_k, settings.max_prompt_chars)
        records, scores, latencies = [], [], []
        for i, item in enumerate(items, start=1):
            started = time.perf_counter()
            answer = pipeline.ask(item.question)
            latency = time.perf_counter() - started
            cited = [(s.page_start, s.page_end) for s in answer.sources if s.cited]
            retrieved = [(s.page_start, s.page_end) for s in answer.sources]
            score = score_answer(item, answer.answer, cited, retrieved)
            scores.append(score)
            latencies.append(latency)
            records.append({**asdict(score), "question": item.question, "answer": answer.answer, "expected": item.answer,
                            "gold_pages": item.pages, "cited_pages": [s.pages for s in answer.sources if s.cited],
                            "retrieved_pages": [s.pages for s in answer.sources], "latency_s": round(latency, 1)})
            mark = "ok " if score.correct else "BAD"
            extra = f" missing {score.missing}" if score.missing else ""
            print(f"[{i:2d}/{len(items)}] {mark} {item.id} {latency:5.1f}s{extra}", flush=True)
    except OllamaError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()

    config = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "llm_model": settings.llm_model,
        "embed_model": settings.embed_model,
        "retrieval_mode": settings.retrieval_mode,
        "top_k": settings.top_k,
        "chunks": store.count(),
        "chunk_max_words": settings.chunk_max_words,
    }
    summary = summarize(scores, latencies)
    RESULTS_DIR.mkdir(exist_ok=True)
    report = markdown_summary(summary, config)
    (RESULTS_DIR / f"{args.name}.json").write_text(
        json.dumps({"config": config, "summary": summary, "items": records}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / f"{args.name}.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
