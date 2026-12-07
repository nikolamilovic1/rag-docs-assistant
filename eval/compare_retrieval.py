"""Compare embedding models and chunk sizes on retrieval alone (no LLM), for every retrieval mode.

    python -m eval.compare_retrieval
    python -m eval.compare_retrieval --models nomic-embed-text embeddinggemma:300m --words 120 180 300

Each combination gets its own index under data/bench/ (built once, reused later), and the table
reports hit@k and MRR over the answerable questions. Needs Ollama with the models pulled.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eval.run_eval import evaluate_retrieval
from eval.scoring import load_questions
from ragdocs.config import get_settings
from ragdocs.ingest import build_index
from ragdocs.llm import Embedder, OllamaClient, OllamaError
from ragdocs.store import VectorStore

BENCH_DIR = Path("data/bench")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["nomic-embed-text", "embeddinggemma:300m", "qwen3-embedding:0.6b"])
    parser.add_argument("--words", nargs="+", type=int, default=[180])
    parser.add_argument("--top-k", type=int, nargs="+", default=[5])
    args = parser.parse_args(argv)

    base = get_settings()
    client = OllamaClient(base.ollama_url, base.llm_timeout)
    items = load_questions()
    rows = []
    try:
        for model in args.models:
            for words in args.words:
                settings = base.model_copy(update={"embed_model": model, "chunk_max_words": words,
                                                   "index_dir": BENCH_DIR / f"{model.replace(':', '_')}-{words}w"})
                embedder = Embedder(client, model, settings.keep_alive, num_thread=settings.num_thread)
                store = VectorStore(settings.index_dir, settings.collection)
                build_index(settings, store, embedder.embed_documents, log=lambda _: None)
                for k in args.top_k:
                    results = evaluate_retrieval(items, store, embedder, settings, k)
                    rows.append((model, words, store.count(), k, results))
                    print(f"{model} {words}w k={k}: " + "  ".join(f"{m} {r[f'hit@{k}']}/{r['mrr']}" for m, r in results.items()), flush=True)
    except OllamaError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()

    print("\n| Embedding model | Chunk words | Chunks | k | Dense hit@k / MRR | BM25 hit@k / MRR | Hybrid hit@k / MRR |")
    print("|---|---|---|---|---|---|---|")
    for model, words, count, k, results in rows:
        cells = [f"{r[f'hit@{k}']:.0f}% / {r['mrr']:.2f}" for r in (results["dense"], results["bm25"], results["hybrid"])]
        print(f"| `{model}` | {words} | {count} | {k} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
