# RAG Docs Assistant

[![tests](https://github.com/nikolamilovic1/rag-docs-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/nikolamilovic1/rag-docs-assistant/actions/workflows/tests.yml)

Ask questions about PDF documents and get short answers that cite the exact pages they come from. Retrieval-augmented generation (RAG) with a small local LLM (Qwen3 4B through Ollama), hybrid search in Chroma, a FastAPI backend with a web UI, and an evaluation set that measures how often the answers are right. The demo document is the EU AI Act (Regulation (EU) 2024/1689, 144 pages).

![The answer streams in, cites Article 99 on page 115, and the PDF viewer opens at that page](docs/demo.gif)

**Live demo:** https://rag-docs-assistant.redpebble-f1132300.italynorth.azurecontainerapps.io, on Azure Container Apps within the free monthly grant. It scales to zero when idle, so the first visit after a pause takes about a minute and a half to start, and an answer takes 25–50 s on its 4 vCPUs.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (python -m ragdocs.ingest)"]
        PDF["PDF"] --> P["Pages<br/>pypdf, headers and<br/>footers removed"]
        P --> C["Chunks<br/>one article at a time,<br/>with page numbers"]
        C --> E["Embeddings<br/>EmbeddingGemma 300M"]
        E --> DB[("Chroma")]
    end
    subgraph Query["Question (FastAPI)"]
        Q["Question"] --> D["Dense search<br/>Chroma, cosine"]
        Q --> K["Keyword search<br/>BM25, stemmed"]
        D --> F["Reciprocal rank<br/>fusion, top 5"]
        K --> F
        F --> L["Qwen3 4B via Ollama<br/>answers only from<br/>numbered sources"]
        L --> A["Answer with [n]<br/>citations mapped<br/>to pages"]
    end
    DB -.-> D
    DB -.-> K
```

1. **Pages.** pypdf extracts the text of each page. Lines that repeat on many pages, such as the Official Journal's running header and the "51/144" footer, are removed, so they don't end up inside chunks. pypdf also drops superscripts, which turned the compute threshold "10²⁵ FLOPs" into "1025" (and the model repeated it); exponents are recognised by their smaller, raised font and kept as `10^25`.
2. **Chunks that follow the document.** The chunker recognises the headings of EU legal acts (chapters, sections, articles, annexes) and never lets a chunk cross one. It packs whole sentences and numbered points into chunks of at most 180 words, and every chunk remembers the pages its lines came from and its heading path, for example `CHAPTER XII · PENALTIES › Article 99 · Penalties`. The heading path is embedded together with the text, so a chunk knows which article it belongs to.
3. **Hybrid retrieval.** Dense search finds paraphrases ("fine" for "penalty"); BM25 finds exact terms that embeddings blur, such as article numbers and amounts. The two rankings are fused with reciprocal rank fusion, and the five best chunks become numbered sources.
4. **Grounded answers.** The LLM sees only the numbered sources. It must cite them as `[1]`, `[2]`, and must answer "I could not find the answer in the documents." when they don't contain the answer. The API turns every `[n]` into the document, pages and article of source n. In the UI, a click on a citation opens the PDF at that page.

## Evaluation

[eval/questions.jsonl](eval/questions.jsonl) holds 30 questions about the AI Act: 25 whose answers are in the text (fines, deadlines, definitions, prohibitions, obligations) and 5 whose answers are not (the GDPR's fines, who developed ChatGPT, the capital of Montenegro, the head of the AI Office, the year the Act was "repealed"). Each answerable question lists the facts a correct answer must contain and the pages where they are.

- **Correct answer**: contains every required fact. Facts are compared after normalisation, so "EUR 35 000 000", "€35,000,000" and "35 million euros" all match, while "135 000 000" does not. For an unanswerable question, the answer must be exactly the refusal sentence the prompt asks for.
- **Citations**: the answer cites at least one source, and a cited source lies on a gold page.
- **Retrieval**: a gold page is among the sources given to the model (hit@k), and how high the first one ranks (MRR).

String checks are transparent and reproducible; an LLM judge built on the same 4B model would not be reliable. A unit test checks that every gold page really contains the facts listed for it.

```bash
python -m eval.run_eval                    # answers, citations and retrieval (about 6 minutes here)
python -m eval.run_eval --retrieval-only   # dense, BM25 and hybrid retrieval, no LLM
python -m eval.compare_retrieval           # embedding models x chunk sizes
```

### Results

Qwen3 4B Instruct (4-bit), EmbeddingGemma 300M, hybrid retrieval over 654 chunks, on a laptop with an Intel Core Ultra 7 355 (integrated GPU through Vulkan, 16 GB RAM). The full answers are in [eval/results/topk5.json](eval/results/topk5.json).

| Metric | 5 sources (default) | 8 sources |
|---|---|---|
| Correct answers, all 30 questions | **93.3%** (28/30) | 93.3% (28/30) |
| Correct answers, 25 answerable questions | 92% | 92% |
| Unanswerable questions refused | 100% (5/5) | 100% (5/5) |
| Answers that cite a source | 100% | 100% |
| Answers citing a gold page | 96% | 100% |
| Retrieval: gold page among the sources | 96% | 100% |
| Retrieval MRR | 0.82 | 0.83 |
| Median time per answer | 11.4 s | 16.0 s |

What went wrong:

- **Definition of "AI system"** (5 sources): retrieval found recital 12, which explains the concept, but not the definition itself in Article 3(1) on page 46. The answer paraphrases the recital and misses "machine-based". With 8 sources the definition is retrieved and quoted exactly.
- **Areas listed in Annex III** (both): the list runs over four chunks and only the first one was retrieved, so the answer names three of the eight areas. Long lists are a known weak spot of chunk retrieval.
- **"From which date does the AI Act generally apply?"** (8 sources): the model answered 2 August 2025, the date for general-purpose AI models, instead of 2 August 2026. More context fixed one answer and broke another while making every answer 40% slower, so the default stays at 5 sources.

### Retrieval: embedding models and chunk sizes

Hit@5 / MRR over the 25 answerable questions, with 180-word chunks (`python -m eval.compare_retrieval`, no LLM involved):

| Embedding model | Parameters | Dense | BM25 | Hybrid |
|---|---|---|---|---|
| `nomic-embed-text` v1.5 | 137M | 88% / 0.70 | 92% / 0.77 | 92% / 0.74 |
| `embeddinggemma:300m` | 308M | 92% / 0.81 | 92% / 0.77 | **96% / 0.82** |
| `qwen3-embedding:0.6b` | 0.6B | 72% / 0.52 | 92% / 0.77 | 88% / 0.71 |

- EmbeddingGemma retrieves best, so it is the default. With it, hybrid retrieval beats dense and BM25 alone; with the two weaker embedding models it does no better than BM25 alone.
- BM25 is strong on its own because questions about a legal text reuse its terms ("fine", "deployer", "serious incident"). Stemming matters: without it, "fine" did not match "fines" and BM25 missed the penalties article.
- Qwen3-Embedding did worst at dense retrieval despite its benchmark scores. It was run through Ollama with the query instruction from its model card; I did not tune it further.
- 180 words is the best chunk size for all three models. With EmbeddingGemma and hybrid retrieval, 120-word chunks reach 92% / 0.80 and 300-word chunks 92% / 0.77.

<details>
<summary>All combinations (3 models x 3 chunk sizes x 2 values of k)</summary>

| Embedding model | Chunk words | Chunks | k | Dense hit@k / MRR | BM25 hit@k / MRR | Hybrid hit@k / MRR |
|---|---|---|---|---|---|---|
| `nomic-embed-text` | 120 | 987 | 5 | 84% / 0.71 | 88% / 0.77 | 92% / 0.73 |
| `nomic-embed-text` | 120 | 987 | 8 | 88% / 0.72 | 92% / 0.78 | 96% / 0.74 |
| `nomic-embed-text` | 180 | 654 | 5 | 88% / 0.70 | 92% / 0.77 | 92% / 0.74 |
| `nomic-embed-text` | 180 | 654 | 8 | 92% / 0.71 | 92% / 0.77 | 96% / 0.74 |
| `nomic-embed-text` | 300 | 409 | 5 | 88% / 0.70 | 88% / 0.75 | 84% / 0.68 |
| `nomic-embed-text` | 300 | 409 | 8 | 92% / 0.71 | 92% / 0.76 | 88% / 0.69 |
| `embeddinggemma:300m` | 120 | 987 | 5 | 92% / 0.77 | 88% / 0.77 | 92% / 0.80 |
| `embeddinggemma:300m` | 120 | 987 | 8 | 92% / 0.77 | 92% / 0.78 | 100% / 0.81 |
| `embeddinggemma:300m` | 180 | 654 | 5 | 92% / 0.81 | 92% / 0.77 | 96% / 0.82 |
| `embeddinggemma:300m` | 180 | 654 | 8 | 96% / 0.82 | 92% / 0.77 | 100% / 0.83 |
| `embeddinggemma:300m` | 300 | 409 | 5 | 88% / 0.78 | 88% / 0.75 | 92% / 0.77 |
| `embeddinggemma:300m` | 300 | 409 | 8 | 92% / 0.79 | 92% / 0.76 | 96% / 0.78 |
| `qwen3-embedding:0.6b` | 120 | 987 | 5 | 72% / 0.52 | 88% / 0.77 | 84% / 0.64 |
| `qwen3-embedding:0.6b` | 120 | 987 | 8 | 76% / 0.53 | 92% / 0.78 | 96% / 0.65 |
| `qwen3-embedding:0.6b` | 180 | 654 | 5 | 72% / 0.52 | 92% / 0.77 | 88% / 0.71 |
| `qwen3-embedding:0.6b` | 180 | 654 | 8 | 84% / 0.54 | 92% / 0.77 | 96% / 0.73 |
| `qwen3-embedding:0.6b` | 300 | 409 | 5 | 80% / 0.54 | 88% / 0.75 | 84% / 0.70 |
| `qwen3-embedding:0.6b` | 300 | 409 | 8 | 80% / 0.54 | 92% / 0.76 | 92% / 0.71 |

</details>

## Run it

### With Docker Compose

You need Docker with Compose. The first start downloads the models (about 3.1 GB) and builds the index.

```bash
git clone https://github.com/nikolamilovic1/rag-docs-assistant.git
cd rag-docs-assistant
docker compose up --build
```

Open http://localhost:8000 when the log shows `Uvicorn running`. With an Intel or AMD GPU, add the GPU override, which runs Ollama through Vulkan:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Ollama needs about 4 GB of RAM for the two models. On a laptop with an Intel Core Ultra 7 355, an answer takes about 12 s on the integrated GPU and about 20 s on the CPU. On that CPU Ollama starts only 2 of 8 threads, which makes answers three times slower; check with `docker compose logs ollama | grep n_threads` and set the thread count if yours is low too:

```bash
NUM_THREAD=8 docker compose up --build
```

### Without Docker for the API

For development, run the API from a virtual environment (Python 3.12) and Ollama on its own: install it from [ollama.com](https://ollama.com), or run it in Docker as below.

```bash
docker run -d --name ollama -p 127.0.0.1:11434:11434 -v ollama:/root/.ollama ollama/ollama:0.40.21
docker exec ollama ollama pull qwen3:4b-instruct
docker exec ollama ollama pull embeddinggemma:300m

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m ragdocs.ingest
uvicorn ragdocs.main:app --port 8000
```

To use your own documents, put PDFs in `data/docs/` and run `python -m ragdocs.ingest` again. The headings it recognises are those of EU legislation; other documents are chunked by size and still cite their pages.

### On Azure, within the free grant

[deploy/Dockerfile](deploy/Dockerfile) builds one container for the cloud: Ollama for CPUs (without the 4.4 GB of CUDA libraries in the official image), both models, the API, and an index built at image build time. A cold start then only loads the models from local disk. [deploy/main.bicep](deploy/main.bicep) runs it on Azure Container Apps (Consumption plan):

- **Scales to zero.** While nobody uses the demo, no replica runs and nothing is billed. The first request after a pause waits while Azure pulls the 3.2 GB image and starts the container: 84 s in a test. Answers then take 25–50 s.
- **One replica at most**, with 4 vCPU and 8 GiB. Heavy traffic gets status 429 instead of more replicas, which caps the cost.
- **No Log Analytics workspace**, so there are no log ingestion charges.
- **Free in practice.** Each subscription gets 180,000 vCPU-seconds and 360,000 GiB-seconds a month for free, which is about 12.5 hours of active use at this size. [deploy/budget.bicep](deploy/budget.bicep) emails you as soon as anything is charged.

```bash
# 1. Build and push ghcr.io/<owner>/rag-docs-assistant: run the "publish" workflow in the Actions tab,
#    then make the package public in its GitHub settings.
# 2. Deploy with the Azure CLI (or prefix each command with: docker run -it -v ~/.azure:/root/.azure -v $PWD:/repo -w /repo mcr.microsoft.com/azure-cli)
az login
az provider register --namespace Microsoft.App --wait
az group create --name rag-docs-assistant --location italynorth   # West Europe refused new subscriptions
az deployment group create --resource-group rag-docs-assistant --template-file deploy/main.bicep \
  --parameters image=ghcr.io/<owner>/rag-docs-assistant:latest
az deployment sub create --location italynorth --template-file deploy/budget.bicep --parameters contactEmail=<you@example.com>

# To remove everything again:
az group delete --name rag-docs-assistant
```

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/ask` | Answer with citations and the sources the model saw |
| `POST` | `/api/ask/stream` | The same, streamed as newline-delimited JSON: `sources`, then `token` events, then `answer` |
| `GET` | `/api/search?q=...&k=5&mode=hybrid` | Retrieval only, without the LLM |
| `GET` | `/api/documents` | Indexed documents with page and chunk counts |
| `GET` | `/api/health` | Ollama, models and index status |
| `GET` | `/files/{name}.pdf` | The PDFs, so citations can link to `#page=N` |

Interactive docs are at http://localhost:8000/docs.

```bash
curl -s http://localhost:8000/api/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the maximum fine for a prohibited AI practice?"}'
```

The response, shortened:

```jsonc
{
  "question": "What is the maximum fine for a prohibited AI practice?",
  "answer": "The maximum fine for a prohibited AI practice is EUR 35,000,000 or, if the offender is an undertaking, up to 7% of its total worldwide annual turnover for the preceding financial year, whichever is higher [2].",
  "citations": [
    2
  ],
  "refused": false,
  "sources": [  // all 5 sources; only the cited one is shown here
    {
      "n": 2,
      "id": "eu_ai_act_2024_1689:0571",
      "doc": "eu_ai_act_2024_1689.pdf",
      "section": "Article 99 · Penalties",
      "page_start": 115,
      "page_end": 115,
      "pages": "p. 115",
      "text": "3. Non-compliance with the prohibition of the AI practices referred to in Article 5 shall be subject to administrative fines of up to EUR …",
      "score": 0.0318,
      "cited": true
    }
  ],
  "timings": {
    "retrieval_s": 0.17,
    "generation_s": 15.77
  }
}
```

If Ollama is down, the API answers with status 503 and says how to start it. If the index is missing, or was built from other documents or settings, it says how to rebuild it. While `MAX_CONCURRENT_ANSWERS` answers are being written, further questions get status 429 instead of waiting in a queue.

## Configuration

Settings come from environment variables or a `.env` file; all of them are in [ragdocs/config.py](ragdocs/config.py).

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `LLM_MODEL` | `qwen3:4b-instruct` | Model that writes the answers |
| `EMBED_MODEL` | `embeddinggemma:300m` | Embedding model* |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid`, `dense` or `bm25` |
| `TOP_K` | `5` | Sources given to the model, up to 10. Sources that would not fit in the context window are dropped, lowest ranked first |
| `CHUNK_MAX_WORDS` | `180` | Chunk size* |
| `NUM_THREAD` | unset | CPU threads for Ollama, if it picks too few |
| `MAX_CONCURRENT_ANSWERS` | `2` | Answers written at the same time; further requests get 429 |

\* The index remembers the documents, chunk size and embedding model it was built with, and the API refuses an index that doesn't match. Run `python -m ragdocs.ingest` after changing them; the Docker image does this at every start.

## Tests

The tests need neither Ollama nor a network connection: the LLM and the embeddings are replaced by fakes, and Chroma runs in a temporary folder. Some tests read the real AI Act PDF to check page extraction, chunking, and that every gold page of the evaluation set really contains the expected facts.

```bash
pip install -r requirements-dev.txt
pytest
```

## Project layout

```
ragdocs/
  pdf.py         page text, running headers and footers removed
  chunking.py    structure-aware chunks with page ranges
  llm.py         Ollama client: embeddings and chat, streaming
  store.py       Chroma collection
  retrieval.py   dense, BM25 and hybrid retrieval
  rag.py         prompt, citations, refusals, the pipeline
  ingest.py      PDFs -> chunks -> embeddings -> Chroma
  main.py        FastAPI app
  static/        web UI (one HTML file)
eval/
  questions.jsonl       30 questions with required facts and gold pages
  run_eval.py           answer accuracy, citations, retrieval
  compare_retrieval.py  embedding models x chunk sizes x retrieval modes
  results/              the latest results
deploy/
  Dockerfile     one cloud container: Ollama for CPUs, models, API, prebuilt index
  cloud.sh       starts Ollama and the API inside it
  main.bicep     Azure Container Apps, scales to zero
  budget.bicep   a cost alert for the subscription
data/docs/       the EU AI Act PDF
```

## Limitations

- The evaluation set is small: 25 answerable and 5 unanswerable questions, written from the text of the Act. A difference of one or two questions between two configurations is noise, not a finding.
- Answers are scored by string matching on required facts (amounts, dates, key terms). A correct paraphrase can count as wrong, and a wrong answer that happens to contain the facts can count as right.
- Only powers of ten are rebuilt from superscripts; other superscripts, such as footnote markers in other documents, are read as plain digits.
- Footnotes stay in the text. They mostly reference other legal acts and add a little noise to the chunks they land in.
- The chunker knows the headings of EU legislation. Other PDFs are chunked by size, still with page citations. Scanned PDFs need OCR first, and tables are read as plain text.
- Each question is answered on its own; there is no conversation memory.
- The API has no authentication or rate limiting. Put it behind a proxy before exposing it to the internet.

## Source document

[Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) (the Artificial Intelligence Act), Official Journal of the European Union, L series, 12 July 2024. © European Union, https://eur-lex.europa.eu. Reuse of EU legal texts is authorised provided the source is acknowledged (Commission Decision 2011/833/EU). Only the Official Journal published on EUR-Lex is authentic.
