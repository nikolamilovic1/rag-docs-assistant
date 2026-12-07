#!/bin/sh
# Runs Ollama and the API in one container.
#   sh cloud.sh prepare   at build time: pull the models and build the index
#   sh cloud.sh serve     at run time: start Ollama, load the model, serve the API on port 8000
set -eu

wait_for_ollama() {
    python - <<'EOF'
import sys, time, urllib.request
for _ in range(120):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
        sys.exit(0)
    except OSError:
        time.sleep(0.5)
sys.exit("Ollama did not start within 60 s")
EOF
}

case "${1:-serve}" in
prepare)
    ollama serve > /tmp/ollama.log 2>&1 &
    pid=$!
    wait_for_ollama
    ollama pull "$LLM_MODEL"
    ollama pull "$EMBED_MODEL"
    NUM_THREAD="${NUM_THREAD:-$(nproc)}" python -m ragdocs.ingest
    kill "$pid"
    wait "$pid" || true
    ;;
serve)
    ollama serve &
    wait_for_ollama
    # Rebuilds the index only if documents or settings differ from the image (normally a no-op).
    python -m ragdocs.ingest
    # Load both models in the background, with the options the API uses, so the first question
    # doesn't wait for them.
    python - <<'EOF' &
from ragdocs.config import get_settings
from ragdocs.llm import Embedder, OllamaClient
from ragdocs.rag import OllamaChat

settings = get_settings()
client = OllamaClient(settings.ollama_url, settings.llm_timeout)
Embedder(client, settings.embed_model, settings.keep_alive, num_thread=settings.num_thread).embed_query("warm up")
OllamaChat.from_settings(client, settings).chat([{"role": "user", "content": "Reply with OK."}])
EOF
    exec uvicorn ragdocs.main:app --host 0.0.0.0 --port 8000
    ;;
*)
    echo "usage: cloud.sh prepare|serve" >&2
    exit 2
    ;;
esac
