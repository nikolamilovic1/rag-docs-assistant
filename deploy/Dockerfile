# One container for the cloud: Ollama (CPU only) with both models baked in, the API, and a prebuilt
# index. A cold start then only has to load the models from local disk.
#
#   docker build -f deploy/Dockerfile -t rag-docs-assistant-cloud .
#   docker run -p 8000:8000 --cpus 4 --memory 8g rag-docs-assistant-cloud

ARG OLLAMA_VERSION=0.40.21

FROM ollama/ollama:${OLLAMA_VERSION} AS ollama
# The CUDA and MLX runners make up 4.4 GB of this image; the cloud container runs on CPUs.
RUN rm -rf /usr/lib/ollama/cuda_* /usr/lib/ollama/mlx_cuda_* /usr/lib/ollama/include

FROM python:3.12-slim

ARG LLM_MODEL=qwen3:4b-instruct
ARG EMBED_MODEL=embeddinggemma:300m

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LLM_MODEL=${LLM_MODEL} \
    EMBED_MODEL=${EMBED_MODEL} \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_MODELS=/models \
    OLLAMA_MAX_LOADED_MODELS=2 \
    OLLAMA_NUM_PARALLEL=1 \
    LLAMA_ARG_CACHE_RAM=512 \
    MAX_CONCURRENT_ANSWERS=1

WORKDIR /app
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama

COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1000 app && mkdir -p /models /app/data/index && chown -R app:app /models /app
USER app

COPY --chown=app:app ragdocs ./ragdocs
COPY --chown=app:app data/docs ./data/docs
COPY --chown=app:app deploy/cloud.sh ./cloud.sh

# Download the models and embed the documents now, not at every cold start.
RUN sh cloud.sh prepare

EXPOSE 8000
CMD ["sh", "cloud.sh", "serve"]
