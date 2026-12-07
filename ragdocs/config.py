"""Settings, read from environment variables or a .env file (names are case-insensitive)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Models, served by Ollama
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:4b-instruct"
    embed_model: str = "embeddinggemma:300m"
    temperature: float = 0.0
    num_ctx: int = 4096  # context window in tokens: room for eight sources and the answer
    max_answer_tokens: int = 512  # caps runaway generation, which is slow on a CPU
    keep_alive: str = "30m"  # how long Ollama keeps a model in memory after a request
    llm_timeout: float = 600.0  # seconds; a CPU can need minutes for a long answer
    num_thread: int | None = None  # CPU threads for Ollama; unset lets Ollama decide, which can pick too few

    # Documents and index
    docs_dir: Path = Path("data/docs")
    index_dir: Path = Path("data/index")
    collection: str = "documents"
    chunk_max_words: int = 180
    chunk_overlap_words: int = 0

    # Retrieval
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    top_k: int = 5  # sources given to the LLM
    candidates: int = 30  # results taken from each retriever before fusion

    # API
    max_concurrent_answers: int = 2  # further requests get 429 instead of queueing behind a slow LLM

    @property
    def max_prompt_chars(self) -> int:
        """Prompt size that leaves room for the answer in the context window.

        Real prompts here run at about 4.4 characters per token; 3.5 leaves a margin for text that
        tokenizes worse, such as tables and numbers.
        """
        return int((self.num_ctx - self.max_answer_tokens) * 3.5)


@lru_cache
def get_settings() -> Settings:
    return Settings()
