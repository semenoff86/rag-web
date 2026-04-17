from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, confloat, conint


class RagConfig(BaseModel):
    # --- RAG chunking ---
    chunk_size: conint(ge=100, le=2000) = 500
    chunk_overlap: conint(ge=0, le=500) = 50

    # --- Retrieval ---
    top_k: conint(ge=1, le=10) = 5
    use_reranking: bool = False
    similarity_threshold: confloat(ge=0.0, le=1.0) = 0.3

    # --- Generation ---
    temperature: confloat(ge=0.0, le=1.0) = 0.2
    system_prompt: str = (
        "Ты - полезный AI-ассистент. Отвечай на русском языке, опираясь на контекст."
    )

    # --- Embeddings (can be changed in config.json even if not in UI) ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_provider: str = "auto"  # "auto" | "sentence_transformers" | "openai_compatible"

    # --- Vector store ---
    vector_store: str = "chroma"  # currently only chroma is implemented
    collection_name: str = "rag_documents"

    # --- LLM ---
    llm_provider: str = "openai_compatible"  # openai_compatible | ollama
    llm_model: str = "gpt-3.5-turbo"


class ConfigStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self, default: Optional[RagConfig] = None) -> RagConfig:
        if not self.path.exists():
            cfg = default or RagConfig()
            self.save(cfg)
            return cfg

        data = json.loads(self.path.read_text(encoding="utf-8"))
        return RagConfig.model_validate(data)

    def save(self, cfg: RagConfig) -> None:
        self.path.write_text(cfg.model_dump_json(indent=2, ensure_ascii=False), encoding="utf-8")

