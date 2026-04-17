from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import List, Tuple, Optional

from .config import RagConfig
from .embedding_store import EmbeddingStore
from .history_store import HistoryStore
from .llm_client import LLMClient


@dataclass
class RetrievedChunk:
    chunk_text: str
    source: str
    distance: float

    @property
    def similarity(self) -> float:
        # В существующей консольной логике использовалась формула similarity = 1 - distance.
        # Для стабильности мы дополнительно зажимаем в диапазон 0..1.
        sim = 1.0 - float(self.distance)
        if sim < 0.0:
            return 0.0
        if sim > 1.0:
            return 1.0
        return sim


class RagService:
    def __init__(
        self,
        *,
        config: RagConfig,
        base_dir,
        embedding_store: EmbeddingStore,
        history_store: HistoryStore,
    ) -> None:
        self._lock = threading.RLock()
        self.config = config
        self.base_dir = base_dir
        self.embedding_store = embedding_store
        self.history_store = history_store
        self.llm_client = LLMClient(provider=config.llm_provider, model=config.llm_model)

    def update_config(self, config: RagConfig) -> None:
        with self._lock:
            needs_collection_reset = (
                config.embedding_model != self.config.embedding_model
                or config.embedding_provider != self.config.embedding_provider
            )

            self.config = config
            self.llm_client = LLMClient(provider=config.llm_provider, model=config.llm_model)
            if needs_collection_reset:
                self.embedding_store.embedding_model = config.embedding_model
                self.embedding_store.embedding_provider = config.embedding_provider
                self.embedding_store.clear_collection()

    def index_documents(self, docs: List[Tuple[str, str]]) -> int:
        with self._lock:
            return self.embedding_store.add_documents(
                docs,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            )

    def ask(
        self,
        *,
        question: str,
        session_id: Optional[str] = None,
    ) -> Tuple[str, List[str], str, int]:
        """
        Returns: (answer, sources, session_id, latency_ms)
        """
        start = time.time()
        if not session_id:
            session_id = str(uuid.uuid4())

        with self._lock:
            retrieved = self.embedding_store.search(question, top_k=self.config.top_k)

        chunks = [RetrievedChunk(chunk_text=c, source=s, distance=d) for c, s, d in retrieved]

        filtered: List[RetrievedChunk] = []
        for ch in chunks:
            if ch.similarity >= self.config.similarity_threshold:
                filtered.append(ch)

        if self.config.use_reranking:
            filtered.sort(key=lambda x: x.similarity, reverse=True)
        else:
            # У Chroma порядок уже соответствует n_results, но после фильтра может измениться.
            filtered.sort(key=lambda x: x.similarity, reverse=True)

        context = self._format_context(filtered)
        answer = self.llm_client.generate_answer(
            system_prompt=self.config.system_prompt,
            context=context,
            question=question,
            temperature=self.config.temperature,
        )

        latency_ms = int((time.time() - start) * 1000)

        sources = list(dict.fromkeys([c.source for c in filtered if c.source]))
        self.history_store.add_message(session_id, "user", question)
        self.history_store.add_message(session_id, "assistant", answer)

        return answer, sources, session_id, latency_ms

    def _format_context(self, search_chunks: List[RetrievedChunk]) -> str:
        if not search_chunks:
            return "Релевантных документов не найдено."

        context_parts: List[str] = []
        for i, ch in enumerate(search_chunks, 1):
            context_parts.append(f"[Документ {i} - {ch.source}]\n{ch.chunk_text}\n")
        return "\n".join(context_parts)

