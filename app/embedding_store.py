from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import chromadb
from chromadb.config import Settings
from openai import OpenAI

from .documents import chunk_text


DEFAULT_PROXYAPI_OPENAI_BASE_URL = "https://api.proxyapi.ru/openai/v1"


class EmbeddingStore:
    """
    Хранилище чанков в Chroma + эмбеддинги (локально через sentence-transformers
    или OpenAI-compatible API).
    """

    def __init__(
        self,
        *,
        persist_directory: Path,
        collection_name: str,
        embedding_model: str,
        embedding_provider: str = "auto",  # auto | sentence_transformers | openai_compatible
    ) -> None:
        self.persist_directory = persist_directory
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embedding_provider = embedding_provider

        self._lock = threading.RLock()
        self._local_model = None
        self._openai_client: OpenAI | None = None

        # Важное: задаем space="cosine", чтобы расстояния были адекватнее для threshold 0..1.
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _get_openai_client(self) -> OpenAI:
        if self._openai_client is not None:
            return self._openai_client

        api_key = (
            os.getenv("PROXYAPI_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        if not api_key:
            raise RuntimeError(
                "OpenAI embeddings requested, but PROXYAPI_API_KEY/OPENAI_API_KEY is not set."
            )

        base_url = (
            os.getenv("PROXYAPI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_PROXYAPI_OPENAI_BASE_URL
        )

        self._openai_client = OpenAI(api_key=api_key, base_url=base_url)
        return self._openai_client

    def _get_local_model(self):
        # Lazy import: чтобы проект мог стартовать даже если sentence-transformers не установлен.
        if self._local_model is not None:
            return self._local_model
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._local_model = SentenceTransformer(self.embedding_model)
        return self._local_model

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        with self._lock:
            provider = self.embedding_provider
            if provider == "auto":
                provider = self._infer_provider()

            if provider == "sentence_transformers":
                return self._embed_local(texts)
            if provider == "openai_compatible":
                return self._embed_openai(texts)

            raise RuntimeError(f"Unsupported embedding_provider: {provider}")

    def _infer_provider(self) -> str:
        try:
            # Проверяем, что модель sentence-transformers доступна.
            self._get_local_model()
            return "sentence_transformers"
        except Exception:
            if os.getenv("PROXYAPI_API_KEY") or os.getenv("OPENAI_API_KEY"):
                return "openai_compatible"
            raise

    def _embed_local(self, texts: List[str]) -> List[List[float]]:
        model = self._get_local_model()
        # normalize_embeddings=True -> cosine similarity becomes dot-product-like and stable.
        vectors = model.encode(texts, normalize_embeddings=True).tolist()
        return vectors

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        client = self._get_openai_client()
        resp = client.embeddings.create(
            model=self.embedding_model,
            input=texts,
            encoding_format="float",
        )
        return [item.embedding for item in resp.data]

    def clear_collection(self) -> None:
        with self._lock:
            # Удаляем всю коллекцию и пересоздаем (иначе размер/тип эмбеддингов может не совпасть).
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def reload(self) -> None:
        """Пересоздает клиент Chroma и коллекцию из persist_directory."""
        with self._lock:
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(anonymized_telemetry=False),
            )
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def add_documents(
        self,
        documents: List[Tuple[str, str]],
        *,
        chunk_size: int,
        chunk_overlap: int,
    ) -> int:
        """
        documents: список (doc_name, full_text)
        Возвращает количество добавленных чанков.
        """
        with self._lock:
            all_chunks: List[str] = []
            all_metadatas: List[dict] = []
            all_ids: List[str] = []

            chunk_counter = self.collection.count()
            for doc_name, doc_text in documents:
                chunks = chunk_text(
                    doc_text,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                for c in chunks:
                    all_chunks.append(c)
                    all_metadatas.append(
                        {
                            "source": doc_name,
                            "source_tag": (doc_name.split()[0] if doc_name else doc_name),
                        }
                    )
                    all_ids.append(f"chunk_{chunk_counter}")
                    chunk_counter += 1

            if not all_chunks:
                return 0

            embeddings = self._embed_texts(all_chunks)
            self.collection.add(
                embeddings=embeddings,
                documents=all_chunks,
                metadatas=all_metadatas,
                ids=all_ids,
            )
            return len(all_chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int,
    ) -> List[Tuple[str, str, float]]:
        """
        Возвращает: список (chunk_text, source, distance)
        """
        if self.collection.count() == 0:
            return []

        query_emb = self._embed_texts([query])[0]
        res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=min(top_k, self.collection.count()),
        )

        out: List[Tuple[str, str, float]] = []
        docs0 = res.get("documents", [[]])[0]
        metas0 = res.get("metadatas", [[]])[0]
        dists0 = res.get("distances", [[]])[0]
        for chunk_text, meta, dist in zip(docs0, metas0, dists0):
            source = str((meta or {}).get("source", ""))
            out.append((chunk_text, source, float(dist)))
        return out

