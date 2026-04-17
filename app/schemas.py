from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from .config import RagConfig


class UploadResponse(BaseModel):
    file_name: str
    status: Literal["indexed", "skipped", "error"]
    preview: str = ""
    error_message: Optional[str] = None


class AskRequest(BaseModel):
    question: str
    session_id: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)
    session_id: str
    latency_ms: int


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime


class HistoryItem(BaseModel):
    session_id: str
    created_at: datetime
    last_question: str
    messages: List[HistoryMessage]


class ConfigOut(RagConfig):
    pass


class ConfigUpdate(BaseModel):
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    top_k: Optional[int] = None
    temperature: Optional[float] = None
    system_prompt: Optional[str] = None
    use_reranking: Optional[bool] = None
    similarity_threshold: Optional[float] = None
    embedding_model: Optional[str] = None
    embedding_provider: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None


class ExportResponse(BaseModel):
    download_url: str

