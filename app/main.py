from __future__ import annotations

import io
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import List
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .auth import verify_login_password
from .config import ConfigStore, RagConfig
from .documents import read_upload_file
from .embedding_store import EmbeddingStore
from .history_store import HistoryStore
from .rag_service import RagService
from .schemas import (
    AskRequest,
    AskResponse,
    ConfigOut,
    ConfigUpdate,
    ExportResponse,
    HistoryItem,
    UploadResponse,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = DATA_DIR / "config.json"
HISTORY_DB_PATH = DATA_DIR / "history.sqlite3"
CHROMA_DIR = DATA_DIR / "chroma_db"
EXPORTS_DIR = DATA_DIR / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def build_service() -> tuple[FastAPI, RagService]:
    # Явно указываем путь к .env, чтобы работало при запуске из разных cwd.
    env_path = BASE_DIR / ".env"
    load_dotenv(dotenv_path=str(env_path), override=False)

    config_store = ConfigStore(CONFIG_PATH)
    config = config_store.load(default=RagConfig())

    history_store = HistoryStore(HISTORY_DB_PATH)

    embedding_store = EmbeddingStore(
        persist_directory=CHROMA_DIR,
        collection_name=config.collection_name,
        embedding_model=config.embedding_model,
        embedding_provider=config.embedding_provider,
    )

    rag_service = RagService(
        config=config,
        base_dir=DATA_DIR,
        embedding_store=embedding_store,
        history_store=history_store,
    )

    # Добавляем небольшие sample-документы, если база пустая.
    try:
        if embedding_store.collection.count() == 0:
            from embeddings import get_sample_documents  # type: ignore

            rag_service.index_documents(get_sample_documents())
    except Exception:
        # Если sample не удалось добавить - сервис все равно должен стартовать.
        pass

    app = FastAPI(title="RAG Web Service", version="1.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_rag_service() -> RagService:
        return rag_service

    def get_config_store() -> ConfigStore:
        return config_store

    # --- Routes ---

    @app.post("/upload", response_model=List[UploadResponse], dependencies=[Depends(verify_login_password)])
    async def upload(files: List[UploadFile] = File(...), rag: RagService = Depends(get_rag_service)) -> List[UploadResponse]:
        responses: List[UploadResponse] = []

        for f in files:
            try:
                filename = f.filename or "document"
                raw = await f.read()
                text, source_name = read_upload_file(filename, raw)
                preview = (text or "")[:500]
                try:
                    rag.index_documents([(source_name, text)])
                    responses.append(
                        UploadResponse(
                            file_name=filename,
                            status="indexed",
                            preview=preview,
                        )
                    )
                except Exception as e:
                    responses.append(
                        UploadResponse(
                            file_name=filename,
                            status="error",
                            preview=preview,
                            error_message=f"Indexing error: {e}",
                        )
                    )
            except Exception as e:
                responses.append(
                    UploadResponse(
                        file_name=f.filename or "document",
                        status="error",
                        preview="",
                        error_message=str(e),
                    )
                )

        return responses

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_login_password)])
    async def ask(payload: AskRequest, rag: RagService = Depends(get_rag_service)) -> AskResponse:
        answer, sources, session_id, latency_ms = rag.ask(
            question=payload.question,
            session_id=payload.session_id,
        )
        return AskResponse(
            answer=answer,
            sources=sources,
            session_id=session_id,
            latency_ms=latency_ms,
        )

    @app.get("/config", response_model=ConfigOut, dependencies=[Depends(verify_login_password)])
    async def get_config(cfg_store: ConfigStore = Depends(get_config_store)) -> ConfigOut:
        cfg = cfg_store.load(default=RagConfig())
        return ConfigOut.model_validate(cfg.model_dump())

    @app.put("/config", response_model=ConfigOut, dependencies=[Depends(verify_login_password)])
    async def put_config(update: ConfigUpdate, cfg_store: ConfigStore = Depends(get_config_store), rag: RagService = Depends(get_rag_service)) -> ConfigOut:
        current = cfg_store.load(default=RagConfig())
        update_data = update.model_dump(exclude_unset=True)
        new_cfg = current.model_copy(update=update_data)
        cfg_store.save(new_cfg)
        rag.update_config(new_cfg)
        return ConfigOut.model_validate(new_cfg.model_dump())

    @app.get("/history", response_model=List[HistoryItem], dependencies=[Depends(verify_login_password)])
    async def history(rag: RagService = Depends(get_rag_service)) -> List[HistoryItem]:
        # History хранится в rag.history_store
        return rag.history_store.get_history(limit=100)

    @app.get("/export", response_model=ExportResponse, dependencies=[Depends(verify_login_password)])
    async def export_kb() -> ExportResponse:
        ts = int(time.time())
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        zip_base = EXPORTS_DIR / f"knowledge_base_{ts}"

        if not CHROMA_DIR.exists():
            raise HTTPException(status_code=404, detail="KB is empty (no chroma folder).")

        # shutil.make_archive создаёт <zip_base>.zip
        shutil.make_archive(str(zip_base), "zip", root_dir=str(CHROMA_DIR.parent), base_dir=str(CHROMA_DIR.name))
        return ExportResponse(download_url=f"/download/{zip_base.name}.zip")

    @app.get("/download/{file_name}", dependencies=[Depends(verify_login_password)])
    async def download(file_name: str) -> FileResponse:
        path = EXPORTS_DIR / file_name
        if not path.exists():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(str(path), filename=file_name)

    @app.post("/import", dependencies=[Depends(verify_login_password)])
    async def import_kb(file: UploadFile = File(...), rag: RagService = Depends(get_rag_service)) -> dict:
        if not file.filename or not file.filename.lower().endswith(".zip"):
            raise HTTPException(status_code=400, detail="Upload a .zip file")

        tmp_dir = Path(tempfile.mkdtemp(prefix="rag_import_"))
        try:
            zip_path = tmp_dir / file.filename
            content = await file.read()
            zip_path.write_bytes(content)

            if CHROMA_DIR.exists():
                shutil.rmtree(CHROMA_DIR)

            # распаковываем zip в tmp, ожидаем структуру как <tmp>/chroma_db/...
            shutil.unpack_archive(str(zip_path), str(tmp_dir))
            extracted_chroma = tmp_dir / CHROMA_DIR.name
            if not extracted_chroma.exists():
                raise HTTPException(status_code=400, detail="Invalid zip structure (missing chroma_db folder).")

            shutil.copytree(extracted_chroma, CHROMA_DIR)

            # Пересоздаем клиент Chroma
            rag.embedding_store.reload()
            return {"status": "ok"}
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return app, rag_service


app, _rag = build_service()

