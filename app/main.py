from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.models import ChatRequest, ChatResponse, DeleteDocumentResponse, DocumentSummary, HistoryResponse, UploadResponse
from app.services.chat_history import ChatHistoryStore
from app.services.embeddings import HashingEmbedder
from app.services.rag import RagService
from app.services.vector_store import JsonVectorStore


app = FastAPI(title="RAG Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")


def get_rag_service(settings: Settings = Depends(get_settings)) -> RagService:
    embedder = HashingEmbedder()
    vector_store = JsonVectorStore(settings.vector_store_path, embedder)
    history = ChatHistoryStore(settings.chat_store_path)
    return RagService(settings, vector_store, history)


@app.get("/")
def index() -> FileResponse:
    return FileResponse("app/static/index.html")


@app.post("/api/upload", response_model=UploadResponse)
async def upload_documents(files: list[UploadFile] = File(...), rag: RagService = Depends(get_rag_service)) -> UploadResponse:
    try:
        indexed_files, chunks_added = await rag.ingest_uploads(files)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return UploadResponse(indexed_files=indexed_files, chunks_added=chunks_added)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, rag: RagService = Depends(get_rag_service)) -> ChatResponse:
    try:
        answer, sources = await rag.ask(request.session_id, request.question.strip(), request.document)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ChatResponse(answer=answer, session_id=request.session_id, sources=sources)


@app.get("/api/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: str, settings: Settings = Depends(get_settings)) -> HistoryResponse:
    history = ChatHistoryStore(settings.chat_store_path)
    return HistoryResponse(session_id=session_id, messages=history.get(session_id))


@app.delete("/api/history/{session_id}", response_model=HistoryResponse)
def clear_history(session_id: str, settings: Settings = Depends(get_settings)) -> HistoryResponse:
    history = ChatHistoryStore(settings.chat_store_path)
    history.clear(session_id)
    return HistoryResponse(session_id=session_id, messages=[])


@app.get("/api/documents", response_model=list[DocumentSummary])
def documents(settings: Settings = Depends(get_settings)) -> list[DocumentSummary]:
    store = JsonVectorStore(settings.vector_store_path, HashingEmbedder())
    return [DocumentSummary(**summary) for summary in store.document_summaries()]


@app.delete("/api/documents/{document_name:path}", response_model=DeleteDocumentResponse)
def delete_document(document_name: str, settings: Settings = Depends(get_settings)) -> DeleteDocumentResponse:
    safe_name = Path(document_name).name
    if safe_name != document_name:
        raise HTTPException(status_code=400, detail="Invalid document name.")

    store = JsonVectorStore(settings.vector_store_path, HashingEmbedder())
    if not store.has_document(safe_name):
        raise HTTPException(status_code=404, detail=f"'{safe_name}' was not found in the index.")

    chunks_deleted = store.delete_document(safe_name)

    upload_deleted = False
    upload_path = settings.upload_dir / safe_name
    if upload_path.exists() and upload_path.is_file():
        upload_path.unlink()
        upload_deleted = True

    history = ChatHistoryStore(settings.chat_store_path)
    histories_deleted = history.delete_document_sessions(safe_name)

    return DeleteDocumentResponse(
        document=safe_name,
        chunks_deleted=chunks_deleted,
        upload_deleted=upload_deleted,
        histories_deleted=histories_deleted,
    )
