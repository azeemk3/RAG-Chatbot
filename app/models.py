from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    indexed_files: list[str]
    chunks_added: int


class DeleteDocumentResponse(BaseModel):
    document: str
    chunks_deleted: int
    upload_deleted: bool
    histories_deleted: int


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = "default"
    document: str = Field(..., min_length=1)


class Source(BaseModel):
    document: str
    chunk_id: str
    score: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[Source]


class ChatMessage(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[ChatMessage]


class DocumentSummary(BaseModel):
    document: str
    chunks: int
