from pathlib import Path
import re

from fastapi import UploadFile

from app.config import Settings
from app.models import Source
from app.services.chat_history import ChatHistoryStore
from app.services.document_loader import SUPPORTED_EXTENSIONS, extract_text
from app.services.llm import generate_answer
from app.services.text_splitter import split_text
from app.services.vector_store import JsonVectorStore


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class RagService:
    def __init__(self, settings: Settings, vector_store: JsonVectorStore, history: ChatHistoryStore) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.history = history

    async def ingest_uploads(self, files: list[UploadFile]) -> tuple[list[str], int]:
        indexed_files: list[str] = []
        total_chunks = 0

        for upload in files:
            filename = Path(upload.filename or "document").name
            suffix = Path(filename).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"{filename} is not supported. Use PDF, DOCX, or TXT.")

            destination = self.settings.upload_dir / filename
            destination.write_bytes(await upload.read())

            text = extract_text(destination)
            chunks = split_text(text, self.settings.chunk_size, self.settings.chunk_overlap)
            if not chunks:
                continue
            total_chunks += self.vector_store.add_document(filename, chunks)
            indexed_files.append(filename)

        return indexed_files, total_chunks

    async def ask(self, session_id: str, question: str, document: str) -> tuple[str, list[Source]]:
        if not self.vector_store.has_document(document):
            raise ValueError(f"Select an indexed document before chatting. '{document}' was not found.")

        scoped_session_id = f"{session_id}::{document}"
        history = self.history.get(scoped_session_id)
        retrieval_query = _with_recent_context(question, history)
        results = self.vector_store.search(retrieval_query, self.settings.top_k, document=document)
        if not _has_document_evidence(question, document, results):
            raise ValueError(
                "Outside selected document knowledge: the selected document does not contain enough "
                "information to answer this question."
            )

        context = "\n\n".join(
            f"[{i + 1}] Source: {result.chunk.document}\n{result.chunk.text}"
            for i, result in enumerate(results)
        )

        answer = await generate_answer(self.settings, question, context, history)
        self.history.append(scoped_session_id, "user", question)
        self.history.append(scoped_session_id, "assistant", answer)

        sources = [
            Source(
                document=result.chunk.document,
                chunk_id=result.chunk.id,
                score=round(result.score, 4),
                text=result.chunk.text[:500],
            )
            for result in results
        ]
        return answer, sources


def _with_recent_context(question: str, history: list[dict[str, str]]) -> str:
    recent = " ".join(message["content"] for message in history[-4:])
    return f"{recent} {question}".strip()


def _has_document_evidence(question: str, document: str, results) -> bool:
    if not results:
        return False
    if _is_overview_question(question):
        return True
    if _mentions_document(question, document):
        return True

    query_tokens = _meaningful_tokens(question)
    if not query_tokens:
        return True
    if query_tokens & DOCUMENT_FIELD_TOKENS:
        return True

    evidence_tokens: set[str] = set()
    for result in results:
        evidence_tokens.update(_meaningful_tokens(result.chunk.text))
        evidence_tokens.update(_meaningful_tokens(result.chunk.document))

    return bool(query_tokens & evidence_tokens)


def _is_overview_question(question: str) -> bool:
    normalized = " ".join(_tokens(question))
    overview_phrases = {
        "summary",
        "summarize",
        "overview",
        "key points",
        "main points",
        "what is this document about",
        "describe this document",
    }
    return any(phrase in normalized for phrase in overview_phrases)


def _mentions_document(question: str, document: str) -> bool:
    normalized_question = " ".join(_tokens(question))
    compact_question = "".join(_tokens(question))
    names = {
        " ".join(_tokens(document)),
        " ".join(_tokens(Path(document).stem)),
        "".join(_tokens(document)),
        "".join(_tokens(Path(document).stem)),
    }
    return any(name and (name in normalized_question or name in compact_question) for name in names)


def _meaningful_tokens(text: str) -> set[str]:
    return {
        _stem(token)
        for token in _tokens(text)
        if len(token) > 2 and token not in STOPWORDS
    }


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def _stem(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return f"{token[:-3]}y"
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


DOCUMENT_FIELD_TOKENS = {
    "address",
    "certification",
    "contact",
    "education",
    "email",
    "experience",
    "experienc",
    "github",
    "linkedin",
    "name",
    "phone",
    "project",
    "qualification",
    "skill",
    "technology",
    "title",
}


STOPWORDS = {
    "about",
    "again",
    "answer",
    "are",
    "can",
    "document",
    "does",
    "file",
    "for",
    "from",
    "give",
    "have",
    "help",
    "how",
    "into",
    "mentioned",
    "please",
    "provide",
    "question",
    "selected",
    "show",
    "that",
    "the",
    "this",
    "what",
    "which",
    "with",
    "you",
}
