import json
import re
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from app.services.embeddings import HashingEmbedder, cosine_similarity


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass
class StoredChunk:
    id: str
    document: str
    text: str
    embedding: list[float]


@dataclass
class SearchResult:
    chunk: StoredChunk
    score: float


class JsonVectorStore:
    def __init__(self, path: Path, embedder: HashingEmbedder) -> None:
        self.path = path
        self.embedder = embedder
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._chunks = self._load()

    def add_document(self, document_name: str, chunks: list[str]) -> int:
        self._chunks = [chunk for chunk in self._chunks if chunk.document != document_name]
        new_chunks = [
            StoredChunk(
                id=str(uuid.uuid4()),
                document=document_name,
                text=chunk,
                embedding=self.embedder.embed(chunk),
            )
            for chunk in chunks
        ]
        self._chunks.extend(new_chunks)
        self._save()
        return len(new_chunks)

    def delete_document(self, document_name: str) -> int:
        original_count = len(self._chunks)
        self._chunks = [chunk for chunk in self._chunks if chunk.document != document_name]
        deleted_count = original_count - len(self._chunks)
        if deleted_count:
            self._save()
        return deleted_count

    def search(self, query: str, top_k: int, document: str | None = None) -> list[SearchResult]:
        query_embedding = self.embedder.embed(query)
        query_tokens = _tokens(query)
        targeted_documents = self._targeted_documents(query)
        chunks = [chunk for chunk in self._chunks if document is None or chunk.document == document]
        results = [
            SearchResult(
                chunk=chunk,
                score=_hybrid_score(
                    query_embedding=query_embedding,
                    query_tokens=query_tokens,
                    query=query,
                    chunk=chunk,
                    targeted_documents=targeted_documents,
                ),
            )
            for chunk in chunks
        ]
        results.sort(key=lambda result: result.score, reverse=True)
        if document is not None:
            return results[:top_k]
        return [result for result in results[:top_k] if result.score > 0]

    def has_document(self, document: str) -> bool:
        return any(chunk.document == document for chunk in self._chunks)

    def document_summaries(self) -> list[dict[str, int | str]]:
        counts: dict[str, int] = {}
        for chunk in self._chunks:
            counts[chunk.document] = counts.get(chunk.document, 0) + 1
        return [{"document": document, "chunks": count} for document, count in sorted(counts.items())]

    def _load(self) -> list[StoredChunk]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        return [StoredChunk(**item) for item in raw]

    def _save(self) -> None:
        self.path.write_text(
            json.dumps([asdict(chunk) for chunk in self._chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _targeted_documents(self, query: str) -> set[str]:
        normalized_query = _normalize(query)
        compact_query = _compact(query)
        matches: set[str] = set()
        for chunk in self._chunks:
            names = {
                _normalize(chunk.document),
                _normalize(Path(chunk.document).stem),
                _compact(chunk.document),
                _compact(Path(chunk.document).stem),
            }
            if any(name and (name in normalized_query or name in compact_query) for name in names):
                matches.add(chunk.document)
        return matches


def _hybrid_score(
    query_embedding: list[float],
    query_tokens: Counter[str],
    query: str,
    chunk: StoredChunk,
    targeted_documents: set[str],
) -> float:
    semantic = cosine_similarity(query_embedding, chunk.embedding)
    lexical = _lexical_overlap(query_tokens, _tokens(f"{chunk.document} {chunk.text}"))
    filename_score = _filename_score(query, chunk.document)

    score = (0.55 * semantic) + (0.35 * lexical) + filename_score
    if targeted_documents:
        score += 3.0 if chunk.document in targeted_documents else -1.0
    return score


def _lexical_overlap(query_tokens: Counter[str], chunk_tokens: Counter[str]) -> float:
    meaningful_query_tokens = {
        token: count
        for token, count in query_tokens.items()
        if len(token) > 2 and token not in STOPWORDS
    }
    if not meaningful_query_tokens:
        return 0.0

    overlap = sum(min(count, chunk_tokens.get(token, 0)) for token, count in meaningful_query_tokens.items())
    return overlap / sum(meaningful_query_tokens.values())


def _filename_score(query: str, document: str) -> float:
    normalized_query = _normalize(query)
    normalized_document = _normalize(document)
    normalized_stem = _normalize(Path(document).stem)

    if normalized_document and normalized_document in normalized_query:
        return 2.0
    if normalized_stem and normalized_stem in normalized_query:
        return 1.6

    query_tokens = set(_tokens(query))
    document_tokens = {token for token in _tokens(document) if len(token) > 1}
    if not document_tokens:
        return 0.0
    return 0.8 * (len(query_tokens & document_tokens) / len(document_tokens))


def _tokens(text: str) -> Counter[str]:
    return Counter(token.lower() for token in TOKEN_RE.findall(text))


def _normalize(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def _compact(text: str) -> str:
    return "".join(TOKEN_RE.findall(text.lower()))


STOPWORDS = {
    "about",
    "again",
    "answer",
    "are",
    "can",
    "document",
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
    "show",
    "summary",
    "tell",
    "that",
    "the",
    "this",
    "what",
    "which",
    "with",
    "you",
}
