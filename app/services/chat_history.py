import json
from pathlib import Path


class ChatHistoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._sessions = self._load()

    def get(self, session_id: str) -> list[dict[str, str]]:
        return self._sessions.get(session_id, [])

    def append(self, session_id: str, role: str, content: str) -> None:
        self._sessions.setdefault(session_id, []).append({"role": role, "content": content})
        self._save()

    def clear(self, session_id: str) -> None:
        self._sessions[session_id] = []
        self._save()

    def delete_document_sessions(self, document: str) -> int:
        scoped_suffix = f"::{document}"
        matching_sessions = [
            session_id
            for session_id in self._sessions
            if session_id == document or session_id.endswith(scoped_suffix)
        ]
        for session_id in matching_sessions:
            del self._sessions[session_id]
        if matching_sessions:
            self._save()
        return len(matching_sessions)

    def _load(self) -> dict[str, list[dict[str, str]]]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self._sessions, ensure_ascii=False, indent=2), encoding="utf-8")
