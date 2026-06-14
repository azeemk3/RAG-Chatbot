from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RAG Chatbot"
    upload_dir: Path = Path("storage/uploads")
    vector_store_path: Path = Path("storage/vector_store.json")
    chat_store_path: Path = Path("storage/chat_history.json")
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 4

    llm_provider: str = "fallback"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.1-8b-instant"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.0-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.vector_store_path.parent.mkdir(parents=True, exist_ok=True)
    settings.chat_store_path.parent.mkdir(parents=True, exist_ok=True)
    return settings
