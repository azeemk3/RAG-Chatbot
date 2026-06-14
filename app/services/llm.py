import httpx

from app.config import Settings


SYSTEM_PROMPT = (
    "You are a helpful RAG assistant. Answer only using the provided document context. "
    "Do not use outside knowledge, guesses, or information from other documents. "
    "If the selected document context does not contain the answer, say that the selected document does not provide enough information."
)


async def generate_answer(settings: Settings, question: str, context: str, history: list[dict[str, str]]) -> str:
    try:
        provider = settings.llm_provider.lower()
        if provider == "openai" and settings.openai_api_key:
            return await _openai(settings, question, context, history)
        if provider == "groq" and settings.groq_api_key:
            return await _groq(settings, question, context, history)
        if provider == "gemini" and settings.gemini_api_key:
            return await _gemini(settings, question, context, history)
        if provider == "ollama":
            return await _ollama(settings, question, context, history)
    except httpx.HTTPStatusError as exc:
        return _provider_error(settings.llm_provider, exc, question, context)
    except httpx.HTTPError as exc:
        fallback = _fallback_answer(question, context)
        return (
            f"{settings.llm_provider.title()} request failed: {exc}. "
            "I used the local RAG fallback instead.\n\n"
            f"{fallback}"
        )
    return _fallback_answer(question, context)


def _messages(question: str, context: str, history: list[dict[str, str]]) -> list[dict[str, str]]:
    recent_history = history[-8:]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *recent_history,
        {
            "role": "user",
            "content": f"Document context:\n{context}\n\nQuestion: {question}",
        },
    ]


async def _openai(settings: Settings, question: str, context: str, history: list[dict[str, str]]) -> str:
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json={"model": settings.openai_model, "messages": _messages(question, context, history), "temperature": 0.2},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


async def _groq(settings: Settings, question: str, context: str, history: list[dict[str, str]]) -> str:
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            json={"model": settings.groq_model, "messages": _messages(question, context, history), "temperature": 0.2},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


async def _gemini(settings: Settings, question: str, context: str, history: list[dict[str, str]]) -> str:
    contents = []
    for message in history[-8:]:
        role = "model" if message["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": message["content"]}]})

    contents.append(
        {
            "role": "user",
            "parts": [
                {
                    "text": (
                        f"{SYSTEM_PROMPT}\n\n"
                        f"Document context:\n{context}\n\n"
                        f"Question: {question}"
                    )
                }
            ],
        }
    )

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(
            url,
            params={"key": settings.gemini_api_key},
            json={
                "contents": contents,
                "generationConfig": {"temperature": 0.2},
            },
        )
        response.raise_for_status()
        data = response.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return "Gemini did not return an answer for this request."
        parts = candidates[0].get("content", {}).get("parts", [])
        return "\n".join(part.get("text", "") for part in parts).strip()


async def _ollama(settings: Settings, question: str, context: str, history: list[dict[str, str]]) -> str:
    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": settings.ollama_model,
                "messages": _messages(question, context, history),
                "stream": False,
                "options": {"temperature": 0.2},
            },
        )
        response.raise_for_status()
        return response.json().get("message", {}).get("content", "").strip()


def _fallback_answer(question: str, context: str) -> str:
    if not context.strip():
        return "I could not find relevant context in the selected document. Please select an indexed document and ask about its contents."
    return (
        "Based on the most relevant uploaded document sections, here is the useful context I found:\n\n"
        f"{context[:1800].strip()}\n\n"
        "Configure OpenAI, Groq, Gemini, or Ollama in `.env` for a more natural generated answer."
    )


def _provider_error(provider: str, exc: httpx.HTTPStatusError, question: str, context: str) -> str:
    detail = exc.response.text
    try:
        payload = exc.response.json()
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                detail = error.get("message") or payload.get("message") or detail
            elif isinstance(error, str):
                detail = error
            else:
                detail = payload.get("message") or detail
        elif isinstance(payload, str):
            detail = payload
    except ValueError:
        detail = detail[:500]

    fallback = _fallback_answer(question, context)
    return (
        f"{provider.title()} is currently unavailable: HTTP {exc.response.status_code}. "
        f"{_short_provider_detail(detail)}\n\n"
        "I used the local RAG fallback instead:\n\n"
        f"{fallback}"
    )


def _short_provider_detail(detail: str) -> str:
    first_line = detail.strip().splitlines()[0] if detail.strip() else "The provider rejected the request."
    if "quota" in detail.lower():
        return "The configured API key/project has no remaining quota for this model."
    if "model" in detail.lower() and "not found" in detail.lower():
        return "The configured Ollama model is not installed yet. Run `ollama pull llama3.2:1b`."
    return first_line[:240]
