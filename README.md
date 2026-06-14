# RAG Chatbot

A simple Retrieval-Augmented Generation chatbot with a FastAPI backend and a ChatGPT-style web interface.

## Features

- Upload `.pdf`, `.docx`, and `.txt` files
- Extract, clean, chunk, embed, and index document text
- Retrieve relevant context for each question
- Answer using OpenAI, Groq, Ollama, or a local extractive fallback
- Maintain session-based chat history for follow-up questions
- Simple ChatGPT-like UI served by FastAPI

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

By default the app uses Ollama with `llama3.2:1b`, a small local model suitable for lightweight RAG answers.

Install Ollama, then pull the model:

```bash
ollama pull llama3.2:1b
```

Without a running Ollama server, the app still returns a local context-based fallback answer.

## Run

Recommended on Windows:

```powershell
.\run.ps1
```

The script installs/checks dependencies, checks Ollama, avoids the `uvicorn.exe` PATH issue by using `python -m uvicorn`, and automatically moves to the next port if `8000` is busy.

Useful options:

```powershell
.\run.ps1 -SkipInstall
.\run.ps1 -Port 8001
.\run.ps1 -PullOllamaModel
```

Manual run:

```powershell
python -m uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

## API

- `POST /api/upload` - upload one or more documents
- `POST /api/chat` - ask a question
- `GET /api/history/{session_id}` - fetch chat history
- `DELETE /api/history/{session_id}` - clear chat history
- `GET /api/documents` - list indexed documents

## Project Structure

```text
app/
  main.py
  config.py
  models.py
  services/
    chat_history.py
    document_loader.py
    embeddings.py
    llm.py
    rag.py
    text_splitter.py
    vector_store.py
  static/
    index.html
    styles.css
    app.js
storage/
  uploads/
  vector_store.json
  chat_history.json
```
