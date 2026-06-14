const messagesEl = document.querySelector("#messages");
const chatForm = document.querySelector("#chatForm");
const questionInput = document.querySelector("#questionInput");
const sendButton = document.querySelector("#sendButton");
const fileInput = document.querySelector("#fileInput");
const uploadButton = document.querySelector("#uploadButton");
const uploadStatus = document.querySelector("#uploadStatus");
const documentList = document.querySelector("#documentList");
const newChatButton = document.querySelector("#newChat");
const selectedDocumentLabel = document.querySelector("#selectedDocumentLabel");
const chatSubtitle = document.querySelector("#chatSubtitle");

const sessionId = localStorage.getItem("rag_session_id") || crypto.randomUUID();
localStorage.setItem("rag_session_id", sessionId);

let hasMessages = false;
let selectedDocument = localStorage.getItem("rag_selected_document") || "";

function updateComposerState() {
  const hasDocument = Boolean(selectedDocument);
  questionInput.disabled = !hasDocument;
  sendButton.disabled = !hasDocument;
  questionInput.placeholder = hasDocument
    ? `Ask about ${selectedDocument}`
    : "Select a document first";
  selectedDocumentLabel.textContent = hasDocument
    ? `Selected: ${selectedDocument}`
    : "Choose one document to start chatting.";
  chatSubtitle.textContent = hasDocument
    ? `Using only: ${selectedDocument}`
    : "Select a document first, then ask questions grounded only in that file.";
}

function clearEmptyState() {
  if (!hasMessages) {
    messagesEl.innerHTML = "";
    hasMessages = true;
  }
}

function addMessage(role, content, sources = []) {
  clearEmptyState();

  const row = document.createElement("article");
  row.className = `message ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "You" : "R";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = content;

  if (sources.length) {
    const sourceBox = document.createElement("div");
    sourceBox.className = "sources";
    sourceBox.textContent = "Sources";

    sources.forEach((source, index) => {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = `${index + 1}. ${source.document} - score ${source.score}`;
      const text = document.createElement("p");
      text.textContent = source.text;
      details.append(summary, text);
      sourceBox.appendChild(details);
    });

    bubble.appendChild(sourceBox);
  }

  row.append(avatar, bubble);
  messagesEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function setLoading(isLoading) {
  sendButton.disabled = isLoading || !selectedDocument;
  questionInput.disabled = isLoading || !selectedDocument;
}

async function loadDocuments() {
  const response = await fetch("/api/documents");
  const documents = await readJsonResponse(response);
  documentList.innerHTML = "";

  if (!documents.length) {
    const item = document.createElement("li");
    item.textContent = "No documents indexed yet.";
    documentList.appendChild(item);
    selectedDocument = "";
    localStorage.removeItem("rag_selected_document");
    updateComposerState();
    return;
  }

  if (!documents.some((doc) => doc.document === selectedDocument)) {
    selectedDocument = "";
    localStorage.removeItem("rag_selected_document");
  }

  documents.forEach((doc) => {
    const item = document.createElement("li");
    const row = document.createElement("div");
    row.className = "document-row";

    const selectButton = document.createElement("button");
    selectButton.type = "button";
    selectButton.textContent = `${doc.document} (${doc.chunks} chunks)`;
    selectButton.className = doc.document === selectedDocument ? "selected" : "";
    selectButton.addEventListener("click", () => selectDocument(doc.document));

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "delete-document";
    deleteButton.textContent = "Delete";
    deleteButton.setAttribute("aria-label", `Delete ${doc.document}`);
    deleteButton.addEventListener("click", () => deleteDocument(doc.document));

    row.append(selectButton, deleteButton);
    item.appendChild(row);
    documentList.appendChild(item);
  });

  updateComposerState();
}

async function loadHistoryForSelectedDocument() {
  if (!selectedDocument) return;
  const scopedSessionId = `${sessionId}::${selectedDocument}`;
  const response = await fetch(`/api/history/${encodeURIComponent(scopedSessionId)}`);
  const history = await response.json();
  if (!history.messages.length) return;
  history.messages.forEach((message) => addMessage(message.role, message.content));
}

async function selectDocument(documentName) {
  selectedDocument = documentName;
  localStorage.setItem("rag_selected_document", selectedDocument);
  hasMessages = false;
  messagesEl.innerHTML = `
    <div class="empty-state">
      <div class="empty-icon">R</div>
      <h2>${escapeHtml(selectedDocument)}</h2>
      <p>Ask questions using only this document.</p>
    </div>
  `;
  await loadDocuments();
  await loadHistoryForSelectedDocument();
  questionInput.focus();
}

async function deleteDocument(documentName) {
  const confirmed = window.confirm(`Delete "${documentName}" from the index and uploads?`);
  if (!confirmed) return;

  uploadStatus.textContent = `Deleting ${documentName}...`;

  try {
    const response = await fetch(`/api/documents/${encodeURIComponent(documentName)}`, {
      method: "DELETE",
    });
    const result = await readJsonResponse(response);
    if (!response.ok) throw new Error(result.detail || "Delete failed");

    if (selectedDocument === documentName) {
      selectedDocument = "";
      localStorage.removeItem("rag_selected_document");
      hasMessages = false;
      messagesEl.innerHTML = `
        <div class="empty-state">
          <div class="empty-icon">R</div>
          <h2>Select a document to begin</h2>
          <p>The selected document was deleted.</p>
        </div>
      `;
    }

    uploadStatus.textContent = `Deleted ${result.document} (${result.chunks_deleted} chunks).`;
    await loadDocuments();
  } catch (error) {
    uploadStatus.textContent = error.message;
  }
}

uploadButton.addEventListener("click", async () => {
  if (!fileInput.files.length) {
    uploadStatus.textContent = "Choose at least one file first.";
    return;
  }

  uploadButton.disabled = true;
  uploadStatus.textContent = "Indexing documents...";

  const formData = new FormData();
  Array.from(fileInput.files).forEach((file) => formData.append("files", file));

  try {
    const response = await fetch("/api/upload", { method: "POST", body: formData });
    const result = await readJsonResponse(response);
    if (!response.ok) throw new Error(result.detail || "Upload failed");

    uploadStatus.textContent = `Indexed ${result.indexed_files.length} file(s), ${result.chunks_added} chunks.`;
    fileInput.value = "";
    await loadDocuments();
  } catch (error) {
    uploadStatus.textContent = error.message;
  } finally {
    uploadButton.disabled = false;
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;
  if (!selectedDocument) {
    addMessage("assistant", "Please select one indexed document before starting the chat.");
    return;
  }

  addMessage("user", question);
  questionInput.value = "";
  questionInput.style.height = "auto";
  setLoading(true);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: sessionId, document: selectedDocument }),
    });
    const result = await readJsonResponse(response);
    if (!response.ok) throw new Error(result.detail || "Chat request failed");
    addMessage("assistant", result.answer, result.sources);
  } catch (error) {
    addMessage("assistant", error.message);
  } finally {
    setLoading(false);
    questionInput.focus();
  }
});

async function readJsonResponse(response) {
  const text = await response.text();
  if (!text) return {};

  try {
    return JSON.parse(text);
  } catch {
    return {
      detail: text.startsWith("Internal Server Error")
        ? "The backend hit an internal error. Check the terminal running uvicorn for the full traceback."
        : text,
    };
  }
}

questionInput.addEventListener("input", () => {
  questionInput.style.height = "auto";
  questionInput.style.height = `${questionInput.scrollHeight}px`;
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

newChatButton.addEventListener("click", async () => {
  if (selectedDocument) {
    const scopedSessionId = `${sessionId}::${selectedDocument}`;
    await fetch(`/api/history/${encodeURIComponent(scopedSessionId)}`, { method: "DELETE" });
  }
  hasMessages = false;
  messagesEl.innerHTML = `
    <div class="empty-state">
      <div class="empty-icon">R</div>
      <h2>${selectedDocument ? escapeHtml(selectedDocument) : "Select a document to begin"}</h2>
      <p>${selectedDocument ? "New chat started for this document." : "Answers will use only the selected document knowledge."}</p>
    </div>
  `;
});

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value;
  return div.innerHTML;
}

updateComposerState();
loadDocuments().then(loadHistoryForSelectedDocument);
