# Local RAG Knowledge Assistant

A fully local Retrieval-Augmented Generation (RAG) web application for querying PDF and DOCX documents with source citations and conversation history—running entirely on your machine without external LLM APIs.

## Tech Stack

- **Document Parsing & Chunking:** [Docling](https://github.com/docling-project/docling) (`HybridChunker`, max 512 tokens) + `pypdfium2` (automatic born-digital vs. scanned PDF detection)
- **Embeddings:** `BAAI/bge-m3` via `langchain-huggingface` (`sentence-transformers`)
- **Vector Database:** `FAISS` (`faiss-cpu`), persisted locally in `data/vectorstore/`
- **LLM:** `qwen3.5:4b` via local [Ollama](https://ollama.com/) (`langchain-ollama`)
- **Backend:** FastAPI, Uvicorn, Pydantic
- **Observability:** [LangSmith](https://smith.langchain.com/) (`@traceable` spans for retrieval, generation, and indexing)
- **Frontend:** Vanilla HTML, CSS, and ES-module JavaScript served directly by FastAPI

## Key Features

- **100% Local & Private:** Document parsing, embeddings, vector search, and LLM inference all run locally.
- **Smart OCR Detection:** Uses `pypdfium2` to check if a PDF already has selectable text—skipping slow OCR for digital PDFs while automatically enabling Docling OCR for scanned PDFs.
- **Structure-Aware Chunking:** Preserves section headings and page provenance via Docling's `HybridChunker` aligned with the `BAAI/bge-m3` tokenizer.
- **Multi-Document & Out-of-Scope Retrieval:** Uses Maximal Marginal Relevance (MMR) for chunk diversity across documents and a relevance score threshold to filter out unrelated context.
- **Background Indexing with Stage Progress:** Builds and rebuilds the FAISS index asynchronously with live stage status updates (`Loading` → `Chunking` → `Embedding` → `Saving`).
- **Source Citations & Follow-up Memory:** Answers stream token-by-token over Server-Sent Events (SSE), include collapsible citations (filename, page number, section hierarchy, text preview), and retain recent chat history.

## Project Structure

```text
├── backend/
│   ├── api_schemas.py      # Pydantic request/response models
│   ├── main.py             # FastAPI app, lifespan preloading, CORS, static mount
│   └── routes.py           # REST endpoints (/health, /documents, /ingest, /query)
├── src/
│   ├── config.py           # Environment configuration via pydantic-settings
│   ├── loaders.py          # PDF/DOCX loading + born-digital detection
│   ├── chunking.py         # Token-aware Docling HybridChunker
│   ├── embeddings.py       # Cached BAAI/bge-m3 embedding loader
│   ├── vectorstore.py      # FAISS creation, caching, loading, rebuilds
│   ├── retriever.py        # MMR + score-threshold retrieval and context formatting
│   ├── rag_chain.py        # Prompt loading, Ollama LLM invocation, source extraction
│   └── schemas.py          # Core dataclasses (RAGResponse, SourceCitation)
├── frontend/
│   ├── index.html          # Single-page UI layout
│   ├── style.css           # Styling
│   └── js/
│       ├── api.js          # Fetch API wrapper
│       └── app.js          # UI state machine and chat/document handlers
├── prompts/
│   └── rag_prompt.txt      # Grounded RAG prompt template
├── data/
│   ├── documents/          # Uploaded PDF and DOCX files
│   └── vectorstore/        # Persisted FAISS index (index.faiss, index.pkl)
├── .env.example            # Sample environment configuration
└── requirements.txt        # Python dependencies
```

## Prerequisites

- **Python 3.11+**
- **[Ollama](https://ollama.com/)** installed and running locally with the chat model pulled:
  ```bash
  ollama pull qwen3.5:4b
  ```

## Setup & Run

1. **Clone the repository and create a virtual environment:**
   ```bash
   python -m venv venv
   ```
   Activate it:
   - **Windows (PowerShell):**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     source venv/bin/activate
     ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   - **Windows (PowerShell):**
     ```powershell
     Copy-Item .env.example .env
     ```
   - **macOS / Linux:**
     ```bash
     cp .env.example .env
     ```
   Adjust `.env` if you want to change models, retrieval parameters, or device (`cpu` vs. `cuda`).

4. **Start the server:**
   ```bash
   uvicorn backend.main:app --reload
   ```

5. **Open the app:**
   Visit `http://localhost:8000` in your browser, upload `.pdf` or `.docx` documents (or use the sample files in `data/documents/`), click **Build knowledge base**, and start asking questions.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns index status, document count, and active model names |
| `GET` | `/documents` | Lists uploaded PDF/DOCX files |
| `POST` | `/documents` | Uploads one or more PDF/DOCX files (default limit: 20 MB/file) |
| `DELETE` | `/documents/{filename}` | Deletes a document from `data/documents/` |
| `POST` | `/ingest` | Starts background indexing (`{"rebuild": false \| true}`) |
| `GET` | `/ingest/status` | Polls background indexing state and stage message |
| `POST` | `/query` | Queries the knowledge base with optional `chat_history` and `k` |
| `POST` | `/query/stream` | Streams grounded answer tokens, sources, and completion over SSE |

## Configuration

All settings in `.env` (see [`.env.example`](.env.example)) are loaded via `pydantic-settings`:

- **LLM:** `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_TEMPERATURE`, `LLM_NUM_CTX`, `LLM_REASONING`, `OLLAMA_BASE_URL`
- **Embeddings & Chunking:** `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `EMBEDDING_DEVICE`, `EMBEDDING_BATCH_SIZE`, `PARSER_MODE`, `CHUNK_MAX_TOKENS`
- **Retrieval:** `RETRIEVER_K`, `RETRIEVER_FETCH_K`, `RETRIEVER_LAMBDA_MULT`, `RETRIEVER_SCORE_THRESHOLD`
- **Router:** `ROUTER_ENABLED`, `ROUTER_DEFAULT_ROUTE`, `ROUTER_MODEL`, `ROUTER_PROMPT_PATH`, `GENERAL_PROMPT_PATH`
- **Paths & API:** `DOCUMENTS_DIR`, `VECTORSTORE_DIR`, `SESSIONS_DIR`, `PROMPT_PATH`, `MAX_UPLOAD_MB`, `CORS_ORIGINS`
- **Observability (LangSmith):** `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` (set `LANGSMITH_TRACING=true` and add your API key from [smith.langchain.com](https://smith.langchain.com/) to trace queries, retrieved chunks, and LLM calls)

## Cloud Deployment (Low-RAM PaaS + Per-Session Uploads)

For low-RAM hosts (Render, Railway, Fly.io), use [`Dockerfile`](Dockerfile), [`requirements-cloud.txt`](requirements-cloud.txt), and [`render.yaml`](render.yaml):

- **Lightweight parsing (`PARSER_MODE=lightweight`):** Uses `pypdfium2` + `python-docx` + `RecursiveCharacterTextSplitter` instead of `docling` / `torch`.
- **Per-session isolation:** The frontend automatically generates an `X-Session-Id` so each user uploads, builds, and queries their own workspace under `SESSIONS_DIR`. Mount a persistent disk at `/app/data` in production.
- **Recommended Cloud Providers:**
  - **LLM (Groq):** `LLM_PROVIDER=openai`, `LLM_BASE_URL=https://api.groq.com/openai/v1`, `LLM_MODEL=llama-3.3-70b-versatile`, `LLM_API_KEY=<GROQ_API_KEY>`
  - **LLM (xAI Grok):** `LLM_PROVIDER=openai`, `LLM_BASE_URL=https://api.x.ai/v1`, `LLM_MODEL=grok-3-mini`, `LLM_API_KEY=<XAI_API_KEY>`
  - **Embeddings (Best free-tier quality):** `EMBEDDING_PROVIDER=google_genai`, `EMBEDDING_MODEL=models/gemini-embedding-001`, `EMBEDDING_API_KEY=<GEMINI_API_KEY>`
  - **Embeddings (Low-cost OpenAI):** `EMBEDDING_PROVIDER=openai`, `EMBEDDING_MODEL=text-embedding-3-small`, `EMBEDDING_API_KEY=<OPENAI_API_KEY>`
