# Enterprise RAG Agents

[![CI](https://github.com/Gintovt/enterprise-rag-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/Gintovt/enterprise-rag-agents/actions/workflows/ci.yml)

Upload a PDF or UTF-8 text file, ask a business question, and inspect the exact excerpts behind the answer. The Streamlit web interface calls FastAPI over HTTP. LangGraph coordinates routing, retrieval, generation and review. Qdrant persists the searchable text and its vectors.

## One-command demo

From the repository root, run this single command with Docker Compose v2. **No `.env` file, API key or model download is required.** The first build needs internet access to fetch container images and Python dependencies.

```bash
docker compose up --build -d --wait
```

1. Open [Document chat](http://127.0.0.1:8501). The sidebar should show **Local demo**.
2. Click **Try a sample report** to index a fictional report in Qdrant, or upload your own PDF or UTF-8 TXT file and click **Index document**.
3. For the sample, ask **How did revenue change in Q2?** The expected answer is `Revenue grew 8% in Q2 to $2.4 million. [1]`. Expand **Sources** to inspect the text behind `[1]` and **Agent trace** to see how the graph handled the question.

The demo runs the same upload, retrieval and citation pipeline as live mode. A local mock provider hashes words into deterministic 1,536-dimensional vectors. It routes English and Russian requests with rules, ranks sentences from retrieved chunks by keyword overlap and returns up to three matching quotations. Summaries select up to five sentences. The demo critic checks that each quoted sentence occurs in its cited excerpt. A missing match gives `no_context` or `unverified`.

Use the language and terminology of the source. This extractive demo cannot reliably interpret paraphrases, translate, calculate new values or verify that the original document is correct. The bundled stack performs model operations locally and makes no OpenAI requests in demo mode.

## Switch to a live provider

Copy `.env.example` to `.env`, set `DEMO_MODE=false`, and supply a valid `OPENAI_API_KEY`. Adjust `OPENAI_BASE_URL` and the model settings when using a compatible provider. Run the same Compose command again. The provider must support chat completions with JSON object mode, `max_completion_tokens` and embeddings.

| Configuration | Effective mode |
| --- | --- |
| `DEMO_MODE=true` (default), with or without a key | Local demo |
| `DEMO_MODE=false` with a missing, blank or recognized placeholder key | Local demo |
| `DEMO_MODE=false` with a configured provider key | Live provider |

The service cannot validate arbitrary credentials offline. A rejected live request returns HTTP 503. Check `GET /health` for the effective `demo_mode` flag. Demo vectors live in `<COLLECTION>_demo_v1` and live vectors in `<COLLECTION>`. Index files separately in each mode. Switching back restores access to the previous collection.

## How an answer is built

```mermaid
flowchart TD
    Start["Question"] --> R["Router"]
    R -->|General| Help["Explain supported tasks"]
    R -->|Document question| Search["Retriever - filtered cosine search"]
    R -->|Summary| Scroll["Retriever - filtered scroll"]
    Search --> Context["Any excerpts?"]
    Scroll --> Context
    Context -->|No| Empty["Return no_context"]
    Context -->|Yes| G["Generator - draft claims and citation IDs"]
    G --> C["Critic - validate IDs and check evidence"]
    C -->|Grounded| Answer["Render verified answer and sources"]
    C -->|Rejected on first attempt| Feedback["Return feedback"]
    Feedback --> G
    C -->|Empty draft or second rejection| Stop["Abstain - unverified"]
```

1. **Ingestion** parses PDFs page by page with pypdf. `RecursiveCharacterTextSplitter` creates chunks of up to 1,000 characters with up to 150 characters of overlap. TXT files use page 1. The selected provider embeds the chunks before the service writes points to Qdrant.
2. **Router** classifies the request. General questions receive a short help message. Business facts and summaries require evidence.
3. **Retriever** applies exact metadata filters in Qdrant. Questions use cosine similarity and a minimum score. Summaries scroll matching points and sort the selected excerpts into document order. If there are more matches than `top_k`, the summary covers a subset and `context_truncated` is true. Use a document ID to avoid mixing files.
4. **Generator** receives numbered excerpts as untrusted data. It returns claims with structured citation IDs. The server rejects invented IDs, duplicates within a claim and inline citation labels.
5. **Critic** checks each claim against its cited evidence using exact quotation checks in demo mode or a separate model call in live mode. One rejection can trigger one rewrite using the same excerpts and feedback. There are **two generation attempts total**. An empty draft or final rejection returns no claims or sources. Successful answers get server-generated labels in first-use order.

A `verified` response means the configured grader accepted the claims. Models can miss errors, including errors induced by malicious text. Review the returned excerpts before using an answer for a consequential decision.

## Run with Docker Compose

To start from a fresh checkout and check both services, run the following commands.

```bash
git clone https://github.com/Gintovt/enterprise-rag-agents.git
cd enterprise-rag-agents
docker compose up --build -d --wait
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8501/_stcore/health
```

Open [Document chat](http://127.0.0.1:8501) in a browser or [Swagger UI](http://127.0.0.1:8000/docs) for the REST schema. Both ports bind to the host loopback interface. Compose waits for Qdrant, starts FastAPI and then starts Streamlit. Only the API container receives the provider key. The UI calls `http://api:8000` from inside the Compose network.

Qdrant is reachable inside the stack at `http://qdrant:6333` and stores data in the `vectors` volume. Leave `QDRANT_API_KEY` empty for this bundled server.

```bash
docker compose logs -f api ui
docker compose down
```

Stopping the stack preserves the named volume. Removing it deletes the indexed documents.

## Use the Streamlit interface

1. If the API requires authentication, open **API key** in the sidebar and enter the shared `API_KEY`. Keep `OPENAI_API_KEY` on the backend. **Connected** reports the public health check, which does not test the shared key.
2. Choose a PDF or TXT file and click **Index document**. The app selects the uploaded version by document ID. To search across sessions, choose **All indexed documents**. Use **Search settings** to filter by exact filename or page and adjust the excerpt limit.
3. Type a question or choose **Summarize**, **Key figures** or **Deadlines**. Expand **Sources** to review numbered excerpts, pages and document IDs. **Agent trace** shows the route, retrieval and grading attempts. A partial summary warning means only a subset of matching excerpts was used.
4. **New chat** clears the displayed conversation. Each question runs independently. The last 30 successful exchanges and the list of uploads are held in the current browser session. Reloading resets that session. Indexed text remains in Qdrant.

## Run locally

Install Python 3.11+ and [uv](https://docs.astral.sh/uv/). Run the following in the repository root. The local server also defaults to demo mode.

```bash
uv sync --locked --python 3.12
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Leave the API running. In a second terminal in the repository root, start [Streamlit](http://127.0.0.1:8501).

```bash
uv run python -m streamlit run app/ui.py
```

The default sync installs both the `ui` and `dev` dependency groups. The Docker targets install the API and UI dependencies separately.

With an empty `QDRANT_URL`, the app opens embedded Qdrant under `data/qdrant`. Run one process per local storage directory. Use a Qdrant server for shared storage. Local data and Compose data are independent.

## Try the API

The following examples use a POSIX shell and cURL. When `API_KEY` is set, add `-H "X-API-Key: $API_KEY"` to both POST requests with the same value in your shell.

### Upload a file

```bash
printf '%s\n' 'Revenue grew 8% in Q2. Operating costs fell 3%.' > report.txt
curl -fsS -F 'file=@report.txt' http://127.0.0.1:8000/documents/upload
# For a PDF, replace report.txt with the path to your document.
```

HTTP 201 returns `document_id`, `filename` and `chunks`. The service hashes the filename and bytes to derive a stable ID. Re-uploading identical content under the same name updates the same points. Changed content creates a separate version. Keep the ID for version-specific queries.

### Ask a question

```bash
curl -fsS http://127.0.0.1:8000/chat/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How did revenue change in Q2?","filters":{"filename":"report.txt","page":1},"top_k":6}'
```

An example successful response with the document ID abbreviated for display follows.

```json
{
  "route": "documents",
  "status": "verified",
  "answer": "Revenue grew 8% in Q2. [1]",
  "sources": [
    {
      "citation": 1,
      "document_id": "…",
      "filename": "report.txt",
      "page": 1,
      "chunk_index": 0,
      "text": "Revenue grew 8% in Q2. Operating costs fell 3%."
    }
  ],
  "trace": ["router:documents", "retriever:1", "generator:1", "critic:pass"],
  "context_truncated": false
}
```

### Summarize a document

```bash
curl -fsS http://127.0.0.1:8000/chat/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Summarize the quarterly results.","filters":{"filename":"report.txt"},"top_k":16}'
```

All filters are optional and combine with AND. Supported fields are `filename`, `document_id` (64 lowercase hex digits) and `page` (one-based). Chunk indices start at zero. Questions accept 1–2,000 characters and `top_k` accepts 1–16, default 6.

| Result | Meaning |
| --- | --- |
| `verified` | Supported claims with numbered source excerpts |
| `general` | Scope guidance without document retrieval |
| `no_context` | No matching chunks passed the filters or threshold |
| `unverified` | No supported draft survived review |

These are HTTP 200 chat outcomes. HTTP 401 indicates invalid authentication, 413 a size limit, 422 invalid input and 503 an unavailable dependency or invalid provider output. `GET /health` checks collection availability without spending tokens. In the demo it returns `{"status":"ok","demo_mode":true}`.

## Configuration

Environment variables override `.env`. See [.env.example](.env.example) for defaults.

| Variable | Purpose |
| --- | --- |
| `DEMO_MODE` | Defaults to `true`. Set to `false` and provide a key to enable live model calls |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | Provider credentials and API root including the version path |
| `CHAT_MODEL` | Routing, generation and grading model |
| `EMBEDDING_MODEL`, `EMBEDDING_SIZE` | Live embedding model and expected output dimension |
| `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_PATH` | Remote server connection or embedded directory |
| `COLLECTION` | Qdrant collection name |
| `MIN_SCORE` | Live semantic search threshold, default 0.25. Demo uses 0.001 followed by keyword matching |
| `MAX_UPLOAD_BYTES` | File size cap, default 5 MiB, configurable up to 20 MiB |
| `API_KEY` | Optional shared key for both POST routes, entered manually in Streamlit |
| `RAG_API_URL` | API root as seen from Streamlit, default `http://127.0.0.1:8000`. Compose overrides this value |

Use a fresh collection and re-ingest when changing the embedding model, even if the vector size matches. Startup rejects incompatible dimensions or distance metrics. Tune the score threshold with representative questions.

## Deployment considerations

- This service assumes one trusted document collection. Every authorized caller can access every document. Enable `API_KEY`, apply TLS, rate limits and access controls at the gateway, and isolate tenants before sharing it. Metadata filters do not provide authorization.
- In live mode the embedding provider receives extracted text. Chat requests include questions and, when needed, retrieved excerpts. Qdrant stores plaintext chunks in both modes. Use approved providers and configure storage access, encryption, retention and backups for your data.
- PDFs must contain extractable text. OCR and encrypted documents are unsupported. Limits include 150 PDF pages, 240,000 extracted characters and 256 chunks per upload. Use isolated workers with resource limits for untrusted PDFs. Compressed files can consume significant memory during extraction.
- The SDK uses a 30-second timeout and one retry per call. A graph invocation may make multiple calls. Set gateway timeouts and quotas accordingly. The trace contains step labels and counts, with no private model reasoning.

## Development and CI

```bash
uv sync --locked
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
```

The tests run without model credentials. They exercise the graph, temporary Qdrant storage, PDF extraction, metadata filters, persistence, citation rejection, bounded retries and automatic demo selection. Live provider calls are mocked. GitHub Actions runs the checks on Python 3.11 and 3.12. It also starts Compose without an env file and drives Streamlit through indexing, retrieval and answer verification against the running API and Qdrant.
