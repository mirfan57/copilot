# IRIS Co-Pilot — Claude Code Context

IRIS Co-Pilot is a production-ready AI-powered financial document intelligence platform: upload DOCX/PDF financial reports, ask questions, get LLM-synthesized answers backed by semantic search over embedded document chunks.

## Read Context Files In This Order

1. [ARCHITECTURE.md](.claude-context/ARCHITECTURE.md) — System design and data flow first
2. [CORE_MODULES.md](.claude-context/CORE_MODULES.md) — What each service does
3. [KEY_PATTERNS.md](.claude-context/KEY_PATTERNS.md) — Recurring idioms and gotchas
4. [FILE_INDEX.md](.claude-context/FILE_INDEX.md) — Where to go for any given task
5. [DEPENDENCIES.md](.claude-context/DEPENDENCIES.md) — External libraries and why each exists
6. [CONFIG.md](.claude-context/CONFIG.md) — All configurable settings and env vars
7. [INSIGHTS.md](.claude-context/INSIGHTS.md) — Edge cases, surprises, performance notes
8. [QUICK_START.md](.claude-context/QUICK_START.md) — Common tasks and how to approach them

## Directory Structure

```
iris_copilot/
├── app/                    # Main FastAPI application
│   ├── main.py             # Entry point: routers, middleware, lifespan
│   ├── core/               # Auth, config, rate limiting, DI container
│   ├── routers/            # HTTP handlers (4 routes)
│   ├── services/           # All business logic (15+ services)
│   └── utils/              # Pydantic models, logging, exceptions
├── inference-server/       # Separate ML service (embeddings + reranking)
│   └── app/main.py
├── docker-compose.yml      # 3 containers: inference, app, nginx
├── Dockerfile
├── nginx.conf
├── requirements.txt
└── .env                    # All secrets and configuration
```

## Key Constraints

- **Never import ML models directly in the main app** — all embedding/reranking goes through the inference server HTTP API at `ML_MODELS_SERVICE_URL`.
- **Authentication is mandatory** — every request requires `X-API-Key` header matching `iris-sk-{24chars}` format.
- **Two storage paths per document** — Qdrant (vectors) AND `processed_docs/{doc_id}/` (raw JSON). Both must stay in sync.
- **MongoDB stores conversation history** — every query reads prior turns; context is pruned at 128k tokens.
- **Multi-tenant scoping** — with `X-User-Id` header: collections are `iris_doc_{user_id}`; without: `iris_doc_{document_id}`. Never mix scopes.
- **Docker networking** — services reference each other by container name (`inference-server`, `qdrant`, `mongodb`), not localhost.
- **LLM provider switching** — per-request headers `x-azure-key` + `x-azure-endpoint` override `.env` defaults; OpenRouter is the fallback provider.

## Important Patterns

- All services injected via `app/core/dependencies.py` — never instantiate services directly in routers.
- Async throughout — every DB call, HTTP call, and file I/O uses `async/await`.
- `processed_docs/{document_id}/` contains: `contents/` (text chunks JSON), `tables/` (extracted table JSON), `metadata/` (TOC + document info).
- The LLM uses function calling with three tools: `combined_search`, `calculate`, `use_toc`. The chatbot loops up to 5 times until the model stops calling functions.
