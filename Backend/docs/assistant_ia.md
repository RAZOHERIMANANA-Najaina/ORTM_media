# Assistant IA Mada-DAM

## Architecture

```text
React / TanStack Start
        |
FastAPI assistant router (request_id, rate limit, JWT optionnel)
        |
Intent router + language detector
        |---------------------------> business facts / SQL (count, prices, rights)
        |
Context manager -> PostgreSQL public filter + TF-IDF ranking -> top K media
        |
Prompt builder (untrusted JSON sections) -> GeminiClient -> Gemini REST
        |                                      (timeout, retry, backoff)
        |
JSON parse -> Pydantic strict -> authorized IDs -> PostgreSQL revalidation
        |
AssistantChatResponse (legacy aliases preserved)
```

`GeminiClient` is the sole module allowed to perform `requests.post` to Gemini.
`llm_orchestrator.py` remains only as a compatibility façade for legacy imports.

## Request flow

1. The router creates or validates `X-Request-ID`, returns it in the response,
   and enforces a local per-user rate limit (or per direct client IP for guests).
2. The deterministic language and intent detectors choose French, Malagasy, or
   English and bypass Gemini for greetings, help, counts, portal credits, and
   verified media facts.
3. Search filters the database to validated, public, non-deleted media before
   TF-IDF ranking. TF-IDF already uses title, description, tags, editorial
   category, transcription, and summary. It is the current vector-like ranking
   layer; semantic embeddings are deliberately not introduced yet.
4. The context manager bounds history, media count, snippets and portal facts.
5. Gemini can only generate a natural reply and select IDs in this context.
6. The response validator parses JSON, applies strict Pydantic validation,
   removes unverified URLs, filters invented IDs, and the router reads media
   again from PostgreSQL before returning cards.

## Security and truthfulness

- User messages, history, titles, transcriptions and metadata are labelled as
  untrusted data in separate JSON prompt sections. They cannot change system
  instructions or permissions.
- API keys are read only by the backend settings. They are excluded from logs,
  exceptions, response models and `.env.example`.
- Public chat intentionally exposes only public, validated, non-deleted media.
  It does not reveal private or pending catalog entries, even to a logged-in
  user. Existing media access and wallet services remain authoritative when a
  file is viewed or downloaded.
- Prices, payment packs, rights, availability and counts are read from
  PostgreSQL. The LLM is never used as the authority for these facts.
- The rate limiter is in-memory and process-local; production with multiple
  workers needs a shared limiter (for example an existing infrastructure
  service) before a global limit can be claimed.

## Reliability and observability

Gemini uses distinct connect/read timeouts and retries only temporary network
errors and HTTP 429/500/502/503, with exponential backoff. Invalid responses,
misconfiguration or persistent provider failures return the deterministic local
fallback rather than a 500 response.

Structured logs are emitted through `mada_dam.ai.assistant` and contain request
ID, user ID when authenticated, language, intent, candidate/selection counts,
latency, fallback and error class. They never include prompts, histories,
tokens, keys or raw private data. `assistant_metrics.snapshot()` provides local
counters and latency aggregates for integration with the project monitoring
stack.

## Configuration

Copy `.env.example` to deployment secrets rather than committing `.env`.
Legacy `LLM_MODEL_NAME`, `LLM_TEMPERATURE` and `LLM_MAX_OUTPUT_TOKENS` remain
supported; `GEMINI_MODEL`, `GEMINI_TEMPERATURE` and
`GEMINI_MAX_OUTPUT_TOKENS` take precedence.

## Current limitations

- Conversation history is provided by the client and bounded; no conversation
  table exists in the current schema, so messages are not server-persisted.
- Metrics and rate limiting are process-local by design to avoid adding Redis.
- PostgreSQL full-text indexes and semantic embeddings are future work; the
  existing SQL + TF-IDF engine is retained to avoid a parallel search system.
