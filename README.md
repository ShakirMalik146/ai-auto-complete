# Personal AI Autocomplete Gateway

A Python/FastAPI backend that serves code completions to an editor. It parses FIM
(fill-in-the-middle) prompts, builds a searchable index of a codebase, ranks the most
relevant code with a from-scratch BM25 implementation, and injects that context into a
language model prompt.

Built to answer one question: *how does the backend behind an autocomplete product
actually work?* No pre-built RAG framework, no vector database, no agent library — the
index, the ranking, and the caching are implemented directly on SQLite.

```
Editor (Continue) ──HTTP──▶ FastAPI gateway ──HTTPS──▶ Gemini / Codestral
                            │
                            ├─ FIM parsing
                            ├─ TTL + LRU cache
                            ├─ SQLite code index (BM25)
                            └─ JSONL request log
```

---

## Demo

Same prompt and same model, the only difference is whether retrieved repo context was
injected:

![RAG off vs on](docs/demo.png)

Retrieval cost is real but small:

![benchmark](docs/bench.png)

---

## Try it in the browser

A web version lives in `spaces-demo/` (Streamlit). Two tabs: autocomplete that shows
the completion next to the exact chunks retrieved for it (RAG on/off toggle), and an
agent that answers questions about the codebase using two tools — BM25 search and a
file reader — with every tool call printed on screen. The demo indexes this project's
own source, so asking "where is BM25's idf computed?" makes it quote itself.

---

## Security

The public demo holds a model key, so it's hardened: 6 req/min per visitor plus a
shared 300/day budget, a 10-minute response cache, input caps on everything, a
sandboxed file reader (8/8 path traversal attempts blocked), a two-tool allowlist for
the agent, clean errors instead of tracebacks, and the key kept server-side. No admin
routes exist — nothing privileged sits behind any URL.

---

## What it does

- **`POST /v1/completions`** — OpenAI-compatible endpoint that the Continue extension
  calls on every pause in typing.
- **`POST /v1/index`** — walks a repository, splits Python files into function/class
  chunks, and writes an inverted index.
- **Context injection** — at completion time, the gateway builds a query from the code
  around the cursor, retrieves the top 6 chunks, and puts them in a `<repo_context>`
  block in the prompt.
- **Repo Q&A agent** — the same index powers a function-calling agent (`search_code`,
  `read_file`) that answers questions about a codebase with citations.

The result is a suggestion that follows the conventions of *your* codebase instead of
generic boilerplate:

```python
# prompt typed by the developer
@router.post("/upload")
async def upload(

# completion produced with repo context
file: UploadFile = File(...),
):

```

---

## Request lifecycle

1. **Parse** — Continue sends `<fim_prefix>…<fim_suffix>…<fim_middle>`. These are split
   back into real prefix/suffix; passing the raw string to a model produces garbage.
2. **Trim** — prefix capped at 4,000 chars, suffix at 1,000.
3. **Cache lookup** — SHA-256 of `(prefix, suffix, max_tokens, temperature)`, 120 s TTL,
   256-entry LRU.
4. **Retrieve** — build a query from the last 6 lines, run BM25 over the index filtered
   by language, apply a path/name boost, cap the result at 1,800 chars.
5. **Generate** — call the provider, clean the output, store it in the cache, append one
   JSON line to `logs/requests.jsonl`.

---

## Design decisions

| Decision | Alternative | Why |
|---|---|---|
| SQLite + hand-written BM25 | pgvector / Chroma / embeddings | Zero dependencies, no download, and ranking is measurable. Lexical recall is the known trade-off. |
| Chunk per function/class (Python AST) | Fixed line windows | Keeps units semantically whole; a 200-line file pasted into a prompt is mostly noise. |
| SHA-1 per file for incremental re-index | mtime comparison | mtime changes on checkout/copy; content hashes don't. |
| In-process TTL + LRU cache | Redis | One user, one process. A cache server would add an operational dependency for no gain. |
| Retrieval after the cache lookup | Always retrieve | Cache hits stay at ~0 ms; only misses pay the index cost. |
| `journal_mode=DELETE` | WAL | WAL produced a 1.7 GB uncheckpointed journal under a single long transaction. DELETE is self-cleaning here. |
| Commit every 200 files while indexing | One transaction per repo | Bounds memory and makes the run resumable. |

---

## Data model

Four tables in one SQLite file:

```
files     (id, path, lang, size, mtime, sha1)
chunks    (id, file_id, kind, name, start_line, end_line, text, n_tokens)
postings  (token, chunk_id, tf)          -- the inverted index
meta      (key, value)
```

`postings` is what makes retrieval O(lookups) instead of a table scan. `n_tokens` exists
so BM25 can normalise by chunk length.

**BM25 used here:**

```
score = sum idf(term) * tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl))
idf   = ln(1 + (N - df + 0.5) / (df + 0.5)),  k1 = 1.5, b = 0.75
```

followed by a bounded re-rank: `× (1 + 0.5*name_overlap + 0.25*path_overlap)`, max `2.0`.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/completion` | Simple `{prefix, suffix, language}` interface |
| `POST` | `/v1/completions` | OpenAI-compatible (what the editor calls) |
| `POST` | `/v1/index` | Index a repository folder |
| `GET` | `/v1/index/status` | Files, chunks, tokens, size, repos in the index |
| `GET` | `/health` | Provider, model, cache size, RAG state |

Every completion response carries `x-latency-ms` and `x-cache` (`hit` / `miss`) headers.

---

## Performance

`bench.py --runs 50`, Windows, one user, free-tier provider:

| Metric | p50 | p95 | max |
|---|---|---|---|
| BM25 search (k=8, 16 chunks) | 0.41 ms | 0.98 ms | 1.52 ms |
| `build_context` (query + search + budget) | 0.94 ms | 1.39 ms | 1.56 ms |
| Gateway overhead (cache miss, mock provider) | 0.81 ms | 1.20 ms | 1.28 ms |
| Gateway cache hit | 0.85 ms | 1.73 ms | 1.82 ms |
| End-to-end (real provider, n=91) | 1038 ms | 10086 ms | 17798 ms |

Cache hit rate: 47.7% over 174 logged completions (measured during development, so
inflated by repeated test prompts).

The end-to-end number is dominated by the free-tier LLM call. The backend adds under
1 ms to a ~1 s model call. The p95 tail is provider variance, not retrieval: the slowest
logged completions took 10-18 s against a 20 s timeout.

---

## What broke, and what I changed

Kept here on purpose — these were the real engineering problems.

1. **Index took 47 minutes and produced a 1.7 GB WAL.** Cause: every row written in one
   transaction. Fix: commit every 200 files; switch off WAL.
2. **`database is locked`.** Cause: a stale process holding the file while a second
   indexer ran. Fix: `busy_timeout` + a 30 s timeout, plus a lock around the endpoint.
3. **27,835 files indexed from a 6-file repo.** Cause: `.md`/`.json` were in the
   extension allowlist and a `docs/` folder was walked. Fix: code-only extensions,
   expanded ignore list, hard `MAX_FILES` stop.
4. **A Python prompt returned TypeScript.** Cause: lexical ranking is language-blind.
   Fix: filter on `files.lang` inside the SQL, and recompute idf/avgdl on the filtered
   subset.
5. **Two repos collided on `app/main.py`.** Cause: paths stored relative to root. Fix:
   prefix paths with the repository name.
6. **Gemini 400s on tool calls.** Cause: newer models attach a thought_signature that
   must be echoed back untouched. Fix: send the model's turn back as received.
7. **The model sent "abc" instead of a line number and the demo crashed.** Fix: safe
   int parsing with clamped defaults.
8. **Network errors showed raw tracebacks.** Fix: all failures return one clean
   sentence.
9. **Hugging Face began charging for Gradio Spaces (402).** Fix: moved to Streamlit
   Community Cloud; deploy script kept as a record.

---

## Limitations

- Lexical retrieval only: `login` will not find `authenticate`. Embeddings are the fix;
  unmeasured here, so not implemented.
- Single-writer SQLite: fine for one user, not for concurrency.
- Latency is provider-bound (~1.3 s on the free tier), not retrieval-bound.
- Language detection for filtering is Python-only; other languages search unfiltered.
- The cache key ignores retrieved context, so a changed index can serve a stale answer
  for up to 120 s.

---

## Tests

33 tests across the gateway, indexer and retrieval. No mocks of the code under test;
index tests run in tmp_path only.

```
python -m pytest -q
33 passed
```

---

## Run locally

```powershell
cd "W:\Documents\Default Project\ai-auto-complete\backend"
uv venv
uv pip install fastapi uvicorn httpx python-dotenv
```

`.env`:

```env
PROVIDER=gemini          # or mock, codestral
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash-lite
RAG=1
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Index a repository, then inspect retrieval:

```powershell
cd "W:\Documents\Default Project\ai-auto-complete"
.\backend\.venv\Scripts\python.exe -m rag.indexer "W:\path\to\repo"
.\backend\.venv\Scripts\python.exe -m rag.search "upload file" --lang python -k 3
```

---

## Stack

Python 3.14 · FastAPI · Streamlit · Gradio · Pydantic · httpx · SQLite · pytest · uv · Continue (editor extension)

No RAG framework, no vector database, no ORM.
