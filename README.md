# Personal AI Autocomplete Gateway

A FastAPI backend that gives code completions to my editor. It reads FIM
(fill-in-the-middle) prompts, keeps a searchable index of my codebases, and feeds the
most relevant code to Gemini so suggestions match my project's own style.

The index, the search ranking and the caching are written by hand on top of SQLite.
No RAG framework, no vector database, no agent library.

```
Editor (Continue) ──HTTP──▶ FastAPI gateway ──HTTPS──▶ Gemini
                            │
                            ├─ FIM parsing
                            ├─ TTL + LRU cache
                            ├─ SQLite code index (BM25)
                            └─ JSONL request log
```

---

## Demo

Same prompt, same model. The only difference is whether retrieved repo context was
injected:

![RAG off vs on](docs/demo.png)

Retrieval is fast:

![benchmark](docs/bench.png)

---

## Try it in the browser

There's a web version in `spaces-demo/` (Streamlit) with two tabs. The first is the
autocomplete: type code, hit Complete, and see the completion next to the exact chunks
it was retrieved from — there's a toggle to switch retrieval off and watch the answer
turn generic. The second tab is a small agent that answers questions about a codebase
using two tools (BM25 search and a file reader), and prints every tool call it makes.
The demo indexes this project's own source, so asking "where is BM25's idf computed?"
makes it quote itself.

---

## What it does

- `POST /v1/completions` — the OpenAI-style endpoint my editor calls
- `POST /v1/index` — walks a repo, splits Python files into function/class chunks,
  and writes the index
- At completion time it builds a query from the lines around the cursor, pulls the top
  6 chunks, and puts them in a `<repo_context>` block in the prompt
- The same index also powers a function-calling agent (`search_code`, `read_file`)
  that answers questions about a codebase with file and line citations

Example of what comes back when retrieval is on:

```python
# typed by me
@router.post("/upload")
async def upload(

# completed by the model, using my repo's style
file: UploadFile = File(...),
):
```

---

## How a request flows

1. Continue sends `<fim_prefix>…<fim_suffix>…<fim_middle>` — these get split back into
   a real prefix and suffix
2. Prefix is capped at 4,000 chars, suffix at 1,000
3. Cache lookup: SHA-256 of the inputs, 120 s TTL, 256-entry LRU
4. On a miss: build a query from the last few lines, run BM25, boost by name and path
   matches, cap the result at 1,800 chars
5. Call the model, clean the output, cache it, log one JSON line

---

## Design choices

| Choice | Instead of | Reason |
|---|---|---|
| SQLite + BM25 written by hand | pgvector, embeddings | no dependencies, and I can measure and tune the ranking myself |
| One chunk per function/class (AST) | fixed line windows | chunks stay semantically whole |
| SHA-1 per file for re-indexing | mtime | mtimes change on checkout; content hashes don't |
| In-process TTL + LRU cache | Redis | one user, one process |
| `journal_mode=DELETE` | WAL | WAL grew to 1.7 GB under my first long transaction; DELETE cleans itself |
| Commit every 200 files while indexing | one big transaction | bounded memory, resumable runs |

---

## Data model

Four tables in one SQLite file:

```
files     (id, path, lang, size, mtime, sha1)
chunks    (id, file_id, kind, name, start_line, end_line, text, n_tokens)
postings  (token, chunk_id, tf)          -- the inverted index
meta      (key, value)
```

BM25 with k1 = 1.5, b = 0.75, then a bounded re-rank
(`× (1 + 0.5·name_overlap + 0.25·path_overlap)`, max 2.0).

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/completion` | simple `{prefix, suffix, language}` |
| `POST` | `/v1/completions` | OpenAI-compatible (what the editor calls) |
| `POST` | `/v1/index` | index a repository folder |
| `GET` | `/v1/index/status` | files, chunks, tokens, repos |
| `GET` | `/health` | provider, model, cache size, RAG state |

Every completion carries `x-latency-ms` and `x-cache` (`hit` / `miss`) headers.

---

## Speed

Measured with `bench.py --runs 50`, on my machine, free-tier provider:

| Metric | p50 | p95 |
|---|---|---|
| BM25 search (k=8) | 0.41 ms | 0.98 ms |
| build_context (query + search + budget) | 0.94 ms | 1.39 ms |
| gateway overhead (cache miss, mock provider) | 0.81 ms | 1.20 ms |
| end-to-end (real provider, n=91) | 1038 ms | 10086 ms |

The backend adds under 1 ms to a ~1 s model call. The p95 tail is the free-tier
provider being slow, not retrieval.

---

## Things that broke

1. **Indexing took 47 minutes and grew a 1.7 GB WAL** — every row was written in one
   transaction. Fixed by committing every 200 files and dropping WAL.
2. **`database is locked`** — a stale process held the file while a second indexer
   ran. Fixed with a busy timeout and a lock around the endpoint.
3. **27,835 files indexed from a 6-file repo** — `.md` and `.json` were in the
   extension allowlist. Fixed with a code-only allowlist and a hard file cap.
4. **A Python prompt returned TypeScript** — BM25 doesn't know languages. Fixed by
   filtering on `files.lang` inside the SQL.
5. **Two repos collided on `app/main.py`** — paths were stored relative to each root.
   Fixed by prefixing every path with the repo name.
6. **Gemini 400s on tool calls** — newer models attach a thought_signature that must
   be echoed back untouched. Fixed by sending the model's turn back as received.
7. **The model sent `"abc"` instead of a line number and the demo crashed** — tool
   arguments now go through a safe parser with clamped defaults.
8. **Network errors showed raw tracebacks** — all failures now return one clean
   sentence.
9. **Hugging Face started charging for Gradio Spaces (402)** — the demo moved to
   Streamlit Community Cloud instead.

---

## Limitations

- BM25 is lexical: `login` won't find `authenticate`. Embeddings would fix that, but I
  haven't measured them on my data, so I left them out.
- Single-writer SQLite: fine for one user, not for concurrency.
- End-to-end latency is provider-bound, not retrieval-bound.
- The public demo's rate-limit counters are in memory, so a restart resets them.

---

## Security

The public demo holds a model key, so it's hardened: 6 requests a minute per visitor,
a shared daily budget, a 10-minute response cache, input caps on everything, a
sandboxed file reader (8/8 path traversal attempts blocked), a two-tool allowlist for
the agent, clean errors instead of tracebacks, and the key kept server-side. There's
no admin panel — nothing privileged sits behind any URL.

---

## Tests

33 tests across the gateway, the indexer and retrieval. They don't mock the code
they're testing; index tests run in throwaway `tmp_path` folders only.

```
python -m pytest -q
33 passed
```

---

## Run it

```powershell
cd backend
uv venv
uv pip install fastapi uvicorn httpx python-dotenv
```

Put your key in `backend\.env`:

```env
PROVIDER=gemini
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash-lite
RAG=1
```

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Index a repo and try retrieval:

```powershell
backend\.venv\Scripts\python.exe -m rag.indexer "W:\path\to\repo"
backend\.venv\Scripts\python.exe -m rag.search "upload file" --lang python -k 3
```

---

## Stack

Python 3.14 · FastAPI · Streamlit · Gradio · Pydantic · httpx · SQLite · pytest · uv ·
Continue (editor extension)
