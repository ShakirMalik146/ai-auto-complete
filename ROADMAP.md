# Personal AI Autocomplete — Roadmap

**Last updated:** 2026-12-08
**Overall:** ~65% done — repo-aware autocomplete works end to end

```
OVERALL  █████████████░░░░░░░  65%
```

---

## 1. Big picture (what is being built)

```
   YOUR EDITOR                     YOUR SERVER                  OUTSIDE
┌──────────────────┐          ┌─────────────────────┐      ┌──────────────┐
│  Devin Desktop   │  HTTP    │  FastAPI Gateway    │ HTTP │  Gemini      │
│  └ Continue ext  │ ───────▶ │  (your own code)    │ ───▶ │  flash-lite  │
│                  │ ◀─────── │                     │ ◀─── │  (free)      │
└──────────────────┘  ghost   └─────────────────────┘      └──────────────┘
                                    │
                                    │  ← BUILT (Phases 1-2)
                                    ▼
                          ┌─────────────────────┐
                          │  RAG layer          │  ← STILL TO DO (Phases 3-5)
                          │  pull context from  │
                          │  your own repos     │
                          └─────────────────────┘
```

---

## 2. Layer-by-layer progress

```
P1  Core loop (editor → gateway → model)   ████████████████████  100%  ✅ DONE
P2  Gateway reliability (cache/trim/log)   ██████████████░░░░░░   70%  🟡 mostly
P3  RAG pipeline (index + retrieve)        ████████████████░░░░   80%  🟡 tuned
P4  Quality / personalization tuning       ░░░░░░░░░░░░░░░░░░░░    0%  🔴 TODO
P5  Packaging (one-click start, docs)      ██░░░░░░░░░░░░░░░░░░   10%  🔴 TODO
```

**Weighted total:** 65%

---

## 3. Phase 1 — Core loop ✅ DONE

Everything verified:

- [x] FastAPI gateway + uv venv
- [x] `POST /v1/completion` (your own API)
- [x] `POST /v1/completions` (OpenAI-compatible; Continue calls this)
- [x] Continue extension installed inside Devin
- [x] FIM token parsing (`<fim_prefix>/<fim_suffix>/<fim_middle>`)
- [x] Gemini `gemini-3.5-flash-lite` live (~1s response)
- [x] Ghost text working in Devin
- [x] `clean_completion` (leading-space bug fixed)

**Effort spent:** ~8-10 sittings. **Remaining:** nothing.

---

## 4. Phase 2 — Gateway reliability 🟡 70%

| Item | Status |
| --- | --- |
| Context trimming (4000/1000 chars) | ✅ |
| TTL + LRU cache | ✅ |
| JSONL request logging | ✅ |
| Latency headers (`x-latency-ms`) | ✅ |
| Provider fallback (Gemini fails → mock) | ⬜ |
| Timeout / retry with backoff | ⬜ |
| 429 handling (rate limit → queue/substitute) | 🟡 (returns empty) |
| Config validation at startup | ⬜ |
| `/stats` endpoint (p50/p95 latency) | ⬜ |

**Remaining effort:** ~2-3 hours

---

## 5. Phase 3 — RAG pipeline 🔴 0% (THE REAL PROJECT)

Right now the model only sees the **open file**. With RAG it gets knowledge of **your whole repo** — that is what makes this "personal".

### 3a. Indexing (offline, once + incremental)

```
your repo
   │
   ├─▶ file walker (ignore .venv, node_modules, builds)
   │
   ├─▶ chunker (split per function/class)
   │
   ├─▶ embeddings (local model — free, offline)
   │
   └─▶ vector store (SQLite + numpy / Chroma / pgvector)
```

- [x] Repo walker + ignore rules
- [x] Chunker (Python AST → functions/classes, BM25 tokens)
- [ ] Embedding model (local: `bge-small` / `all-MiniLM`)
- [x] Index store (SQLite: files / chunks / postings)
- [ ] `POST /v1/index` endpoint (repo path → index)
- [x] Incremental re-index (only changed files)

**Effort so far:** ~5 hours. **Remaining:** ~2-3 hours (embeddings + endpoint)

### 3b. Retrieval (online, every keystroke)

- [x] Build a query from the code around the cursor
- [x] Top-K relevant chunks (BM25)
- [x] Language filter (no TypeScript in a Python prompt)
- [x] File-path / name based boost (function name + path overlap)
- [x] Duplicate chunk filter
- [x] Fit inside the token budget (1800 chars)

**Effort so far:** ~4 hours. **Remaining:** ~1 hour

### 3c. Prompt assembly

- [x] System prompt: "write code in my style"
- [x] `<repo_context>` block fed from retrieval
- [ ] Import/style hints (patterns from your repo)
- [ ] A/B comparison: RAG on vs off

**Effort so far:** ~2 hours. **Remaining:** ~2 hours

---

## 6. Phase 4 — Quality tuning 🔴 0%

- [ ] Suggestions respect the file's imports (no wrong imports)
- [ ] Boring/log duplication filter
- [ ] Multi-line vs single-line decision
- [ ] Comment / docstring generation mode
- [ ] Few-shot example of your coding style
- [ ] Latency target < 800ms
- [ ] Acceptance-rate tracking (accepted vs rejected)

**Effort:** ~3-4 hours

---

## 7. Phase 5 — Packaging 🔴 10%

- [ ] `start.ps1` — one click to start the server
- [ ] Windows autostart (starts on login)
- [ ] `README.md` — setup steps
- [ ] `.env.example`
- [ ] Tests (`pytest`) — 5-6 basic tests
- [ ] Git repo + GitHub push
- [ ] Optional: Docker

**Effort:** ~3 hours

---

## 8. Total remaining

| Phase | Work | Hours | Sittings |
| --- | --- | --- | --- |
| P2 | fallback/retry/stats | 2-3 | 1-2 |
| P3a | embeddings + index endpoint | 2-3 | 2 |
| P3b | path boost + dedupe | 2 | 1-2 |
| P3c | import hints + A/B | 2 | 1-2 |
| P4 | tuning | 3-4 | 2-3 |
| P5 | packaging | 3 | 2 |
| **Total** | | **14-17 hrs** | **~9-13 sittings** |

> One sitting = ~1.5 hours of guided work. That is **2-3 weeks** (a little daily) or **~1 week** (3-4 hours daily).

---

## 9. Milestones

```
M1  Autocomplete works                 ✅ 2026-12-07  (you are here)
M2  Gateway bulletproof                ⬜ +3 hrs
M3  Repo index built                   ⬜ +7 hrs    ← biggest jump
M4  Suggestions use RAG                ⬜ +15 hrs   ← the "personal" moment
M5  Quality + packaging done           ⬜ +21 hrs   ← portfolio-ready
```

---

## 10. What you can SKIP (scope control)

If you want it faster, drop these — the project still works:

- ❌ Docker
- ❌ Redis / Celery (SQLite + in-process cache is enough)
- ❌ pgvector (SQLite + BM25 is enough for now)
- ❌ Multi-provider routing
- ❌ Acceptance-rate dashboard
- ❌ Tests (later)

**Minimum "done" project:** P1 ✅ + P3b + P3c = **~8-11 hours**. After that you have a real repo-aware autocomplete.
