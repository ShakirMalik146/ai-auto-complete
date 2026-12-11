import asyncio
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Personal Autocomplete Gateway")

RAG_ENABLED = os.getenv("RAG", "1") != "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from rag.context import build_context
    from rag.indexer import CODE_EXTS, DEFAULT_DB as INDEX_DB, MAX_FILES, index_repo
    from rag.search import index_stats, repo_counts
except Exception:
    build_context = None
    index_repo = None
    index_stats = None
    repo_counts = None
    INDEX_DB = None
    CODE_EXTS = None
    MAX_FILES = None
    RAG_ENABLED = False

PROVIDER = os.getenv("PROVIDER", "mock").lower()
CODESTRAL_URL = "https://api.mistral.ai/v1/fim/completions"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

PREFIX_CHARS = 4000
SUFFIX_CHARS = 1000
CACHE_MAX_ITEMS = 256
CACHE_TTL_SECONDS = 120
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

_index_lock = asyncio.Lock()

class CompletionRequest(BaseModel):
    prefix: str = ""
    suffix: str = ""
    language: str = ""
    filepath: str = ""
    max_tokens: int = 128
    temperature: float = 0.2


class OpenAICompletionRequest(BaseModel):
    model: str = "gateway"
    prompt: str = ""
    suffix: str = ""
    max_tokens: int = 128
    temperature: float = 0.2
    stop: Optional[list[str]] = None


class IndexRequest(BaseModel):
    path: str
    reset: bool = False
    all_exts: bool = False
    max_files: int = 5000


def parse_fim_prompt(prompt: str, suffix: str) -> tuple[str, str]:
    prompt = prompt.split("<fim_middle>", 1)[0]
    if "<fim_suffix>" in prompt:
        before, after = prompt.split("<fim_suffix>", 1)
        return before.replace("<fim_prefix>", ""), after
    return prompt.replace("<fim_prefix>", ""), suffix


def trim_context(prefix: str, suffix: str) -> tuple[str, str]:
    return prefix[-PREFIX_CHARS:], suffix[:SUFFIX_CHARS]


def detect_language(prompt: str, language: str) -> str:
    if language:
        return language
    if any(word in prompt for word in ("def ", "import ", "class ", "self.")):
        return "python"
    return ""


def clean_completion(text: str) -> str:
    # NOTE: leading spaces matter in code, so only strip newlines here
    text = text.replace("\r\n", "\n").lstrip("\n").rstrip()
    if text.startswith("```"):
        lines = text.split("\n")[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines.pop()
        text = "\n".join(lines)

    lines = text.split("\n")
    if lines and not lines[0].strip():
        lines = lines[1:]
    return "\n".join(lines).rstrip()


_cache: "OrderedDict[str, tuple[float, str]]" = OrderedDict()


def cache_key(prefix: str, suffix: str, max_tokens: int, temperature: float) -> str:
    raw = f"{prefix}\x00{suffix}\x00{max_tokens}\x00{temperature}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cache_get(key: str) -> Optional[str]:
    entry = _cache.get(key)
    if entry is None:
        return None

    saved_at, text = entry
    if time.time() - saved_at > CACHE_TTL_SECONDS:
        del _cache[key]
        return None

    _cache.move_to_end(key)
    return text


def cache_put(key: str, text: str) -> None:
    _cache[key] = (time.time(), text)
    _cache.move_to_end(key)
    while len(_cache) > CACHE_MAX_ITEMS:
        _cache.popitem(last=False)


def log_event(event: dict) -> None:
    event["time"] = datetime.now(timezone.utc).isoformat()
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "requests.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass


def mock_completion(prefix: str, language: str) -> str:
    if detect_language(prefix, language) == "python":
        return "pass"
    return "// mock completion from my gateway"


async def post_json(url: str, payload: dict, headers: dict, timeout: float, name: str) -> httpx.Response:
    try:
        async with httpx.AsyncClient() as client:
            return await client.post(url, json=payload, headers=headers, timeout=timeout)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"{name} request failed: {e}") from e


def require_key(name: str) -> str:
    key = os.getenv(name, "")
    if not key:
        raise HTTPException(status_code=500, detail=f"{name} is not set in .env")
    return key


async def codestral_completion(prefix: str, suffix: str, max_tokens: int, temperature: float) -> str:
    api_key = require_key("CODESTRAL_API_KEY")
    payload = {
        "model": "codestral-latest",
        "prompt": prefix,
        "suffix": suffix,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    res = await post_json(
        CODESTRAL_URL, payload, {"Authorization": f"Bearer {api_key}"}, 8.0, "provider"
    )
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail=res.text)
    return res.json()["choices"][0]["message"]["content"]


def build_gemini_prompt(prefix, suffix, context=""):
    repo = f"<repo_context>\n{context}\n</repo_context>\n\n" if context else ""
    return (
        "You are a code autocomplete engine. Continue the code at the cursor.\n"
        "Rules:\n- Output ONLY the code to insert at the cursor.\n"
        "- No explanations, no markdown fences, no repeating existing code.\n"
        "- Keep it short (1-3 lines) unless more is clearly needed.\n\n"
        f"{repo}"
        f"<before_cursor>\n{prefix}\n</before_cursor>\n"
        f"<after_cursor>\n{suffix}\n</after_cursor>\n\n"
        "Code to insert at the cursor:"
    )

async def gemini_completion(prefix: str, suffix: str, max_tokens: int, temperature: float, context: str = "") -> str:
    api_key = require_key("GEMINI_API_KEY")

    config = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
        "stopSequences": ["</after_cursor>", "\n\n\n", "```"],
    }
    if GEMINI_MODEL.startswith("gemini-2.5"):
        config["thinkingConfig"] = {"thinkingBudget": 0}

    payload = {
        "contents": [{"role": "user", "parts": [{"text": build_gemini_prompt(prefix, suffix, context)}]}],
        "generationConfig": config,
    }
    res = await post_json(GEMINI_URL, payload, {"x-goog-api-key": api_key}, 20.0, "gemini")

    if res.status_code == 429:
        return ""
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail=f"gemini error {res.status_code}: {res.text[:300]}")

    candidates = res.json().get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts)


async def make_completion(prefix: str, suffix: str, language: str, max_tokens: int, temperature: float, context: str = "") -> str:
    if PROVIDER == "mock":
        return mock_completion(prefix, language)
    if PROVIDER == "codestral":
        return await codestral_completion(prefix, suffix, max_tokens, temperature)
    if PROVIDER == "gemini":
        return await gemini_completion(prefix, suffix, max_tokens, temperature, context)
    raise HTTPException(status_code=500, detail=f"Unknown PROVIDER: {PROVIDER}")


async def retrieve(prefix: str, language: str = "") -> str:
    if not RAG_ENABLED or build_context is None:
        return ""
    lang = detect_language(prefix, language) or None
    return await asyncio.to_thread(build_context, prefix, "", None, 6, lang)


async def gateway_completion(
    prefix: str,
    suffix: str,
    language: str,
    max_tokens: int,
    temperature: float,
    route: str,
) -> tuple[str, bool, int]:
    prefix, suffix = parse_fim_prompt(prefix, suffix)
    prefix, suffix = trim_context(prefix, suffix)

    key = cache_key(prefix, suffix, max_tokens, temperature)
    start = time.perf_counter()
    info = {
        "route": route,
        "provider": PROVIDER,
        "prefix_chars": len(prefix),
        "suffix_chars": len(suffix),
    }

    text = cache_get(key)
    if text is not None:
        ms = int((time.perf_counter() - start) * 1000)
        log_event({**info, "cached": True, "latency_ms": ms})
        return text, True, ms

    context = await retrieve(prefix, language)
    raw = await make_completion(prefix, suffix, language, max_tokens, temperature, context)
    text = clean_completion(raw)
    ms = int((time.perf_counter() - start) * 1000)
    cache_put(key, text)
    log_event({
        **info,
        "cached": False,
        "latency_ms": ms,
        "rag_chars": len(context),
        "prompt_preview": prefix[-120:],
        "completion": text[:120],
    })
    return text, False, ms


def set_timing_headers(response: Response, latency: int, cached: bool) -> None:
    response.headers["x-latency-ms"] = str(latency)
    response.headers["x-cache"] = "hit" if cached else "miss"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "provider": PROVIDER,
        "model": GEMINI_MODEL,
        "cache_items": len(_cache),
        "rag": RAG_ENABLED,
    }


@app.get("/v1/index/status")
def index_status():
    if index_stats is None or INDEX_DB is None:
        raise HTTPException(status_code=503, detail="rag module not available")
    if not INDEX_DB.exists():
        return {"ready": False, "db": str(INDEX_DB), "repos": []}

    info = index_stats(INDEX_DB)
    return {
        "ready": True,
        "db": str(INDEX_DB),
        "size_kb": round(INDEX_DB.stat().st_size / 1024, 1),
        "files": info["files"],
        "chunks": info["chunks"],
        "tokens": info["tokens"],
        "indexed_at": info.get("indexed_at"),
        "repos": repo_counts(INDEX_DB),
    }


@app.post("/v1/index")
async def build_index(body: IndexRequest):
    if index_repo is None or INDEX_DB is None:
        raise HTTPException(status_code=503, detail="rag module not available")

    root = Path(body.path).expanduser()
    if not root.is_dir():
        raise HTTPException(status_code=400, detail=f"not a folder: {root}")
    if _index_lock.locked():
        raise HTTPException(status_code=409, detail="indexing already running")

    async with _index_lock:
        if body.reset and INDEX_DB.exists():
            INDEX_DB.unlink()
        stats = await asyncio.to_thread(
            index_repo,
            root,
            INDEX_DB,
            None if body.all_exts else CODE_EXTS,
            body.max_files,
        )

    return {"repo": root.name, "db": str(INDEX_DB), **stats}


@app.post("/v1/completion")
async def completion(body: CompletionRequest, response: Response):
    text, cached, latency = await gateway_completion(
        body.prefix, body.suffix, body.language, body.max_tokens, body.temperature, "/v1/completion"
    )
    set_timing_headers(response, latency, cached)
    return {"completion": text, "cached": cached, "latency_ms": latency}


@app.post("/v1/completions")
async def completions(body: OpenAICompletionRequest, response: Response):
    text, cached, latency = await gateway_completion(
        body.prompt, body.suffix, "", body.max_tokens, body.temperature, "/v1/completions"
    )
    set_timing_headers(response, latency, cached)
    return {
        "id": "cmpl-local",
        "object": "text_completion",
        "created": int(time.time()),
        "model": body.model,
        "choices": [{"text": text, "index": 0, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
