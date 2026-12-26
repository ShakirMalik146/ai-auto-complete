import json
import os
import sys
import time
from contextlib import closing
from pathlib import Path

import gradio as gr
import httpx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rag.context import build_context
from rag.indexer import index_repo
from rag.search import index_stats, open_db, search

DB = ROOT / "rag" / "index.sqlite3"
DEMO_REPO = ROOT / "demo_repo"
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_KEY = os.getenv("GEMINI_API_KEY", "")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

DEFAULT_PREFIX = (
    "from fastapi import APIRouter, UploadFile, File, Form\n\n"
    "router = APIRouter()\n\n\n"
    '@router.post("/upload")\n'
    "async def upload_file(\n    "
)


def ensure_index():
    if not DB.exists():
        index_repo(DEMO_REPO, DB)
        return
    if not index_stats(DB)["chunks"]:
        index_repo(DEMO_REPO, DB)


def clean(text):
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


def call_gemini(payload):
    res = httpx.post(URL, json=payload, headers={"x-goog-api-key": API_KEY}, timeout=30)
    if res.status_code != 200:
        raise RuntimeError(f"gemini error {res.status_code}: {res.text[:200]}")
    return res.json()


def gemini_text(payload):
    data = call_gemini(payload)
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts)


def completion_prompt(prefix, suffix, context):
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


def run_autocomplete(prefix, suffix, language, rag_on):
    started = time.perf_counter()
    language = language or ""
    context = build_context(prefix, lang=language or None) if rag_on else ""
    if API_KEY:
        try:
            raw = gemini_text({
                "contents": [
                    {"role": "user", "parts": [{"text": completion_prompt(prefix, suffix, context)}]}
                ],
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": 128,
                    "stopSequences": ["</after_cursor>", "\n\n\n", "```"],
                },
            })
            text = clean(raw) if raw else "(no completion)"
        except RuntimeError as e:
            text = str(e)
    else:
        text = "pass" if language == "python" else "// mock mode"
    ms = int((time.perf_counter() - started) * 1000)
    return text, context or "(no context retrieved)", ms


def tool_search(args):
    with closing(open_db(DB)) as conn:
        hits = search(conn, args.get("query", ""), k=5)
    return {
        "results": [
            {
                "path": hit.path,
                "lines": f"{hit.start_line}-{hit.end_line}",
                "symbol": hit.name or hit.kind,
                "text": hit.text,
            }
            for hit in hits
        ]
    }


def to_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def tool_read(args):
    rel = args.get("path", "").strip()
    if rel.startswith(DEMO_REPO.name + "/"):
        rel = rel[len(DEMO_REPO.name) + 1:]
    root = DEMO_REPO.resolve()
    path = (root / rel).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        return {"error": "path outside the indexed repo"}
    if not path.is_file():
        return {"error": f"file not found: {rel}"}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, to_int(args.get("start_line"), 1))
    end = to_int(args.get("end_line"), start + 80)
    end = max(start, min(len(lines), end))
    if end - start > MAX_LINES:
        end = start + MAX_LINES
    return {"path": rel, "lines": "\n".join(lines[start - 1:end])}


TOOLS_IMPL = {"search_code": tool_search, "read_file": tool_read}

TOOLS_DECL = [{
    "functionDeclarations": [
        {
            "name": "search_code",
            "description": (
                "Search the indexed Python codebase with BM25. Returns ranked chunks"
                " with path, line range and code text."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {"query": {"type": "STRING"}},
                "required": ["query"],
            },
        },
        {
            "name": "read_file",
            "description": "Read a line range from a file in the indexed codebase.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "path": {"type": "STRING"},
                    "start_line": {"type": "INTEGER"},
                    "end_line": {"type": "INTEGER"},
                },
                "required": ["path"],
            },
        },
    ]
}]

AGENT_SYSTEM = (
    "You answer questions about a small Python codebase (a FastAPI gateway with a BM25"
    " code index). Use search_code to find relevant code and read_file to inspect it."
    " Answer concisely and cite file paths with line numbers."
)


def run_agent(question):
    trace = []
    if not API_KEY:
        hits = tool_search({"query": question})["results"]
        lines = [f"- `{h['path']}:{h['lines']}`" for h in hits]
        text = "mock mode: raw BM25 hits, set GEMINI_API_KEY for the real agent\n\n" + "\n".join(lines)
        return text, "\n".join(trace)
    contents = [{"role": "user", "parts": [{"text": f"{AGENT_SYSTEM}\n\nQuestion: {question}"}]}]
    try:
        for step in range(4):
            data = call_gemini({
                "contents": contents,
                "tools": TOOLS_DECL,
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
            })
            candidates = data.get("candidates") or []
            if not candidates:
                return "(no answer)", "\n".join(trace)
            parts = candidates[0].get("content", {}).get("parts") or []
            call = next((p["functionCall"] for p in parts if "functionCall" in p), None)
            if call is None:
                answer = "".join(p.get("text", "") for p in parts)
                return (answer or "(empty answer)"), "\n".join(trace)
            name = call["name"]
            args = call.get("args", {})
            result = TOOLS_IMPL.get(name, lambda a: {"error": "unknown tool"})(args)
            trace.append(f"step {step + 1}: {name}({json.dumps(args)})")
            contents.append(candidates[0]["content"])
            contents.append({"role": "user", "parts": [
                {"functionResponse": {"name": name, "response": result}}
            ]})
        return "Stopped after 4 tool calls.", "\n".join(trace)
    except RuntimeError as e:
        return str(e), "\n".join(trace)


def build_ui():
    with gr.Blocks(title="Repo-Aware Code Assistant") as demo:
        gr.Markdown(
            "# Repo-Aware Code Assistant\n"
            "An agent grounded in its own source code: the indexed repo you are querying"
            " is this project's own gateway and BM25 index."
        )
        with gr.Tab("Autocomplete"):
            prefix = gr.Textbox(label="Code before the cursor", lines=6, value=DEFAULT_PREFIX)
            suffix = gr.Textbox(label="Code after the cursor", lines=2, value="")
            language = gr.Dropdown(choices=["", "python"], value="python", label="Language")
            rag_on = gr.Checkbox(value=True, label="Inject retrieved repo context")
            go = gr.Button("Complete", variant="primary")
            completion = gr.Textbox(label="Completion", lines=6)
            context = gr.Textbox(label="Retrieved context", lines=10)
            latency = gr.Number(label="Latency (ms)")
            go.click(run_autocomplete, [prefix, suffix, language, rag_on],
                     [completion, context, latency])
        with gr.Tab("Ask your repo"):
            question = gr.Textbox(label="Question about the codebase", lines=2,
                                  value="where is the bm25 idf computed?")
            ask = gr.Button("Ask", variant="primary")
            answer = gr.Markdown()
            trace = gr.Textbox(label="Agent tool trace", lines=4)
            ask.click(run_agent, [question], [answer, trace])
    return demo


ensure_index()
demo = build_ui()

if __name__ == "__main__":
    demo.launch()
