import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app import main as gw
from rag.context import build_context

PROMPT = (
    "from fastapi import APIRouter, UploadFile, File, Form\n\n"
    "router = APIRouter()\n\n\n"
    "@router.post(\"/upload\")\n"
    "async def upload_file(\n    "
)


async def run(label, context):
    raw = await gw.gemini_completion(PROMPT, "", 60, 0.2, context)
    text = gw.clean_completion(raw)
    print(f"--- {label} ---")
    print(text if text else "(empty)")
    print()


async def main():
    context = build_context(PROMPT, lang="python")
    print(f"retrieved: {len(context)} chars\n")
    await run("RAG off", "")
    await run("RAG on", context)


asyncio.run(main())