import argparse
import asyncio
import json
import sys
import time
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from rag.context import build_context
from rag.indexer import DEFAULT_DB
from rag.search import open_db, search

PROMPTS = [
    "def upload_file(file):\n    return ",
    "from fastapi import APIRouter\n\nrouter = APIRouter()\n\n\n@router.get(\"/posts\")\nasync def list_posts(\n    ",
    "class Post(Base):\n    __tablename__ = ",
    "async def get_feed(session, user):\n    result = await session.execute(",
    "def login_user(email, password):\n    return ",
    "password = hashlib.sha256(",
]


def pct(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round(p / 100 * (len(ordered) - 1)))
    return ordered[min(max(idx, 0), len(ordered) - 1)]


def timed(fn, runs):
    times = []
    for i in range(runs):
        start = time.perf_counter()
        fn(i)
        times.append((time.perf_counter() - start) * 1000)
    return times


def bench_search(db, runs):
    if not db.exists():
        return None
    queries = [PROMPTS[i % len(PROMPTS)] for i in range(runs)]
    with closing(open_db(db)) as conn:
        return timed(lambda i: search(conn, queries[i], k=8), runs)


def bench_context(db, runs):
    if not db.exists():
        return None
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(runs)]
    return timed(lambda i: build_context(prompts[i], db_path=db), runs)


def bench_gateway(runs):
    from app import main as gw

    gw.PROVIDER = "mock"
    gw.RAG_ENABLED = False
    gw.log_event = lambda event: None
    gw._cache.clear()

    def miss(i):
        prefix = f"def bench_{i}(a, b):\n    return a + b\n"
        asyncio.run(gw.gateway_completion(prefix, "", "python", 32, 0.2, "/bench"))

    def hit(i):
        asyncio.run(gw.gateway_completion("def hit():\n    pass\n", "", "python", 32, 0.2, "/bench"))

    hit(0)
    return timed(miss, runs), timed(hit, runs)


def read_log(path):
    entries = []
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def bench_log(path):
    entries = read_log(path)
    text = [e for e in entries if e.get("route") == "/v1/completions"]
    if not text:
        return None, 0, 0
    live = [e["latency_ms"] for e in text if e.get("cached") is False and "latency_ms" in e]
    cached = sum(1 for e in text if e.get("cached") is True)
    rate = cached / len(text) * 100
    return live, len(text), rate


def row(name, times, note=""):
    if not times:
        print(f"{name:<34} no data")
        return
    print(
        f"{name:<34} n={len(times):<4} p50={pct(times, 50):8.2f}ms"
        f"  p95={pct(times, 95):8.2f}ms  max={max(times):8.2f}ms  {note}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure retrieval and gateway latency")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--log", default=str(ROOT / "backend" / "logs" / "requests.jsonl"))
    args = parser.parse_args(argv)

    db = Path(args.db)
    print(f"runs={args.runs}  db={db}")
    print()

    rows = [
        ("search (bm25, k=8)", bench_search(db, args.runs)),
        ("build_context (budgeted)", bench_context(db, args.runs)),
    ]
    cold, warm = bench_gateway(args.runs)
    rows.append(("gateway (cache miss, mock llm)", cold))
    rows.append(("gateway (cache hit)", warm))
    live, total, rate = bench_log(Path(args.log))
    rows.append(("end-to-end (real log, provider)", live))

    for name, times in rows:
        row(name, times)

    print()
    if total:
        print(f"log: {total} completions, cache hit rate {rate:.1f}%")
    else:
        print("log: no /v1/completions entries yet")


if __name__ == "__main__":
    main()