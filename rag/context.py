import re
from contextlib import closing
from pathlib import Path

from .indexer import DEFAULT_DB
from .search import open_db, search

MAX_CHARS = 1800
MIN_SCORE = 1.0
TAIL_LINES = 6
MAX_WORDS = 14


def build_query(prefix, filepath=""):
    tail = "\n".join(prefix.strip().splitlines()[-TAIL_LINES:])
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", tail)
    if filepath:
        words += re.findall(r"[A-Za-z_]{3,}", Path(filepath).stem)
    return " ".join(dict.fromkeys(words[-MAX_WORDS:]))


def build_context(prefix, filepath="", db_path=None, k=6, lang=None):
    db = Path(db_path or DEFAULT_DB)
    if not db.exists():
        return ""

    query = build_query(prefix, filepath)
    if not query:
        return ""

    try:
        with closing(open_db(db)) as conn:
            hits = search(conn, query, k=k, lang=lang)
    except Exception:
        return ""

    blocks = []
    used = 0
    for hit in hits:
        if hit.score < MIN_SCORE:
            continue
        block = f"{hit.path}:{hit.start_line}-{hit.end_line}\n{hit.text}"
        if used + len(block) > MAX_CHARS:
            continue
        blocks.append(block)
        used += len(block)

    return "\n\n".join(blocks)
