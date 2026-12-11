import argparse
import ast
import hashlib
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

IGNORE_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "__pycache__",
    "node_modules", "site-packages", "dist", "build", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".idea", ".vscode", ".next", "target",
    "obj", ".gradle", "coverage", "htmlcov", ".tox", "logs",
    "docs", "doc", "vendor", "third_party", "out", "tmp", "assets",
}

CODE_EXTS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".kt",
    ".cs", ".cpp", ".cc", ".c", ".h", ".hpp", ".rb", ".php", ".swift",
}

EXT_LANG = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".go": "go", ".rs": "rust",
    ".java": "java", ".kt": "kotlin", ".cs": "csharp", ".cpp": "cpp",
    ".cc": "cpp", ".c": "c", ".h": "c", ".hpp": "cpp", ".rb": "ruby",
    ".php": "php", ".swift": "swift", ".sql": "sql", ".sh": "shell",
    ".ps1": "powershell", ".md": "markdown", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".json": "json",
}

MAX_FILE_BYTES = 512 * 1024
MAX_CHUNK_CHARS = 4000
MIN_CHUNK_CHARS = 20
TEXT_MAX_LINES = 60
MAX_FILES = 5000

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "of", "to", "in",
    "on", "for", "and", "or", "if", "else", "return", "not", "with", "as",
    "at", "by", "from", "this", "that", "it", "we", "you", "i", "def",
    "self", "none", "true", "false", "import", "class", "pass",
}

DEFAULT_DB = Path(__file__).resolve().parent / "index.sqlite3"

WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CAMEL_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z]+|[a-z]+")


def tokenize(text):
    out = []
    for word in WORD_RE.findall(text):
        for part in word.split("_"):
            if not part:
                continue
            for piece in CAMEL_RE.findall(part) or [part]:
                piece = piece.lower()
                if len(piece) >= 2 and piece not in STOPWORDS:
                    out.append(piece)
    return out


@dataclass(slots=True)
class Chunk:
    kind: str
    name: str
    start_line: int
    end_line: int
    text: str


def trim(text):
    if len(text) <= MAX_CHUNK_CHARS:
        return text
    return text[:MAX_CHUNK_CHARS]


def chunk_python(source):
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_text(source)

    chunks = []
    covered = [False] * len(lines)

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
        end = node.end_lineno or node.lineno
        body = "\n".join(lines[start:end]).rstrip()
        if len(body) >= MIN_CHUNK_CHARS:
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            chunks.append(Chunk(kind, node.name, start + 1, end, trim(body)))
        for i in range(start, min(end, len(lines))):
            covered[i] = True

    rest = [(i, line) for i, line in enumerate(lines) if not covered[i] and line.strip()]
    if rest:
        body = "\n".join(line for _, line in rest).rstrip()
        if len(body) >= MIN_CHUNK_CHARS:
            first, last = rest[0][0] + 1, rest[-1][0] + 1
            chunks.append(Chunk("module", "", first, last, trim(body)))

    return chunks or chunk_text(source)


def chunk_text(source):
    lines = source.splitlines()
    chunks = []
    start = None
    count = 0

    for i, line in enumerate(lines):
        if start is None and line.strip():
            start = i
        if start is None:
            continue
        count += 1
        if (line.strip() == "" and count >= 8) or count >= TEXT_MAX_LINES or i == len(lines) - 1:
            body = "\n".join(lines[start:i + 1]).rstrip()
            if len(body) >= MIN_CHUNK_CHARS:
                chunks.append(Chunk("block", "", start + 1, i + 1, trim(body)))
            start = None
            count = 0

    return chunks


def chunk_for(path, source):
    if path.suffix.lower() == ".py":
        return chunk_python(source)
    return chunk_text(source)


SCHEMA = """
create table if not exists meta (
    key   text primary key,
    value text
);
create table if not exists files (
    id    integer primary key,
    path  text unique not null,
    lang  text,
    size  integer,
    mtime real,
    sha1  text
);
create table if not exists chunks (
    id         integer primary key,
    file_id    integer not null references files(id) on delete cascade,
    kind       text,
    name       text,
    start_line integer,
    end_line   integer,
    text       text not null,
    n_tokens   integer
);
create table if not exists postings (
    token    text not null,
    chunk_id integer not null references chunks(id) on delete cascade,
    tf       integer not null,
    primary key (token, chunk_id)
);
create index if not exists idx_postings_token on postings(token);
create index if not exists idx_chunks_file on chunks(file_id);
"""


def open_db(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("pragma busy_timeout = 30000")
    conn.execute("pragma journal_mode = delete")
    conn.execute("pragma foreign_keys = on")
    conn.executescript(SCHEMA)
    return conn


def drop_file(conn, file_id):
    conn.execute(
        "delete from postings where chunk_id in"
        " (select id from chunks where file_id = ?)",
        (file_id,),
    )
    conn.execute("delete from chunks where file_id = ?", (file_id,))
    conn.execute("delete from files where id = ?", (file_id,))


def add_chunks(conn, file_id, chunks):
    added = 0
    for chunk in chunks:
        tokens = tokenize(chunk.text)
        if not tokens:
            continue
        cur = conn.execute(
            "insert into chunks"
            " (file_id, kind, name, start_line, end_line, text, n_tokens)"
            " values (?, ?, ?, ?, ?, ?, ?)",
            (file_id, chunk.kind, chunk.name, chunk.start_line, chunk.end_line,
             chunk.text, len(tokens)),
        )
        conn.executemany(
            "insert or replace into postings (token, chunk_id, tf) values (?, ?, ?)",
            [(token, cur.lastrowid, tf) for token, tf in Counter(tokens).items()],
        )
        added += 1
    return added


def walk_files(root, allowed=None):
    allowed = allowed or CODE_EXTS
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in IGNORE_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            path = Path(dirpath) / name
            suffix = path.suffix.lower()
            if suffix not in allowed:
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            yield path, EXT_LANG.get(suffix, suffix.lstrip("."))


def index_repo(root, db_path=DEFAULT_DB, allowed=None, max_files=MAX_FILES):
    root = Path(root).resolve()
    prefix = root.name + "/"
    started = time.perf_counter()
    conn = open_db(db_path)
    stats = {"seen": 0, "indexed": 0, "skipped": 0, "chunks": 0, "errors": 0}
    live = set()
    gone = []

    try:
        known = {
            row[0]: (row[1], row[2], row[3], row[4])
            for row in conn.execute("select path, id, mtime, size, sha1 from files")
            if row[0].startswith(prefix)
        }

        for path, lang in walk_files(root, allowed):
            stats["seen"] += 1
            if stats["seen"] > max_files:
                print(f"stopping at {max_files} files, narrow the folder")
                break

            rel = prefix + path.relative_to(root).as_posix()
            live.add(rel)
            try:
                info = path.stat()
                raw = path.read_bytes()
            except OSError:
                stats["errors"] += 1
                continue

            digest = hashlib.sha1(raw).hexdigest()
            old = known.get(rel)
            if old and old[2] == info.st_size and old[3] == digest:
                stats["skipped"] += 1
                continue

            if old:
                drop_file(conn, old[0])
            cur = conn.execute(
                "insert into files (path, lang, size, mtime, sha1) values (?, ?, ?, ?, ?)",
                (rel, lang, info.st_size, info.st_mtime, digest),
            )
            source = raw.decode("utf-8", "replace")
            stats["chunks"] += add_chunks(conn, cur.lastrowid, chunk_for(path, source))
            stats["indexed"] += 1

            if stats["indexed"] % 200 == 0:
                conn.commit()
                print(f"  {stats['indexed']} files, {stats['chunks']} chunks")

        gone = [rel for rel in known if rel not in live]
        for rel in gone:
            drop_file(conn, known[rel][0])

        conn.execute(
            "insert or replace into meta (key, value) values ('root', ?)", (str(root),)
        )
        conn.execute(
            "insert or replace into meta (key, value) values ('indexed_at', ?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"),),
        )
        conn.commit()
    finally:
        conn.close()

    stats["removed"] = len(gone)
    stats["seconds"] = round(time.perf_counter() - started, 2)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description="Turn a repo into a searchable index")
    parser.add_argument("repo", help="folder path, e.g. W:\\OmniRoute")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--max-files", type=int, default=MAX_FILES)
    parser.add_argument("--all-exts", action="store_true",
                        help="also index .md/.json/.yaml")
    parser.add_argument("--reset", action="store_true", help="delete the index first")
    args = parser.parse_args(argv)

    root = Path(args.repo).expanduser()
    if not root.is_dir():
        sys.exit(f"folder not found: {root}")

    db = Path(args.db)
    if args.reset and db.exists():
        db.unlink()
        print(f"deleted old index: {db}")

    stats = index_repo(
        root,
        db,
        allowed=None if args.all_exts else CODE_EXTS,
        max_files=args.max_files,
    )

    print(f"root     : {root.resolve()}")
    print(f"db       : {db.resolve()}")
    print(f"seen     : {stats['seen']} files")
    print(f"indexed  : {stats['indexed']} files")
    print(f"skipped  : {stats['skipped']} (unchanged)")
    print(f"removed  : {stats['removed']}")
    print(f"chunks   : {stats['chunks']}")
    print(f"errors   : {stats['errors']}")
    print(f"time     : {stats['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
