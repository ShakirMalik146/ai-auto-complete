import argparse
import math
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .indexer import DEFAULT_DB, tokenize

K1 = 1.5
B = 0.75
NAME_BOOST = 0.5
PATH_BOOST = 0.25
MAX_BOOST = 2.0
CANDIDATES = 4


@dataclass(slots=True)
class Hit:
    path: str
    kind: str
    name: str
    start_line: int
    end_line: int
    score: float
    text: str

    def label(self):
        tag = f"{self.kind} {self.name}".strip()
        return f"{self.path}:{self.start_line}-{self.end_line}  [{tag}]  score={self.score:.2f}"


def open_db(path):
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def search(conn, query, k=8, lang=None):
    terms = list(dict.fromkeys(tokenize(query)))
    if not terms:
        return []

    sql = "select count(*), avg(c.n_tokens) from chunks c join files f on f.id = c.file_id"
    params = ()
    if lang:
        sql += " where f.lang = ?"
        params = (lang,)
    row = conn.execute(sql, params).fetchone()
    n_chunks, avgdl = row[0], row[1] or 1.0
    if not n_chunks:
        return []

    scores = {}
    for term in terms:
        sql = (
            "select p.chunk_id, p.tf, c.n_tokens from postings p"
            " join chunks c on c.id = p.chunk_id"
            " join files f on f.id = c.file_id"
            " where p.token = ?"
        )
        if lang:
            sql += " and f.lang = ?"
        rows = conn.execute(sql, (term, lang) if lang else (term,)).fetchall()
        if not rows:
            continue

        df = len(rows)
        idf = math.log(1 + (n_chunks - df + 0.5) / (df + 0.5))
        for chunk_id, tf, dl in rows:
            norm = tf + K1 * (1 - B + B * (dl or 1) / avgdl)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + idf * tf * (K1 + 1) / norm

    if not scores:
        return []

    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:k * CANDIDATES]
    ids = [chunk_id for chunk_id, _ in ranked]
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        "select c.id, c.kind, c.name, c.start_line, c.end_line, c.text, f.path"
        " from chunks c join files f on f.id = c.file_id"
        f" where c.id in ({marks})",
        ids,
    ).fetchall()

    found = {row["id"]: row for row in rows}
    hits = []
    for chunk_id, score in ranked:
        row = found.get(chunk_id)
        if row is None:
            continue
        hits.append(
            Hit(
                path=row["path"],
                kind=row["kind"] or "",
                name=row["name"] or "",
                start_line=row["start_line"] or 0,
                end_line=row["end_line"] or 0,
                score=score,
                text=row["text"],
            )
        )
    return drop_duplicates(boost(hits, terms))[:k]


def boost(hits, terms):
    wanted = set(terms)
    for hit in hits:
        factor = 1.0
        factor += NAME_BOOST * len(wanted & set(tokenize(hit.name)))
        factor += PATH_BOOST * len(wanted & set(tokenize(hit.path)))
        hit.score *= min(factor, MAX_BOOST)
    return sorted(hits, key=lambda hit: hit.score, reverse=True)


def drop_duplicates(hits):
    seen = set()
    kept = []
    for hit in hits:
        key = hit.text[:200]
        if key in seen:
            continue
        seen.add(key)
        kept.append(hit)
    return kept


def index_stats(db_path=DEFAULT_DB):
    with closing(open_db(db_path)) as conn:
        row = conn.execute(
            "select (select count(*) from files),"
            " (select count(*) from chunks),"
            " (select count(distinct token) from postings)"
        ).fetchone()
        meta = dict(conn.execute("select key, value from meta").fetchall())
    return {"files": row[0], "chunks": row[1], "tokens": row[2], **meta}


def repo_counts(db_path=DEFAULT_DB):
    with closing(open_db(db_path)) as conn:
        rows = conn.execute(
            "select substr(path, 1, instr(path, '/') - 1) as repo, count(*)"
            " from files group by repo order by count(*) desc"
        ).fetchall()
    return [{"repo": row[0], "files": row[1]} for row in rows]


def snippet(text, limit=6):
    lines = [line for line in text.splitlines() if line.strip()][:limit]
    return "\n".join("    " + line[:110] for line in lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search the code index")
    parser.add_argument("query", nargs="+", help="words to look for")
    parser.add_argument("-k", type=int, default=5, help="number of results")
    parser.add_argument("--lang", help="only this language, e.g. python")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--full", action="store_true", help="print the whole chunk")
    args = parser.parse_args(argv)

    db_path = Path(args.db)
    if not db_path.exists():
        sys.exit(f"index not found: {db_path}\nrun first: python -m rag.indexer <folder>")

    info = index_stats(db_path)
    root = info.get("root", "?")
    print(f"index: {info['files']} files | {info['chunks']} chunks | root={root}\n")

    with closing(open_db(db_path)) as conn:
        hits = search(conn, " ".join(args.query), k=args.k, lang=args.lang)

    if not hits:
        return 1

    for i, hit in enumerate(hits, 1):
        print(f"{i}. {hit.label()}")
        print(hit.text if args.full else snippet(hit.text))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
