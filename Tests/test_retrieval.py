from contextlib import closing

from rag import indexer
from rag.context import build_context, build_query
from rag.search import Hit, boost, drop_duplicates, open_db, search


def make_index(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "web").mkdir(parents=True)
    (repo / "pkg" / "auth.py").write_text(
        'def login_user(email, password):\n'
        '    """Verify a user and return a token."""\n'
        '    return verify_password(email, password)\n',
        encoding="utf-8",
    )
    (repo / "pkg" / "uploads.py").write_text(
        "def upload_file(file):\n    return file.filename\n",
        encoding="utf-8",
    )
    (repo / "web" / "auth.ts").write_text(
        'export function loginUser() {\n  return "token";\n}\n',
        encoding="utf-8",
    )
    db = tmp_path / "index.sqlite3"
    indexer.index_repo(repo, db)
    return db


def test_search_finds_the_matching_function(tmp_path):
    db = make_index(tmp_path)
    with closing(open_db(db)) as conn:
        hits = search(conn, "login token", k=3)

    assert hits
    assert hits[0].name == "login_user"


def test_search_language_filter_excludes_other_languages(tmp_path):
    db = make_index(tmp_path)
    with closing(open_db(db)) as conn:
        python = search(conn, "login token", k=5, lang="python")
        typescript = search(conn, "login token", k=5, lang="typescript")

    assert python
    assert all(hit.path.endswith(".py") for hit in python)
    assert typescript
    assert all(hit.path.endswith(".ts") for hit in typescript)


def test_boost_prefers_a_name_match():
    hits = [
        Hit("pkg/uploads.py", "function", "upload_file", 1, 2, 10.0, "body a"),
        Hit("pkg/other.py", "function", "helper", 1, 2, 10.0, "body b"),
    ]
    ranked = boost(hits, ["upload", "file"])

    assert ranked[0].name == "upload_file"
    assert ranked[0].score > ranked[1].score


def test_boost_is_capped():
    hits = [Hit("upload/file.py", "function", "file_upload", 1, 2, 1.0, "body")]
    ranked = boost(hits, ["upload", "file"])

    assert ranked[0].score <= 2.0


def test_drop_duplicates_keeps_the_first_copy():
    same = "def add(a, b):\n    return a + b\n"
    hits = [
        Hit("a.py", "function", "add", 1, 2, 5.0, same),
        Hit("b.py", "function", "add", 9, 10, 4.0, same),
        Hit("c.py", "function", "sub", 1, 2, 3.0, "def sub(a, b):\n    return a - b\n"),
    ]
    kept = drop_duplicates(hits)

    assert [hit.path for hit in kept] == ["a.py", "c.py"]


def test_build_query_uses_only_the_last_lines():
    prefix = "\n".join(f"line{i} = {i}" for i in range(20))
    query = build_query(prefix + "\nfinal_value = compute_total(items)")

    assert "final_value" in query
    assert "line0" not in query


def test_build_query_is_empty_for_blank_prefix():
    assert build_query("   \n\n") == ""


def test_build_context_returns_empty_without_an_index(tmp_path):
    prefix = "def login_user(email, password):\n    return "

    assert build_context(prefix, db_path=tmp_path / "missing.sqlite3") == ""


def test_build_context_returns_the_relevant_chunk(tmp_path):
    db = make_index(tmp_path)
    context = build_context("def login_user(email, password):\n    return ", db_path=db, lang="python")

    assert "login_user" in context
    assert "pkg/auth.py" in context
    assert len(context) <= 1810