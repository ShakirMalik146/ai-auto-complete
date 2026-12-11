from rag import indexer
from rag.search import index_stats


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_tokenize_splits_identifiers_and_drops_stopwords():
    tokens = indexer.tokenize("readConfigFile reads_config_file return the 42")

    assert "read" in tokens
    assert "config" in tokens
    assert "file" in tokens
    assert "reads" in tokens
    assert "return" not in tokens
    assert "the" not in tokens


def test_chunk_python_names_functions_and_classes():
    source = (
        "import os\n\n\n"
        "def add(a, b):\n    return a + b\n\n\n"
        "class Store:\n    def get(self, key):\n        return key\n"
    )
    chunks = indexer.chunk_python(source)
    names = {chunk.name for chunk in chunks}
    add = next(chunk for chunk in chunks if chunk.name == "add")

    assert {"add", "Store"} <= names
    assert add.kind == "function"
    assert add.start_line == 4
    assert add.end_line == 5


def test_chunk_python_falls_back_to_blocks_on_syntax_error():
    chunks = indexer.chunk_python("def broken(:\n    pass\n")

    assert chunks
    assert all(chunk.kind == "block" for chunk in chunks)


def test_index_repo_skips_files_outside_the_allowlist(tmp_path):
    repo = tmp_path / "demo"
    write(repo / "app.py", "def add(a, b):\n    return a + b\n")
    write(repo / "notes.md", "# not code\n")
    db = tmp_path / "index.sqlite3"

    stats = indexer.index_repo(repo, db)

    assert stats["seen"] == 1
    assert stats["indexed"] == 1
    assert index_stats(db)["chunks"] == 1


def test_index_repo_skips_unchanged_files(tmp_path):
    repo = tmp_path / "demo"
    write(repo / "app.py", "def add(a, b):\n    return a + b\n")
    db = tmp_path / "index.sqlite3"

    indexer.index_repo(repo, db)
    stats = indexer.index_repo(repo, db)

    assert stats["indexed"] == 0
    assert stats["skipped"] == 1


def test_index_repo_replaces_a_changed_file(tmp_path):
    repo = tmp_path / "demo"
    path = write(repo / "app.py", "def add(a, b):\n    return a + b\n")
    db = tmp_path / "index.sqlite3"
    indexer.index_repo(repo, db)

    write(path, "def add(a, b):\n    return a + b + 1\n")
    stats = indexer.index_repo(repo, db)

    assert stats["indexed"] == 1
    assert stats["skipped"] == 0
    assert index_stats(db)["files"] == 1


def test_index_repo_drops_deleted_files(tmp_path):
    repo = tmp_path / "demo"
    path = write(repo / "app.py", "def add(a, b):\n    return a + b\n")
    db = tmp_path / "index.sqlite3"
    indexer.index_repo(repo, db)

    path.unlink()
    stats = indexer.index_repo(repo, db)

    assert stats["removed"] == 1
    assert index_stats(db)["files"] == 0


def test_index_repo_stops_at_max_files(tmp_path):
    repo = tmp_path / "demo"
    for i in range(5):
        write(repo / f"mod{i}.py", f"def f{i}():\n    return {i}\n")
    db = tmp_path / "index.sqlite3"

    stats = indexer.index_repo(repo, db, max_files=2)

    assert stats["indexed"] == 2