import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
REPO_ID = "ShakirMalik123/repo-aware-code-assistant"
TOKEN_FILE = PROJECT.parent / "hf-token.txt"
ENV_FILE = PROJECT / "backend" / ".env"


def read(path, prefix):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


def main():
    token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    key = read(ENV_FILE, "GEMINI_API_KEY=")
    api = HfApi(token=token)

    api.create_repo(
        repo_id=REPO_ID,
        repo_type="space",
        space_sdk="gradio",
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=REPO_ID,
        repo_type="space",
        folder_path=str(ROOT),
        commit_message="deploy repo-aware code assistant demo",
        ignore_patterns=["*.sqlite3", "*.sqlite3-*", "server.out", "server.err", "__pycache__/*"],
    )
    if key:
        api.add_space_secret(repo_id=REPO_ID, key="GEMINI_API_KEY", value=key)
        print("secret GEMINI_API_KEY set")
    print(f"live at https://huggingface.co/spaces/{REPO_ID}")


if __name__ == "__main__":
    main()
