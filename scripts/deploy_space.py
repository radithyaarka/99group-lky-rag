"""Upload this Space to Hugging Face.

Uses the HTTP API directly rather than a CLI, so the only requirement is a write
token in the environment. The token is read from HF_TOKEN and never printed.

    $env:HF_TOKEN = "<write token>"
    python scripts/deploy_space.py

Two files are renamed on upload: the Space needs `README.md` to carry the frontmatter
that declares the Docker SDK, and the repo's own README is the GitHub one. So the
local README-HF.md becomes README.md in the Space.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPACE = "radithyaarka/lky-chatbot"

# (local path, path inside the Space). Directories are walked.
INCLUDE = [
    ("Dockerfile", "Dockerfile"),
    ("README-HF.md", "README.md"),
    ("pyproject.toml", "pyproject.toml"),
    ("LICENSE", "LICENSE"),
    (".dockerignore", ".dockerignore"),
]
INCLUDE_DIRS = ["src", "corpus", "static", "templates", "eval", "scripts"]
# A Space must not receive the local secrets or the test suite.
SKIP_PARTS = {".env", "__pycache__", ".pytest_cache", "tests", "form-answers"}


def collect() -> list[tuple[str, pathlib.Path]]:
    files: list[tuple[str, pathlib.Path]] = []
    for local, remote in INCLUDE:
        path = ROOT / local
        if not path.is_file():
            raise SystemExit(f"missing {local}")
        files.append((remote, path))
    for directory in INCLUDE_DIRS:
        base = ROOT / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKIP_PARTS for part in path.parts):
                continue
            if path.suffix in {".pyc"}:
                continue
            files.append((str(path.relative_to(ROOT)).replace("\\", "/"), path))
    return files


def api(path: str, token: str, method: str = "GET", body: bytes | None = None, content_type: str | None = None):
    request = urllib.request.Request(
        f"https://huggingface.co{path}",
        data=body,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            **({"Content-Type": content_type} if content_type else {}),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def main() -> int:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("HF_TOKEN is not set. Create a write token at")
        print("  https://huggingface.co/settings/tokens")
        print("then:  $env:HF_TOKEN = '<token>'")
        return 2

    status, payload = api("/api/whoami-v2", token)
    if status != 200:
        print(f"token rejected ({status})")
        return 1
    user = json.loads(payload)["name"]
    space = SPACE if "/" in SPACE else f"{user}/{SPACE}"
    print(f"authenticated as {user}; target space {space}")

    # Create the Space if it does not exist. 409 means it already does.
    status, payload = api(
        "/api/repos/create",
        token,
        method="POST",
        body=json.dumps(
            {
                "name": space.split("/", 1)[1],
                "type": "space",
                "sdk": "docker",
                "private": False,
            }
        ).encode(),
        content_type="application/json",
    )
    if status not in (200, 201, 409):
        print(f"create failed ({status}): {payload.decode('utf-8', 'ignore')[:300]}")
        return 1
    print("space exists" if status == 409 else "space created")

    files = collect()
    print(f"uploading {len(files)} files")
    failures = 0
    for index, (remote, path) in enumerate(files, 1):
        data = path.read_bytes()
        status, payload = api(
            f"/api/spaces/{space}/upload/main/{remote}",
            token,
            method="POST",
            body=data,
            content_type="application/octet-stream",
        )
        if status in (200, 201):
            print(f"  [{index}/{len(files)}] {remote} ({len(data)} bytes)")
        else:
            failures += 1
            print(f"  [{index}/{len(files)}] {remote} FAILED {status}: {payload.decode('utf-8', 'ignore')[:160]}")

    print()
    print(f"https://huggingface.co/spaces/{space}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
