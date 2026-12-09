"""
Documentation hygiene: relative links and repository paths named in the current
documents must exist.

Historical material (``docs/history``) and local-only material (``docs/reference``)
are excluded: they describe the repository as it used to be.
"""

import os
import re
import unittest
from urllib.parse import unquote

from src.utils import PROJECT_ROOT

EXCLUDED_DIRS = {
    ".git", ".venv", ".claude", ".agents", ".sixth", "Datasets", "models", "results",
    "CSV", "notebooks", "Google Colab", "code archives", "experiments", "__pycache__",
}
EXCLUDED_PREFIXES = ("docs/history/", "docs/reference/")

LINK_RE = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
# Backticked paths that start at a known top-level folder, e.g. `docs/research/protocol.md`.
PATH_RE = re.compile(r"`((?:docs|src|tests|manifests)/[A-Za-z0-9_./\-]+)`")
# Entries that are deliberately named although they do not exist (yet).
ALLOWED_MISSING = {
    "docs/reference/",           # ignored by Git; absent in a fresh clone
    "manifests/plantvillage/splits/v3/",
}


def _markdown_files():
    for root, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
        for name in files:
            if not name.lower().endswith(".md"):
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, PROJECT_ROOT).replace("\\", "/")
            if rel.startswith(EXCLUDED_PREFIXES):
                continue
            # The journal is a dated record; its paths were true on the day.
            if rel.startswith("docs/journal/"):
                continue
            yield rel, full


def _strip_code_fences(text):
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


class TestDocumentationLinks(unittest.TestCase):
    def test_relative_links_resolve(self):
        broken = []
        for rel, full in _markdown_files():
            with open(full, encoding="utf-8") as handle:
                text = _strip_code_fences(handle.read())
            for target in LINK_RE.findall(text):
                if re.match(r"^(https?:|mailto:|file:|#)", target):
                    continue
                path = unquote(target.split("#", 1)[0])
                if not path:
                    continue
                resolved = os.path.normpath(os.path.join(os.path.dirname(full), path))
                if not os.path.exists(resolved):
                    broken.append(f"{rel} -> {target}")
        self.assertEqual(broken, [], "broken relative links")

    def test_named_repository_paths_exist(self):
        missing = []
        for rel, full in _markdown_files():
            with open(full, encoding="utf-8") as handle:
                text = _strip_code_fences(handle.read())
            for path in PATH_RE.findall(text):
                if path in ALLOWED_MISSING or "<" in path or "*" in path or "NN" in path or "YYYY" in path:
                    continue
                if not os.path.exists(os.path.join(PROJECT_ROOT, *path.rstrip("/").split("/"))):
                    missing.append(f"{rel}: `{path}`")
        self.assertEqual(sorted(set(missing)), [], "documents name paths that do not exist")


if __name__ == "__main__":
    unittest.main()
