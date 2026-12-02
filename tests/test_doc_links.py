from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_GLOBS = ("*.md", "docs/*.md", "docs/adr/*.md", "docs/agents/*.md")
LINK_TARGET = re.compile(r"\]\(([^)\s]+)\)")
QUOTED_PATH = re.compile(r"`((?:docs|tests|tester_framework|strategy|tools|config|pine_scripts_examples)/[^`\s*<>]+\.[A-Za-z]+)`")


def doc_files() -> list[Path]:
    return sorted({path for pattern in DOC_GLOBS for path in ROOT.glob(pattern)})


def link_targets(text: str) -> list[str]:
    return [
        target.split("#")[0] for target in LINK_TARGET.findall(text)
        if not target.startswith(("http://", "https://", "mailto:", "#"))
    ]


def missing_paths(doc: Path) -> list[str]:
    text = doc.read_text(encoding="utf-8")
    linked = [(doc.parent / target, target) for target in link_targets(text)]
    quoted = [(ROOT / path, path) for path in QUOTED_PATH.findall(text)]
    name = doc.relative_to(ROOT).as_posix()
    return [f"{name}: {shown}" for path, shown in linked + quoted if not path.exists()]


def test_doc_links_and_quoted_paths_point_to_files_that_exist():
    assert [missing for doc in doc_files() for missing in missing_paths(doc)] == []


def test_link_targets_skip_web_links_and_anchors():
    text = "[a](docs/x.md#part) [b](https://example.com) [c](#here) [d](../y.md)"
    assert link_targets(text) == ["docs/x.md", "../y.md"]


def test_quoted_paths_name_repo_folders_only():
    text = "See `docs/adr/0009-a.md`, `results/`, `tests/test_smoke.py` and `x.py`."
    assert QUOTED_PATH.findall(text) == ["docs/adr/0009-a.md", "tests/test_smoke.py"]
