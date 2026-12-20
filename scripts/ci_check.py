#!/usr/bin/env python3
"""Lightweight repository checks that do not need model weights or MLX."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

REQUIRED_ASSETS = (
    "hello_mlx_42.png",
    "vision_ocr.png",
    "vision_chart.png",
    "vision_ui.png",
    "vision_code.png",
)
REQUIRED_RESULTS = (
    "oq5e_continue_results.json",
    "oq5e_compare_rerun.json",
    "oq5e_proof_results.json",
)
FORBIDDEN_SNIPPETS = (
    "/Users/",
    "/home/",
    "trust_remote_code=True",
    "trust_remote_code = True",
)
WORKFLOW_FORBIDDEN = (
    "pull_request_target",
    "secrets.",
)


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def check_python() -> None:
    files = sorted(EVAL.glob("*.py"))
    if not files:
        fail("no eval scripts found")
    try:
        ast.parse(Path(__file__).read_text(), filename=str(Path(__file__)))
    except SyntaxError as exc:
        fail(f"scripts/ci_check.py: {exc}")
    print("ok python scripts/ci_check.py")
    for path in files:
        source = path.read_text()
        try:
            ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            fail(f"{path.relative_to(ROOT)}: {exc}")
        for snippet in FORBIDDEN_SNIPPETS:
            if snippet in source:
                fail(f"{path.relative_to(ROOT)} contains forbidden snippet: {snippet}")
        print(f"ok python {path.relative_to(ROOT)}")


def check_results() -> None:
    for name in REQUIRED_RESULTS:
        path = RESULTS / name
        if not path.is_file():
            fail(f"missing results/{name}")
        text = path.read_text()
        for snippet in ("/Users/", "/home/"):
            if snippet in text:
                fail(f"results/{name} contains local path {snippet}")
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            fail(f"results/{name} is not valid JSON: {exc}")
        print(f"ok json results/{name}")


def check_workflows() -> None:
    workflow_dir = ROOT / ".github" / "workflows"
    files = sorted(workflow_dir.glob("*.yml")) + sorted(workflow_dir.glob("*.yaml"))
    if not files:
        fail("no GitHub Actions workflows found")
    for path in files:
        text = path.read_text()
        for snippet in WORKFLOW_FORBIDDEN:
            if snippet in text:
                fail(f"{path.relative_to(ROOT)} contains forbidden snippet: {snippet}")
        if "permissions:" not in text or "contents: read" not in text:
            fail(f"{path.relative_to(ROOT)} must set permissions.contents to read")
        print(f"ok workflow {path.relative_to(ROOT)}")


def check_assets() -> None:
    for name in REQUIRED_ASSETS:
        path = ASSETS / name
        if not path.is_file() or path.stat().st_size == 0:
            fail(f"missing or empty assets/{name}")
        print(f"ok asset assets/{name}")


def main() -> None:
    check_python()
    check_results()
    check_workflows()
    check_assets()
    print("all checks passed")


if __name__ == "__main__":
    main()
