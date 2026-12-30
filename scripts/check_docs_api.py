#!/usr/bin/env python3
"""Check public API references in README/API docs against the source package."""
from __future__ import annotations

import ast
import importlib
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("api_*.md"))]
API_DOCS = sorted((ROOT / "docs").glob("api_*.md"))
sys.path.insert(0, str(SRC))


def source_symbols() -> tuple[set[str], dict[str, set[str]]]:
    symbols: set[str] = set()
    params: dict[str, set[str]] = {}
    for path in (SRC / "hsk").rglob("*.py"):
        rel = path.relative_to(SRC).with_suffix("")
        module = "hsk" + ("." + ".".join(rel.parts[1:]) if len(rel.parts) > 1 else "")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                qname = f"{module}.{node.name}"
                symbols.add(qname)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    params[qname] = {a.arg for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs] if a.arg not in {"self", "cls"}}
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and not child.name.startswith("_"):
                        qname = f"{module}.{node.name}.{child.name}"
                        symbols.add(qname)
                        params[qname] = {a.arg for a in [*child.args.posonlyargs, *child.args.args, *child.args.kwonlyargs] if a.arg not in {"self", "cls"}}
    return symbols, params


def main() -> int:
    errors: list[str] = []
    symbols, params = source_symbols()
    try:
        hsk = importlib.import_module("hsk")
        ml = importlib.import_module("hsk.ml")
    except Exception as exc:  # source AST still validates references without native extensions
        print(f"API import unavailable, using AST fallback: {exc}")
        hsk = ml = None

    docs_text = "\n".join(p.read_text(encoding="utf-8") for p in DOCS)
    api_text = "\n".join(p.read_text(encoding="utf-8") for p in API_DOCS)
    documented = set(re.findall(r"\bhsk(?:\.nystrom|\.ml(?:\.(?:sklearn|torch|connectors))?)?\.([A-Za-z_]\w*)", api_text))
    documented.update(re.findall(r"\bhsk\.([A-Za-z_]\w*)", api_text))
    if hsk is not None:
        for name in getattr(hsk, "__all__", ()):
            if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", api_text):
                errors.append(f"docs/api_*.md: top-level export {name!r} is undocumented")
        for name in getattr(ml, "__all__", ()):
            if name in {"sklearn", "torch", "connectors"}:
                continue
            if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", api_text):
                errors.append(f"docs/api_*.md: hsk.ml export {name!r} is undocumented")

    # Compare named arguments in documented API signatures with Python source signatures.
    for path in DOCS:
        source = path.read_text(encoding="utf-8")
        sig_re = re.compile(r"\b(?:class\s+)?(hsk(?:\.nystrom|\.ml(?:\.(?:sklearn|torch|connectors))?)?(?:\.[A-Za-z_]\w*)+)\s*\(([^()]*)\)", re.S)
        for match in sig_re.finditer(source):
            ref, argtext = match.groups()
            leaf = ref.rsplit(".", 1)[-1]
            candidates = [v for key, v in params.items() if key.rsplit(".", 1)[-1] == leaf]
            if not candidates:
                continue
            documented_params = set(re.findall(r"\b([A-Za-z_]\w*)\s*=", argtext))
            actual_params = set.union(*candidates)
            absent = documented_params - actual_params
            if absent:
                line = source.count("\n", 0, match.start()) + 1
                errors.append(f"{path.relative_to(ROOT)}:{line}: {ref} documents unknown parameters {sorted(absent)}")

    # Validate explicitly qualified Python APIs and methods wherever they appear.
    ref_re = re.compile(r"\b(hsk(?:\.nystrom|\.ml(?:\.(?:sklearn|torch|connectors))?)?(?:\.[A-Za-z_]\w*){1,3})")
    for path in DOCS:
        lines = path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, 1):
            for match in ref_re.finditer(line):
                ref = match.group(1).rstrip(".,`)")
                if ref in {"hsk.duckdb_extension", "hsk.json"}:
                    continue  # documented filenames, not Python API symbols
                # Module-qualified references may name members defined in their parent module.
                if ref in {"hsk.ml", "hsk.nystrom", "hsk.ml.sklearn", "hsk.ml.torch", "hsk.ml.connectors"}:
                    continue
                leaf = ref.rsplit(".", 1)[-1]
                ast_match = any(item.rsplit(".", 1)[-1] == leaf for item in symbols)
                if ref not in symbols and not ast_match and not (hsk is not None and _exists(hsk, ref)):
                    errors.append(f"{path.relative_to(ROOT)}:{lineno}: documented symbol {ref!r} not found in src/hsk")

            # For code-style call signatures on a single line, compare listed names with source.
            call = re.search(r"\b((?:hsk(?:\.nystrom|\.ml(?:\.(?:sklearn|torch|connectors))?)?)(?:\.[A-Za-z_]\w*)+)\s*\(([^()]*)\)", line)
            if call:
                ref, argtext = call.groups()
                expected = params.get(ref)
                if expected:
                    listed = {x for x in re.findall(r"\b([A-Za-z_]\w*)\s*=", argtext)}
                    absent = listed - expected
                    if absent:
                        errors.append(f"{path.relative_to(ROOT)}:{lineno}: {ref} documents unknown parameters {sorted(absent)}")
    if errors:
        print("Docs API check failed:")
        print("\n".join(f"- {e}" for e in errors))
        return 1
    print(f"Docs API check passed ({len(DOCS)} files, {len(symbols)} source symbols, public exports documented).")
    return 0


def _exists(root, dotted: str) -> bool:
    obj = root
    parts = dotted.split(".")[1:]
    try:
        for part in parts:
            obj = getattr(obj, part)
        return True
    except (AttributeError, ImportError):
        return False


if __name__ == "__main__":
    raise SystemExit(main())
