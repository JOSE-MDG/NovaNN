#!/usr/bin/env python3
"""Search current C/C++ declarations for reusable NovaNN helpers."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SOURCE_SUFFIXES = {".h", ".hh", ".hpp", ".c", ".cc", ".cpp", ".cu", ".hip"}
CONTROL = {
    "if",
    "for",
    "while",
    "switch",
    "return",
    "sizeof",
    "typeof",
    "alignof",
    "catch",
    "static_assert",
    "__attribute__",
    "defined",
}
FUNCTION_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
MACRO_RE = re.compile(
    r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE
)
TYPE_RE = re.compile(
    r"\b(?:typedef\s+)?(?:struct|union|enum|class)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
TYPEDEF_END_RE = re.compile(
    r"\btypedef\b[^;{}]*\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\]\s*)?;"
)


@dataclass(frozen=True)
class Entry:
    path: str
    line: int
    kind: str
    name: str
    signature: str
    summary: str


def mask_comments(text: str) -> str:
    out = list(text)
    i = 0
    while i < len(text):
        if text.startswith("//", i):
            end = text.find("\n", i)
            if end < 0:
                end = len(text)
            for j in range(i, end):
                out[j] = " "
            i = end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = len(text) - 2 if end < 0 else end
            for j in range(i, min(end + 2, len(text))):
                if out[j] != "\n":
                    out[j] = " "
            i = end + 2
        else:
            i += 1
    return "".join(out)


def line_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def doc_for(text: str, declaration_offset: int) -> str:
    prefix = text[:declaration_offset]
    end = prefix.rfind("*/")
    block = ""
    if end >= 0 and not prefix[end + 2 :].strip():
        start = prefix.rfind("/**", 0, end)
        if start >= 0:
            block = text[start : end + 2]
    if block:
        block = re.sub(r"^/\*\*|\*/$", "", block.strip(), flags=re.DOTALL)
        lines = []
        for raw in block.splitlines():
            line = re.sub(r"^\s*\*?\s?", "", raw).strip()
            if not line or line.startswith("@"):
                if line.startswith("@brief "):
                    lines.append(line[len("@brief ") :].strip())
                continue
            lines.append(line)
        return " ".join(lines[:2]).strip()
    lines = []
    for raw in reversed(prefix.splitlines()):
        stripped = raw.strip()
        if not stripped:
            if lines:
                break
            continue
        if not stripped.startswith("///"):
            break
        lines.append(stripped[3:].strip())
    lines.reverse()
    return " ".join(lines[:2]).strip()


def previous_boundary(text: str, offset: int) -> int:
    depth = 0
    i = offset - 1
    while i >= 0:
        ch = text[i]
        if ch in ")]":
            depth += 1
        elif ch in "([":
            if depth:
                depth -= 1
        elif depth == 0 and ch in ";{}":
            return i
        i -= 1
    return -1


def looks_like_control_or_call(prefix: str) -> bool:
    stripped = prefix.strip()
    if not stripped:
        return True
    if "=" in stripped or "->" in stripped or stripped.endswith("."):
        return True
    first = re.match(r"[A-Za-z_][A-Za-z0-9_]*", stripped)
    return bool(first and first.group(0) in CONTROL)


def scan_functions(masked: str, original: str, path: str) -> list[Entry]:
    entries: list[Entry] = []
    occupied: set[tuple[int, str]] = set()
    for match in FUNCTION_RE.finditer(masked):
        name = match.group(1)
        if name in CONTROL:
            continue
        open_paren = match.end() - 1
        depth = 0
        close = -1
        for i in range(open_paren, len(masked)):
            if masked[i] == "(":
                depth += 1
            elif masked[i] == ")":
                depth -= 1
                if depth == 0:
                    close = i
                    break
        if close < 0:
            continue
        suffix = masked[close + 1 : close + 200]
        qualifier = re.match(
            r"\s*(?:(?:const|volatile|override|final|noexcept(?:\s*\([^)]*\))?|"
            r"__attribute__\s*\(\([^)]*\)\)|\[\[[^\]]*\]\]|"
            r"->\s*[^;{]+?)\s*)*(?P<end>[;{,])",
            suffix,
        )
        if not qualifier:
            continue
        boundary = previous_boundary(masked, match.start())
        prefix = masked[boundary + 1 : match.start()]
        if looks_like_control_or_call(prefix):
            continue
        if len(prefix.strip()) > 240 or "#include" in prefix:
            continue
        start = boundary + 1
        while start < match.start() and masked[start].isspace():
            start += 1
        signature = " ".join(masked[start : close + 1].split())
        kind = "definition" if qualifier.group("end") == "{" else "declaration"
        line = line_at(masked, start)
        original_line_start = original.rfind("\n", 0, start) + 1
        # A multi-line return type starts on an earlier line.
        while original_line_start > 0:
            prior_start = original.rfind("\n", 0, original_line_start - 1) + 1
            prior = original[prior_start:original_line_start].strip()
            if prior.startswith(
                (
                    "static ",
                    "inline ",
                    "extern ",
                    "[[",
                    "__attribute__",
                    "template",
                )
            ):
                start = (
                    prior_start
                    + len(original[prior_start:])
                    - len(original[prior_start:].lstrip())
                )
                signature = " ".join(masked[start : close + 1].split())
                line = line_at(masked, start)
                original_line_start = prior_start
            else:
                break
        entries.append(
            Entry(path, line, kind, name, signature, doc_for(original, start))
        )
        occupied.add((line, name))
    return entries


def scan_file(path: Path, root: Path) -> list[Entry]:
    original = path.read_text(encoding="utf-8", errors="replace")
    masked = mask_comments(original)
    relative = path.relative_to(root).as_posix()
    entries = scan_functions(masked, original, relative)
    seen = {(e.line, e.name) for e in entries}
    for match in MACRO_RE.finditer(masked):
        name = match.group(1)
        line = line_at(masked, match.start(1))
        if (line, name) not in seen:
            line_end = masked.find("\n", match.start())
            line_end = len(masked) if line_end < 0 else line_end
            signature = " ".join(original[match.start() : line_end].split())
            entries.append(
                Entry(
                    relative,
                    line,
                    "macro",
                    name,
                    signature,
                    doc_for(original, match.start()),
                )
            )
    for regex in (TYPE_RE, TYPEDEF_END_RE):
        for match in regex.finditer(masked):
            name = match.group(1)
            line = line_at(masked, match.start(1))
            if name in CONTROL or any(
                n == name and abs(l - line) <= 2 for l, n in seen
            ):
                continue
            start = match.start()
            line_end = masked.find(";", match.end())
            if line_end < 0 or line_end - start > 300:
                line_end = match.end()
            signature = " ".join(original[start : line_end + 1].split())
            entries.append(
                Entry(
                    relative,
                    line,
                    "type",
                    name,
                    signature,
                    doc_for(original, start),
                )
            )
    return entries


def score(entry: Entry, tokens: list[str]) -> int:
    name = entry.name.casefold()
    summary = entry.summary.casefold()
    signature = entry.signature.casefold()
    path = entry.path.casefold()
    total = 0
    for token in tokens:
        if token in name:
            total += 6
        if token in summary:
            total += 3
        if token in signature:
            total += 2
        if token in path:
            total += 1
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "query", nargs="+", help="words that describe the helper or its name"
    )
    parser.add_argument(
        "--kind", choices=["all", "function", "macro", "type"], default="all"
    )
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--path", action="append", type=Path, help="directory or file to scan"
    )
    parser.add_argument(
        "--any", action="store_true", help="match any query word instead of all"
    )
    args = parser.parse_args()

    root = args.root.resolve()
    paths = (
        [p.resolve() for p in args.path]
        if args.path
        else [
            root / "ncore" / "include",
            root / "ncore" / "native",
            root / "ncore" / "src",
        ]
    )
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                p for p in path.rglob("*") if p.suffix in SOURCE_SUFFIXES
            )
    entries: list[Entry] = []
    for path in sorted(set(files)):
        if path.suffix in SOURCE_SUFFIXES:
            entries.extend(scan_file(path, root))

    if args.kind == "function":
        entries = [
            e for e in entries if e.kind in {"declaration", "definition"}
        ]
    elif args.kind != "all":
        entries = [e for e in entries if e.kind == args.kind]

    tokens = [token.casefold() for token in args.query]
    require_all = not args.any

    def haystack(entry: Entry) -> str:
        return (
            f"{entry.name} {entry.signature} {entry.summary} {entry.path}"
        ).casefold()

    def matches(entry: Entry) -> bool:
        hay = haystack(entry)
        return (
            all(token in hay for token in tokens)
            if require_all
            else any(token in hay for token in tokens)
        )

    found = [entry for entry in entries if matches(entry)]
    if not found and require_all:
        print("No match with every word; retrying with any word.", flush=True)
        found = [
            entry
            for entry in entries
            if any(token in haystack(entry) for token in tokens)
        ]
    found.sort(
        key=lambda entry: (-score(entry, tokens), entry.path, entry.line)
    )
    if not found:
        print("No matching signatures.")
        return 1
    for entry in found[: args.limit]:
        print(f"{entry.path}:{entry.line}  [{entry.kind}] {entry.name}")
        print(f"  {entry.signature}")
        if entry.summary:
            print(f"  {entry.summary}")
    print(f"\n{len(found)} match(es); showing {min(len(found), args.limit)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
