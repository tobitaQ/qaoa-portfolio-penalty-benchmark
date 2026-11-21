# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT
"""The 25-page version says nothing with a number in it that the full-length draft does not say.

``check_tables.py`` binds the cells of the full-length draft and its supplement to the committed
result files. The 25-page version (``system_paper_computing.md``) is a cut of that draft, so it is
bound through it instead of a second time:

* each of its tables has exactly the rows of the full-length table it is (``TABLES`` of
  ``build_computing_supplement.py`` says which), so a cell cannot differ;
* every number in its prose occurs in the full-length draft or its supplement, pointers (section,
  table, figure and citation numbers) aside, so the condensation introduced none;
* every pointer into the supplement names a section or a table that the supplement has;
* the supplement on disk is what ``build_computing_supplement.py`` writes from the current
  full-length draft, so a later edit of the draft cannot leave it stale.

The second check is a subset test on tokens and not a proof of each sentence: it catches a number
that was retyped wrong or computed anew, not one moved to the wrong sentence.

    python papers/system_paper/check_condensed.py
"""
from __future__ import annotations

import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_computing_supplement as supp  # noqa: E402

SHORT = HERE / "system_paper_computing.md"

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?(?:e-\d+)?[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]*")
_POINTER = re.compile(
    r"\b(?:Sections?|Tables?|Figures?|Fig\.)\s+S?\d+(?:\.\d+)?(?:(?:–|, | and |, and )S?\d+(?:\.\d+)?)*"
    r"|\bS\d+(?:\.\d+)?\b"
    r"|\[\d+(?:\s*,\s*\d+)*(?:,\s*[^\]\d][^\]]*)?\]")


def tables(md: str) -> dict[int, list[str]]:
    """table number -> its rows, the separator row dropped."""
    out: dict[int, list[str]] = {}
    lines = md.split("\n")
    for i, line in enumerate(lines):
        m = re.match(r"^\*\*Table (\d+)\.\s", line)
        if not m:
            continue
        j = i
        while j < len(lines) and not lines[j].lstrip().startswith("|"):
            j += 1
        rows = []
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            rows.append(lines[j].strip())
            j += 1
        out[int(m.group(1))] = rows
    return out


def prose(md: str) -> str:
    """The text outside table rows and headings, pointers removed."""
    keep = [l for l in md.split("\n") if not l.lstrip().startswith(("|", "#"))]
    return _POINTER.sub(" ", "\n".join(keep))


def numbers(text: str) -> set[str]:
    return {t.rstrip(",") for t in _NUM.findall(text)}


def check(short: str | None = None) -> list[str]:
    short = SHORT.read_text(encoding="utf-8") if short is None else short
    long_md = supp.LONG.read_text(encoding="utf-8")
    old_supp = supp.OLD_SUPP.read_text(encoding="utf-8")
    bad: list[str] = []

    # 1. Tables: row for row the full-length draft's.
    long_tables, short_tables = tables(long_md), tables(short)
    source = {int(label): n for n, label in supp.TABLES.items() if not label.startswith("S")}
    if sorted(short_tables) != sorted(source):
        bad.append(f"the short text has Tables {sorted(short_tables)}, expected {sorted(source)}")
    for k, rows in short_tables.items():
        if k in source and rows != long_tables[source[k]]:
            diff = [r for r in rows if r not in long_tables[source[k]]]
            bad.append(f"Table {k} is not Table {source[k]} of the full-length draft: "
                       f"{len(diff)} row(s) differ, first {diff[:1]}")

    # 2. Numbers: none that the full-length documents do not carry.
    known = numbers(long_md) | numbers(old_supp)
    new = sorted(numbers(prose(short)) - known)
    if new:
        bad.append(f"numbers in the short text that the full-length draft does not carry: {new}")

    # 3. Pointers into the supplement.
    built, problems = supp.build()
    bad += problems
    have_sections = set(re.findall(r"(?m)^#{2,3} (\d+(?:\.\d+)?)[. ]", built))
    n_tables = len(re.findall(r"(?m)^\*\*Table \d+\.", built))
    for m in re.finditer(r"\bSections? ((?:S\d+(?:\.\d+)?(?:–|, | and |, and )?)+)|\((S\d+(?:, S\d+)*)\)", short):
        for label in re.findall(r"S(\d+(?:\.\d+)?)", m.group(0)):
            if label not in have_sections:
                bad.append(f"the short text points at Section S{label}, which the supplement lacks")
    for label in re.findall(r"\bTables? S(\d+)", short):
        if int(label) > n_tables:
            bad.append(f"the short text points at Table S{label}; the supplement has {n_tables}")
    short_sections = set(re.findall(r"(?m)^#{2,3} (\d+(?:\.\d+)?)[. ]", short))
    for label in set(re.findall(r"\bSections? (\d+(?:\.\d+)?)", built)) | \
            set(re.findall(r"\bSections? (\d+(?:\.\d+)?)", short)):
        if label not in short_sections:
            bad.append(f"Section {label} is pointed at and the short text has no such section")

    # 4. The supplement on disk is the one the current draft gives.
    if not supp.OUT.exists() or supp.OUT.read_text(encoding="utf-8") != built:
        bad.append(f"{supp.OUT.name} is stale: run build_computing_supplement.py")
    return bad


def main() -> int:
    bad = check()
    for b in bad:
        print("  - " + b)
    print(f"check_condensed: {len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
