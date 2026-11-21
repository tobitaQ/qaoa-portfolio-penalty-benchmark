# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT
"""Assemble the supplement of the 25-page version (Computing) from the full-length draft.

The full-length draft (``system_paper_draft.md``) and its supplement stay the source of every
number: ``check_tables.py`` binds their cells to the committed result files. The 25-page main text
(``system_paper_computing.md``) keeps six of the fifteen tables; everything else it drops is not
rewritten but *moved*, verbatim, into the supplement this script writes
(``system_paper_computing_supplement.md``): the existing supplement (Sections S1-S8) followed by
the sections of the full-length draft that the short text only summarizes (S9-S14).

Moving a section changes three kinds of pointer, and nothing else:

* a table number: the six tables kept in the main text take their new numbers there (unprefixed,
  as the supplement's convention has it), the nine moved ones become Tables S5-S13;
* a section number, by ``SECTIONS``;
* the existing supplement's one reference, which is entry 33 of the full-length list. Citations
  stay in the full-length draft's numbering here; ``md_to_acm.py --computing`` renumbers them by
  first appearance and writes the list.

The script refuses to write if a pointer is left that names nothing.

    python papers/system_paper/build_computing_supplement.py
"""
from __future__ import annotations

import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
LONG = HERE / "system_paper_draft.md"
OLD_SUPP = HERE / "system_paper_supplement.md"
OUT = HERE / "system_paper_computing_supplement.md"

#: Table of the full-length draft -> its label in the 25-page version.
TABLES = {3: "1", 5: "2", 6: "3", 8: "4", 9: "5", 13: "6",
          1: "S5", 4: "S6", 2: "S7", 7: "S8", 10: "S9", 11: "S10", 12: "S11", 14: "S12", 15: "S13"}
MAIN_TABLES = {n for n, label in TABLES.items() if not label.startswith("S")}

#: Section of the full-length draft -> its label in the 25-page version. Where the main text keeps
#: a condensed section and the supplement the full one, the pointer goes to the full one.
SECTIONS = {"2.1": "2.1", "2.2": "S12.1", "2.3": "2.2", "3": "3", "3.1": "3.1", "3.2": "3.2",
            "3.3": "S12.2", "4": "4", "4.1": "S10.1", "4.2": "S11.1", "4.3": "S12.3", "4.4": "4.3",
            "4.5": "4.4", "5": "5", "5.1": "S10.2", "5.2": "S11.2", "5.3": "S12.4", "5.4": "5.3",
            "5.5": "S5", "6": "S13", "7": "S14"}

#: The moved sections: (new heading, [(new subheading or None, heading of the full-length draft,
#: first paragraph to keep or None for the whole section)]).
PLAN = [
    ("## 9. The 13 relations in full",
     [(None, "### 3.1 P1: Bound records and checkable relations", "**The relations.**")]),
    ("## 10. E-S1: design and results in full",
     [("### 10.1 Design", "### 4.1 E-S1: Does the record catch a mix-up? (P1)", None),
      ("### 10.2 Results", "### 5.1 E-S1: fault detection and coverage", None)]),
    ("## 11. E-S2: design and results in full",
     [("### 11.1 Design", "### 4.2 E-S2: Does a misconfigured run stop before it is billed? (P2)", None),
      ("### 11.2 Results", "### 5.2 E-S2: execution guards and cost control", None)]),
    ("## 12. Reconstruction at three levels (P3, E-S3)",
     [("### 12.1 Vocabulary", "### 2.2 Vocabulary", None),
      ("### 12.2 P3: Three reconstruction levels with recorded cost",
       "### 3.3 P3: Three reconstruction levels with recorded cost", None),
      ("### 12.3 Design", "### 4.3 E-S3: What does a reader need, and what does it cost? (P3)", None),
      ("### 12.4 Results", "### 5.3 E-S3: reconstruction cost and recovery", None)]),
    ("## 13. Implementation defects: discovery and verification coverage",
     [(None, "## 6. Implementation defects: discovery and verification coverage", None)]),
    ("## 14. Gaps found while writing, and limitations in full",
     [(None, "## 7. Limitations", None)]),
]

ABSTRACT = (
    "This supplement holds the parts of the paper's record that a reader needs in order to "
    "reproduce or audit it, but not in order to follow it. Sections S1 to S8 give the "
    "infrastructure footprint and the provider-side controls as of September 2026, the "
    "service-side task ledger, the commands every table came from with what each took in "
    "wall-clock, the three column-coverage passes, the secondary analysis the record allowed, the "
    "itemized cloud spend, the stopping-stage figure, and the detections by perturbation size. "
    "Sections S9 to S14 give in full what the main text summarizes: the 13 relations with their "
    "tolerances (S9), the design and the remaining results of the fault injection (S10) and of "
    "the guard and cost-control measurements (S11), the reconstruction of the released package at "
    "three levels (S12), the implementation defects of the numerical study beside the checks that "
    "now hold them (S13), and the gaps in the platform found while writing, with the limitations "
    "in full (S14). Section, table and reference numbers without an S prefix refer to the main "
    "text.")

_SEP = r"(?:–|, | and |, and )"


def sections(md: str) -> dict[str, str]:
    """heading line -> body, for every ``##`` and ``###`` heading."""
    parts = re.split(r"(?m)^(#{2,3} .*)$", md)
    return {h.strip(): b.strip("\n") for h, b in zip(parts[1::2], parts[2::2])}


def _expand(first: str, rest: str) -> list[str]:
    """"3" + "–6" -> ["3", "4", "5", "6"]; "3" + " and 4" -> ["3", "4"]."""
    items = [first]
    for sep, n in re.findall(rf"({_SEP})(\d+(?:\.\d+)?)", rest):
        if sep == "–" and "." not in n and "." not in items[-1]:
            items += [str(k) for k in range(int(items[-1]) + 1, int(n) + 1)]
        else:
            items.append(n)
    return items


def _join(labels: list[str]) -> str:
    if len(labels) <= 2:
        return " and ".join(labels)
    return ", ".join(labels[:-1]) + ", and " + labels[-1]


def remap(text: str, problems: list[str]) -> str:
    """Rewrite the table and section pointers of the full-length draft."""
    def tables(m: re.Match) -> str:
        labels = []
        for n in _expand(m.group(1), m.group(2)):
            if int(n) not in TABLES:
                problems.append(f"Table {n} has no place in the 25-page version")
                return m.group(0)
            labels.append(TABLES[int(n)])
        labels.sort(key=lambda s: (s.startswith("S"), int(s.lstrip("S"))))
        return ("Tables " if len(labels) > 1 else "Table ") + _join(labels)

    def secs(m: re.Match) -> str:
        labels = []
        for n in _expand(m.group(1), m.group(2)):
            if n not in SECTIONS:
                problems.append(f"Section {n} has no place in the 25-page version")
                return m.group(0)
            labels.append(SECTIONS[n])
        return ("Sections " if len(labels) > 1 else "Section ") + _join(labels)

    # A caption ("**Table 4. ...") is numbered by lift(), not here.
    # A list continues only as "3–6", "3 and 4" or "3, 4, and 5": "(Table 10, 227 s)" is one table.
    num = r"\d+(?:\.\d+)?"
    tail = rf"((?:(?:, {num})*,? and {num}|–{num})?)"
    text = re.sub(rf"(?<!\*\*)\bTables? (\d+){tail}", tables, text)
    text = re.sub(rf"\bSections? ({num}){tail}", secs, text)
    # A pointer that now lands in this document needs no "of the main text" / "of the supplement".
    text = re.sub(r"\b((?:Table|Section|Figure)s? S[\d.]+(?:(?:, | and |, and )S[\d.]+)*) of the "
                  r"(?:main text|supplement|supplementary material)", r"\1", text)
    text = re.sub(r"supplementary material, (Section S[\d.]+)", r"\1", text)
    text = re.sub(r"the supplementary material \((Section S[\d.]+)\)", r"\1", text)
    return text


def lift(body: str, start: str | None, counter: list[int], problems: list[str]) -> str:
    """One section of the full-length draft: cut to ``start``, tables dropped or renumbered."""
    if start is not None:
        if start not in body:
            problems.append(f"{start!r} not found")
        body = body[body.index(start):]
    out: list[str] = []
    lines = body.split("\n")
    i = 0
    while i < len(lines):
        m = re.match(r"^\*\*Table (\d+)\.\s", lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        n = int(m.group(1))
        block = []
        while i < len(lines) and not lines[i].lstrip().startswith("|"):      # the caption
            block.append(lines[i])
            i += 1
        while i < len(lines) and lines[i].lstrip().startswith("|"):          # the rows
            block.append(lines[i])
            i += 1
        if n in MAIN_TABLES:
            continue
        counter[0] += 1
        if TABLES[n] != f"S{counter[0]}":
            problems.append(f"Table {n} lands as S{counter[0]}, and TABLES says {TABLES[n]}")
        # The caption's own number is set by LaTeX; the source number only has to be an integer.
        block[0] = re.sub(r"^\*\*Table \d+\.", f"**Table {counter[0]}.", block[0])
        out += block
    return "\n".join(out).strip("\n")


def build() -> tuple[str, list[str]]:
    problems: list[str] = []
    long_sections = sections(LONG.read_text(encoding="utf-8"))
    old = OLD_SUPP.read_text(encoding="utf-8")
    head, rest = old.split("## Abstract", 1)
    keywords = "**Keywords.**" + rest.split("**Keywords.**", 1)[1].split("\n---", 1)[0]
    body = rest.split("\n---\n", 1)[1].split("\n## References", 1)[0].strip("\n")
    n_old_tables = len(re.findall(r"(?m)^\*\*Table \d+\.", body))
    # The existing supplement's one reference is entry 33 of the full-length list.
    if re.findall(r"\[(\d+)\]", body) and set(re.findall(r"\[(\d+)\]", body)) != {"1"}:
        problems.append("the existing supplement cites something other than its entry 1")
    body = re.sub(r"\[1\]", "[33]", body)

    counter = [n_old_tables]
    moved: list[str] = []
    for heading, pieces in PLAN:
        moved.append(heading)
        for sub, source, start in pieces:
            if source not in long_sections:
                problems.append(f"the full-length draft has no heading {source!r}")
                continue
            if sub:
                moved.append(sub)
            moved.append(lift(remap(long_sections[source], problems), start, counter, problems))

    text = remap(body, problems) + "\n\n" + "\n\n".join(moved)
    md = (head + "## Abstract\n\n" + ABSTRACT + "\n\n" + keywords.strip() + "\n\n---\n\n"
          + text.strip("\n") + "\n")

    # Every S-pointer names something this document has.
    have_sections = {m for m in re.findall(r"(?m)^#{2,3} (\d+(?:\.\d+)?)[. ]", md)}
    for label in sorted(set(re.findall(r"\bS(\d+(?:\.\d+)?)\b", md))):
        kind = re.search(rf"(Section|Table|Figure)s?[^.;()]*?\bS{re.escape(label)}\b", md)
        if kind and kind.group(1) == "Section" and label not in have_sections \
                and label.split(".")[0] not in have_sections:
            problems.append(f"Section S{label} is pointed at and does not exist")
    n_tables = len(re.findall(r"(?m)^\*\*Table \d+\.", md))
    for label in sorted({int(x) for x in re.findall(r"\bTables? S(\d+)", md)}):
        if label > n_tables:
            problems.append(f"Table S{label} is pointed at and the supplement has {n_tables} tables")
    return md, problems


def main() -> int:
    md, problems = build()
    if problems:
        print("refusing to write: " + "; ".join(sorted(set(problems))), file=sys.stderr)
        return 1
    OUT.write_text(md, encoding="utf-8")
    print(f"wrote {OUT} ({len(md.split())} words)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
