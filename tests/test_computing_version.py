# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT

"""The 25-page version of the system paper (Computing) is a cut of the full-length draft.

It is not bound to the result files a second time: its tables must be the full-length draft's row
for row, its prose may carry no number that draft does not, its supplement is assembled from that
draft by a script, and its citations are renumbered from that draft's list. These tests pin each
of those and show that each check fails when it should.
"""
from __future__ import annotations

import importlib.util
import pathlib
import re

import pytest

SYS = pathlib.Path(__file__).resolve().parent.parent / "papers" / "system_paper"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SYS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cc():
    return _load("check_condensed")


@pytest.fixture(scope="module")
def acm():
    return _load("md_to_acm")


def test_the_short_text_is_bound_through_the_full_length_draft(cc) -> None:
    assert cc.check() == []


def test_a_retyped_number_a_changed_cell_and_a_dangling_pointer_are_each_caught(cc) -> None:
    md = cc.SHORT.read_text(encoding="utf-8")
    assert "relations catch 346 and the control catches 167" in md
    bad = cc.check(md.replace("relations catch 346 and the control catches 167", "relations catch 347 and the control catches 167"))
    assert any("347" in b for b in bad)
    row = "| T3 + artifacts | row-npz, npz-internal, seed-distinct (batch clause), identities (artifact clauses) | 10 | 346 | 135 |"
    assert row in md
    bad = cc.check(md.replace(row, row.replace("| 135 |", "| 136 |")))
    assert any(b.startswith("Table 2 is not Table 5") for b in bad)
    bad = cc.check(md.replace("(Section S13)", "(Section S19)", 1))
    assert any("Section S19" in b for b in bad)


def test_the_supplement_moves_every_table_the_short_text_drops(cc) -> None:
    built, problems = cc.supp.build()
    assert problems == []
    long_tables = cc.tables(cc.supp.LONG.read_text(encoding="utf-8"))
    moved = cc.tables(built)
    for n, label in cc.supp.TABLES.items():
        if label.startswith("S"):
            # Row for row, with only the pointers inside the cells rewritten.
            want = [cc.supp.remap(r, []) for r in long_tables[n]]
            assert moved[int(label[1:])] == want, f"Table {n} -> {label}"
    # No pointer of the full-length numbering survives the move by accident: "Table 14" was the
    # defect table there and no table of the short text.
    assert not re.search(r"(?<!\*\*)\bTables? (?:[7-9]|1\d)\b", built)   # captions aside
    assert "(Table S9, 227 s)" in built          # one table and a duration, not a list of two


def test_citations_are_renumbered_by_first_appearance_from_the_one_list(acm, cc) -> None:
    md = acm.renumber_citations(cc.SHORT.read_text(encoding="utf-8"))
    body, refs = md.split("\n## References\n")
    cited = [int(k) for m in acm._CITE.finditer(body) for k in re.split(r"\s*,\s*", m.group(1))]
    seen = list(dict.fromkeys(cited))
    assert seen == list(range(1, len(seen) + 1))
    assert re.findall(r"(?m)^\[(\d+)\] ", refs) == [str(k) for k in seen]
    assert refs.lstrip().startswith("[1] Tobita H (2026) Feasibility without preference")
    with pytest.raises(ValueError, match=r"\[99\] is cited"):
        acm.renumber_citations("text [99].\n")
