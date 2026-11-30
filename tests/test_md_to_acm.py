# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT

"""Regression tests for the Markdown -> acmart converter of the system paper.

The converter had no tests, and that is how it broke. It shares ``inline()``
with the numerical paper's converter, and when that pass started holding the
draft's own braces behind sentinels -- so that a set literal such as
``N in {12, 16, 20}`` survives -- it also escaped the braces of macros this
converter had already inserted. ``cite()`` ran first, so every bibliography
key came out as a literal ``\\cite\\{ref1\\}``. The reference guard refused to
write the LaTeX, which is the right failure, but it refused for two releases:
the shipped release carries a draft its own converter cannot rebuild. These
tests pin the pipeline order instead of the symptom.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def acm():
    """The system paper's converter, loaded by path like the paper's own tools."""
    spec = importlib.util.spec_from_file_location(
        "md_to_acm", ROOT / "papers" / "system_paper" / "md_to_acm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_citations_keep_their_macro_braces(acm) -> None:
    """A bracketed number becomes a \\cite whose braces LaTeX still reads."""
    out = acm.prose("The platform of [1] and the tracker of [2], [3].")
    assert r"\cite{ref1}" in out
    assert r"\cite{ref2}" in out and r"\cite{ref3}" in out
    assert r"\cite\{" not in out


def test_citation_with_a_locator_keeps_its_optional_argument(acm) -> None:
    """The locator reaches the optional argument as written, braces intact."""
    out = acm.prose("as [4, Sec. 3.2] reports")
    assert r"\cite[Sec. 3.2]{ref4}" in out
    assert r"\cite[" in out and r"\cite\[" not in out


def test_the_drafts_own_braces_are_escaped_exactly_once(acm) -> None:
    """Set literals reach the PDF as braces, not as a line break plus a group."""
    out = acm.prose("sizes N in {12, 16, 20} were run")
    assert r"\{12, 16, 20\}" in out
    assert r"\\{" not in out and r"\\}" not in out


def test_the_whole_draft_converts_and_every_entry_is_cited(acm) -> None:
    """The guard that caught the escaped keys, run over the real manuscript."""
    md = acm.SRC.read_text(encoding="utf-8")
    assert acm.check_references(md, acm.convert(md)) == []


def test_the_springer_target_writes_the_back_matter_the_journal_asks_for(acm) -> None:
    """The Journal of Supercomputing: abstract of at most 150 words, four to six
    keywords, a Declarations section before the references, DOIs as links, and
    every entry still cited. The target is module state, so it is put back."""
    md = acm.SRC.read_text(encoding="utf-8")
    abstract = md.split("## Abstract")[1].split("**Keywords.**")[0]
    assert 100 <= len(abstract.split()) <= 150
    keywords = md.split("**Keywords.**")[1].split("\n\n")[0]
    assert 4 <= len(keywords.split(";")) <= 6
    acm.TARGET = "sn"
    try:
        tex = acm.convert(acm.springer_references(md))
    finally:
        acm.TARGET = "acm"
    assert tex.startswith(r"\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}")
    assert tex.index(r"\backmatter") < tex.index(r"\section*{Declarations}") \
        < tex.index(r"\begin{thebibliography}")
    # Each declaration is a run-in head of the class, like the availability one:
    # as bold text the first lost its indent after the heading and the rest kept theirs.
    for head in ("Funding", "Competing interests", "Ethics approval and consent",
                 "Author contributions"):
        assert rf"\bmhead{{{head}}}" in tex
    assert r"\bmhead{Data and code availability}" in tex and r"\Description" not in tex
    bib = tex.split(r"\begin{thebibliography}")[1]
    assert "doi:10." not in bib and "https://doi.org/10.5281/zenodo.24032941" in bib
    assert "submitted to" not in bib          # the list holds published work only
    # Springer basic form: surname and initials, the year in parentheses, no quoted titles.
    assert r"\bibitem{ref1} Tobita H (2026) " in bib and "``Feasibility" not in bib
    assert "vol. " not in bib and " and W. Mauerer" not in bib
    assert acm.check_references(md, tex) == []


def test_the_springer_list_cannot_drift_from_the_drafts(acm) -> None:
    """The restyled list is a second copy; a DOI corrected in the draft alone,
    or an entry added to it, stops the Springer build instead of going out stale."""
    md = acm.SRC.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[2\] identifiers differ"):
        acm.springer_references(md.replace("doi:10.1049/qtc2.12012", "doi:10.1049/qtc2.12013"))
    with pytest.raises(ValueError, match=r"\[9\] does not open with 'Mauerer'"):
        acm.springer_references(md.replace("[9] V. Gierisch and W. Mauerer", "[9] W. Mauerer and V. Gierisch"))
    extra = md.replace("\n[2] B. Weder", "\n[46] A. Nobody, \"Nothing,\" 2026.\n\n[2] B. Weder", 1)
    with pytest.raises(ValueError, match="numbers 46 entries"):
        acm.springer_references(extra)
    supp = (acm.HERE / "system_paper_supplement.md").read_text(encoding="utf-8")
    assert "Amazon Web Services (2026)" in acm.springer_references(supp, supplement=True)
