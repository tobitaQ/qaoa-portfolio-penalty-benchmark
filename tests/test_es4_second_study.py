# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT
"""E-S4: the relations on the second study's record, fixed at what the paper reports."""

import random

import pytest

pytest.importorskip("pandera")
from experiments.system_paper import es4_second_study as S  # noqa: E402


def test_the_committed_record_is_clean():
    found = {tag: S.check(S.load(tag)) for tag in S.ARMS}
    assert all(not v for f in found.values() for v in f.values())


def test_the_record_as_first_checked_had_one_row_the_parser_no_longer_reads_that_way():
    rec = S.load("sonnet46", S.A2 / "e2_llm_sonnet46.jsonl.parse284")
    # the summary on disk is the corrected one, so only what reads the rows is asked
    assert S.check_control(rec) == [] and S.rel_score_recompute(rec) == []
    assert "[284]" in S.rel_answer_parse(rec)[0]


def test_the_relaunch_file_is_refused_by_the_manifest():
    rec = S.load("sonnet46", S.A2 / "e2_llm_sonnet46.jsonl.duplicated")
    assert S.rel_manifest(rec) == ["539 repeated rows over 839"]


def test_scores_left_by_the_old_parser_pass_the_control_and_fail_the_recomputation():
    rec = S.replay_stale_scores()
    assert S.check_control(rec) == []
    assert S.rel_score_recompute(rec)


def test_an_upstream_cut_is_detected_by_nothing():
    """The stated gap: the record does not say why an answer ended."""
    base = S.load("sonnet46")
    clean = S.check(base)
    rec = base.copy()
    S.FAULTS["10 answers cut before the pick"](rec, random.Random(0))
    assert S.check(rec) == clean


def test_a_reseeded_profile_table_is_caught_only_by_the_relation_that_regenerates_it():
    base = S.load("sonnet46")
    clean = S.check(base)
    rec = base.copy()
    S.FAULTS["profile table of another seed"](rec, random.Random(0))
    found = S.check(rec)
    assert [k for k in found if found[k] != clean[k]] == ["profile-input"]
