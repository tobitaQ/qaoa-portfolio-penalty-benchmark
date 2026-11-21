# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT

"""Recompute every E2 row's picks from its text, and its verdict from the picks.

The harness scores a row once, at the moment the answer comes back, and writes
the verdict into the same line. That is fine until the parser changes: when the
answer parser was rewritten, the tickers on disk changed and the verdicts next
to them did not, so a row could carry three valid tickers and no score at all.
The analyser then dropped those rows and reported a feasible count far below
the file's own.

The first version of this script recomputed the verdict from the tickers on
disk and trusted the tickers. One row of the Sonnet 4.6 withheld arm then kept
the six tickers the old parser's fallback had collected from an answer cut
mid-sentence, where the current parser reads three, and the arm reported 299
answers for 300. The record-level check of the system paper found it
(`experiments/system_paper/es4_second_study.py`, relation `answer-parse`). The
only thing on a row that is not derived is the text, so that is where this
starts now.

Parsing and scoring are pure functions of the text and the profile's lambda, so
both can be redone for every row from what is on disk. This rewrites the arm's file in
place with `feasible`, `g_F`, `rank`, `optimal`, `within_tau` and
`overlap_with_truth` recomputed for every row, and prints what moved. Run it
after any change to `parse_tickers`.

    python -m experiments.a2_app.e2_rescore --model sonnet46 --stated-objective
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.a1_reuse.probe_condition_changes import Instance, W1
from experiments.a2_app.e2_input_sensitivity import K, LAM_OF_RISK, parse_tickers

OUT = Path(__file__).parent / "results"
SCORES = ("g_F", "rank", "optimal", "within_tau", "overlap_with_truth")


def score(tickers: list[str], lam: float, inst: dict, truth: dict) -> dict:
    """The verdict for one answer: feasibility first, then the regret of the pick."""
    ins = inst[lam]
    tk = [str(t).strip().upper() for t in tickers]
    feasible = len(tk) == K and len(set(tk)) == K and all(t in ins.tickers for t in tk)
    rec: dict = {"feasible": feasible}
    if not feasible:
        return rec
    bits = np.array([1 if t in tk else 0 for t in ins.tickers])
    rg = ins.regret(int("".join(map(str, bits)), 2))
    rec.update({"g_F": rg["g_F"], "rank": rg["rank"], "optimal": rg["optimal"],
                "within_tau": rg["within_tau"],
                "overlap_with_truth": len(set(tk) & set(truth[lam]))})
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="haiku45")
    ap.add_argument("--stated-objective", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="report what would move, write nothing")
    a = ap.parse_args(argv)
    tag = f"{a.model}_stated" if a.stated_objective else a.model
    path = OUT / f"e2_llm_{tag}.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]

    inst = {lam: Instance(12, 0, W1, lam, K) for lam in sorted(set(LAM_OF_RISK.values()))}
    truth = {}
    for lam, ins in inst.items():
        bits = [int(b) for b in format(ins.optimum, f"0{ins.n}b")]
        truth[lam] = [t for t, b in zip(ins.tickers, bits) if b]

    prof = pd.read_csv(OUT / f"e2_profiles_{len(rows)}.csv").set_index("profile_id")
    moved = {"tickers": 0, "feasible": 0, "scored": 0, **{s: 0 for s in SCORES}}
    for r in rows:
        lam = float(prof.loc[r["profile_id"], "lam"])
        parsed = parse_tickers(r["text"])
        if parsed != r["tickers"]:
            moved["tickers"] += 1
            r["tickers"] = parsed
        new = score(r["tickers"], lam, inst, truth)
        if bool(r.get("feasible")) != new["feasible"]:
            moved["feasible"] += 1
        if new["feasible"] and any(s not in r for s in SCORES):
            moved["scored"] += 1
        for s in SCORES:
            if s in new and s in r and r[s] != new[s]:
                moved[s] += 1
            r.pop(s, None)
        r.update(new)
    print(f"{path.name}: {len(rows)} rows, {sum(r['feasible'] for r in rows)} feasible")
    print("changed:", {k: v for k, v in moved.items() if v})
    if a.dry_run:
        print("dry run: nothing written")
        return 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"rewrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
