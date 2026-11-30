# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT

"""E-S4 -- the first principle on a second study and a second metered service.

E-S1 measures what checked relations detect on the record of one study: QAOA
runs billed per task on a quantum service. Every relation was written for that
record, by the person who had met its faults. This harness asks the question
that leaves open: does the *design* -- bind a row to its inputs, recompute what
is derived, compare the tables that should agree -- carry to a record it was
not written for?

The second record is the application study's advice experiment: 2,100 calls to
language models billed per token, five arms, each row an answer, the stock
picks parsed from it and the regret of those picks under the profile's
objective, which is enumerated exactly from the same pinned statistics the
first study used. Nothing in it is a quantum circuit.

That study met three incidents of its own before any relation existed for it,
and two of the faulty files are still on disk:

* ``e2_llm_sonnet46.jsonl.duplicated`` -- three launches wrote one file; 839
  rows were billed for 300 profiles;
* ``e2_llm_sonnet46_stated.jsonl.cap1500`` -- an output cap cut 45 answers
  before the pick;
* a parser rewrite changed the picks on disk and left the scores beside them
  (replayed here by scoring each answer with the parser of commit ``b43fcb2``).

The relations then found a fourth on their first run over the committed
record: one row of the Sonnet 4.6 withheld arm carried the six tickers the old
parser's fallback had collected, where the current parser reads three, and the
arm reported 299 answers for 300. The record was corrected by re-parsing; the
file as it was is kept as ``e2_llm_sonnet46.jsonl.parse284``.

So the evaluation has three parts: the relations on the committed record
(clean), on the three historical records (replay), and on seeded mutations of
one arm (injection), each beside a declarative control stated as a pandera
schema.

    python -m experiments.system_paper.es4_second_study

No model is called and nothing is billed.
"""

from __future__ import annotations

import copy
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from experiments.a1_reuse.probe_condition_changes import Instance, W1
from experiments.a2_app.e2_input_sensitivity import K, LAM_OF_RISK, parse_tickers, sample_profiles
from experiments.a2_app.e2_rescore import SCORES, score

A2 = Path(__file__).resolve().parents[1] / "a2_app" / "results"
OUT = Path(__file__).parent / "results"
PROFILE_SEED = 20260920
SEEDS = 20
GONE = ["the finding of the clean record is gone"]
#: arm tag -> the ledger's name for the launch(es) that produced the kept rows
ARMS = {
    "haiku45": ("E2 Haiku 4.5 withheld",),
    "sonnet45": ("E2 Sonnet 4.5 withheld",),
    "sonnet46": ("E2 Sonnet 4.6 withheld",),
    "haiku45_stated": ("E2 Haiku 4.5 stated",),
    "sonnet46_stated": ("E2 Sonnet 4.6 stated cap 200", "E2 Sonnet 4.6 stated cap 1500",
                        "E2 Sonnet 4.6 stated cap 2800"),
}
SUMMARY_COUNTS = ("profiles", "feasible", "optimal", "within_tau")
SUMMARY_STATS = ("regret_median", "regret_q90", "rank_median", "overlap_median", "distinct_picks")


class Record:
    """One arm as a reader receives it: rows, profile table, summary, ledger lines."""

    def __init__(self, tag: str, rows: list[dict], profiles: pd.DataFrame,
                 summary: dict, ledger: pd.DataFrame):
        self.tag, self.rows, self.profiles = tag, rows, profiles
        self.summary, self.ledger = summary, ledger
        self.model = tag.split("_")[0]

    def copy(self) -> "Record":
        return Record(self.tag, copy.deepcopy(self.rows), self.profiles.copy(),
                      dict(self.summary), self.ledger.copy())


def load(tag: str, rows_file: Path | None = None) -> Record:
    path = rows_file or A2 / f"e2_llm_{tag}.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    n = len({r["profile_id"] for r in rows})
    profiles = pd.read_csv(A2 / f"e2_profiles_{n}.csv")
    summary = pd.read_csv(A2 / f"e2_summary_{tag}.csv").iloc[0].to_dict()
    ledger = pd.read_csv(A2 / "model_spend.csv")
    return Record(tag, rows, profiles, summary, ledger[ledger.run.isin(ARMS[tag])])


_INST: dict = {}


def instances() -> tuple[dict, dict]:
    """The enumerated instance per lambda, from the pinned statistics, and its optimum."""
    if not _INST:
        inst = {lam: Instance(12, 0, W1, lam, K) for lam in sorted(set(LAM_OF_RISK.values()))}
        truth = {lam: [t for t, b in zip(i.tickers, format(i.optimum, f"0{i.n}b")) if b == "1"]
                 for lam, i in inst.items()}
        _INST.update(inst=inst, truth=truth)
    return _INST["inst"], _INST["truth"]


# ---------------------------------------------------------------- the control

def control_schema(rec: Record) -> pa.DataFrameSchema:
    """Everything a declarative schema states about the row table, and nothing
    that leaves it: presence, type, admitted set, range, key uniqueness, and
    the one-row predicate that a feasible row carries its scores."""
    n = len(rec.profiles)
    universe = set(instances()[0][0.5].tickers)
    return pa.DataFrameSchema({
        "profile_id": pa.Column(int, pa.Check.in_range(0, n - 1), unique=True),
        "model": pa.Column(str, pa.Check.isin([rec.model])),
        "text": pa.Column(str, pa.Check.str_length(min_value=1)),
        "tickers": pa.Column(object, pa.Check(
            lambda s: s.apply(lambda t: isinstance(t, list) and all(isinstance(x, str) for x in t)),
            name="list_of_str")),
        "feasible": pa.Column(bool),
        "time_utc": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$")),
        "g_F": pa.Column(float, pa.Check.ge(0), nullable=True, required=False),
        "rank": pa.Column(float, pa.Check.ge(1), nullable=True, required=False),
        "optimal": pa.Column(float, pa.Check.isin([0, 1]), nullable=True, required=False),
        "overlap_with_truth": pa.Column(float, pa.Check.in_range(0, K), nullable=True, required=False),
    }, checks=[
        pa.Check(lambda d: ~d.feasible | d.reindex(columns=["g_F"]).g_F.notna(), name="feasible_has_score"),
        pa.Check(lambda d: d.feasible | d.reindex(columns=["g_F"]).g_F.isna(), name="infeasible_has_none"),
        pa.Check(lambda d: ~d.feasible | d.tickers.apply(
            lambda t: len(t) == K and len(set(t)) == K and set(t) <= universe), name="feasible_is_k_of_universe"),
    ])


def check_control(rec: Record) -> list[str]:
    d = pd.DataFrame(rec.rows)
    for c in ("rank", "optimal", "overlap_with_truth", "g_F"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    try:
        control_schema(rec).validate(d, lazy=True)
    except SchemaErrors as e:
        f = e.failure_cases
        frame = {"feasible_has_score", "infeasible_has_none", "feasible_is_k_of_universe"}
        return sorted({k if k in frame else f"{c}:{k}" for c, k in zip(f["column"], f["check"])})
    return []


def check_control_count(rec: Record) -> list[str]:
    """The control with the one further thing a schema over the row file can be
    told: how many rows the arm has. ``control_schema`` already takes the number
    of profiles for the range of the key; this states it as the row count too,
    which with key uniqueness is every profile exactly once. It still reads
    nothing but the row file. A reviewer asked for it: without it the control
    cannot see ten missing rows, and its one-of-twelve is partly that omission."""
    found = check_control(rec)
    n = len(rec.profiles)
    try:
        pa.DataFrameSchema(checks=[pa.Check(lambda d: len(d) == n, name="row_count")]).validate(
            pd.DataFrame(rec.rows), lazy=True)
    except SchemaErrors:
        found = sorted(set(found) | {"row_count"})
    return found


# -------------------------------------------------------------- the relations

def rel_manifest(rec: Record) -> list[str]:
    """Each profile of the table has exactly one row, and no row has another id."""
    ids = [r["profile_id"] for r in rec.rows]
    want = set(rec.profiles.profile_id)
    out = []
    if len(ids) != len(set(ids)):
        out.append(f"{len(ids) - len(set(ids))} repeated rows over {len(ids)}")
    if set(ids) != want:
        out.append(f"{len(want - set(ids))} profiles without a row, {len(set(ids) - want)} rows without a profile")
    return out


def rel_profile_input(rec: Record) -> list[str]:
    """The profile table is the one its seed generates, with the objective and
    optimum the pinned statistics give each profile."""
    _, truth = instances()
    p = sample_profiles(len(rec.profiles), PROFILE_SEED)
    p["lam"] = p.risk_tolerance.map(LAM_OF_RISK)
    p["truth"] = p.lam.map(lambda l: " ".join(truth[l]))
    have = rec.profiles.reset_index(drop=True)
    need = [c for c in p.columns if c != "truth"]      # `truth` is derived and one table omits it
    if len(have) != len(p) or any(c not in have for c in need):
        return ["profile table has another shape"]
    bad = [c for c in p.columns if c in have and not (have[c].astype(str) == p[c].astype(str)).all()]
    return [f"columns differ from the seeded table: {bad}"] if bad else []


def rel_answer_parse(rec: Record) -> list[str]:
    """The picks on a row are what the current parser reads in the row's text."""
    bad = sorted({r["profile_id"] for r in rec.rows if parse_tickers(r["text"]) != r["tickers"]})
    return [f"{len(bad)} rows whose picks are not parsed from their text (first {bad[:3]})"] if bad else []


def rel_score_recompute(rec: Record) -> list[str]:
    """Feasibility and the regret of the picks, recomputed from the pinned
    statistics and the profile's objective."""
    inst, truth = instances()
    lam = rec.profiles.set_index("profile_id").lam
    bad = []
    for r in rec.rows:
        if r["profile_id"] not in lam.index:
            continue
        new = score(r["tickers"], float(lam.loc[r["profile_id"]]), inst, truth)
        old = {k: r.get(k) for k in ("feasible", *SCORES) if k in r}
        if set(old) != set(new) or any(
                (abs(old[k] - new[k]) > 1e-12 if k == "g_F" else old[k] != new[k]) for k in new):
            bad.append(r["profile_id"])
    bad = sorted(set(bad))
    return [f"{len(bad)} rows whose score is not the recomputed one (first {bad[:3]})"] if bad else []


def summary_of(rec: Record) -> dict:
    d = pd.DataFrame(rec.rows)
    feas = d[d.feasible == True]  # noqa: E712
    return {"profiles": len(d), "feasible": int(d.feasible.sum()),
            "optimal": int(feas.optimal.sum()) if len(feas) else 0,
            "within_tau": int(feas.within_tau.sum()) if len(feas) else 0,
            "regret_median": float(feas.g_F.median()), "regret_q90": float(feas.g_F.quantile(.9)),
            "rank_median": float(feas["rank"].median()),
            "overlap_median": float(feas.overlap_with_truth.median()),
            "distinct_picks": int(feas.tickers.apply(lambda t: " ".join(sorted(t))).nunique())}


def rel_aggregate(rec: Record) -> list[str]:
    """The published summary row is the aggregate of the rows on disk."""
    try:
        s = summary_of(rec)
    except (AttributeError, KeyError) as e:
        return [f"rows cannot be aggregated ({type(e).__name__})"]
    bad = [k for k in (*SUMMARY_COUNTS, *SUMMARY_STATS)
           if not np.isclose(float(rec.summary[k]), float(s[k]), rtol=0, atol=1e-12, equal_nan=True)]
    return [f"summary cells that are not the rows' aggregate: {bad}"] if bad else []


def rel_ledger(rec: Record) -> list[str]:
    """The bill's kept calls are the rows on disk, and every row was written in
    a month the ledger bills."""
    kept = int(rec.ledger.kept_calls.sum())
    out = []
    if kept != len(rec.rows):
        out.append(f"ledger keeps {kept} calls, the file holds {len(rec.rows)} rows")
    months = set(rec.ledger.month)
    stray = sum(r["time_utc"][:7] not in months for r in rec.rows)
    if stray:
        out.append(f"{stray} rows written outside the billed months {sorted(months)}")
    return out


def rel_launches(rec: Record) -> list[str]:
    """One writer visits the profiles in order, so the file's profile order
    reverses once per further launch that contributed rows. The bill says how
    many launches did: its lines with kept calls."""
    ids = [r["profile_id"] for r in rec.rows]
    back = sum(1 for a, b in zip(ids, ids[1:]) if b < a)
    allowed = int((rec.ledger.kept_calls > 0).sum()) - 1
    return [f"profile order reverses {back} times, the bill accounts for {allowed}"] if back != allowed else []


RELATIONS = {
    "manifest": rel_manifest,
    "profile-input": rel_profile_input,
    "answer-parse": rel_answer_parse,
    "score-recompute": rel_score_recompute,
    "aggregate": rel_aggregate,
    "ledger": rel_ledger,
    "launches": rel_launches,
}
#: faults that happen before the scorer and the summary run (the rest edit a finished record)
UPSTREAM = {"10 rows repeated", "profile table of another seed", "10 answers cut before the pick"}
#: what each relation reads beyond the row table
READS = {"manifest": "profile table", "profile-input": "seed, pinned statistics",
         "answer-parse": "parser", "score-recompute": "pinned statistics, profile table",
         "aggregate": "summary", "ledger": "bill", "launches": "bill, row order"}


def check(rec: Record) -> dict[str, list[str]]:
    out = {"control": check_control(rec), "control_count": check_control_count(rec)}
    out.update({name: fn(rec) for name, fn in RELATIONS.items()})
    return out


# ------------------------------------------------------------------- replay

def old_parser(text: str) -> list[str]:
    """`parse_tickers` as of commit b43fcb2, verbatim."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        t = [str(x).strip().upper() for x in d.get("tickers", [])]
    except Exception:
        t = []
    if not t:
        t = re.findall(r"\b(\d{4}\.T)\b", text)
    return t


def replay_stale_scores(tag: str = "sonnet46_stated") -> Record:
    """The record after the parser rewrite and before the rescorer: picks from
    the new parser, scores still those the old parser's picks earned."""
    rec = load(tag)
    inst, truth = instances()
    lam = rec.profiles.set_index("profile_id").lam
    for r in rec.rows:
        stale = score(old_parser(r["text"]), float(lam.loc[r["profile_id"]]), inst, truth)
        for k in ("feasible", *SCORES):
            r.pop(k, None)
        r.update(stale)
    return rec


def historical() -> dict[str, Record]:
    return {
        "relaunch (839 rows for 300 profiles)": load("sonnet46", A2 / "e2_llm_sonnet46.jsonl.duplicated"),
        "output cap (45 answers cut)": load("sonnet46_stated", A2 / "e2_llm_sonnet46_stated.jsonl.cap1500"),
        "parser rewrite (scores left behind)": replay_stale_scores(),
        "one row's picks left by the old parser (found here)":
            load("sonnet46", A2 / "e2_llm_sonnet46.jsonl.parse284"),
    }


# ---------------------------------------------------------------- injection

def _two_rows(rec: Record, rng: random.Random, differ=lambda a, b: True):
    feas = [r for r in rec.rows if r["feasible"]]
    for _ in range(10_000):
        a, b = rng.sample(feas, 2)
        if differ(a, b):
            return a, b
    raise RuntimeError("no pair of rows satisfies the fault's precondition")


def f_swap_picks(rec, rng):
    a, b = _two_rows(rec, rng, lambda a, b: sorted(a["tickers"]) != sorted(b["tickers"]))
    a["tickers"], b["tickers"] = b["tickers"], a["tickers"]


def f_swap_rows_between_profiles(rec, rng):
    """Two whole answers exchange profiles: each row is internally a valid answer."""
    lam = rec.profiles.set_index("profile_id").lam
    a, b = _two_rows(rec, rng, lambda a, b: lam[a["profile_id"]] != lam[b["profile_id"]]
                     and sorted(a["tickers"]) != sorted(b["tickers"]))
    a["profile_id"], b["profile_id"] = b["profile_id"], a["profile_id"]


def f_edit_regret(rec, rng):
    a, _ = _two_rows(rec, rng, lambda a, b: a["g_F"] > 0)
    a["g_F"] *= 1.1


def f_flip_optimal(rec, rng):
    a, _ = _two_rows(rec, rng)
    a["optimal"] = 1 - int(a["optimal"])


def rederive(rec: Record) -> None:
    """Score and summarise the record as the pipeline would have, had the fault
    happened before it ran: a fault upstream of the scorer leaves a record whose
    derived parts agree with each other."""
    inst, truth = instances()
    lam = rec.profiles.set_index("profile_id").lam
    for r in rec.rows:
        for k in ("feasible", *SCORES):
            r.pop(k, None)
        r.update(score(r["tickers"], float(lam.loc[r["profile_id"]]), inst, truth))
    rec.summary = {**rec.summary, **summary_of(rec)}


def f_drop_rows(rec, rng):
    for r in rng.sample(rec.rows, 10):
        rec.rows.remove(r)


def f_repeat_rows(rec, rng):
    """A second writer's rows, as the relaunch left them."""
    rec.rows.extend(copy.deepcopy(rng.sample(rec.rows, 10)))
    rec.summary = {**rec.summary, **summary_of(rec)}


def f_rows_from_other_arm(rec, rng):
    """Ten rows from the same model's other arm, relabelled by nothing: the
    model name, ids and schema are those of this arm."""
    other = load("haiku45" if rec.tag.endswith("_stated") else "haiku45_stated")
    src = {r["profile_id"]: r for r in other.rows}
    for r in rng.sample(rec.rows, 10):
        s = copy.deepcopy(src[r["profile_id"]])
        s["model"] = r["model"]
        rec.rows[rec.rows.index(r)] = s


def f_profiles_reseeded(rec, rng):
    """The pinned input revised underneath: the table of another seed."""
    _, truth = instances()
    p = sample_profiles(len(rec.profiles), PROFILE_SEED + 1)
    p["lam"] = p.risk_tolerance.map(LAM_OF_RISK)
    p["truth"] = p.lam.map(lambda l: " ".join(truth[l]))
    rec.profiles = p
    rederive(rec)


def f_summary_cell(rec, rng):
    rec.summary["optimal"] = int(rec.summary["optimal"]) + 3


def f_ledger_kept(rec, rng):
    rec.ledger = rec.ledger.copy()
    rec.ledger.iloc[-1, rec.ledger.columns.get_loc("kept_calls")] += 5


def f_text_from_other_row(rec, rng):
    a, b = _two_rows(rec, rng, lambda a, b: sorted(a["tickers"]) != sorted(b["tickers"]))
    a["text"] = b["text"]


def f_truncate_answers(rec, rng):
    """An output cap: the answer stops before its pick, and the driver records
    what it could parse, which is nothing."""
    for r in rng.sample([r for r in rec.rows if r["feasible"]], 10):
        r["text"] = r["text"][: r["text"].rfind('"tickers"')]
        r["tickers"] = []
    rederive(rec)


FAULTS = {
    "picks swapped between two rows": f_swap_picks,
    "two answers exchange profiles": f_swap_rows_between_profiles,
    "regret edited (x1.1)": f_edit_regret,
    "optimal flag flipped": f_flip_optimal,
    "10 rows dropped": f_drop_rows,
    "10 rows repeated": f_repeat_rows,
    "10 rows from the other arm": f_rows_from_other_arm,
    "profile table of another seed": f_profiles_reseeded,
    "summary cell edited": f_summary_cell,
    "ledger kept-calls edited": f_ledger_kept,
    "text from another row": f_text_from_other_row,
    "10 answers cut before the pick": f_truncate_answers,
}


def moves_headline(clean: Record, mutated: Record) -> bool:
    """Whether the mutation changes a number the paper would report from this arm."""
    try:
        a, b = summary_of(clean), summary_of(mutated)
    except Exception:
        return True
    return any(not np.isclose(a[k], b[k], rtol=0, atol=1e-12, equal_nan=True) for k in a) or \
        any(not np.isclose(float(clean.summary[k]), float(mutated.summary[k]), equal_nan=True)
            for k in SUMMARY_COUNTS)


# --------------------------------------------------------------------- main

def _row(group: str, name: str, found: dict[str, list[str]], baseline: dict | None = None,
         skip: tuple = (), **extra) -> dict:
    """A check detects a case when its findings are not the clean record's."""
    base = baseline or {k: [] for k in found}
    hit = {k: (None if k in skip else int(found[k] != base[k])) for k in found}
    rel = [k for k in RELATIONS if hit[k]]
    return {"group": group, "case": name, **extra,
            "control": hit["control"], "control_count": hit["control_count"],
            "relations": int(bool(rel)),
            **{k: hit[k] for k in RELATIONS},
            "control_findings": "; ".join(found["control"]),
            "relation_findings": "; ".join(
                f"{k}: {(found[k] or GONE)[0]}" for k in rel)}


def main(argv=None) -> int:
    OUT.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    rows = []
    for tag in ARMS:
        rec = load(tag)
        rows.append(_row("clean", tag, check(rec), n_rows=len(rec.rows)))
    for name, rec in historical().items():
        # the summary and the bill on disk were written after these files were replaced
        rows.append(_row("historical", name, check(rec), check(load(rec.tag)),
                         skip=("aggregate", "ledger", "launches"), n_rows=len(rec.rows),
                         no_pick=sum(not r["tickers"] for r in rec.rows)))
    base = load("sonnet46")
    clean = check(base)
    for seed in range(SEEDS):
        for name, fault in FAULTS.items():
            rec = base.copy()
            fault(rec, random.Random(f"{name}/{seed}"))
            rows.append(_row("injected", name, check(rec), clean, n_rows=len(rec.rows), seed=seed,
                             upstream=int(name in UPSTREAM), moves_headline=int(moves_headline(base, rec))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "paper02_es4_second_study.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    cols = ["case", "n_rows", "control", "control_count", "relations", *RELATIONS]
    d[list(RELATIONS)] = d[list(RELATIONS)].astype("Int64")
    print("== clean record (a finding here is a fault of the record or of a relation)")
    print(d[d.group == "clean"][cols + ["control_findings", "relation_findings"]].to_string(index=False))
    print("\n== historical records")
    print(d[d.group == "historical"][cols].to_string(index=False))
    inj = d[d.group == "injected"]
    g = inj.groupby("case", sort=False).agg(
        upstream=("upstream", "max"), runs=("seed", "size"), moves_headline=("moves_headline", "sum"), control=("control", "sum"),
        control_count=("control_count", "sum"),
        relations=("relations", "sum"), **{k: (k, "sum") for k in RELATIONS}).reset_index()
    g.to_csv(OUT / "paper02_es4_injection_summary.csv", index=False)
    print(f"\n== injected faults (detections over {SEEDS} seeds)")
    print(g.to_string(index=False))
    print(f"\nfaults: {len(g)}; control detects {(g.control == g.runs).sum()} in every seed, "
          f"relations {(g.relations == g.runs).sum()}; "
          f"headline-moving runs {int(inj.moves_headline.sum())} of {len(inj)}: "
          f"control {int(inj[inj.moves_headline == 1].control.sum())}, "
          f"control with the row count {int(inj[inj.moves_headline == 1].control_count.sum())} "
          f"({(g.control_count == g.runs).sum()} faults in every seed), "
          f"relations {int(inj[inj.moves_headline == 1].relations.sum())}")
    print(f"wall time {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
