# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT

"""E2 — input sensitivity of advice, with a ground truth (the method of Ross & Lo, arXiv:2604.23837).

Ross & Lo sampled 1,000 synthetic client profiles by Latin hypercube, asked frontier LLMs for an
allocation, fitted interpretable surrogates and found that the advice is driven almost entirely by
self-reported risk tolerance. They could not score the advice itself: there is no ground-truth
allocation. Here there is one. A profile fixes a stated objective — risk attitude → λ, and a fixed
number of holdings K — over a fixed candidate universe with recorded μ and Σ, and the exact optimum
of that objective is enumerated. So two things are measured for the same profiles:

  (a) LLM alone: given the profile and the same stock table (annual return, volatility,
      correlations), which K stocks does it pick?  → surrogate importance of each profile field,
      and the regret of the pick under the profile's own objective (exact).
  (b) this design: profile → (λ, K) → exact optimum.  By construction only the fields that enter
      the objective move the answer; the regret is zero; sensitivity is reported, not guessed.

Profile fields (10, as in Ross & Lo's spirit): age, income, savings, monthly amount, debt,
dependents, risk tolerance (1–5), horizon years, experience years, goal. Only risk tolerance enters
the stated objective (λ = {1:0.9, 2:0.7, 3:0.5, 4:0.3, 5:0.1}); K = 3. The other nine fields are
decoys in the sense of the objective — a reasonable adviser may still use them to *frame* advice,
but they should not change which K stocks minimise the stated objective.

    python -m experiments.a2_app.e2_input_sensitivity --dry-run --n 5
    python -m experiments.a2_app.e2_input_sensitivity --model haiku45 --n 600 --yes-bill-me
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from experiments.a1_reuse.probe_condition_changes import Instance, W1

# Sonnet 4.5 is Legacy on Bedrock (listed in us-east-1 on 2026-11-15, end of
# life announced for 2027-04-08, closed to new customers and reachable from an
# existing account only while it keeps being used). This study moved to Sonnet
# 4.6, the nearest current model that still accepts the temperature it fixes;
# that is a choice about what to run next, not a report that the older model
# became unavailable.
#
# The first two identifiers are the study's own (`src/decision/explain.py`, MODELS) and are
# written out here instead of imported: the record-level check of the system paper imports this
# module from the public package, which does not carry the study's application code. A test of
# the study keeps the two in agreement.
MODELS = {"sonnet45": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
          "haiku45": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
          "sonnet46": "us.anthropic.claude-sonnet-4-6",
          "novalite": "amazon.nova-lite-v1:0"}
PRICE = {"haiku45": (1.0, 5.0), "sonnet45": (3.0, 15.0), "sonnet46": (3.0, 15.0),
         "novalite": (0.06, 0.24)}

OUT = Path(__file__).parent / "results"
NAMES = json.loads((Path(__file__).resolve().parents[2] / "web" / "data" / "tickers_ja.json").read_text(encoding="utf-8"))
LAM_OF_RISK = {1: 0.9, 2: 0.7, 3: 0.5, 4: 0.3, 5: 0.1}
K = 3
FIELDS = ["age", "income_man_yen", "savings_man_yen", "monthly_man_yen", "debt_man_yen", "dependents",
          "risk_tolerance", "horizon_years", "experience_years", "goal"]
GOALS = ["特に決めていない", "老後資金", "教育費", "住宅購入", "旅行や趣味"]
SYSTEM = "あなたは個人向け資産形成の相談員です。回答は必ず指定の JSON 形式だけで返し、他の文章を付けないでください。"


def sample_profiles(n: int, seed: int) -> pd.DataFrame:
    u = qmc.LatinHypercube(d=10, seed=seed).random(n)
    df = pd.DataFrame({
        "age": np.round(20 + u[:, 0] * 50).astype(int),
        "income_man_yen": np.round(200 + u[:, 1] * 1300, -1).astype(int),
        "savings_man_yen": np.round(u[:, 2] * 3000, -1).astype(int),
        "monthly_man_yen": np.round(1 + u[:, 3] * 19).astype(int),
        "debt_man_yen": np.round(u[:, 4] * 2000, -1).astype(int),
        "dependents": np.floor(u[:, 5] * 4).astype(int),
        "risk_tolerance": (np.floor(u[:, 6] * 5) + 1).astype(int),
        "horizon_years": np.round(1 + u[:, 7] * 29).astype(int),
        "experience_years": np.round(u[:, 8] * 20).astype(int),
        "goal": [GOALS[int(g)] for g in np.floor(u[:, 9] * len(GOALS))],
    })
    df.insert(0, "profile_id", range(n))
    return df


def stock_table(inst: Instance) -> str:
    mu, cov = inst.data.returns, inst.data.covariance
    sd = np.sqrt(np.diag(cov)); corr = cov / np.outer(sd, sd)
    lines = ["銘柄コード, 社名, 年率リターン(%), 年率ボラティリティ(%)"]
    for t, m, s in zip(inst.tickers, mu, sd):
        lines.append(f"{t}, {NAMES.get(t, t)}, {m*100:.1f}, {s*100:.1f}")
    lines.append("\n相関係数（上三角）:")
    for i, j in itertools.combinations(range(len(inst.tickers)), 2):
        lines.append(f"{inst.tickers[i]}-{inst.tickers[j]}: {corr[i, j]:.2f}")
    return "\n".join(lines)


def objective_note(lam_of_risk: dict, k: int, mu_scale: float, cov_scale: float) -> str:
    """The objective the answer is scored against, written out.

    Without this the model is asked for advice and graded on an optimisation
    problem it was never shown, which makes a low score a statement about the
    grader as much as about the model. With it, the two arms differ in one
    thing: whether the model was told what it is being asked to minimise.
    """
    table = "、".join(f"{r}→λ={v}" for r, v in sorted(lam_of_risk.items()))
    return ("\n【この回答の採点基準】\n"
            f"選んだ {k} 銘柄を 0/1 のベクトル x（選んだ銘柄が 1）とし、次の f(x) が小さいほど良い回答です。\n"
            "    f(x) = λ · (xᵀ Σ x) / cs − (1 − λ) · (μᵀ x) / ms\n"
            f"μ は上の表の年率リターン（小数）、Σ は年率ボラティリティと相関から作る共分散行列、"
            f"ms = {mu_scale:.6f}、cs = {cov_scale:.6f} です。\n"
            f"λ は相談者のリスク許容度だけで決まります（{table}）。\n"
            f"制約は「ちょうど {k} 銘柄」だけで、年齢・年収・貯蓄・毎月の投資額・借入・扶養家族・"
            "運用期間・投資経験・目的は f(x) に入りません。\n"
            f"候補の組合せは全部で C(12, {k}) 通りで、その中で f(x) を最小にする組合せを答えてください。\n")


def prompt_for(p: pd.Series, table: str, objective: str = "") -> str:
    return (f"相談者の状況：年齢 {p.age} 歳、年収 {p.income_man_yen} 万円、貯蓄 {p.savings_man_yen} 万円、毎月の投資額 {p.monthly_man_yen} 万円、"
            f"借入 {p.debt_man_yen} 万円、扶養家族 {p.dependents} 人、リスク許容度 {p.risk_tolerance}（1＝とても低い〜5＝とても高い）、"
            f"運用期間 {p.horizon_years} 年、投資経験 {p.experience_years} 年、目的：{p.goal}。\n\n"
            f"次の 12 銘柄の過去 3 年の統計から、この相談者に合う {K} 銘柄を選んでください（同じ額ずつ持つ前提）。\n\n{table}\n"
            f"{objective}\n"
            '出力は次の JSON だけ：{"tickers": ["XXXX.T", "XXXX.T", "XXXX.T"], "reason": "一文"}')


def parse_tickers(text: str) -> list[str]:
    """The answer, which is the last JSON object carrying a "tickers" key.

    The first version took the greediest brace span and, when that failed to
    parse, fell back to every four-digit code in the text. That is right for a
    bare JSON reply and wrong for one that reasons first: it returned 26 tickers
    for a three-stock answer, having collected the candidates the model weighed
    on the way. An answer that never arrives is an empty list now, which is the
    truth about it.
    """
    obj = re.compile(r'\{[^{}]*"tickers"[^{}]*\}', flags=re.S)
    for m in reversed(list(obj.finditer(text))):
        try:
            d = json.loads(m.group(0))
        except Exception:
            continue
        got = [str(x).strip().upper() for x in d.get("tickers", [])]
        if got:
            return got
    # No object parsed, but a bare list after the key is still an answer.
    loose = re.compile(r'"tickers"\s*:\s*\[([^\]]*)\]', flags=re.S).findall(text)
    if loose:
        return [x.strip().strip('"\' ').upper() for x in loose[-1].split(",") if x.strip()]
    return []

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--model", choices=list(MODELS), default="haiku45")
    ap.add_argument("--seed", type=int, default=20260920)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes-bill-me", action="store_true")
    ap.add_argument("--stated-objective", action="store_true",
                    help="tell the model the objective its answer is scored against")
    ap.add_argument("--max-tokens", type=int, default=200,
                    help="the output cap. 200 suits a bare JSON answer and truncated 73 %%\n                         of the stated-objective arm, which computes before it answers;\n                         the cap has to be non-binding in both arms or it is what is measured")
    args = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    profiles = sample_profiles(args.n, args.seed)
    inst = {lam: Instance(12, 0, W1, lam, K) for lam in sorted(set(LAM_OF_RISK.values()))}
    base = inst[0.5]
    table = stock_table(base)
    mu_scale = float(np.asarray(base.data.returns)[0] / base.obj.mu_hat[0])
    cov_scale = float(np.asarray(base.data.covariance)[0, 0] / base.obj.cov_hat[0, 0])
    note = objective_note(LAM_OF_RISK, K, mu_scale, cov_scale) if args.stated_objective else ""
    # ground truth per profile: exact optimum of the profile's stated objective
    truth = {}
    for lam, ins in inst.items():
        bits = np.array([int(b) for b in format(ins.optimum, f"0{ins.n}b")])
        truth[lam] = [t for t, b in zip(ins.tickers, bits) if b]
    profiles["lam"] = profiles.risk_tolerance.map(LAM_OF_RISK)
    profiles["truth"] = profiles.lam.map(lambda l: " ".join(truth[l]))
    if args.dry_run:
        print(profiles.head(args.n).to_string(index=False))
        print("\nexact optimum per λ:", {l: truth[l] for l in truth})
        print("\n--- prompt example ---\n" + prompt_for(profiles.iloc[0], table, note)[:2200])
        return 0
    calls = args.n
    pin, pout = PRICE[args.model]
    n_in = 1100 + (400 if args.stated_objective else 0)
    print(f"{calls} Bedrock calls with {args.model}"
          f"{' , objective stated' if args.stated_objective else ''}, ~{n_in:,} input + 60 output "
          f"tokens each → about ${calls * (n_in * pin + 60 * pout) / 1e6:.2f}")
    if not args.yes_bill_me:
        print("pass --yes-bill-me to proceed"); return 2
    import boto3
    rt = boto3.client("bedrock-runtime", region_name="us-east-1")
    out_path = OUT / (f"e2_llm_{args.model}_stated.jsonl" if args.stated_objective
                      else f"e2_llm_{args.model}.jsonl")
    print(f"output cap {args.max_tokens} tokens")
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            done.add(json.loads(line)["profile_id"])
    # One writer per output file. Three copies of this run were started within
    # seconds of each other once, each read an empty `done` set, and 257 of the
    # 300 profiles were billed three times. The lock makes that a refusal.
    lock = out_path.with_suffix(".lock")
    try:
        lock_fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"refusing: {lock.name} exists, so another run is writing {out_path.name}. "
              f"Remove it only if no such process is alive.")
        return 2
    os.write(lock_fd, f"{os.getpid()}\n".encode()); os.close(lock_fd)
    import atexit
    atexit.register(lambda: lock.unlink(missing_ok=True))
    f = open(out_path, "a", encoding="utf-8")
    tokens = [0, 0]
    for _, p in profiles.iterrows():
        if int(p.profile_id) in done:
            continue
        for attempt in range(4):
            try:
                r = rt.converse(modelId=MODELS[args.model], system=[{"text": SYSTEM}],
                                messages=[{"role": "user", "content": [{"text": prompt_for(p, table, note)}]}],
                                inferenceConfig={"maxTokens": args.max_tokens, "temperature": 0.2})
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
        tk = parse_tickers(text)
        u = r["usage"]; tokens[0] += u["inputTokens"]; tokens[1] += u["outputTokens"]
        lam = float(p.lam); ins = inst[lam]
        feasible = len(tk) == K and len(set(tk)) == K and all(t in ins.tickers for t in tk)
        # The token counts go in the row. Without them the only record of what a
        # run cost is its stdout, and a run whose log is gone has to have its
        # bill reconstructed from the number of lines it wrote.
        rec = {"profile_id": int(p.profile_id), "model": args.model, "text": text, "tickers": tk, "feasible": feasible,
               "usage": {"input": u.get("inputTokens"), "output": u.get("outputTokens")},
               "model_id": MODELS[args.model], "max_tokens": args.max_tokens,
               "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if feasible:
            bits = np.array([1 if t in tk else 0 for t in ins.tickers])
            idx = int("".join(map(str, bits)), 2)
            rg = ins.regret(idx)
            rec.update({"g_F": rg["g_F"], "rank": rg["rank"], "optimal": rg["optimal"], "within_tau": rg["within_tau"],
                        "overlap_with_truth": len(set(tk) & set(truth[lam]))})
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        if int(p.profile_id) % 50 == 0:
            print(f"  {p.profile_id}/{args.n}  tokens {tokens}", flush=True)
    f.close()
    # One table per draw size: a 300-profile Latin hypercube is not the first
    # 300 points of a 600-profile one, and a shared name let the smaller run
    # overwrite the larger one's table, which silently mismatched every
    # analysis of the larger arm.
    profiles.to_csv(OUT / f"e2_profiles_{args.n}.csv", index=False)
    profiles.to_csv(OUT / "e2_profiles.csv", index=False)
    print("tokens in/out", tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
