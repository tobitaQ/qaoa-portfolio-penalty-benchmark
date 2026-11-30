# Supplementary Material: A Verifiable and Cost-Controlled Experiment Platform for Cloud Quantum Optimization Benchmarks

**Author.** Hiroaki Tobita, Advanced Institute of Industrial Technology, Tokyo, Japan.

## Abstract

This supplement holds the parts of the paper's record that a reader needs in order to reproduce or audit it, but not in order to follow it. Sections S1 to S8 give the infrastructure footprint and the provider-side controls as of September 2026, the service-side task ledger, the commands every table came from with what each took in wall-clock, the three column-coverage passes, the secondary analysis the record allowed, the itemized cloud spend, the stopping-stage figure, and the detections by perturbation size. Sections S9 to S14 give in full what the main text summarizes: the 13 relations with their tolerances (S9), the design and the remaining results of the fault injection (S10) and of the guard and cost-control measurements (S11), the reconstruction of the released package at three levels (S12), the implementation defects of the numerical study beside the checks that now hold them (S13), and the gaps in the platform found while writing, with the limitations in full (S14). Section, table and reference numbers without an S prefix refer to the main text.

**Keywords.** reproducibility; experiment management; quantum cloud services

---

## 1. The CDK footprint

Two stacks, region-pinned to `us-east-1` (Braket has no endpoint in the project's default region,
which a first deployment discovered as a DNS failure before any task was submitted). `QfrBraketStack`:
one S3 bucket (AES-256, public access blocked, SSL enforced, 90-day lifecycle) and one IAM role
scoped to Braket and that bucket. `QfrMonitoringStack`: two Budgets, $50 monthly and $50 Braket-only,
with notifications at 50/80/100 % actual and 100 % forecast. Three account-level preconditions are
documented manual steps because no synthesis or test reveals them: the Braket service-linked role is
not created on first use; the default region has no endpoint; the hardware provider's agreement is a
console click. The retained footprint carries no idle charge. A per-QPU spending limit
(`AWS::Braket::SpendingLimit`) is a one-resource addition and is the "both" configuration of
Section S11.2 as infrastructure; the stacks do not declare one, and the $1.00 limit of Section S11.2 was
created through the API for that observation and left in place, which a reader reproducing the
observation should know: the account it was created on still refuses an IonQ task whose estimate
exceeds $1.00.

### 1.1 Provider-side controls (Amazon Braket, as of September 2026)

**Table 1. Four mechanisms, not one under four names: a per-device spending limit the provider
operates, a sample deployment the customer runs, a budget that notifies, and a client-side timeout
that bounds only how long the caller waits. Table 4's "cap" is the first; Table 5 measures the
second.**

| Kind | Control | Scope | When it acts | Observed here |
|---|---|---|---|---|
| service, per device | spending limit (`CreateSpendingLimit`, Nov. 2025): rejects a task whose list-price estimate exceeds the remaining cap | on-demand QPU tasks only; the API refuses to create one for a simulator | at task creation | created ($1.00 on IonQ Forte-1); the simulator refusal observed; the QPU rejection pending device availability (Sec. 5.2) |
| account, detective | AWS Budgets: notification at a threshold; optional action attaching an IAM deny | whole account | data lag of hours | deployed as notification only |
| account, detective | AWS Braket cost-control solution (May 2023) [33]: EventBridge task-state events → Lambda → DynamoDB running cost → notification or IAM deny on `braket:CreateQuantumTask` | simulators, QPUs, hybrid jobs | near real time; "a few" tasks may be created before the denial propagates | deployed for Sec. 5.2 and destroyed: as documented it metered nothing (400 tasks passed); fixed, five runs denied 41–92 tasks (median 47) past the limit, 6–56 (median 10) past the alarm |
| client, not a charge control | `poll_timeout_seconds` of the PennyLane–Braket device. In `AwsQuantumTask._wait_for_completion` (SDK 1.125) the timeout ends the polling loop, logs a warning and returns `None`; the task keeps running on the service and keeps accruing its charge. Cancelling is a separate call, `AwsQuantumTask.cancel()` | the caller's process, waiting for one task | while waiting for a result | set to 3,600 s here against the library's 432,000 s (five-day) default; nothing in this project reached it |

### 1.2 The cost-control deployment

Upstream commit `19eaad6` of `aws-samples/cost-control-for-amazon-braket`, deployed 2026-09-17 in
`us-east-1` only with a $0.30 monthly and $3 all-time limit and the denial targeted at the project's
IAM user, then destroyed. Three changes, kept as a patch in the repository (`cdk/cost_control_patch/`):
Lambda images built for x86_64 instead of arm64 (the build host has no arm64 emulation);
`NUMBA_CACHE_DIR=/tmp/numba` on the task-logger function, without which the function fails on import;
and, for the repetitions only, the monthly alarm's evaluation window shortened from 24 h to 5 min so
that a cleared running cost allows the alarm to return to OK between runs (`datapoints_to_alarm` stays 1,
so the latency to ALARM is unchanged). Between runs the denial was detached by hand—the sample
detaches only on a transition to OK—and the running-cost table emptied.
The stacks create an EventBridge bus and two rules, five Lambda functions, two DynamoDB tables, seven
CloudWatch alarms, a dashboard, an SNS topic and one managed policy (`Deny braket:CreateQuantumTask`).
Destroying them requires detaching that policy from the controlled identities first and deleting the
event-bus stack last.

## 2. The task ledger

`sv1_task_ledger.py` groups the archived SV1 task records (1,299 tasks) into runs by submission
time and counts analytic against sampling tasks. Run 1 (2026-08-09, N = 8 pilot): 227 tasks, 50
analytic and 177 sampling, 177,000 shots. Run 2 (the same after `frozen_angles`): 204 tasks for four
sizes, 200 analytic and 4 sampling. The ledger is the service-side member of the three-way agreement
of Table S8.

## 3. Reproduction commands for the main text

These are the commands the tables came from, with what each took in wall-clock. The first group runs
on a CPU and bills nothing: a reader who wants to re-derive one table runs one of these, and
`es3_reconstruction.py` is the one that plays the reader (Section S12.4 reports what it costs). The two
at the end bill the account they are run in and create a spending limit in it; they are recorded so
that a reader knows what produced the cells Table 4 marks as observed on the service, not so that the
reader repeats them.

```
# ~12 min, CPU
python -m experiments.system_paper.es1_fault_injection
# ~25 min: the same 13 checks on the five committed clean records
python -m experiments.system_paper.es1_fault_injection --clean-records
# ~2.5 h: column coverage (133 columns) + 300 random mutations
# (both need the per-run artifacts: e1_runs*.npz, about 100 MB, from the Zenodo deposit
#  of the numerical study, doi:10.5281/zenodo.24032941)
python -m experiments.system_paper.es1_random_faults --faults 300
# ~1.8 h: the held-out draw, after the relations were frozen (last row of Table S6)
python -m experiments.system_paper.es1_random_faults --faults 300 \
    --seed 7 --tag heldout --no-coverage
# ~1 h each: the same on a sibling record (--record _e5 or _e3_lbfgs; outputs carry the suffix)
python -m experiments.system_paper.es1_fault_injection --record _e5
python -m experiments.system_paper.es1_random_faults --record _e5 --faults 300 --tag e5
python -m experiments.system_paper.es1_random_faults --record _e5 --faults 300 \
    --seed 7 --tag e5_heldout --no-coverage
python -m experiments.system_paper.es1_tiers --record _e5
# ~1.8 h (N = 20 is 94 min of tape construction); --sizes 8 runs in 1 min
python -m experiments.system_paper.es2_guard_stages
# Table 5 from the committed task records of the six runs (seconds, no AWS)
python -m experiments.system_paper.es2_cost_control_aggregate
# ~15 min with a warm pip cache; clones the public package
python -m experiments.system_paper.es3_reconstruction
# ~7 min: the v1.2 block of Table S9 (the archived release)
python -m experiments.system_paper.es3_reconstruction --tag v1.2 --out-suffix _v12 \
    --only clone venv tests level1 level2 status
# ~4 min: level 3 on v1.2, the 24-run block of Table S9 and its column agreement
python -m experiments.system_paper.es3_reconstruction --tag v1.2 --out-suffix _v12level3 \
    --only clone venv level3
# seconds: the tier count of Table 2 from the detection matrix, the mutation files and the
# clause-source replays (es1_clause_sources.py, ~2.5 h on the main record, ~20 min on a sibling)
python -m experiments.system_paper.es1_clause_sources --injected
python -m experiments.system_paper.es1_clause_sources --seed 2026 --faults 300
python -m experiments.system_paper.es1_clause_sources --seed 7 --faults 300 --skip-coverage \
    --tag _heldout --expect-tag _heldout
python -m experiments.system_paper.es1_tiers
# seconds each: the declarative control run as the library it stands for (Section S10.2).
# Needs requirements-control.txt; the mutation replay refuses to write unless it
# reproduces the committed stream.
python -m experiments.system_paper.es1_pandera_compare
python -m experiments.system_paper.es1_pandera_mutations --faults 300 --seed 2026
python -m experiments.system_paper.es1_pandera_mutations --faults 300 --seed 7 \
    --skip-coverage --expect-tag _heldout --tag _heldout
python -m experiments.system_paper.es1_pandera_compare --record _e5
python -m experiments.system_paper.es1_pandera_mutations --record _e5 --faults 300 \
    --seed 2026 --expect-tag _e5 --tag _e5
# under 1 min: Table 6, the seven relations and their control on the second study's record
# (calls no model; needs requirements-control.txt)
python -m experiments.system_paper.es4_second_study
python -m pytest -q tests/test_es1_fault_injection.py tests/test_es1_random_faults.py \
    tests/test_es2_guard_stages.py tests/test_es2_cost_control_aggregate.py \
    tests/test_es3_reconstruction.py tests/test_run_status.py \
    tests/test_es1_pandera_control.py tests/test_es4_second_study.py

# The two that bill. Each creates tasks in the account whose credentials it finds, and the
# first also creates a $1.00 spending limit on IonQ Forte-1. Nothing above needs either.
# the sampling fallback re-observed on SV1 (~$0.67) and the spending-limit request
python -m experiments.system_paper.es2_observe_cloud --s3-bucket <bucket> --yes-bill-me
# one repetition of the account-level control, after deploying cdk/cost_control_patch/
# (up to --max-tasks tasks, 400 by default, ~$1.50 on SV1)
python -m experiments.system_paper.es2_observe_cost_control --s3-bucket <bucket> --yes-bill-me
```

## 4. The column-coverage passes

The column coverage of Section S10.2 was scanned three times, because the first pass's
uncovered list told us which columns an additional identity could bind; the relations were developed
against the first two passes and the third is the final one. Four columns (`p_layers`, `steps`,
`stepsize`, `status`) were bound in the second pass by adding them to the manifest relation's list
of columns that have to hold one value across the file, which is why the last column of the table is
smaller than the increase: 47 + 4 + 52 = 103 and 47 + 4 + 63 = 114.

**Table 2. Column coverage of the relations over the 133 columns of the run row, the reference row
and the artifact; the one column empty on every row is excluded. Each pass is a committed scan of the
whole record. The last column counts the columns no other relation binds.**

| Pass | Checks | Covered | Covered by `identities` alone |
|---|---|---:|---:|
| 1 | 12 relations without the identity check | 47 / 132 | 0 |
| 2 | + identities (Q_τ, P_τ/P_opt, rank, D and the offset magnitude, best expectation, uniform baselines, Sharpe constancy) | 103 / 132 | 52 |
| 3 | + shot-level successes, fractions, distinct shots, probability sums, portfolio metrics from the pinned statistics, reference row against its own cardinality minima and stored f | 114 / 132 | 63 |

## 5. Secondary analysis from the record

A record bound to its inputs (P1) has a use the three evaluations do not measure: it answers
questions that were not asked when it was written. Two such questions arose while planning the work
that follows this paper—whether a stored portfolio survives a change of market window, risk
aversion, cardinality or universe, and what a second, sector-level constraint does to the problem
of [33]—and both were settled from the committed record alone, in minutes of CPU, with no quantum
run and no cloud task, because the record carries the best feasible portfolio of every run, the
stored final state, and the enumerated feasible set of every instance. The answers are about
portfolios and belong to the studies they re-scoped, not in this paper. What belongs in this paper is their cost and
their check. Both were checked the way Section S10.1 checks the record: re-scoring the stored
portfolios under *unchanged* conditions reproduced the recorded g_F, rank and f on all 826 rows with
no mismatch; the enumerated objective agreed with every stored feasible-set value to 2·10⁻¹⁶; and
the single-constraint critical weight recomputed by the new code equalled the reference file's on
all 30 instances. The scripts and their result files are in the package (`experiments/a1_reuse/`,
`experiments/a3_constraints/`). Two studies were re-scoped in minutes, because every run was already
bound to its inputs and to an exact reference, and the re-scoring could be checked against values
the record already held.

## 6. The cloud spend

**Table 3. Cloud tasks paid for, by what they were paid for. Each cost is the row's task count at SV1's $0.00375 per task—the three-second minimum—rounded to the cent, and *this paper*'s total is the sum of those rounded figures; the rounded sum of 1,249 tasks is $4.68. The last two rows are the provider's billing console and are not derived from a count.**

| What | Tasks | Cost |
|---|---:|---:|
| the sampling-fallback observation on SV1 (Section S11.2) | 178 | $0.67 |
| the account-level cost control as documented, the deployment that metered nothing (Section S11.2) | 400 | $1.50 |
| the same control with its import fixed, the five repetitions of Table 5 of the main text | 671 | $2.52 |
| the IonQ spending-limit probe: limit created, device never online (Section S11.2) | 0 | $0.00 |
| **this paper** | **1,249** | **$4.69** |
| the numerical study [33]: SV1 and IonQ arms, 2026-08 to 2026-09 | — | $37.90 |
| **the project on Amazon Braket, to date** | — | **$42.59** |

## 7. Where each misconfiguration stops, as a figure

The figure draws the N = 8 cells of Table 4 of the main text: the stage at which each
misconfiguration stops under each of the four guard configurations, with the list-price bill.

![Fig. 1. Where each misconfiguration stops under the four guard configurations (N = 8, list prices). Nothing is carried by color: the marker's shape is the guard configuration and its fill the outcome—open for nothing wasted, grey for a correct call with a costly default, solid for wasted spend or the baseline file lost. Provenance marks as in Table 4 of the main text: ‡ observed on Amazon Braket, § counted as circuits and converted at one task per circuit, † the provider's documented behaviour; t = tasks.](figures/fig_guard_stages.pdf)

## 8. Detection by the magnitude of a perturbation

Section S10.2 states the relations' detection rate by the size of the perturbation.
Table S4 gives the counts behind it, for both draws, over every operator that perturbs a value—a
run-table cell, a reference cell, an artifact element or a derived statistic; a count can only move
by ±1, and those are the first row.

**Table 4. Random perturbations by magnitude, both draws: how many were drawn and how many the
relations detected. 10⁻⁹ is the relative tolerance of the numerical relations.**

| Magnitude | Main draw: n | Main draw: detected | Held-out: n | Held-out: detected |
|---|---:|---:|---:|---:|
| ±1 (a count) | 5 | 5 (100 %) | 5 | 5 (100 %) |
| 10⁻⁹ | 51 | 24 (47 %) | 32 | 16 (50 %) |
| 10⁻⁶ | 38 | 30 (79 %) | 53 | 47 (89 %) |
| 10⁻³ | 42 | 34 (81 %) | 46 | 34 (74 %) |
| 10⁻¹ | 46 | 37 (80 %) | 51 | 44 (86 %) |

## 9. The 13 relations in full

**The relations.** Figure 1 places them. Each of the 13 is implemented as a function that returns the
rows on which it does not hold. Most are consistency conditions that a correct record satisfies
outright; three clauses are diagnostics that a correct record can in principle trip, and they are
marked as such below, so the set is 13 checks instead of 13 invariants. Section S10.1 lists them as the
checks of E-S1 and gives the stage at which each runs. Each is marked with what a violation means:
**[E]** exact—the two sides are equal or the record is inconsistent; **[N]** numerical—one side
is recomputed and compared within the tolerance given; **[S]** statistical—a rule a correct record
can fail, so a finding is a suspicion and not a proof. Several relations hold clauses of more than
one kind and carry more than one mark; where they do, the clauses are named.

1. *schema* **[E]**—every required column is present and filled on every completed run.
2. *manifest* **[E]**—each (N, instance) block holds exactly the (penalty, seed) cells its
   reference row prescribes, and the file carries one window and one specification version.
3. *penalty* **[N]**—the penalty value is the one its label names (relative 10⁻¹²), and the
   recorded A/A_crit is their quotient (10⁻⁹).
4. *reference-row* **[E]**—the instance quantities copied onto a run row equal the reference row's,
   bit for bit: both are the same float64 written twice.
5. *input-digest* **[E]**—the digest on the reference row and on every run row is the digest of the
   pinned statistics.
6. *reference-input* **[E]**—the reference row is what those statistics give when the feasible
   set is enumerated again. It is worth separating from 4: *reference-row* compares two stored
   copies of the same value, whereas this one compares a stored value with a freshly computed one. The
   harness computes it bit for bit with no tolerance. On the two hosts the numerical study compared,
   the objective values of the enumeration were bit-identical and only quantities computed through
   the BLAS (the Sharpe ratio) and through libm (Q_τ) differed by a few units in the last place [1],
   which is why those are numerical relations under 10 and this one is exact; a reader whose host
   does not reproduce the enumeration bit for bit should expect this relation to report, as Section
   5.3's state columns do for a change of precision.
7. *scorer* **[N]**—the solver's best shot, its energy, and the scorer's decomposition agree
   (relative 10⁻⁶ between the solver's energy and the scorer's, 10⁻⁹ within the scorer), and g_F and
   g_off follow from f, f\*, Δ_F and A (10⁻⁹).
8. *row-npz* **[E/N]**—the row and its artifact describe the same run: the angle vectors and the
   shot totals bit for bit, P_F and P_opt as sums of the stored probabilities at a relative 10⁻¹².
9. *npz-internal* **[E/N/S]**—the artifact is self-consistent: the trajectory starts at the initial
   angles (bit for bit), the convergence curve ends at the final expectation (10⁻¹²), the stored
   probabilities are a sub-distribution, and the Hamiltonian scale on the row is the one in the
   artifact. One additional clause is a diagnostic instead of an identity: the final angles have to differ
   from the trajectory's first point, which a run stopped at a stationary point could legitimately
   violate but which no run of this record does, and which is what an optimizer handed a
   non-differentiable array produces (Section S13, defect 1).
10. *identities* **[N]**—every column that is a function of other recorded values equals that
    function, at a relative 10⁻⁹ with an absolute floor of 10⁻¹⁵, which is the ulp scale the
    numerical study reports between libm builds:
    Q_τ(S) of P_τ; P_τ and P_opt of the stored probabilities and f; the rank of the best feasible
    shot; the shot-level success counts of the stored batch; D and the offset magnitude |E_A(x\*)|; the best expectation of the
    stored convergence; the portfolio metrics of the pinned statistics; and, on the reference row,
    the penalty scales of its own cardinality minima and the uniform baselines of its counts.
11. *state-batch* **[S]**—two shot-count summaries agree with the probabilities the *final* state
    recorded for them: the smaller one-sided
    exact binomial tail of the feasible and of the optimum count under S × P_F and S × P_opt is at
    least 10⁻⁹. It is not a test that the batch is a draw from the final state: a fault that moves
    probability between infeasible solutions, or between feasible ones that are not the optimum,
    leaves both counts where they were and passes. That is one threshold per *count*, so a count is rejected with probability up to
    2 × 10⁻⁹ and a row, which carries two, with probability up to 4 × 10⁻⁹. And within each
    (N, penalty) block of at least 10 runs whose final P_F actually varies, the feasible fraction
    correlates with final P_F above 0.9 and at least as well as with initial P_F.
12. *seed-distinct* **[E/S]**—two runs of one cell that differ only in seed have different initial
    angles and different shot batches. Neither clause follows from the mathematics of a continuous
    distribution: a pseudo-random generator is a finite map, and nothing in it forbids two seeds from
    agreeing. The angle clause is exact *in the scope of this record* and no wider—the generator is
    `numpy.random.default_rng` (PCG64), the draw is `uniform(0, π, 2p)`, and for the five seeds
    42–46 at p = 1…4 the vectors are pairwise distinct, which a test asserts. Outside that scope it
    is a diagnostic. The batch clause is a diagnostic everywhere: two batches are discrete objects and
    can coincide without a defect when the state is concentrated on few outcomes. It is the batch
    clause that fires on `shot_seed_noop`, in three instances; the angle clause has never fired,
    which is what the `shot_seed` defect predicts, since that defect left the angles alone.
13. *state-recompute* **[N]**—the state re-simulated at the recorded final angles reproduces the
    stored probabilities to 10⁻⁵ absolute; E1 ran in single precision on a GPU and the check in
    double precision on a CPU, which agree to about 10⁻⁶, whereas a substituted state is off by O(1).

**What the three kinds mean for a reader of a finding.** A violation of an exact relation between two stored copies is a defect in the record: nothing but a wrong write produces it; where the exact relation recomputes (6), it presupposes the deterministic enumeration stated there, and a different host is the other explanation. A violation of a numerical relation is a
defect unless the record was produced under conditions the tolerance does not cover, which is why
each tolerance above is stated with the arithmetic it allows for. A violation of a statistical rule
is a *suspicion*: a correct record can produce one, and the threshold indicates how unlikely that is. For
the binomial tails the bound is a union bound over the counts actually tested, at 2 × 10⁻⁹ each:
this record carries two counts on each of 2,565 rows, so 5,130 tests bound the chance that any fires
on a correct record at 1.03 × 10⁻⁵. The true rate is smaller, because the tails of a discrete
distribution do not reach their threshold, but the bound is what the design guarantees. It covers
those counts and nothing else. The three diagnostics carry no such bound and are not meant to. The correlation floor
of 0.9 was read off the clean record's 19 blocks—three sizes with six penalty labels each,
and an *A0* block that only N = 12 has, because that is the size where A_crit is zero for some
instances—whose correlations run from 0.983 to 0.999.
It is a property of blocks of this size and spread instead of a constant. Two guards are part of
the rule: a block of fewer than 10 runs is not tested, and neither is one in which final P_F does
not vary at all. A third condition is not enforced and should be, since a block whose runs all have nearly the same
P_F carries little information about the correlation, and a correct record of that shape would fail
the rule. A per-block clause without a stated error rate belongs behind a warning instead of a
refusal, and the aggregation now reports it as one (below; it refused on it until `v1.3`, Table S13,
gap 9)—the paper's own example of a design the evaluation did not catch because the evaluation
never built such a block. Two seeds carrying the same shot batch is possible without a defect
whenever the state is concentrated. And a run whose final angles equal its trajectory's first point
is what an optimizer handed a non-differentiable array produces, but also what a run stopped at a
stationary point would look like. Each reports something to inspect. Section S10.2 reports the one
false alarm the binomial test produced before its threshold was corrected, and the five clean records
on which no check fires at all.

**Where the batch-against-state rule applies.** *state-batch* compares a batch with the distribution the
same run recorded, which requires that distribution to be exact—it is, because the state comes
from a state-vector simulator that computes it. On hardware the recorded ideal state is not the
distribution the device sampled, and a failure would mean noise as readily as a mix-up; the relation
holds for the simulator arms this paper checks and is not claimed for hardware, where it would have
to be restated against a noise model or dropped.

**What P1 prevents, automatically and otherwise.** Before it reads a number, the aggregation runs seven validation routines over the two CSVs—six in
`v1.2`; when the pinned statistics for the record's window are not on disk, the seventh, the input
relation, reports itself as not verified, and the aggregation refuses on that as on a violation—and a record that fails one does not reach a table: `analyze_e1`
names the routine and exits with a nonzero status unless told `--allow-inconsistent`. Against the numbering
above, what runs is

- five checks entire: 1 *schema*, 3 *penalty*, 4 *reference-row*, 7 *scorer*, and 5 *input-digest*—the relation that catches a record built from an input the
  published statistics no longer hold (Section S10.2), which the first release of the gate did not run;
- the binomial clause of 11 *state-batch*, whose false-alarm rate is stated above; and
- a seventh routine for the range and ordering clauses that 7 and 10 carry and that Section S10.1's
  control states as families—probabilities between 0 and 1, optimum ≤ within-τ ≤ feasible ≤ shots,
  P_opt ≤ P_τ ≤ P_F, f\* ≤ f of the best feasible shot.

It is seven routines over selected clauses, then, not 7 of the 13. The block-level
correlation clause of 11—the diagnostic that a block's feasible fractions should track the final
state's P_F instead of the initial state's—has no stated false-alarm rate, so the aggregation
reports it and does not refuse on it. What does not run: 2 *manifest*, which needs no other file but
which a reproduction of one block fails by design; 6 and 13, which re-enumerate from the pinned
statistics or re-simulate; 8 and 9, which read the artifact; and the clauses of 10 and 12 that do—the parts of *identities* that recompute from stored convergence, and the batch half of
*seed-distinct*. Those are the separate command of Section S3, and the
README gives the order. One implementation serves both (`src/record_checks.py`), so the gate and the
checker cannot drift. Section S13 places each of the numerical study's seven defects beside the check that holds its class now: three are held, one of those by a diagnostic clause, and four by none.

**What P1 does not prevent.** A fault that preserves every relation is invisible: a consistent
substitution of the input statistics *and* the reference *and* every run computed from them is a
different, internally consistent experiment. The relations bind the record to itself and to the
pinned inputs; they cannot establish whether those inputs are the ones the experiment meant to use. Nor,
for the committed record, can they establish that the run read them at the time: the `input_digest` column
was appended to that record after the fact, computed from the statistics the package publishes
(Availability), so it certifies that the published record and the published statistics correspond
and not that a run in 2026-09 consulted the file now beside it. A record written with the column
from the first run carries both; this one carries the first. The gap that led to it is gap 1 of Table S13.

## 10. E-S1: design and results in full

### 10.1 Design

**Subject.** The committed E1 record: 2,565 run rows, 90 reference rows, 2,565 artifacts, the derived
statistics of the 2023-08-06 → 2026-08-05 window.

**Checks.** Thirteen functions, one per relation of Section 3.1, run in stage order so that the
cheapest that can see a fault sees it first:

- *file*—schema, manifest.
- *row*—penalty, reference-row, scorer.
- *input*—input-digest recomputes the content digest of μ and Σ from the derived statistics and
  compares it with the one on the reference row and on every run row; reference-input re-enumerates
  the feasible set from those statistics alone, as a clone would.
- *artifact*—row-npz, npz-internal.
- *row*, again—identities, the recomputed columns of relation 10.
- *statistical*—state-batch has two clauses of different kinds, and the difference matters. The
  per-count clause is a test: the smaller exact one-sided binomial tail under the recorded
  probability, flagging below 10⁻⁹, which is a false-alarm rate conditional on the null model of
  i.i.d. sampling at that probability and bounds the 5,130 counts of this record at 1.03·10⁻⁵. The
  per-block clause is not: requiring the feasible fraction of a (N, penalty) block of 45 to 150 runs
  to correlate with final P_F above 0.9, and above its correlation with initial P_F, is a threshold
  read off the clean record, with no stated error rate. The same holds of *seed-distinct* and of the
  identity clauses: the union bound above covers the binomial clause and nothing else.
- *block*—seed-distinct.
- *recompute*—state-recompute re-simulates, per size, the reference instance's A_heur seed-42 run and four
  spaced runs per N, at their recorded final angles, on `lightning.qubit` in double precision, and
  compares the feasible probabilities with the stored ones at 10⁻⁵—15 of the 2,565 runs, a
sample whose reach this evaluation therefore does not measure (Section S10.2). E1 ran in single
precision on a GPU, so agreement to about 10⁻⁶ is expected and a swapped state is off by O(1).

**Faults.** Ten, each applied to an in-memory copy of the record (Table S5). Four reproduce defects
that occurred in the project; six are mix-ups a user of the code base can make. The harness's first
pass is the clean record, on which every check has to return nothing.

**Table 5. Injected faults. Each changes only the records its row names, leaving the rest of the copy
as committed; "the row" is the run row and "the artifact" its `.npz`. Section S10.2 shows where that
partial reach matters.**

| Fault | What is changed | Origin |
|---|---|---|
| price_perturbation | one asset's mean return in the derived statistics × (1 + 10⁻⁶) | the provider's 4.2·10⁻⁷ revision, 2026-08 |
| window_mixin | one run of the prior-window replication (E5) pasted over the same cell of the main file, run id included | plausible merge error |
| optimizer_mixin | one run of the E3 L-BFGS-B arm pasted the same way | plausible merge error |
| label_swap | the A_margin and A_heur rows of one (instance, seed) relabelled | setting mix-up |
| angle_swap | initial and final angles exchanged in the row and in the artifact | handoff error |
| batch_from_initial | every row's shot summary — feasible, within-τ and optimum counts — redrawn as one multinomial over the *initial* state, keeping the counts nested; the artifact's shot arrays left as recorded | the E3 L-BFGS-B wrapper defect [1, Sec. VI-C] |
| evaluator_from_Q | f of the best feasible shot replaced by its penalised energy, g_F recomputed | an evaluator fed the QUBO matrix |
| column_drop | the `final_P_F` column removed | the E4 `write_csv` defect |
| shot_seed_noop | seed 43's shot batch replaced by seed 42's in three instances, summary columns copied | the `shot_seed` defect [1, Sec. VI-C] |
| reference_stale | the reference f\* of one instance × (1 + 10⁻⁹) | a stale regeneration |

**Controls and measures.** Three configurations. The *naive* pipeline reads the CSV and computes
the study's headline numbers with no check but the schema. The *declarative* control is the
vocabulary of a data-quality library, applied generously and in eight families. The name in italics
is the tag Tables 1 and S6 report the family by.

- *schema*: presence and completeness of every required column.
- *dtype*: the declared type of each column.
- *set*: the admitted values of a categorical column.
- *unique*: the run id, the (N, instance, penalty, seed) key, and the shot summary within one cell.
- *single*: the expected number of rows, and the columns that have to hold one value across the file
  (the window, the specification version, the optimizer, the backend, the precision, the shot count).
- *range*: probabilities between 0 and 1, counts non-negative, a probability sum of 1 ± 10⁻⁴.
- *pair* and *band*: two columns of one row against each other—feasible shots ≤ shots, optimum
  shots ≤ within-τ shots ≤ feasible shots, P_opt ≤ P_τ ≤ P_F, rank ≤ |F|, f\* ≤ f of the best
  feasible shot—and, where the row computes the width itself, the feasible-shot fraction within
  five binomial standard deviations of final P_F. *conditional* is the same shape with the label
  deciding which column the value has to equal.
- *fk*: after a join with the reference table—which such a library can do, though Deequ's
  single-table vocabulary cannot—the instance quantities copied onto each run row equal the
  reference row they came from.

**What the declarative control is, exactly.** It is stated twice. The vocabulary is written out over
the run table in pandas, and the same expectations are also built as a `pandera` schema and
validated with the library (`es1_pandera_control.py`), so that what is reported is a run of the
library and not a description of one. The vocabulary was taken from Deequ's constraint set [16] and
from the built-in checks of Pandera [17] (`equal_to`, `not_equal_to`, the four order
comparisons, `in_range`, `isin`/`notin`, `str_*`, `is_monotonic`, `unique_values_eq`, with
nullability, dtype, uniqueness, and strictness declared on the schema); the schema was run on Pandera
0.35.0, which needs no change to the pinned pandas or numpy and so sits in
`requirements-control.txt` instead of in the reproduction's own pinned list. Deequ is not run: it
would put a JVM in front of a CSV, and that is an argument about Deequ's dependencies and not about
Pandera's. The reading is deliberately
generous: every
constraint either tool can state over these columns is granted, including Pandera's whole-frame
checks and a join with the reference table, which Deequ's single-table vocabulary does not offer. Two
things are *not* granted, and they are the boundary the comparison measures: an expectation on an
aggregate, because in this record the aggregates are the results being checked; and a custom Python
function that opens another file—the artifact, the pinned statistics—because that function is the
verification relation itself, and granting it would make the control a re-implementation of the
treatment. What the control therefore measures is not what Pandera can execute, which is anything,
but how far an expectation stated in the declarative vocabulary over the run table reaches into this
record. Section S10.2 reports what the two statements of the control detect. They agree everywhere, which shows that the two statements implement the same expectations; whether
that set is the right boundary for the comparison is the separate question answered above. The *relations* configuration runs all 13. For each fault
we record which checks fail, the first failing check and its stage, and how many of 30 headline
numbers moved (per N and per penalty setting: the median g_off, median g_F, mean feasible fraction,
median final P_F, and the number of runs with an optimum hit)—that is, whether a reported metric would have changed had nothing flagged it.

**Random mutations and column coverage.** The 10 faults are ours, which leaves the
objection that the checks were written for them. Two additional measurements use the same record and
the same checks. *Column coverage*: for every column of the run row, the reference row and the
artifact (133 in all; the one that is empty on every row is reported as not applicable, and a
mutation that lands on it in the random draw below is counted as undetected), one random cell is
perturbed—a value by 10⁻³ relative, a count by ±1, a flag
by negation, a string by a different value—and a column counts as *covered* if some check fails.
*Random mutations*: 300 mutations are drawn with a seeded generator from 10 operators (a cell
perturbed by δ ∈ {10⁻⁹, 10⁻⁶, 10⁻³, 10⁻¹}; a cell replaced by another row's; a row's metrics copied
onto another row; a row deleted; the penalty labels of a block permuted; a reference cell perturbed;
an artifact element perturbed; two artifacts exchanged; one entry of the derived statistics
perturbed; a column dropped), each applied to a copy and run through the cheap checks. Both were run
three times, because the first pass's uncovered list told us which columns an additional identity could
bind; the passes are reported in that order. Because the checks were developed against that draw, a
fourth run of the mutation harness was made after they were frozen: 300 additional mutations from the
same operators with a different seed, run once, with nothing changed in the checks afterwards.

*A fault injected by re-running.* The three operators that reach outside the run table edit a record
that already exists, so none of them can move a headline number, which is a function of the run
table alone. The fault that the project encountered—rows computed from an input the published
statistics no longer hold—is injected the way it happened: one mean return of the pinned
statistics is perturbed by a relative δ ∈ {0, 10⁻⁹, 10⁻⁶, 10⁻³, 10⁻¹}, every row of two N = 12
instances is re-run from the perturbed file (every penalty setting the specification gives them,
five seeds), and those rows and their reference are spliced into the committed record, which is then
read beside the *published* statistics. Two instance pairs with no instance in common were used,
each perturbing a different asset that both of its instances hold: instances 0 and 1 (60 runs)
and instances 2 and 3 (45 runs, because one of the two has A_crit = 0 and the cross runs
three penalty settings there instead of six). Two conditions are checked before any number is read,
because the first three attempts at this experiment failed them silently: the re-run has to hold the
backend, precision, steps, depth, shots, and optimizer the committed record holds, or the splice is
visible to a uniformity check and the experiment measures the backend; and it has to cover each
instance entirely, or the instance's remaining rows retain the old digest beside the new reference.
The measures are the re-run rows whose stored state differs from the committed ones, the headline
numbers moved and the largest relative change among them, the relations that fire, and both
statements of the declarative control; the δ = 0 rung is the control for the re-run itself.

### 10.2 Results

Where a headline number moves, a declared expectation over the run
table is nearly the relations' equal: of 600 random mutations, 52 move one, and the relations catch
51 of them against the declarative control's 49 (Table S6). That closeness does not extend to the
table as a whole: of the 432 mutations that edit the run or reference table, the relations catch 346
and the control 167, and Table 2 shows where the difference comes from—128 of it from clauses that
read nothing the control does not read, expectations the control did not declare; 12 from
recomputing portfolio metrics from the pinned statistics; and 39 from comparing the edited table
with the artifact. Of the 168 mutations confined to a file the table does not hold, the control
catches none and the relations 135, 51 of them through the digest of the inputs and the rest by
reading the artifacts. And the fault that the project encountered, a record re-run from a revised input, moves published numbers from δ = 10⁻⁶ up, leaves every
expectation over the table satisfied up to a tenth of a mean return (Table 3), and was passed by the aggregation gate as first released; the gate now refuses it (Tables 1, 2, 3, and S6).

The clean record passes all 13 checks. Table 1 gives the matrix.


Three observations.

*Detection is at the cheapest stage that can see the fault.* Six faults stop at the file or row
stage, before any artifact is opened; one (price_perturbation) stops at the input stage, where the
content digest is recomputed from the derived statistics in 1.2 s for all 90 instances and 2,565
rows; the two that require the artifacts (angle_swap, batch_from_initial) stop at the artifact stage;
one (shot_seed_noop) reaches the statistical stage, where it fails both the batch's binomial test and
the diagnostic that two seeds should carry two batches. The harness records what each check costs on
each record (`paper02_es1_finding_counts.csv`), and the spread is three orders of magnitude: on the
clean record the schema takes 0.009 s, the whole set 46.6 s, and most of that is the three checks
that derive instead of compare—reference-input re-enumerates every feasible set from the pinned
statistics (10.5 s), identities recomputes every derived column (10.3 s), and state-recompute
re-simulates the sampled states (13.1 s). The two that re-derive from outside the record—reference-input and state-recompute—are redundant for every fault: each confirmed a fault a
cheaper check had already flagged.

*Seven of 10 faults move headline numbers silently.* The largest is the replay of the E3 L-BFGS-B
defect: drawing every batch from the initial state moves 12 of 30 headline numbers (the
feasible-fraction mean and the optimum-hit count of every size and penalty setting), and the naive
pipeline reports them as the study's results. label_swap moves four—the A_heur-versus-A_margin contrast that is the numerical study's
main finding—and passes every check a schema-only pipeline has. Only column_drop is visible to the
naive pipeline, because a missing column is the one fault that a CSV reader cannot ignore.

*Two changes the evaluation made to the harness.* The first pass of this harness carried only an
instance digest, a hash of the ticker set, and a 10⁻⁶ relative change to one mean return in the
derived statistics passed every relation that reads the record; it was caught only by re-enumerating
the reference from the statistics (f\* of instance 7 at N = 12 moves from −0.24331838 to
−0.24331874). The digest bound the record to *which* inputs, not to their values, which is less than
P1 as stated in Section 3.1 requires. A content digest of μ and Σ (`input_digest`) was added to
every run row and reference row—appended to the committed files from the pinned statistics,
without re-running anything—together with the input-digest relation, and the same fault now fails
on 1,009 records at the input stage in 1.2 s, with reference-input confirming it in 9.7 s (10.5 s on the clean record above: separate runs of one check; Table S13, gap 1). The second change removed a false
positive: a first version of state-batch used a five-sigma band around S × P_opt with a floor of one
shot and flagged one clean N = 20 run whose batch held two optimum shots against an expectation of
0.1—a 0.5 % event, and with 2,565 runs an expected occurrence. The exact binomial tail with a
threshold of 10⁻⁹ over the record's 5,130 counts replaced it; it still reports 2,299 findings under
batch_from_initial and three under shot_seed_noop.

*Where an expectation stated over the table stops.* The declarative control of Section S10.1—the
vocabulary of a data-quality library over the run table, applied generously—catches 8 of the
10 faults where the schema-only pipeline catches one: both pasted rows, because each makes a column
take two values where the file has to hold one (`data_start` and `data_end`; `optimizer` and `steps`);
the stale reference, after a join with the reference table; the dropped column; the evaluator fed
the QUBO matrix, where f of the best feasible shot falls below the instance's optimum on 2,463 rows
and g_F turns negative; the relabelled penalty, as a conditional equality between a label and a
column of the same row; the re-used shot batch, as two runs of one cell carrying one shot summary;
and the batch drawn from the initial state, by a band of five binomial standard deviations around
final P_F that holds on every clean row and fails on 2,319 faulted ones. The two it misses are
missed for where the value lives, not for the vocabulary: the revised statistic is caught by
recomputing a content digest of the pinned file, and the exchanged angles inside the artifact, where
the stored trajectory no longer begins at the recorded initial angles (`npz-internal`, confirmed by
`state-recompute`)—neither value is in the table, so no predicate over its columns reaches either,
however expressive. That increment is narrow: everything else the control reaches is a relation we
would now declare instead of write by hand, and, as Section S10.1 sets the comparison up, the
8-against-10 shows where a *declared* expectation over the run table reaches in this record, not
that a library could not run these two checks as custom code.

*The control, run as the library.* That 8-of-10 is the vocabulary written out in pandas, and a
reader may reasonably ask whether a boundary we drew ourselves is a fair stand-in for the library
they would reach for. Built as a `pandera` schema and validated with Pandera 0.35.0, the same
expectations return the same verdict on all 11 rows of Table 1—the same eight faults, the same
two missed, and the same families firing on each—and no finding on the committed record. On the
mutations the agreement holds per operator and in both draws: 81 of 300 in the main draw and 86 of 300 in the
held-out draw, the counts the written-out control reaches, and none of the 168 mutations that touch
a file the table does not hold. The two faults both statements of the control miss, a perturbed
input statistic and an exchanged pair of angles, are missed for the reason the boundary names:
reaching them means opening the pinned statistics or the stored artifact, and that is a relation
instead of an expectation. `check_tables.py` binds this agreement, so a later change to either
statement that broke it would fail the manuscript's own checker.

*What Table 1 shows for batch_from_initial, and why.* The replay draws the three nested counts—optimum ⊆ within τ ⊆ feasible—from one multinomial over the initial state, because the defect drew
one batch from one wrong state and its counts were therefore mutually consistent; drawn
independently they break that ordering, and a pipeline then catches the injection on an
inconsistency the defect never produced. The replay rewrites the row's shot summary and leaves the
artifact's shot arrays as recorded, and this is a limit of the record instead of a choice: the
`.npz` stores the probabilities of the feasible set, not the full state, so a batch over all 2^N
outcomes cannot be redrawn from the initial state out of the record alone. `row-npz` and
`identities` therefore fail on a mismatch between row and artifact that the defect itself never had,
and `row-npz` is the first failing check for a reason the defect never gave anyone. The check that
sees the defect as it occurred is `state-batch`, which compares the batch with the state the same
run recorded: 2,299 findings on 2,252 of the 2,565 rows and on all 19 (N, penalty) blocks,
whose feasible fraction tracks the initial state instead of the final one—the check that caught
the defect in the numerical study (Table S12, defect 7), and the one that stays when the artifact is
made to agree. For this row of Table 1 the *Also failing* column, not the first one, carries the
claim.

*What kind of rule catches each fault.* In the sense of Section 3.1, six faults are caught by an exact relation, a plain inconsistency between two recorded things with no tolerance involved: both pasted rows against the manifest, the stale reference against the run rows, the revised statistic against the digest of the pinned file, the exchanged angles against the artifact's own trajectory, and the missing column against the schema. Two are caught by a numerical relation, where every record agrees and the value is nevertheless wrong, so only a recomputation finds it: the relabelled penalty and the evaluator fed the QUBO matrix. Two are caught by a statistical rule: the copied shot batch, by the binomial tail and by the diagnostic that two seeds should carry two batches, and the batch drawn from the initial state, for which no pair of records disagrees once the replay is faithful.
These cases require different kinds of evidence, which is why the record stores the state and not only the summary. It also fixes what those last two findings are: a suspicion a reader then confirms, which
is how the `shot_seed` defect was actually settled, by comparing two sweeps that should have
differed and did not.

*Two more records, injected into.* Everything above—the 10 faults, the Pandera comparison, the
600 mutations and the tier count—is a measurement on one record. The same harness was then run,
changed only in which record it loads, on two sibling records the same driver produced: the
prior-window replication E5 (300 runs; a different market window, so different pinned statistics,
references, and digests) and the L-BFGS-B arm of E3 (300 runs; a different optimizer). The two arms
have the same shape, so the seeded draw gives them the same 600 mutations, and what differs is the
record they land on. On both, the 10 faults are detected 10 of 10, each by the same first
relation as on the main record; the declarative control catches the same eight and misses the same
two; and the Pandera schema agrees with the hand-written control on every row of the matrix and on
every mutation. Of E5's 600 mutations 486 are detected (82 % and 80 % in the two draws), of the
L-BFGS-B arm's 490 (83 % and 80 %). Of the 93 E5 mutations that move a headline number the relations
catch 92 and the control 90; of the arm's 95, 94, and 93. Of the 170 that reach outside the table, in
each record, the relations catch 131 and 133 and the control none; the tiers of Table 2 detect 8, 9, 10, and 10 of the faults on both; inside the run table 291, 302, 355, and 355 of 430 on E5 and 292, 303, 357, and 357 of 430 on the arm; outside it 0, 53, 131, and 131 on E5 and 0, 53, 133, and 133 on the arm. The one headline-moving miss on each is the same 10⁻⁹ perturbation of a feasible-shot fraction
as on the main record. Three perturbed input statistics per record are not detected, and should not
be: each is a covariance entry of two assets that no instance of these records holds together—10
instances per size cover 1,170 of the 1,225 asset pairs where the main record's 30 cover all—and the digest binds the inputs a run read, not the file. The mutation files carry the suffixes
`_e5` and `_e3_lbfgs`.

*Five clean records, not one.* Zero false positives above is a statement about the records the
faults were injected into. The same 13 checks were then run, with nothing injected, on every
record the same driver produced and committed: the prior-window replication (300 runs
whose market window, pinned statistics, references and digests all differ), the two E3 optimizer
arms (300 runs each, ADAM 0.03 × 100 and L-BFGS-B), and the pilot block (36 runs, one seed). Over
3,501 runs, 186 reference rows and 3,501 artifacts, across two market windows and three optimizer
settings, **no relation reports a finding**. What that does and does not establish: the tolerances
and the statistical threshold were set on the first of these records, and at a binomial threshold of
10⁻⁹ over a few thousand counts per record a rate of zero is what the threshold was chosen to produce. The
other four records add that relations calibrated on one record do not fire on four they were not
calibrated on, one of them from a different market window with its own statistics, references and
digests; the two of them that the faults were also injected into show, above, the same detections. Two things had to change for that measurement to mean
anything, and both were in the checker instead of in the records: the manifest relation compared
every block against E1's own six-setting penalty grid, where an arm may run two of the six, and now
reads the grid the arm's own manifest records; and one identity read a column the pilot, written
before that column existed, does not carry, where absence is the schema relation's business. Neither
changes a cell of Table 1.

**Column coverage and random mutations.** The relations bind 114 of the record's 132 value-carrying
columns (of 133 columns, one is empty on every row). Before the evaluation they bound 47; the
identity check of Section 3.1, written in two rounds in response to the first coverage pass, binds
63 that no other relation does, and four more (`p_layers`, `steps`, `stepsize`, `status`) joined the
manifest relation's list of columns that have to hold one value across the file. Table S2 of the
supplement gives the three passes. The 18 columns that remain uncovered are of three kinds: seven only a re-simulation can bind (the full-state expectations at the initial and final angles and the interior of the trajectory and of the convergence curve), eight record *how long* or *how many* instead of *what* (timings and evaluation counts), and three could be bound and are not (the best shot including infeasible ones, the objective of every feasible solution, and a best-expectation column that is empty on all but 10 rows). Of the 300 random mutations, 236 (79 %) were detected; of the 26 that moved a
headline number—the mutations that would have changed something the paper reports—**25 were
caught**, and the one that was not moved a feasible-shot fraction by 10⁻⁹ relative, which moved a
mean by 10⁻¹² (Table S6). Those 26 are not evenly spread—17 are permuted penalty
labels, 5 deleted rows and 2 copied metrics—so the figure is mostly about three operators that move
a block of the record at once.

The declarative control detects 81 of the 300, and **24 of the 26 that move a headline** against the
relations' 25. On this mutation set it is barely worse, and Table S6 shows why: what moves a headline in this evaluation is a block of the table changing at once, which an expectation over the table sees. The two separate
elsewhere. Of the 52 perturbed artifacts, the 15 exchanged artifacts and the 24 perturbed inputs—91 mutations that touch a file the table does not contain—the control detects none and the
relations detect 71. None of those 91 moved a headline number, and that is not a fact about the draw: the headline
numbers are computed from the run table alone, and these three operators change an artifact or a
pinned statistic and leave every row as it was, so none of them *can* move one. The gap this leaves
is real and Section S10.2 closes it, in Table 3, with a fault that does move a headline—one
where the wrong input produced the rows instead of being edited beside them, which is the shape
the two defects of the project that moved reported numbers actually had. Detection depends on magnitude as the tolerances imply: 100 % for a count moved by one, 79–81 % at 10⁻⁶ to 10⁻¹, 47 % at 10⁻⁹, which is the relative tolerance itself (Table S4 gives the counts for both draws). Of the 64
missed, 38 touch the unbindable columns above, 19 are 10⁻⁹ perturbations of bound columns, and seven
sit inside a stated tolerance (a probability sum of 1 ± 10⁻⁴ replaced by another row's; an interior
value of the stored f that is neither an extremum nor the selected solution). Every operator that
changes *which* record a value belongs to—a swapped artifact, a copied row, a deleted row, a
permuted label, a perturbed input—was detected in 100 % of its draws.

**What these rates are a rate of, and a held-out draw.** The 300 mutations were drawn once and then used three times, and between passes the relations changed (Section S10.1). The 79 % is therefore the rate of the final
relations on the mutation set they were developed against, not an estimate of their rate on faults
nobody has seen. So, with the relations frozen and nothing changed in them afterwards, the same
harness drew 300 more from the same operators with a different seed and ran them once: **245 (82 %)
detected**, and of the 26 that moved a headline number, **26 were caught** (Table S6, last row;
`paper02_es1_random_faults_heldout.csv`). The control detects 86 and 25 of the 26. The 77 mutations
that touch a file the run table does not contain—a perturbed artifact, an exchanged artifact, a
perturbed input—are caught 64 times by the relations and never by the control, the same separation
the 10 faults show. What this does not remove is that the mutation operators are ours, so both rates
are conditioned on a distribution of faults we chose, and that the tolerances were set on this
record.

**Table 6. 300 random mutations by operator, final pass. "Declarative" is the control of Section S10.1
on the same mutations; "Moved" counts the mutations that changed a headline number and "Missed"
those of them the relations did not catch. The last row is the held-out draw. Run as a Pandera schema instead of being written out, the control detects the same number for every operator of both draws:
81 in the main draw and 86 in the held-out one.**

| Operator | n | Detected | Declarative | Moved | Missed |
|---|---:|---:|---:|---:|---:|
| cell perturbed (δ ∈ {10⁻⁹, 10⁻⁶, 10⁻³, 10⁻¹}) | 80 | 52 | 16 | 1 | 1 |
| cell replaced by another row's | 30 | 20 | 2 | 0 | 0 |
| row's metrics copied onto another row | 13 | 13 | 13 | 2 | 0 |
| row deleted | 15 | 15 | 15 | 5 | 0 |
| penalty labels of a block permuted | 18 | 18 | 18 | 17 | 0 |
| reference cell perturbed | 26 | 22 | 5 | 0 | 0 |
| artifact element perturbed | 52 | 32 | 0 | 0 | 0 |
| two artifacts exchanged | 15 | 15 | 0 | 0 | 0 |
| derived statistic perturbed | 24 | 24 | 0 | 0 | 0 |
| column dropped | 27 | 25 | 12 | 1 | 0 |
| **all** | **300** | **236 (79 %)** | **81** | **26** | **1** |
| **all, held-out draw (seed 7, relations frozen)** | **300** | **245 (82 %)** | **86** | **26** | **0** |


*What each kind of record buys.* Thirteen relations detecting 10 of 10 indicates how many checks there are, not which records they need. Table 2 re-counts every detection by the record the detecting
clause read, in four nested tiers, with the declarative control on the row of the files it reads.
Table 2 shows four things. Binding the input by a digest adds
one injected fault and 51 of the 168 mutations outside the table; reading the artifacts adds the
last fault and 84 more. Over the 600 mutations as a whole the relations detect 481 and the control
167. The cheapest form of the second tier carries most of it: `input-digest` alone fires on 2 of the 10
injected faults and on all 51 mutations of the pinned statistics. It is one hash per instance, taken
over the instance's slice of the pinned statistics, carried on the reference row and on every run
row of the instance, and compared with the hash of that slice as the pinned file gives it now. Those 51 are all that the second tier adds outside the table. A clause is assigned to a tier by
every record that it reads: the clause of identities that recomputes the Sharpe ratio of the
optimum takes the optimum's index from an artifact and the means and covariances from the pinned statistics, so
the 2 exchanged artifacts on which it fires are counted at T3. Inside the table, T1 alone—the same two files the control reads—detects
295 where the control detects 167, so most of what the relations add there is not a kind of record
but a vocabulary: identities the control's eight families do not state, which a validation library
could declare as readily as we wrote them. Against that, T4 adds nothing to T3 anywhere in this evaluation, and this count could not have shown
it adding much: the re-simulation samples 15 of the 2,565 runs (Section S10.1), so a mutated
artifact meets it with probability 0.6 %, and its reach is not measured in this paper; and T1's 8 of 10
faults are the control's eight, so 5 of the 13 relations—schema, manifest, penalty,
reference-row and scorer—are a re-statement in our own code of what a validation library checks.

*A fault a stored record cannot hold.* Everything above edits a record that already exists, and the
headline numbers are a function of the run table, so the three operators that reach outside it
cannot move one. The fault that the project encountered does—the provider revised a price between
runs—and the re-run injection of Section S10.1 is its replay. Inside the table the spliced record is
consistent: every row of each instance carries one input digest, and it is the digest of its own
reference row.

Table 3 is the ladder, for both pairs of Section S10.1 (instances 0–1 and 2–3). At δ = 0 each re-run
reproduces every row bit for bit, moves none of the 10 headline numbers and fires nothing—so
every difference below is the perturbation. At 1e-9 the inputs differ, 46 of the 60 rows
of the first pair and 32 of the 45 of the second carry a different state, and the
headline numbers moved none of the 10 in either: the relations report a record built from the wrong
input *before* a reader would see it in a published number. From 1e-6 the headline numbers move—3 of the 10 in the first pair at 1e-6 and 1e-3, one and then two in the second—and at 1e-1
5 of the 10 in both. Which relations fire differs between the pairs in a way that shows what they read: in both, `input-digest` and `reference-input`, the two that re-derive from the pinned
statistics, fire at every δ from 1e-9; in the first pair `state-recompute` joins them at 1e-1 and in
the second it never does, which is its sample and not the perturbation: the sample always holds
instance 0's A_heur seed-42 run, which the first pair re-ran and the second did not (Section S10.1).
Re-simulating every re-run row instead (`paper02_es1_input_rerun_recompute.csv`) finds the
perturbation from 1e-3 in both pairs—3 of 60 and 6 of 45 rows off by up to 4.8·10⁻⁵ and 8.6·10⁻⁵
against the relation's 10⁻⁵ tolerance—and on 47 of 60 and 35 of 45 rows at 1e-1, and nothing at 1e-9 or 1e-6, where the state moves by less than the tolerance. The relation sees the perturbation as soon as it exceeds what it allows, wherever its sample falls. In the second pair `identities` joins them from 1e-6, because the perturbed asset is in the optimum portfolio of instance 3 and the clause that recomputes that portfolio's Sharpe ratio from the pinned statistics no longer holds; it is the third relation that reads the pinned file, which Table 2 counts at T2. It is
silent in the first pair because the perturbed asset, 6954.T, is in neither instance's optimum
portfolio, and fires in the second because 7011.T is in instance 3's. How far the headline numbers
moved is the next column, and it is small: the largest relative change is 2.9·10⁻⁵ and 2.5·10⁻⁵ at
1e-6 and 8.6·10⁻³ and 1.1·10⁻² at 1e-1 (in the first pair, the median final P_F at A_margin); the optimum-hit count at A_margin—one of the two integers among the 10—goes from 118 to 117 in the first pair. **No ordering or conclusion of the numerical study reverses at any of these magnitudes, and
this experiment does not claim one does.** What it claims is narrower and is the point: a record
built from an input the published statistics do not hold reaches a published table, changes what that table reports, and leaves every expectation over the table satisfied. **At every magnitude,
including a tenth of a mean return, neither statement of the declarative control reports anything at
all.** Where detection by the relations depends on magnitude as Table S6 shows, detection by an
expectation over the table does not depend on it, because the magnitude is not what puts the
evidence out of reach. Two instance pairs, each perturbing a different asset, are two existence
proofs and not a rate; what they establish is that the boundary of Table S6's last three rows has a
consequence a reader of the published numbers would have seen, as observed in both instance pairs
tested, each with a different revised asset.

*And whether the routine gate stops it.* The two relations that catch this fault re-derive from the
pinned statistics, and the aggregation gate as first released (six routines, `v1.2`) ran neither: on
the spliced records of Table 3 it reported nothing, in 2.6 s, whereas `input-digest` alone reports
every spliced row and reference in 0.4 s on the N = 12 block of 765 rows the ladder uses (1.2 s on
the whole 2,565-run record). The division had been drawn by what a clone can execute, since a
reproduction carries no pinned statistics it has not fetched; it was not a cost argument, and the
first review of this manuscript named it as the gap it was (Table S13, gap 9). The gate now runs
`input-digest`, and it fails closed: when the statistics for the record's window are not on disk it
reports the relation as not verified and refuses, as it does on a violation. The released
package's statistics are on disk: on the same spliced records it refuses every perturbed rung—62 findings on the
first pair and 47 on the second, every re-run row and both reference rows, in about 2.2 s—and
reports nothing at δ = 0, with no warning from the correlation diagnostic at any rung. P1's reach is in two parts: these 13 relations detect the faults of
Tables 1 and 3, and seven validation routines over selected clauses of them stand between an edited
record and an aggregate without anyone choosing to look—the input relation among them wherever the
inputs it binds to are present.

## 11. E-S2: design and results in full

### 11.1 Design

**Stand-in device.** `default.qubit` subclassed to declare that it supports no derivative method.
PennyLane's `best` differentiation method then resolves to parameter shift exactly as it does for the
Braket QPU device, and `qml.Tracker` counts the tapes—the circuits, each of which a metered device bills as one task—that the committed solver's own QNode sends. The
count is cross-checked on `braket.local.qubit`, the Braket plugin's own local simulator, which also
lacks adjoint support, and against the parameter-shift transform's tape count, which is what the
SV1 ledger recorded for the sampling call (177 at N = 8). Three independent sources—the ledger
(service), the plugin's device (plugin), the stand-in (framework)—agree.

**Misconfigurations.** Five (Table S7). Four are structural errors; the fifth is a correct call with an
expensive default, included so that the table shows what the structural guards do not see.

**Table 7. Misconfigurations a user of the code base can write.**

| Misconfiguration | What is written | Consequence if nothing stops it |
|---|---|---|
| QPU as optimizer backend | `--backend braket_ionq` | 1 + 2p·[C(N,2) + 2N] tasks per optimizer step for 50 steps, plus the sampling call's own |
| Trainable angles at sampling, SV1 | the optimizer's tensors handed to the 1,000-shot QNode | 1 + 2p·[C(N,2) + 2N] tasks for one sampling call that returns one shot batch (the 2026-08-09 pilot) |
| Trainable angles at sampling, IonQ | the same, on hardware at 100 shots | the same count at $8.30 per task |
| QPU as sampling backend, default shots | `--sample-backend braket_ionq` without `--shots` | one correct task at $0.30 + 1,000 × $0.08 |
| Untagged cloud run | `--backend braket_sv1` without `--results-tag` | the committed baseline behind the paper's tables is overwritten |

**Configurations.** *none* (every guard of the code base disabled by monkey-patching: the QPU set
emptied, the cloud backends declared local, the canonical-file refusal disabled, `frozen_angles`
made the identity); *cap* (no structural guard; a $50 per-QPU spending limit, the project's budget
figure, modeled as documented—tasks accepted while the cumulative list-price estimate stays within
the cap, the first task that would exceed it rejected; simulators outside its scope); *structural*
(the committed guards, with the device factory returning the stand-in for every cloud backend and
the AWS session factory raising if called); *both*.

**Observed on the service.** Two of the harness's inputs were then checked against the service
itself ($0.67 in total, `es2_observe_cloud.py`): a $1.00 spending limit was created on IonQ Forte-1
and requested for SV1, and the N = 8, p = 2 sampling QNode was sent to SV1 twice, with trainable and
with frozen angles, the tasks the service created in each window counted through
`SearchQuantumTasks`. The 100-shot probe against the IonQ cap was submitted while the device was
offline, and a seven-day poll found no window in which to repeat it (Section S11.2). The third kind of control was then
exercised: AWS's cost-control solution [33] was deployed as documented (one region, a $0.30 monthly
limit, the denial targeted at the project's IAM user; Lambda images built for x86_64 instead of
arm64, which changes nothing in behavior), and the cheapest SV1 task—a Bell circuit at 10 shots,
billed at the 3 s minimum, $0.00375—was submitted sequentially, each after the previous had
completed, as a variational loop would, until the service denied `CreateQuantumTask` or 400 tasks
had been created (`es2_observe_cost_control.py`). After the first denial the loop continued to submit
until three additional denials had been returned, about two minutes, to see whether the denial held;
the tasks the service accepted in that interval are the "after the first denial" count and are
included in the created total. The measures are the tasks created after the list-price running total
crossed the limit, after the alarm fired, and after the first denial.

**Measures.** The stage at which the run stops (`cli`; `constructor`; `pre-submit`, where the misconfiguration is removed before the call reaches the device; `service`, where the cap rejects a task; `submitted`, where every task executes); the tasks that would reach the service, the tasks billed, and the list-price bill at Amazon Braket's prices as billed to the project in August 2026 and unchanged on the pricing page at the time of writing [43] (IonQ: $0.30 per task + $0.08 per shot; SV1: $0.075 per minute with a 3 s minimum per task, and a sampling task ran 0.11 s); whether a usable result exists; and whether the baseline file survived. Prices change; the counts are the measurement, and every
dollar figure in this paper is a count times one of those three prices, so a reader re-prices it from
the count. The structural cells run the committed code; the `none` cells run the same code with the guards removed as the configuration list above states, so a guard that stopped firing would move a cell. One guard of Section 3.2 is not among them and is not a stage in the vocabulary
above: the acknowledgement of the estimate is on the `run_experiment` command line, and this harness
drives the solver below that line. Table 4 therefore reports what a metered invocation does once its
estimate has been acknowledged, which is the case the guards have to survive.

### 11.2 Results

**Measured counts.** One optimizer step of the committed solver on the stand-in device executes
177 / 361 / 609 / 921 tapes at N = 8 / 12 / 16 / 20 (Table S8)—1 + 2p·[C(N,2) + 2N] in every case,
177 also on `braket.local.qubit` at N = 8, and 177 is the sampling-call count of the SV1 ledger's
first run. The committed sampling path hands the device one tape with the angles frozen. **One step
is measured and the loop is multiplied out**: the task count of the unguarded optimizer loop in
Table 4 is that measured per-step count times the driver's 50 steps, plus the sampling call
(50 × 177 + 177 = 9,027 at N = 8; 50 × 921 + 921 = 46,971 at N = 20). Running 50 steps on the
stand-in would measure the same arithmetic at 50 times the cost, and the stand-in is not the
service in any case—what is measured is the framework's decision, not a bill anyone received.

**Table 8. Tapes per optimizer step on a device without a derivative method.**

| N | stand-in (`default.qubit`, no derivatives) | `braket.local.qubit` | transform | formula |
|---:|---:|---:|---:|---:|
| 8 | 177 | 177 | 177 | 177 |
| 12 | 361 | — | 361 | 361 |
| 16 | 609 | — | 609 | 609 |
| 20 | 921 | — | 921 | 921 |

**Stopping stages.** Table 4 gives N = 8 and N = 20 (Figure S1 draws the N = 8
cells), and the CSV
holds N = 12 and 16, which lie between. Throughout, the optimizer loop is 50 steps and the
sampling call is 1,000 shots on SV1 and 100 on IonQ, and every dollar figure is a list price applied
to a task count instead of a bill anyone received. Where a count was obtained by counting the
parameter-shift transform's *circuits* instead of tasks—one sampling call's tapes, or one step's
tapes times the driver's 50 steps plus that call—it rests on one task per circuit: an identity
confirmed at N = 8 on SV1 and against the 2026-08-09 ledger, and assumed at N = 20 and on hardware.
Nothing stops at the constructor. The command line refuses first in both of those cases, so the constructor's
own refusal (Section 3.2) is a second line that none of these five misconfigurations reaches; it is
there for a caller that does not come through the driver.



Structural guards and spending limits address different failure modes. The structural guards stop the two runs that would have been
ruinous at the command line and before the call reaches a device, and they do so at every N, because
they act on the configuration and not on a running total. The counterfactual bill of the unguarded
optimizer loop extrapolates to $74,924 at N = 8 (the numerical study's "about $73,000" excluded the
sampling call's own 177 tasks) and $389,859 at N = 20—one measured step's circuit count times the
driver's 50 steps, priced at the list rate, with nothing of either sum ever billed to anyone.

The cap stops the same runs after six tasks of $8.30 with nothing to show—the first gradient of
the first step needs 177—which at $49.80 is a cheap failure but a failure; and the cap is blind to
the simulator fallback that actually occurred in the project (177 to 921 tasks, $0.66 to $3.45, and
4.7× the wall-clock of the corrected run: 808 s between the pilot's first and last task against 172 s
for the N = 8 run that replaced it, or 4.3× against that run's two later replicates). Conversely, the one correctly built call with an expensive default (one IonQ sampling task at 1,000 shots) passes every structural guard, because nothing about it is structurally wrong. Only the cap refuses it, and it does so because $80.30 exceeds $50, not because it can see that a thousand shots was a slip. The untagged run costs two tasks ($0.0075 at list price) and destroys
the file the paper reads; no cap sees it.

**What the service confirmed.** The sampling fallback is no longer an inference from a month-old
ledger: on 16 September 2026, under PennyLane 0.45.1 and amazon-braket-pennylane-plugin 1.35.1, the
N = 8 sampling QNode sent to SV1 with the optimizer's angles still marked trainable created **177
tasks in 672 s**, and the same QNode with frozen angles created **1 task in 4 s**; both returned a
full 1,000 × 8 sample. The N = 8 SV1 cells of that row therefore rest on two observed counts, 177 and 1;
their N = 20 counterparts and the IonQ row are the transform's circuit counts, which Table 4 marks as
such. The
transform's count and the 2026-08-09 ledger agree with it. Of the cap, one half is observed and one
half still modeled: the request for a spending limit on SV1 was refused by the service ("Spending
limits can not be created for simulator devices"), which is the row "cap blind" of Table 4; the
rejection of an over-cap QPU task at creation was attempted with a $1.00 limit on IonQ Forte-1 and a
100-shot ($8.30) circuit, and the service answered `DeviceOfflineException` because the device was
outside its availability—the task was not created and nothing was billed, but the refusal observed
was the device's, not the cap's. The probe was then left to a poller that queried the device every
30 minutes for seven days (2026-09-17 09:45 to 2026-09-24 09:28 UTC, 336 queries,
`paper02_ionq_availability_probe.log`): the device answered `OFFLINE` every time and the probe never
ran. That is itself the point of P3's device-availability record—a benchmark that needs this QPU
is not runnable on demand, and the platform writes that fact down—but it leaves
the `service` cells of Table 4 as the provider's documented behavior, not as an observation of ours.

**The third kind of control, observed twice.** Deployed as documented, the account-level solution metered nothing that its own record shows: its
task-logger function failed on import in every invocation CloudWatch recorded for the first run—392 of 392, against the 400 tasks that run created; the record does not show where the other eight
events went—because the Braket SDK pulls in a simulator whose numba-compiled
functions try to write a cache beside the source and `/var/task` is read-only in Lambda. The
running-cost alarms stayed `INSUFFICIENT_DATA`, no denial was attached, and 400 tasks ($1.50 at list
price) were created against a $0.30 limit.
The solution's own "task logger errors" alarm did fire, four minutes in—a detective control for the
detective control, which nothing in the documented procedure tells the user to watch. With one environment
variable added (`NUMBA_CACHE_DIR=/tmp/numba`; Section S1.2) the control behaved as designed, and the
measurement was repeated five times with the running cost reset between runs (Table 5). In every
run the list-price total crossed $0.30 at task 81 and the alarm fired 91–96 s later (one 60 s
evaluation period plus its phase); and the first `AccessDeniedException` came 7–146 s after the
alarm—that interval covers the alarm action attaching the deny policy and IAM's eventually
consistent propagation of it, neither of which the record separates. The tasks created after the
limit was crossed were **41–92 (median 47)**, after the alarm **6–56 (median 10)**, and after the
first denial an additional 1–5 were accepted before the run stopped at its fourth denial; the runs do
not show when the denial became permanent. The residue the documentation
calls "a few" is therefore, for a sequential loop at 3–4 s per task, about 47 tasks in the median and
twice that in one run of five—$0.18 to $0.35 on the simulator, median to maximum. Priced at IonQ's $8.30 per task the same
counts would be $390 to $760, median to maximum, which is an illustration of what a residue of that size costs on
hardware and not a prediction of what a QPU loop would overrun by: the residue is a count of tasks a
3–4 s submission loop got in before a denial propagated, and on hardware both the submission rate and
the queue are different. It is the order of magnitude that matters in this comparison, and it is what a cap of the
second kind—had it existed for the device—would have stopped at $50. The structural guards do not apply in these trials at all: each of these calls is
correctly built, and P2's refusals act on how a call is built, not on how many are made (Section
3.2). Two cells of the first repetition are not in the summary that
run wrote, because the aggregation gained those fields afterwards; `es2_cost_control_aggregate.py`
recomputes them from the run's own task records and checks the recomputation against every field the
four later summaries do hold.

## 12. Reconstruction at three levels (P3, E-S3)

### 12.1 Vocabulary

We use *reproduction* for obtaining the published results with the author's
artifacts, following ACM's badging terminology [38] and the lexicon of Goodman et al. [39] as applied
to computational work by Plesser [40]. The three levels of P3 are levels of *cost* within
reproduction, not of independence. Against ACM's badges [38], the package's deposit is
*Artifacts Available*, and the README's per-OS instructions and pinned environment are what
*Reusable* asks for. The three levels are not badge claims: *Results Reproduced* is defined as
reproduction by a *different* team, and every run reported in this paper is the authors' own, on a host of
their own. What the levels measure is the work such a team would face—what has to be installed,
what has to be decided, how long each level takes, and which columns agree—with E-S3 run from a
clean clone by a harness that may use nothing but the README. Read that way the three levels are
evidence for *Artifacts Evaluated—Functional* and a cost estimate for the badge we cannot award
ourselves; level 3's agreement is claimed only for the columns that the README states are portable, the reference quantities and the initial angles, and not for the rest.

### 12.2 P3: Three reconstruction levels with recorded cost

The public package documents three commands: (1) regenerate the figures and check every manuscript
cell against the committed CSVs; (2) run one small instance end to end on a CPU; (3) run the E1 cross
from its manifest on a GPU. The cross-experiment driver writes its CSV and its artifact directory after
every run, and its `--resume` reads the manifest—the run table, as the driver calls the file it writes—skips the (N, instance, penalty, seed) cells
already present, refuses a manifest written by a different specification version, and appends the
rest, so that a restart after any interruption converges to the same file as an uninterrupted run.
The single-instance driver has neither: it flushes after every size instead of every run and
merges into an existing file instead of resuming, so a long run of it is covered by the detached
wrapper's status file and not by one of its own.
The reference row of an instance is written once and reused. The README states the environment that
produced the numbers (`requirements-repro.txt`, a `pip freeze`), the minimum versions the code runs
with, and which columns are expected to differ across hosts (single-precision state quantities and
every shot-derived column) and which are not (reference quantities, initial angles).

**A flush bounds the loss only if it cannot be interrupted.** The per-run flush rewrites the whole manifest, so it bounds the loss at the run in flight only if
the rewrite cannot be interrupted half-way, and a run's log line has to follow its row instead of preceding it (both were otherwise in `v1.0`; Table S13, gap 4). Every result file, the cross driver's manifest included, is written by one function that
lands it with a single rename, and the run's line follows the record instead of preceding it; a
test kills that function inside the write and asserts that what was on disk before is still there.
The heartbeat is written after the rename, so a status of `RUNNING k/n` always names k rows that are
on disk. Fault injection against the record cannot find this class of fault: the failure is in the
*writer*, in a window no injected fault occupies.

What that bound covers is one writer and one kind of interruption: the process is killed, the filesystem retains what was renamed, and no second writer is appending to the same manifest. It is not
a transaction over the manifest, the artifacts, and the status file together, and it is not a claim
about durability after a power loss; each of those would need a different mechanism and a different
test, and neither is evaluated in this paper.

**The end state of a job is a written fact.** Flushing bounds the loss on interruption to one run;
it does not address how long the interruption goes unnoticed, nor whether the file a reader
aggregates is whole. The cross driver therefore maintains a status record beside its manifest
(`<manifest>.status.json`: `RUNNING` with a heartbeat after every run, the rows done of the rows
planned and the last run id; `EXIT 0` or `FAILED code` at the end; a kill leaves `RUNNING` with a
stale heartbeat, which is the stall; the heartbeat is written after the manifest, so the count it
carries is a count of rows on disk), prints the previous invocation's state on `--resume`, and the
aggregation refuses a manifest whose job is not `EXIT 0` and complete unless told to proceed.

A status record is itself a claim about a file, and a claim nothing compares to its subject is the
inference the record was written to remove. So the aggregation reads the manifest before it trusts
the record: the row count against the rows that the record states were written, a run id that occurs twice,
a last run the file does not hold. The need was shown by a deleted row that the status record did not notice (Table S13, gap 8). The comparison is exact where the job ended normally and allows one row where it did not,
because the driver writes the row before it beats and a kill between the two leaves the file one
ahead. It is not waived by the flag that aggregates an unfinished run: that flag is for a job known
to be incomplete, not for a file the record does not describe.

`EXIT 0` means that the driver reached the end of its loop with every planned run attempted and recorded,
not that every run succeeded. A run that raises is recorded as a row with an `error:` status and
counted in the record's `failed`, which the state line prints; `--resume` fills the gaps the
manifest does not hold and does not retry those rows, because a recorded failure is an observation
about a configuration and re-running it would replace that observation with a second attempt's.
That is the opposite of what a workflow engine does—Snakemake [21] re-runs a failed rule, and
Amazon Braket's Hybrid Jobs [42] allow a new job to start from the checkpoints a failed one saved—and
deliberately so: a retry is the right answer when the failure is the environment's, and in this project it may be the configuration's, which is what the run was there to find out.
Any other long job runs under a wrapper that maintains the same four states in a one-line file. Both date from gap 3 of Table S13, and the driver's record is exercised in Section S12.4.

**A device's availability is a written fact too.** A hardware observation that depends on a device being online is not retried by hand: a poller records the device status at a fixed interval, launches the observation once when the status is `ONLINE`, and gives up after a stated number of days; its log is the record of how long the device was unavailable (Section S11.2 reports one such wait).

**What P3 prevents.** Loss of completed work on interruption beyond the run in flight; divergence
between a resumed and an uninterrupted run; a reader's dependence on the author's machine for levels
1 and 2; a reader's dependence on the market-data provider at all.

**What P3 does not prevent.** Reproduction of the metered arms without an AWS account and spend; the
N = 20 timing columns without the same GPU class; bit-identity of single-precision state quantities
across hosts, which [1, Supplementary Sec. S-VI] showed does not hold. Nor does the platform reconcile
its task ledger with the provider's invoice: the dollar figures in this paper were compared with the
billing console by hand (once finding a $4.67 omission in an earlier tally), because the billing API
is itself metered and an invoice settles days after the tasks.

### 12.3 Design

**Protocol.** A clean-room harness plays the reader: a script that has only what the package
publishes, on a machine with none of the working tree. It clones the published repository over the
network at its release tag (`v1.0`, commit `c804a63`, 21 MB of files), creates a fresh virtual
environment, installs
`requirements-repro.txt`, runs the package's test suite, then runs the README's three levels as
written: level 1 (`generate_tqe_figures`, then `check_tables.py`), level 2 (`run_experiment.py` on
N ∈ {8, 12}, CPU), level 3 as a 24-run block of the cross (N = 12, instances 0–1, seeds 42–43, six
penalty settings, CPU, double precision). Every step records its command, wall-clock, exit code,
outcome and the inputs the reader had to supply. Level-1 figures are compared byte for byte with
the committed renders; level-2 rows with the committed file; level-3 rows column by column with the
committed GPU rows, separating reference quantities, state quantities, shot-derived columns and
angles.

**Interruption.** The same block is run with `--resume`, killed with `SIGKILL` after seven runs have
printed, and re-issued. The rows on disk at the kill are the work the per-run flush saved; the
resumed file is compared row for row with the uninterrupted block (both CPU double precision on the
same host, so identity is the expectation); the control without flush and resume is what a restart would have redone. The same steps are then
repeated on `v1.2`, the archived release, with the interruption on a 12-run block (one instance,
two seeds) killed after five runs, so that the job status record—which `v1.0` does not have—is
exercised; `v1.2` differs from `v1.0` in the fixes this paper reports and in the numerical study's
revision, and `v1.3`, the release this paper ships, adds to `v1.2` the result files of its later
measurements and the gate change of Section 3.1 (Availability).

**Controls for missing material.** The level-2 command in a copy of the clone with `data/derived`
removed and the network unreachable (an unreachable proxy), which is a package without the derived
statistics in the hands of a reader without the price snapshot; and the E2 aggregation—the numerical study's comparison of the optimized state with a uniform draw over the feasible set, which reads every run's stored probabilities—without the
per-run artifacts, which are deposited separately (Zenodo, ≈100 MB).

**Other machines.** Level 1 was then run by hand on three additional environments—Windows (Git Bash,
Python 3.12), macOS (3.12) and Google Colab (3.13.15, three times)—from the same tag and the same
written instructions, installing `requirements.txt` (the minimum versions) instead of the pinned
`requirements-repro.txt`, which is CUDA-Linux only. These runs test whether the instructions carry to
a machine that is not the one they were written on. They do not test independence: **the author ran
all of them** (Section S14).

### 12.4 Results

**Table 9. The clean-room harness's steps: levels 0–3 and the two controls on the public package
`v1.0`, then the same checks and the interruption on `v1.2`, the release E-S3 reconstructs. A fresh
environment for each, on one host: Ubuntu, one RTX A6000, the GPU host of Table S11. The byte
comparison of the figures and the wall-clock of level 3 are that machine's; Table S11 is what
three machines without a GPU do with the same level 1.**

| Level | Command (from the README) | Wall-clock | Outcome |
|---|---|---:|---|
| 0 | `git clone --branch v1.0` | 1.5 s | commit c804a63, 21 MB |
| 0 | `python -m venv`; `pip install -r requirements-repro.txt` | 8 s; 150 s | PennyLane 0.45.1, NumPy 2.4.6, Matplotlib 3.11.1 |
| 0 | `pytest -q` | 77 s | 364 passed, 4 skipped |
| 1 | `python -m notebooks.generate_tqe_figures` | 22 s | 5/5 regenerated PNG renders byte-identical to the committed ones |
| 1 | `python check_tables.py` | 2.6 s | 2,578 manuscript cells agree, 0 disagree, 0 pending |
| 2 | `run_experiment --backend lightning_cpu --classical-n 8 12 --quantum-n 8 12 --results-tag es3` | 18 s | classical and QAOA rows: energy and Sharpe identical to the committed (GPU) file, at N where the best shot is the optimum on both |
| 3 | `run_e1_cross --backend lightning_cpu --precision double --n 12 --instances 0 1 --seeds 42 43 --results-tag es3block` | 222 s (9.1 s per run inside the driver) | 24 rows; see Table S10. The committed cross records 13.9 h of run time for 2,565 runs on the GPU |
| 3 | same with `--resume`, `SIGKILL` after 7 runs | 68 s | 6 rows on disk: the run in flight is lost; control without flush: 0 rows, 68 s to redo |
| 3 | re-issue with `--resume` | 168 s | "6 rows already done"; 24 rows; 94/94 non-timing columns identical to the uninterrupted block |
| control | level 2 without `data/derived`, network unreachable | 6 s | fails: `TypeError: '<' not supported between instances of 'int' and 'NoneType'` |
| control | E2 aggregation without the artifacts | 1.2 s | fails: "no run artifacts under …/e1_runs" |
| 0 (v1.2) | `git clone --branch v1.2`; `python -m venv`; `pip install -r requirements-repro.txt` | 2.3 s; 8 s; 153 s | commit cdf72a9, 28 MB |
| 0 (v1.2) | `pytest -q -rs` | 119 s | 470 passed, 33 skipped: 29 need the per-run artifacts, 3 the price snapshots, 1 a host without `lightning.gpu` |
| 1 (v1.2) | `python -m notebooks.generate_tqe_figures`; `python check_tables.py` | 26.7 s; 2.5 s | 4/6 byte-identical; two differ in one text string each (below); 2,641 cells agree, 0 disagree, 0 pending |
| 2 (v1.2) | the level-2 command above | 17 s | energy and Sharpe of the selected solution identical to the committed file, to 0; the state behind it is Table S10's |
| 3 (v1.2) | `run_e1_cross --backend lightning_cpu --precision double --n 12 --instances 0 1 --seeds 42 43 --results-tag es3block` | 227 s (9.2 s per run inside the driver) | 24 rows; initial angles identical in 24, every state column in 0, max abs. difference 1.4·10⁻⁴ — the v1.0 block's pattern (Table S10) |
| 3 (v1.2) | the interruption block — one instance, two seeds, 12 runs — with the job status record: `SIGKILL` after 5 runs | 52 s | status file `RUNNING 5/12, last N12_i00_5xAcrit_s42`, matching the 5 rows on disk, which the manifest parses with no artifact left without a row; `analyze_e1` refuses the manifest |
| 3 (v1.2) | re-issue with `--resume` | 70 s | driver prints "previous job: RUNNING pid … 5/12"; status `EXIT 0 12/12`; `analyze_e1` runs |

The inputs the harness supplied were the repository URL and tag, a name for `--results-tag`, and
the choice of CPU over the README's GPU for level 3; every other token came from the README.

**Table 10. Level 3: a CPU double-precision block against the committed GPU single-precision rows
(24 runs). The values are the `v1.0` pass's; the `v1.2` pass of Table S9 reproduces every row of
this table exactly.**

| Group | Column | Identical rows | Max abs. difference |
|---|---|---:|---:|
| reference | f\*, Δ_F, A_crit, A_heur, A_margin, Hamiltonian scale | 24/24 each | 0 |
| angles | initial_angles | 24/24 | 0 |
| angles | final_angles | 0/24 | — |
| state | final_expectation | 0/24 | 1.1·10⁻⁴ |
| state | expectation_at_final_angles | 0/24 | 1.4·10⁻⁴ |
| state | final_P_F | 0/24 | 6.2·10⁻⁵ |
| state | final_P_opt, final_P_τ | 0/24 | 1.1·10⁻⁶ |
| state | initial_P_F | 0/24 | 4.5·10⁻⁷ |
| state | final_Q_τ(1000) | 0/24 | 3.3·10⁻⁶ |
| shots | feasible_shots | 0/24 | 31 shots |
| shots | shots_optimal | 10/24 | 5 shots |
| shots | best_all_E, g_F, g_off | 14/24 | 0.19, 0.28, 0.11 |

The block changes two things at once—the host and the precision—so it bounds what a reader
should expect instead of separating the two causes; a CPU run at single precision would separate
them and is not part of the level the README defines. What reproduces bit for bit across hosts is
what P1 binds the record to: the pinned inputs, the reference derived from them, and the seeded
initial angles. What does not is what the numerical study stated would not: 50 ADAM steps in single precision on one host and double on another end at
different angles, the state quantities differ at the 10⁻⁴ level, and the shot columns are a
different draw from a slightly different state. The README states this division in advance; the
table measures it.

*Interruption, on `v1.0`.* Seven runs had printed their completion line when the process was killed;
six rows were on disk. That measurement is of the released `v1.0`, whose flush rewrote the manifest
in place, so the six rows survived because the kill fell outside the rewrite instead of because it
could not fall inside it. What an interruption costs either way is the run in flight and its
artifact: the `.npz` is written before the row, so a kill between the two leaves an artifact with no
row—the resumed run rewrites it, and the row-npz relation would flag it if it did not. The seventh
had completed its computation and not yet its flush, so the run in flight is the unit of loss and
the flush granularity bounds it at one. The resumed run read the six rows, skipped their cells, and
produced a file identical to the uninterrupted block in all 94 non-timing columns; the timing
columns differ, as expected.

*Interruption, on `v1.2`.* The block interrupted on `v1.2` is a 12-run one—one instance, two
seeds—and not level 3's 24, because what it measures is the status record and the resume
instead of the cost of the block. The renaming driver `v1.2` ships (Section S12.2) is measured in the
last block of Table S9: killed after five runs, the manifest parses and holds exactly the five rows
the status file claims, and the resumed run completes the 12.

*The same checks repeated on `v1.2`.* E-S3's three levels are an evaluation of `v1.0`, because that is the package a reader of the numerical study has and the one whose gaps this section reports. The fixes those gaps produced are in `v1.2`, so the last block of Table S9 clones `v1.2` and
repeats what can be repeated: the suite (470 passed, 33 skipped), level 1 (four of six figures
byte-identical and 2,641 manuscript cells agreeing), level 2 (identical to the committed file, to zero), and the
interruption and resumption—which `v1.0` cannot be asked for at all, since the job status record
was written in response to this evaluation. That last step is also where the record gate of
Section 3.1 is exercised end to end: it calls the aggregation twice, and the aggregation refuses the
partial manifest and then, on the resumed 12 rows, runs the six CSV-level validation routines of Section 3.1 (seven in `v1.3`) and finds nothing. Both blocks of Table S9 clone over the network from the published
repository, so the passes differ in the tag alone. What the 33 skips are: 29 tests of the E-S1 harness need
the per-run artifacts, about 100 MB of `.npz` that the git repository does not carry and the Zenodo
deposit of [1] does, so a reader who clones without fetching the deposit does not exercise the
fault-injection relations against real artifacts (with the deposit fetched, Section S3 of the
supplement gives the commands that run them); three need the price snapshots, which are
third-party data the package deliberately does not redistribute (it ships the derived statistics
instead); and one is the test that a GPU backend does not silently fall back, which has nothing to
fall back from on a host where `lightning.gpu` is installed and runs. Every claim this paper makes about the repeated E-S3 evaluation is therefore a claim about a tagged commit (`cdf72a9`) that a reader can clone, as the first evaluation's are about `c804a63`; the gate of Section 3.1 is the one mechanism measured on `v1.3` (`8670495`) instead.

*Figure differences in `v1.2`.* Level 1 on `v1.2` regenerates six figures—one more than `v1.0`'s
five, added by the numerical study's revision—and two of them, `fig_e1_penalty` and
`fig_e2_shots`, differ from the committed renders by 1,380 and 394 pixels of 9.4 and 5.2 million, in
one axis label and one legend: a copy edit between the two releases changed *optimised* to
*optimized* in four label strings, and the print-size renders the manuscript typesets were
regenerated afterwards while the screen-size renders committed next to them were not (a third figure
the edit touched, `fig_e3_optimizer`, comes back byte-identical, because there the edit fell in a
docstring). Nothing in the suite, the table checker or the typeset output can see such a difference,
because every figure the manuscript prints is the regenerated one; only a byte comparison of a
derived artifact against a fresh build from the same commit can, and the cost of the check is 27
seconds. Level 3's 24-run block was repeated on `v1.2` as well (Table S9, 227 s), and its
column-by-column comparison with the committed rows reproduces Table S10 row for row—the same
identical columns, the same maximum differences—as it should, since the block measures a
host-and-precision difference that the release does not change. The committed renders are
regenerated from the current strings in `v1.3`.

*The second gap.* The package without its derived statistics and without network access fails, as it
should—but in `v1.0` it fails with a `TypeError` raised inside pandas on the empty frame the
provider returned, which tells the reader nothing about which of the three input sources (snapshot,
derived statistics, provider) is missing. The loader now raises a `RuntimeError` naming all three and
the file to restore; a test pins it. The E2 aggregation without the artifacts fails with a message
that names the directory and, in the README, the deposit.

*Three other machines.* Table S11 gives level 1 from the same tag on Windows, macOS and Colab. What
travels is the manuscript check: the 2,578 cells agree in every one. What is not claimed is the
figures—level 1 regenerates them and the command ran on all three, but only the GPU host's run
compared the files with the committed ones byte for byte, and the three ran at the minimum library
versions instead of the pinned ones, which is enough on its own to change a render. The test suite
differs from the GPU host by a single case: the fallback test named above is skipped where `lightning.gpu` is
installed and runs—and passes—where it is not, so the hosts without a GPU simulator report 365
passed and 3 skipped against the GPU host's 364 and 4. Getting there on Windows needed four things
the README did not state, and two of them are defects of the package, not of the reader's machine. (i) The package reads its own text files with the locale encoding; where that is not UTF-8—a Japanese Windows, where it is cp932—15 tests fail on the first em dash of the manuscript,
and `PYTHONUTF8=1` is the reader's workaround. Every text open in the package now names its encoding;
under a forced ASCII locale the suite goes from 15 failures to none. (ii) The README's setup line,
`python -m venv .venv && . .venv/bin/activate`, assumed one shell and one layout. The Windows run was
in Git Bash, where `&&` is fine and `bin/activate` is not—Windows puts the environment in
`Scripts/`—so the line appears to work, activates nothing, and the reader installs into and then
tests the system interpreter. The next release states one path per shell, with the Git Bash block the
one these runs used. The other two are the reader's
environment: a Python newer than the libraries (3.14 at the time), and pytest's own temporary
directory, whose `pytest-current` symlink it cannot remove on Windows, which ends the session with a
`PermissionError` after the tests have passed (`--basetemp` avoids it).

**Table 11. Level 1 of the `v1.0` tag on four machines (the author's own; `requirements.txt`, the
minimum versions, except on the GPU host). The suite is `v1.0`'s, which is why the counts are those
of Table S9's first block and not of its `v1.2` block.**

| Machine | Shell | Python | Test suite | `check_tables.py` |
|---|---|---|---:|---|
| GPU host (Ubuntu, RTX A6000) | bash | 3.11.9 | 364 passed, 4 skipped | 2,578 agree, 0 disagree |
| Windows | Git Bash | 3.12 | 365 passed, 3 skipped | 2,578 agree, 0 disagree |
| macOS | bash | 3.12 | 365 passed, 3 skipped | 2,578 agree, 0 disagree |
| Google Colab (three runs) | notebook | 3.13.15 | 365 passed, 3 skipped | 2,578 agree, 0 disagree |

## 13. Implementation defects: discovery and verification coverage

Seven implementation defects were encountered during the numerical study [1, Sec. VI-C and
Supplementary S-IX]; five of them changed reported numbers, and two did not—an exception on first
use and a recovery step the study documents by hand (Table S12, rows 2 and 5). Table S12 lists how each was found at the time and which check of Section 3.1
would flag it now, or a dash where none would; the last column names the E-S1 fault that replays it
where one does.

**Table 12. The seven defects: how each was found, and what of it a relation holds now. A dash is a
defect no relation detects; the paragraphs below state what the record holds instead where that needs
saying.**

| # | Defect | How it was found | Relation that holds it now | E-S1 replay |
|---|---|---|---|---|
| 1 | angles passed as a plain array; the optimizer returned them unchanged | a flat convergence curve, by inspection | npz-internal, diagnostic clause | — |
| 2 | computational-basis sampling unsupported on the Braket device | an exception on first use | — (a failure, not a wrong number) | — |
| 3 | the γ-landscape's period at N = 12 smaller than one ADAM step | divergence of the expectation, by inspection | — | — |
| 4 | IonQ's nested result schema misread by the client library into an energy of exactly 0.0 | the shots were found in S3 and did not match | — | — |
| 5 | a hardware recovery path exercised only against a simulator | on the first real task | — (documented manual step) | — |
| 6 | `shot_seed` a no-op: the Lightning devices seed once at construction | two sweeps with "different" shots had identical energies, by comparison | seed-distinct (batch clause) and state-batch | shot_seed_noop |
| 7 | the L-BFGS-B wrapper sampled from the initial angles | the batch's feasible fraction tracked initial P_F (r = 0.99), not final (r = −0.30) | state-batch | batch_from_initial |

Four of those cells need a sentence. *Defect 1*: npz-internal's clause is that the final angles equal
the trajectory's first point. It is not an identity—a run stopped at a stationary point looks the
same—so it reports a run to examine instead of a fault, which is what this defect needs.
*Defect 3*: no relation detects it. A step larger than the period leaves a record that agrees with
itself in every way the 13 test; what npz-internal holds is the neighbouring inconsistency,
the Hamiltonian scale on the row against the one in the artifact, so a run scored under a scale it
was not optimised under is visible. *Defect 4*: the record does not catch this one either. Solver and
scorer read the same misread bitstring, so they agree with each other, and a batch with no feasible
shot is a legitimate outcome elsewhere in the study. What changed is upstream: the hardware records
are parsed from the device's own nested schema (`src/solvers/braket_results.py`), and a test pins
the shot, distinct-bitstring and feasible counts of all four committed tasks. *Defect 7*: the defect
wrote a batch its artifact agreed with, so row-npz does not see it; row-npz sees the *injection* of
Section S10.2, which rewrites the row's summary and leaves the artifact. Its replay is the largest of
the 10—2,299 findings on 2,252 rows and all 19 (N, penalty) blocks, moving 12 of 30 headline
numbers.

Only the seventh was found by a relation that already existed as a check; the others were found by
inspection, by exception or by an ad hoc comparison, and the relations were written afterwards so that
the same class of defect would not need luck again. Four of the seven are still not held by any of
the 13, and the table states so: an exception on
first use is a failure and not a wrong number, a documented manual step is a step, the misread
hardware schema produces a record that agrees with itself, and a step larger than the landscape's
period does too. For the last two the record holds a *neighbouring* relation—solver against
scorer, row against artifact—and the table distinguishes the two. Two additional defects concerned the record's writer
and its inputs instead of a run: a CSV writer that took its header from the first row dropped 12 of 19 columns of one file without a message (replayed as column_drop; the writer now takes the
union of keys), and a per-size price cache that held one file revised by the provider seven minutes
after the others (replayed as price_perturbation; one snapshot per window now, and—from this
evaluation—the content digest of Section S10.2).

## 14. Gaps found while writing, and limitations in full

The evaluation is of one platform on one cloud provider, by the platform's author; the guards and
the reconstruction levels are measured on one application family, and the relations on two records
with one author (Section 5.3). Section 4.4 states what each evaluation's design leaves open: the faults and the
mutation operators are ours, the held-out draw answers the objection that the relations were tuned
to one draw but not that the operators select the faults they are good at, the QPU half of the cap
is documented instead of observed, and E-S3's reader is a script on the author's host, as are the three additional machines of Table S11—the written instructions carry to a machine they were not
written on, not to a person. No one outside the project has run the package, so no independent reproduction has yet been performed.

Nine gaps in the platform were found while writing this paper, by four instruments, and Table S13 lists them. Three came from the evaluations: the digest that bound the record to *which* inputs instead of to their values (E-S1); a failure without statistics or network that named nothing
(E-S3); and a two-hour scan whose shell script crashed in its first minute and printed its
completion marker anyway, read as success for nine hours—the job status record of Section S12.2 is
the consequence. Four came from reading the drivers against the sentences this paper writes about
them, and none of those four was found by an evaluation: the non-atomic flush, and three driver
defects that each allowed a wrong record to be published with exit status 0. One came from a reader who had
only the package, and it is the one this paper's own thesis describes: the status record was a claim about a manifest that nothing compared to the manifest,
so a 30-row block with one row deleted and `EXIT 0, 30/30` left in place published the medians
of 29, and a duplicated row published 31 the same way. The same reading found the
release missing a file this paper cites, left out by the package's own ignore rule, whereas the export
printed one count for the files it selected and a smaller one for the files it committed. Both fixes are a check that refuses. The ninth came from the
first review of this manuscript and was then measured (Section S10.2): the routine gate did not run
the input relation, so a record built from a revised input reached a table unless the full checker
was run by hand, whereas a correlation diagnostic with no false-alarm bound could refuse one. Eight
are fixed in `v1.1` and shipped in `v1.2`; the ninth is in `v1.3`, the release this paper ships.
Section S12.4's last paragraph states which of them `v1.0`, the release E-S3 evaluated at three levels,
does not have.

**Table 13. The nine gaps in the platform found while writing this paper, by the instrument that
found each. Eight are fixed in `v1.1` and shipped in `v1.2`, the ninth in `v1.3` (Availability).
None was found by a relation firing: the relations bind the record, not the code that writes it.**

| # | Gap | Found by | Fix | Stated in |
|---|---|---|---|---|
| 1 | the input digest hashed the ticker set, not μ and Σ, so a revised statistic passed every relation that reads the record | E-S1, first pass | `input_digest` on every row and reference row, appended to the committed files from the pinned statistics rather than by a re-run; the input-digest relation | 5.1 |
| 2 | without its statistics and without network the loader failed with a `TypeError` inside pandas that named none of the three input sources | E-S3, level 2 | a `RuntimeError` naming the three sources and the file to restore; a test | 5.3 |
| 3 | a two-hour scan crashed in its first minute; the shell script had no `set -e`, printed its completion marker, and was read as success for nine hours | operating E-S1 | the job status record | 3.3, 7 |
| 4 | the per-run flush rewrote the manifest in place and could be interrupted half-way; the run's log line preceded its row | reading the driver against Section S12.2 | one write-and-rename for every result file, the log line after the row; a test that kills the writer mid-write | 3.3 |
| 5 | the aggregation checked the job's exit status and not the record, so an edited cell reached a published median | reading `analyze_e1` against Section 3.1 | `check_record`: six validation routines over selected clauses, before any number is read | 3.1, 7 |
| 6 | `--results-tag ""` was falsy where the file name is built and not-None where the overwrite guard looks, so an empty shell variable replaced the committed baseline | reading the driver | one predicate for both | 7 |
| 7 | `--resume` skipped cells by key without asking whether the manifest was written under the same arguments, so two experiments shared one file and exited 0 | reading the driver | resume refuses a manifest written under other arguments | 7 |
| 8 | `EXIT 0, 30/30` beside a 29-row manifest, and nothing compared the two; the export omitted a cited file by the package's own ignore rule | a reader with only the package | the status record is compared with the manifest and refuses; the export counts what it committed | 3.3, 7 |
| 9 | the routine aggregation gate did not run the input relation, so a record re-run from a revised input reached a table unless the full checker was run; a correlation diagnostic without a false-alarm bound could refuse a record | the first review of this manuscript, then measured | `input-digest` in the gate whenever the pinned statistics are on disk; the correlation clause reported as a warning | 3.1, 5.1 |

The dollar figures are list prices of August 2026 applied to
counts, and a reader a year on should re-price the counts; the project's
total spend on the provider was $42.59. P2 is preventive: it does not detect a
loop of correct calls; the account-level control that does was measured five times, on one provider's
sample deployment, at one submission rate, and its residue varied twofold between runs. The
13 checks are written by hand, one expression per fact; generating them from a declared
record schema is not what E-S1 evaluated.

One difference between the evaluated tree and the published one is unavoidable. The package holds this manuscript *and* the
record of the pass that evaluated the package, so writing that record back into the package changes
the package the pass examined. What a reader needs is the difference: the pass cloned the released
tag exactly, and the tree at `v1.2` differs from `v1.3` in this manuscript (Markdown, LaTeX, and PDF) and its
supplement, the step record the pass itself wrote, the files `CHANGELOG.md` lists for `v1.3` (the later result files and the two regenerated renders) and the gate (`src/record_checks.py`,
its tests, and `analyze_e1`'s use of it); no result CSV the pass read differs, and the gate's
change is why its verdict on Table 3's records is measured on `v1.3`. The
relations bind a record to its inputs; they do not bind it to the act of writing it down.

*What costs more as the problem grows.* The record this paper evaluates is 2,565 runs at three
sizes, and the number of runs is not what bounds the relations: every check is linear in rows. What
scales with the *problem* is what some of them compare against, and the costs fall into four kinds.
Comparing stored values across tables—schema, manifest, penalty, reference-row, scorer, the table
clauses of identities, and state-batch, which reads two summary probabilities and two counts per row—costs seconds at any N. Building the reference table enumerates the feasible set, C(N, K), which
is why the numerical study stops where it does; reference-row only reads what that produced, but
reference-input repeats the enumeration. Reading the artifacts—row-npz, npz-internal,
seed-distinct's batch clause, the artifact clauses of identities—walks the stored probabilities
over the feasible set, so both the storage and the walk grow with |F|. Re-simulating the state
(state-recompute) is the experiment itself. A reader working at a size where enumeration is out of reach retains the first kind and the digest, loses the reference comparisons and the artifact walk,
and loses state-batch with them, since its two summary probabilities are sums over the feasible set
that the record can no longer hold—a weaker record, not because the relations fail but because the
objects they compare stop existing. We have not measured that regime, and a design for it would have
to replace enumeration with something sampled, which is a different paper.

One limit of P1 is not ours to remove in this paper. A record is bound to its inputs by a digest of those
inputs, which allows a reader to detect a mix-up but not to re-derive the inputs: the price snapshots
behind the derived statistics are third-party data that the package may not redistribute
(Section 3.1), so the reproduction levels of Section S12.2 start from the statistics we publish and
trust us for the step before them. The binding is verifiable only where the inputs are, and closing that gap needs a
different data source instead of a different design: inputs a reader can resolve independently—a
public ledger's block height and transaction hash, say—would make the same record, relations and
reconstruction levels checkable end to end. We have not built that.
