# Benchmark B (Tan–Tankov, sell-only): reference solver and ZHL

Benchmark B is the sell-only case (ψ ≥ 0) of the Tan–Tankov wind-producer trading problem.
Unlike Benchmark A (buy and sell), it has no closed-form solution. This repository contains

1. a dedicated 2-D HJB **reference solver**, validated against the closed form of Benchmark A
   and checked by a grid convergence study;
2. the **ZHL-inspired method** (variance-reduced critic + analytical Hamiltonian policy
   iteration, with the sell-only constraint) trained on B and evaluated against the reference;
3. **diagnostics** of where and why the learned policy differs from the reference, in
   particular near the no-trade boundary ψ = 0.

Benchmark A (SAC, Jia–Zhou and ZHL on the buy-and-sell case) is in a separate repository:
https://github.com/fpasteenberghe-ops/benchmarkA

Model and conventions are identical to `benchmark_tantankov.py` (time in hours, T = 144,
κ ≈ 200, P = 100, X0 = 1, φ0 = 0). The HJB for B has Hamiltonian H(p) = −(p⁻)²/(2κ) and
optimal policy ψ_B = (−∂_φ w/κ)⁺. ψ_REF denotes the numerical reference, ε_REF its error.

---

## Setup

- Python 3.10 with PyTorch (CPU), NumPy, SciPy and Matplotlib (conda environment `sac_env`).
- Run every script **from this folder**: the scripts import `benchmark_tantankov.py`,
  `benchmark_B_reference.py` and `zhl_pi_agent.py` from it and write their results here.

```
conda activate sac_env
python -u <script>.py
```

**Note:** `zhl_pi_agent.py` here is the Benchmark B version (options `constraint="sell"` and
`sampling="trajectory"/"mixed"`). It differs from the file with the same name in the Benchmark A
repository.

**Results and the reference solution are not in this repository.** The reference files are
100–200 MB each and the results several GB; the scripts below regenerate them. Only the frozen
test set `testsets_AB.npz` (2.3 MB) is included, so that all errors are measured on exactly the
same points.

---

## Overview: what to run

| Step | Script | Output |
|---|---|---|
| 1. Validate the solver | `validate_reference_solver.py` | `results/` (validation summary and the first reference `benchmarkB_reference.npz`) |
| 2. Reference + convergence study | `reference_convergence_study.py` | `testsets_AB.npz`, `convergence_study/` (levels and `benchmarkB_reference_REF.npz`) |
| 3. Checks of the reference | `check_section_figures.py`, `convergence_by_region.py` | tables and figures of the reference section; `convergence_by_region/` |
| 4. Train ZHL on B | `run_full_sweep_zhl_pi_B.py` | `sweep_results_zhl_pi_B/` |
| 5. Original evaluation | `analyze_b2.py`, `zhl_B_figures.py` | `analysis_b2/`, `zhl_B_figures/` |
| 6. Re-evaluation on the frozen test set | `reevaluate_zhl_B.py`, `zhl_B_figures_frozen.py` | `reevaluation_B/`, `zhl_B_figures_frozen/` |
| 7. Diagnostics | see below | one folder per script |

Steps 5 and 6 do similar jobs. Step 5 is the **original evaluation**, against the first version
of the reference and on per-run test sets. Step 6 **re-evaluates the same runs** (no retraining)
against the final reference REF on the frozen test set. Step 6 is the current evaluation;
step 5 is kept so that the earlier numbers can be reproduced.

---

## 1–3. Reference solver

`benchmark_B_reference.py` contains the model, the closed-form Benchmark A for validation, and
`HJBSolver2D`, a finite-difference solver in (φ, ξ = ln x) with constraint `"none"` or `"sell"`:
Strang splitting per time step (half diffusion step with Crank–Nicolson in ξ, trading step with
implicit Euler, upwind one-sided stencils and policy iteration, half diffusion step), on a graded
time grid. The stored policy is ψ = (−D⁰w/κ)⁺, with hourly snapshots and finer snapshots in the
last hours.

| File | Content |
|---|---|
| `benchmark_B_reference.py` | model, Benchmark A closed form, `HJBSolver2D`, `simulate_policy` |
| `validate_reference_solver.py` | Part A: the solver without constraint against the closed form of Benchmark A. Part B: the sell-only solution, checked against Pontryagin in the deterministic limit (σ = 0), by self-convergence, by w_B ≥ w_A, and by Monte Carlo cost of ψ_B from (0, 0, 1). Saves the first reference `results/benchmarkB_reference.npz`. About 2.5 h |
| `reference_convergence_study.py` | grid refinement in t, φ and ξ; frozen test set `testsets_AB.npz`; reference REF |
| `check_section_figures.py` | tables and figures of the reference checks |
| `convergence_by_region.py` | observed convergence order near and away from the no-trade boundary |

---

## 4. Training ZHL on B

```
python -u run_full_sweep_zhl_pi_B.py
```

VR critic for N ∈ {72, 144, 288} × seeds {0, 1, 2}, plus TD runs as a check; each run is
10 policy iterations of 6000 critic steps with critic window h0 = 12 h. One run takes about
25–60 min on a laptop CPU at N = 144.
Output: `sweep_results_zhl_pi_B/` with per run a `.json` (metrics and per-iteration history), a
`.npz` (test-set predictions and critic loss) and `_weights.pt`; plus `summary.json`.
`benchmark_B_eval.py` holds the evaluation functions used by the sweep.

---

## 5. Original evaluation

```
python analyze_b2.py
python zhl_B_figures.py
```

`analyze_b2.py` is the Benchmark B counterpart of Benchmark A's `analyze_a2.py`: summary, cost
and convergence tables, the cost decomposition J_N(ψ̂) − w_B = [J_N(ψ̂) − J_N(ψ_B)] + [J_N(ψ_B) − w_B]
(no exact discrete optimum exists for B), trade / no-trade / boundary-band errors with false and
missed trades, critic errors, and VR vs TD for one configuration (N = 72, seed 0).
Output: `analysis_b2/` (`tables.tex`, figures, `analysis_output.txt`).

`zhl_B_figures.py` makes heatmaps of the policy error over (t, X), the error over time and the
policy-iteration curves (N = 144, VR, seeds pooled), in the style of Benchmark A's
`compare_figures.py`. Output: `zhl_B_figures/`.

---

## 6. Re-evaluation on the frozen test set

```
python -u reevaluate_zhl_B.py          # about 10–30 min
python -u zhl_B_figures_frozen.py      # add --plot_only to redraw from saved points
```

Both rebuild each run's returned policy from its saved weights (checked against the saved
predictions) and need `testsets_AB.npz` and `convergence_study/` from step 2.

`reevaluate_zhl_B.py` computes per run: the policy error on the frozen occupancy set (with the
interval max(0, e − ε_REF) ≤ ‖ψ̂ − ψ_B‖ ≤ e + ε_REF), on the coverage set and along the learned
policy's own trajectories; errors in the trade / no-trade region and the boundary band with
false and missed trades; the paired cost gap J_N(ψ̂) − J_N(ψ_REF) on 2000 common paths; and the
critic's value and ∂_φ against w_REF. Once per N it computes the execution-grid sensitivity of
the reference on coupled paths. Seed spread and Monte Carlo intervals are reported separately.
Output: `reevaluation_B/` (`summary.txt`, `runs.json`, `tables.tex`).

`zhl_B_figures_frozen.py` remakes the figures on the frozen test set: heatmaps of |ψ̂ − ψ_REF|
and the signed error (empty bins in grey), error over time with the seed range, and
J(π_k) − J(ψ_REF) per policy iteration with 95% intervals. It also saves the per-point arrays
in `zhl_B_figures_frozen/points/`, which some diagnostics use.

---

## 7. Diagnostics

| File | Question |
|---|---|
| `exec_term_ci.py` | 95% interval for the execution-grid term J_N(ψ_REF) − J_1152(ψ_REF) on coupled paths (one paired difference per path, so the covariance between grid steps is kept); also the part caused by the left-endpoint running cost. Output: `exec_term_ci/` |
| `d4_part2_update_check.py` | Does the stabilised policy update cause the undertrading? Compares it with the exact discrete update on the same critics. Output: `d4_part2/` |
| `run_d4_part1_B.py`, `d4_part1_compare.py` | Does sampling more states near the switch help? Trains with a mixture of trajectory, coverage and switching states at matched budget (`python -u run_d4_part1_B.py mixed`, then `reevaluate_zhl_B.py --runs_dir ... --out reevaluation_B_mixed`, then `d4_part1_compare.py`) |
| `make_initial_critics.py`, `day1_initial_critic_slope.py` | Is the critic's inventory slope already wrong at the start (known-answer check on the first day, when X is frozen)? Produces `fig_day1_initial_critic_slope` |
| `frozen_policy_slope.py` | Does the critic's slope match the true slope of the policy it evaluates, from paired rollouts? |
| `missed_split_full.py` | Why are sales missed? On the frozen occupancy panel, splits missed sales into states where the critic's slope gives no sale at all (−∂_φV ≤ 0) and states with a positive sale below the threshold; also the lost sales volume and the slope error ∂_φV − ∂_φw_REF in the trade and no-trade region. Output: `missed_split/` |
| `zhl_B_paths_costs.py` | Three example paths of ψ_REF and ZHL with the same noise, the realised cost of 20000 paths for both, and the per-path cost difference, also split by realised production f(X_T). Output: `zhl_B_paths_costs/` |
| `gradient_norms.py` | Size of ∂_φw_REF and of the critic's gradient error per time window and per trade / no-trade region, compared with the policy error it can cause. Uses the per-point files of `zhl_B_figures_frozen.py`. Output: `gradient_norms/` |

### Note on the saved critic

The run files store two networks. `critic` is the critic of the last evaluation phase.
`policy_net` is the critic of phase k* − 1, from which the returned policy π_{k*} is built; the
two coincide only when k* is the last iteration. The re-evaluation and the frozen-set figures
use `policy_net`, so their critic errors refer to the network behind the returned policy.

---

## Changes

- **December 2026:** diagnostics of the critic's inventory slope (`make_initial_critics.py`,
  `day1_initial_critic_slope.py`, `frozen_policy_slope.py`), `missed_split_full.py`,
  `zhl_B_paths_costs.py`.
- **November 2026:** re-evaluation on the frozen test set against the final reference;
  convergence by region; stabilised-update check; mixed-sampling experiment.
- **October 2026:** reference solver, convergence study, ZHL sweep on B, original evaluation.

## Reference

Z. Tan and P. Tankov, Optimal trading policies for wind energy producer,
*SIAM Journal on Financial Mathematics* 9(1), 315–346, 2018.
