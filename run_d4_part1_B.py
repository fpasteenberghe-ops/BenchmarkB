"""
DELIVERABLE 4, PART 1: current versus mixed-state sampling of the critic's training states,
Benchmark B, N = 144, VR critic, seeds 0-2 (copy of run_full_sweep_zhl_pi_B.py; only the
CONFIG, the run tag, the output folder and the sampling option differ).

    python -u run_d4_part1_B.py mixed         -> sweep_results_zhl_pi_B_mixed/
    python -u run_d4_part1_B.py trajectory    -> sweep_results_zhl_pi_B_trajectory/
                                                 (only needed if the existing runs in
                                                 sweep_results_zhl_pi_B/ do not reproduce,
                                                 see d4_part1_repro_check.py)
Everything else (10 outer iterations x 6000 critic steps, window 12 h, phi noise schedule,
returned iterate = lowest simulated cost) is the same as in the original sweep, so the budget
of simulated transitions is matched. Afterwards evaluate both folders with reevaluate_zhl_B.py
and compare with d4_part1_compare.py.

---------------------------------------------------------------------------------------------
BENCHMARK B (sell-only, psi >= 0) version of run_full_sweep_zhl_pi.py.

Full (critic loss, N, seed) sweep for A2, the ZHL-inspired VR critic + analytical
Hamiltonian policy iteration (zhl_pi_agent.py with constraint="sell"), evaluated against the
PDE reference policy psi_B (benchmark_B_reference.py, file benchmarkB_reference_wide.npz):
  * occupancy / coverage L2 policy error against psi_B (+ raw arrays for heatmaps)
  * B extras: error in the trade / no-trade region and the boundary band, false and
    missed trades
  * unregularized cost with 95% CI
  * paired cost gap J_N(psi_hat) - J_N(psi_B) on common paths
  * reference terms per N: J_N(psi_B) and w_B(0,0,1) (reference_terms.json)
  * critic value and d/dphi against the reference
  * wall-clock time, n_env, n_updates, n_parameters
There is no discrete-time exact optimum for B, so there is no "discrete" gap here.

Everything is saved as it goes, so an overnight run is safe:
  sweep_results_zhl_pi_B/
    config.json                 settings of this sweep
    log_<date_time>.txt         everything printed to the screen
    summary.json                one row per finished run (all scalar metrics)
    errors.txt                  traceback of any run that crashed
    runs/<tag>.json             same row per run (backup of summary.json)
    runs/<tag>.npz              raw arrays: rewards, TD/log-std history, test sets
    runs/<tag>_weights.pt       final actor + critic weights
    checkpoints/<tag>.pt        training state during a run (deleted when done)

If the script stops (crash, Windows update, laptop asleep), just start it
again with the same command: finished runs are skipped, and an unfinished
run continues after its last finished outer iteration.
A run that crashed is skipped for the rest of the night and retried on the
next start.

Run from the folder that contains benchmark_tantankov.py, zhl_pi_agent.py (the version with
constraint="sell"), benchmark_B_reference.py, benchmark_B_eval.py and
benchmarkB_reference_wide.npz:
    python -u run_full_sweep_zhl_pi_B.py
"""

import os
import sys
import json
import time
import datetime
import traceback
import numpy as np
import torch

import zhl_pi_agent
from benchmark_tantankov import evaluate_unregularized_cost
import benchmark_B_eval as be

# ============================================================================
# CONFIG -- keep ALPHAS / NS / SEEDS / evaluation sizes equal to the SAC
# sweep so the two tables are directly comparable.
# ============================================================================
SAMPLING = sys.argv[1] if len(sys.argv) > 1 else "mixed"   # "mixed" or "trajectory"
assert SAMPLING in ("mixed", "trajectory"), "usage: python -u run_d4_part1_B.py mixed|trajectory"
MIX = (1 / 3, 1 / 3, 1 / 3)       # shares: trajectory, coverage, switching region
COV_PHI, COV_X = (-0.5, 1.5), (0.3, 4.2)   # coverage box for TRAINING. Production lies in [0, 1];
                                  # with phi in [-2, 2] the terminal costs (up to ~900 against ~1 on
                                  # the paths) dominated the squared TD loss and the critic got worse
                                  # (smoke test 10 Nov 2026). The coverage DIAGNOSTIC stays on [-2, 2].
BAND_SD = 0.03                    # phi spread around the critic's no-trade boundary
POOL_REFRESH = 1000               # re-locate the boundary every ... critic steps
CRITIC_LOSSES = ["VR"]
NS = [144]
SEEDS = [0, 1, 2]
NUM_OUTER = 10                    # policy-improvement steps K
CRITIC_STEPS = 6000               # critic updates per policy evaluation
H0_HOURS = 12.0                   # window length h_0
PHI_NOISE = 0.3                   # phi spread of nu^train at k = 0
PHI_NOISE_FINAL = 0.05            # ... decreasing to this value at the last outer iteration
IMPROVEMENT = "discrete"          # Hamiltonian minimizer on the grid ("continuous" = -w_phi/kappa)
N_EPISODES_COST = 1000
N_PATHS_GAP = 1000
N_PATHS_REF = 2000                # J_N(psi_B) per N (computed once, cached)
REFERENCE_PATH = "benchmarkB_reference_wide.npz"

OUTPUT_DIR = f"sweep_results_zhl_pi_B_{SAMPLING}"
# ============================================================================

RUNS_DIR = os.path.join(OUTPUT_DIR, "runs")
CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "summary.json")
ERRORS_PATH = os.path.join(OUTPUT_DIR, "errors.txt")
for d in (OUTPUT_DIR, RUNS_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# Logging: everything printed also goes to a log file (flushed every line)
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def _start_log():
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    f = open(os.path.join(OUTPUT_DIR, f"log_{stamp}.txt"), "a", encoding="utf-8")
    # use the CURRENT stdout/stderr, so output also appears in a Jupyter cell
    # when started with  %run run_full_sweep_zhl_pi.py
    sys.stdout = _Tee(sys.stdout, f)
    sys.stderr = _Tee(sys.stderr, f)


# ---------------------------------------------------------------------------
# Safe writing helpers: write to a temp file, then rename (never half-written)
# ---------------------------------------------------------------------------
def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    os.replace(tmp, path)


def _atomic_npz(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_torch(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_summary():
    """Rebuild the summary from the per-run files, so it is complete even if
    summary.json was lost or damaged."""
    rows = []
    for fn in sorted(os.listdir(RUNS_DIR)):
        if fn.endswith(".json"):
            with open(os.path.join(RUNS_DIR, fn)) as f:
                rows.append(json.load(f))
    return rows


def _scalars(d, prefix=""):
    """All scalar entries of a metric dict (skips arrays), so every number the
    benchmark returns ends up in the summary, whatever its exact keys."""
    return {prefix + k: float(v) for k, v in d.items()
            if v is not None and np.ndim(v) == 0}


def _tag(loss, N, seed):
    return f"zhlpiB_{loss}_{IMPROVEMENT}_h{H0_HOURS:g}_N{N}_K{NUM_OUTER}_{SAMPLING}_seed{seed}"


def reference_terms(N, env):
    """J_N(psi_B) and w_B(0,0,1) for this N, computed once and cached."""
    path = os.path.join(OUTPUT_DIR, "reference_terms.json")
    terms = {}
    if os.path.exists(path):
        with open(path) as f:
            terms = json.load(f)
    if str(N) not in terms:
        print(f"  reference terms for N={N} (once)...", flush=True)
        terms[str(N)] = be.reference_cost_terms_B(env, n_paths=N_PATHS_REF)
        _atomic_json(terms, path)
    return terms[str(N)]


def run_one(loss, N, seed):
    tag = _tag(loss, N, seed)
    print("=" * 70 + f"\nRUN {tag}   ({datetime.datetime.now():%H:%M:%S})\n" + "=" * 70,
          flush=True)
    ckpt_path = os.path.join(CKPT_DIR, f"{tag}.pt")

    t0 = time.time()
    agent, env, episode_rewards = zhl_pi_agent.train(
        num_outer=NUM_OUTER, critic_steps=CRITIC_STEPS, N=N, seed=seed, critic_loss=loss,
        h0_hours=H0_HOURS, phi_noise=PHI_NOISE, phi_noise_final=PHI_NOISE_FINAL,
        improvement=IMPROVEMENT, verbose=True, checkpoint_path=ckpt_path,
        constraint="sell", reference_path=REFERENCE_PATH,
        sampling=SAMPLING, mix=MIX, cov_phi=COV_PHI, cov_x=COV_X, band_sd=BAND_SD,
        pool_refresh=POOL_REFRESH)
    hist = agent.train_history
    print(f"training done ({hist['train_seconds']:.0f}s of training in total); "
          f"saving weights and evaluating...", flush=True)

    # save the trained networks BEFORE evaluation, so they are never lost
    _atomic_torch({"critic": agent.critic.state_dict(), "G": agent.G.state_dict(),
                   "policy_net": agent.policy.net.state_dict() if agent.policy.net is not None else None,
                   "improvement": IMPROVEMENT, "critic_loss": loss, "N": N, "seed": seed,
                   "constraint": "sell", "sampling": SAMPLING},
                  os.path.join(RUNS_DIR, f"{tag}_weights.pt"))

    t_eval = time.time()
    detailed = be.evaluate_policy_error_B(agent, env)
    print("  policy error done", flush=True)
    cost = evaluate_unregularized_cost(agent, env, n_episodes=N_EPISODES_COST)
    print("  unregularized cost done", flush=True)
    gap_ref = be.paired_cost_gap_B(agent, env, n_paths=N_PATHS_GAP)
    print("  paired gap (reference psi_B) done", flush=True)
    critic = be.evaluate_critic_error_B(agent.critic_value_estimate, env)
    print("  critic error done", flush=True)
    ref_terms = reference_terms(N, env)
    eval_seconds = time.time() - t_eval

    _atomic_npz(
        os.path.join(RUNS_DIR, f"{tag}.npz"),
        episode_rewards=np.array(episode_rewards),
        critic_td=np.array(hist["critic_td"]),
        critic_terminal=np.array(hist["critic_terminal"]),
        occ_t=detailed["occ_t"], occ_phi=detailed["occ_phi"], occ_x=detailed["occ_x"],
        occ_psi_hat=detailed["occ_psi_hat"], occ_psi_star=detailed["occ_psi_star"],
        cov_t=detailed["cov_t"], cov_phi=detailed["cov_phi"], cov_x=detailed["cov_x"],
        cov_psi_hat=detailed["cov_psi_hat"], cov_psi_star=detailed["cov_psi_star"],
        occ_region=detailed["occ_region"],
    )

    row = {
        "tag": tag, "algorithm": "zhl_vr_critic_hamiltonian_pi", "benchmark": "B_sell_only",
        "critic_loss": loss, "sampling": SAMPLING,
        "pool_valid_mean": float(np.mean(hist["pool_valid"])) if hist.get("pool_valid") else None,
        "pool_seconds": hist.get("pool_seconds", 0.0),
        "improvement": IMPROVEMENT, "h0_hours": H0_HOURS, "N": N, "seed": seed, "dt": env.dt,
        "num_outer_run": len(hist["outer"]), "critic_steps": CRITIC_STEPS,
        "best_k": hist["best_k"], "n_env": hist["n_env"],
        "n_critic_updates": len(hist["critic_td"]),
        "n_parameters": agent.count_parameters(),
        "wall_clock_seconds": hist["train_seconds"],     # training only, like SAC
        "eval_seconds": eval_seconds,
        "critic_w0": agent.critic_value_estimate([0.0, 0.0, 1.0]),
        "outer_iterations": hist["outer"],               # per-k validation (pi_1 check, gap, ...)
        "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        **_scalars(detailed),
        **_scalars(cost, "cost_"),
        **_scalars(gap_ref, "gap_ref_"),
        **_scalars(critic, "critic_"),
        **_scalars(ref_terms, "ref_"),
    }
    _atomic_json(row, os.path.join(RUNS_DIR, f"{tag}.json"))   # marks the run as DONE

    # the run is fully saved: the training checkpoint is no longer needed
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print(f"  L2_occ={row.get('l2_occupancy', float('nan')):.2e}  "
          f"L2_cov={row.get('l2_coverage', float('nan')):.2e}  "
          f"gap vs psi_B={row.get('gap_ref_mean_diff', float('nan')):.4f}"
          f"+-{row.get('gap_ref_ci95_halfwidth', float('nan')):.4f}  "
          f"false trades={row.get('false_trade_rate', float('nan')):.2%}  "
          f"run time={time.time() - t0:.0f}s", flush=True)
    return row


if __name__ == "__main__":
    _start_log()
    be.get_reference(REFERENCE_PATH)     # fail early if the reference file is missing
    _atomic_json({
        "CRITIC_LOSSES": CRITIC_LOSSES, "NS": NS, "SEEDS": SEEDS, "NUM_OUTER": NUM_OUTER,
        "CRITIC_STEPS": CRITIC_STEPS, "H0_HOURS": H0_HOURS, "PHI_NOISE": PHI_NOISE,
        "PHI_NOISE_FINAL": PHI_NOISE_FINAL, "IMPROVEMENT": IMPROVEMENT,
        "N_EPISODES_COST": N_EPISODES_COST, "N_PATHS_GAP": N_PATHS_GAP,
        "N_PATHS_REF": N_PATHS_REF, "REFERENCE_PATH": REFERENCE_PATH,
        "SAMPLING": SAMPLING, "MIX": MIX, "COV_PHI": COV_PHI, "COV_X": COV_X,
        "BAND_SD": BAND_SD, "POOL_REFRESH": POOL_REFRESH,
        "benchmark": "B_sell_only", "torch": torch.__version__,
        "numpy": np.__version__, "started_at": datetime.datetime.now().isoformat(),
    }, os.path.join(OUTPUT_DIR, "config.json"))

    summary = _load_summary()
    done = {r["tag"] for r in summary}
    failed = []
    combos = [(l, N, s) for l in CRITIC_LOSSES for N in NS for s in SEEDS]

    for i, (loss, N, seed) in enumerate(combos, 1):
        tag = _tag(loss, N, seed)
        if tag in done:
            print(f"[{i}/{len(combos)}] skip {tag} (already done)")
            continue
        print(f"[{i}/{len(combos)}]")
        try:
            summary.append(run_one(loss, N, seed))
            _atomic_json(summary, SUMMARY_PATH)
        except KeyboardInterrupt:
            print("Stopped by user. Restart the same command to continue.")
            raise
        except Exception:
            failed.append(tag)
            msg = traceback.format_exc()
            print(f"!!! RUN {tag} FAILED, continuing with the next run:\n{msg}", flush=True)
            with open(ERRORS_PATH, "a") as f:
                f.write(f"\n===== {tag}  {datetime.datetime.now()} =====\n{msg}")

    _atomic_json(summary, SUMMARY_PATH)
    print(f"\nFINISHED: {len(summary)}/{len(combos)} runs saved in '{OUTPUT_DIR}'.")
    if failed:
        print(f"{len(failed)} run(s) failed (see errors.txt), restart to retry: {failed}")
