"""
make_initial_critics.py
=======================
Recreates the INITIAL critic (policy iteration k = 0: the critic that evaluates pi_0 = 0 and from
which pi_1 is computed) of the finished ZHL runs on Benchmark B, for day1_initial_critic_slope.py.

Why a rerun is needed: train() in zhl_pi_agent.py overwrites its checkpoint after every outer
iteration, and the sweep saves only the final weights (critic of the last iteration and the
returned policy_net). The k = 0 critic was never kept.

Why the rerun gives the same critic: the first outer iteration only depends on the seed and the
settings. With num_outer = 1 the phi spread at k = 0 is phi_noise, as in the 10-iteration run, the
learning-rate schedule restarts per iteration, and warm_start plays no role at k = 0. The script
checks this: it prints the run's own outer-iteration-0 numbers (cost of pi_1, gap, pi_1 error vs
its closed form) next to the rerun's. They should agree to round-off.

Run (Anaconda Prompt, sac_env, in the folder with zhl_pi_agent.py, benchmark_B_eval.py, the
reference files and sweep_results_zhl_pi_B/):
    python -u make_initial_critics.py --N 144 --seeds 0 1 2
Cost: one outer iteration of 6000 critic steps per seed, about a tenth of a full run.
Output: initial_critics/VR_N<N>_seed<s>_k0.pt  (critic state dict + the train() settings used)
"""
import argparse
import glob
import inspect
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zhl_pi_agent as za

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=144)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--loss", default="VR")
ap.add_argument("--runs_dir", default=os.path.join("sweep_results_zhl_pi_B", "runs"))
ap.add_argument("--out", default="initial_critics")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

TRAIN_ARGS = set(inspect.signature(za.train).parameters)


def find_run(N, seed, loss):
    for fn in glob.glob(os.path.join(args.runs_dir, "*.json")):
        with open(fn) as f:
            r = json.load(f)
        if r.get("critic_loss") == loss and int(r.get("N", -1)) == N and int(r.get("seed", -1)) == seed:
            return fn, r
    return None, None


def run_settings(r):
    """train() keyword arguments of the original run: from its 'config' block if present,
    otherwise from the top level of the json. Only names that train() accepts are kept."""
    src = dict(r)
    src.update(r.get("config", {}) or {})
    kw = {k: v for k, v in src.items() if k in TRAIN_ARGS}
    for k in ("mix", "cov_phi", "cov_x"):
        if k in kw and isinstance(kw[k], list):
            kw[k] = tuple(kw[k])
    return kw


def first_outer(r):
    for key in ("outer_iterations", "outer"):
        if isinstance(r.get(key), list) and r[key]:
            return r[key][0]
    h = r.get("history") or {}
    if isinstance(h.get("outer"), list) and h["outer"]:
        return h["outer"][0]
    return None


for seed in args.seeds:
    fn, r = find_run(args.N, seed, args.loss)
    if r is None:
        print(f"no {args.loss} run with N={args.N}, seed={seed} in {args.runs_dir}; skipped")
        continue
    kw = run_settings(r)
    kw.update(N=args.N, seed=seed, critic_loss=args.loss, constraint="sell",
              num_outer=1, checkpoint_path=None, verbose=True, num_episodes=None)
    print(f"\n=== {os.path.basename(fn)}: rerunning outer iteration 0 with "
          + ", ".join(f"{k}={v}" for k, v in sorted(kw.items()) if k not in ("verbose",)))
    agent, env, _ = za.train(**kw)
    new0 = agent.train_history["outer"][0]
    old0 = first_outer(r)
    keys = ("cost_pi_k", "w0_critic", "cost", "gap", "rel_policy_error", "pi1_rel_error")
    if old0 is not None:
        print("  check against the original run, outer iteration 0 (should agree):")
        for k in keys:
            if k in old0 and k in new0:
                print(f"    {k:18s} original {old0[k]: .6f}   rerun {new0[k]: .6f}")
    else:
        print("  (the run's json has no per-iteration history; no reproduction check possible)")
    path = os.path.join(args.out, f"{args.loss}_N{args.N}_seed{seed}_k0.pt")
    torch.save({"critic": agent.critic.state_dict(), "train_kwargs": kw,
                "hidden": kw.get("hidden", 128), "layers": kw.get("layers", 3),
                "value_scale": kw.get("value_scale", 10.0), "outer0": new0}, path)
    print(f"  saved {path}")
