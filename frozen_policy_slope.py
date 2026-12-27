"""
frozen_policy_slope.py
======================
The table asked for on p. 16 of the feedback of 3 Dec 2026: for a FROZEN later policy pi_k,
compare
    p_pi    the true inventory slope of the frozen policy, d/dphi V^{pi_k}_N(t, phi, x),
            estimated by paired rollouts from phi +- d that apply pi_k at every later state
    p_theta the slope of the critic that evaluated pi_k (autograd)
    p_ref   the slope of the optimal reference, d/dphi w_REF
and the sales each slope implies. This splits the slope error as on p. 6:
    p_theta - p_ref = (p_theta - p_pi)   +   (p_pi - p_ref)
                      critic evaluation      evaluated policy vs reference
  * first term dominates  -> the critic does not learn the slope of its own policy (critic fitting)
  * second term dominates -> the critic is right; the policy iterates themselves have the wrong
                             slope (follow the iterations)

Which pairs exist without retraining. The sweep saved the critic of the LAST outer iteration
(ck["critic"], which evaluated pi_{K-1}) and the network of the RETURNED policy (ck["policy_net"]).
They form a pair (policy, its own critic) only when the returned iterate is pi_{K-1}: for N = 144
this holds for seeds 0 and 2 (returned iterate 9 of 10), not for seed 1 (iterate 10). The script
reads the returned iterate from the run's json when it can and refuses runs where the pair does
not match.

The rollouts use the same transition and cost as reevaluate_zhl_B.py (exact log-normal X, psi
held per step, running cost (phi mu + kappa/2 psi^2) dt), but stop at T- and use the jump-averaged
terminal cost P[(phi - m1)^2 + m2 - m1^2] (Model.terminal_value), as the critic is trained to.
This removes the jump noise without changing the expected value. In addition a martingale control
variate sum_n G(t_n, phi_n, X_n) (X_{n+1} - X_n), G = d/dx of the critic (default) or of w_REF, is
subtracted per path: it has mean zero for any G, so it does not bias the slope, and it removes most
of the noise from the future forecast. (Test on pi_0 with the exact value: half-width 1.0 -> 0.014
at 4000 paths, same mean.) The half-width without it is printed for comparison.

Run (Anaconda Prompt, sac_env, folder 'Benchmark B reference solver'):
    python -u frozen_policy_slope.py --N 144 --seeds 0 2
Options: --n_per_group 20 (states per group), --n_paths 4000, --d 0.02 (then d/2 as a check).
Outputs in frozen_policy/: summary.txt, states.json, table.tex. Run time: a few minutes.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zhl_pi_agent as za
from benchmark_B_reference import Model, HJBSolver2D

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=144)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 2])
ap.add_argument("--loss", default="VR")
ap.add_argument("--runs_dir", default=os.path.join("sweep_results_zhl_pi_B", "runs"))
ap.add_argument("--test_file", default="testsets_AB.npz")
ap.add_argument("--study_dir", default="convergence_study")
ap.add_argument("--n_per_group", type=int, default=20)
ap.add_argument("--n_paths", type=int, default=4000)
ap.add_argument("--d", type=float, default=0.02)
ap.add_argument("--out", default="frozen_policy")
ap.add_argument("--cv", choices=["critic", "ref", "none"], default="critic",
                help="martingale control variate: sum G (X_{n+1} - X_n) with G = d/dx of the critic or of w_REF")
ap.add_argument("--force", action="store_true", help="skip the returned-iterate check")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "summary.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


M = Model()
T, KAPPA, N = M.T, M.kappa, args.N
DT = T / N
TH = 1e-4
TS = np.load(args.test_file)
LREF = np.load(os.path.join(args.study_dir, "levels", "B_REF.npz"))
REF = HJBSolver2D.load(os.path.join(args.study_dir, "benchmarkB_reference_REF.npz"), M)
occ_t, occ_phi, occ_x, psiR_occ = TS["occB_t"], TS["occB_phi"], TS["occB_x"], LREF["occ_psi"]
k_ = occ_t / DT
SUB = np.abs(k_ - np.round(k_)) < 1e-6
V_STEP = np.array([float(M.sigma2_integral(n * DT, (n + 1) * DT)) for n in range(N)])  # no jump


# ---- run, pair check, networks ----------------------------------------------------------------
def find_run(seed):
    for fn in glob.glob(os.path.join(args.runs_dir, "*.json")):
        with open(fn) as f:
            r = json.load(f)
        if r.get("critic_loss") == args.loss and int(r.get("N", -1)) == N and int(r.get("seed", -1)) == seed:
            return fn, r
    return None, None


def outer_list(r):
    for key in ("outer_iterations", "outer"):
        if isinstance(r.get(key), list) and r[key]:
            return r[key]
    h = r.get("history") or {}
    return h.get("outer") if isinstance(h.get("outer"), list) else None


def returned_iterate(r):
    for v in (r.get("best_k"), (r.get("history") or {}).get("best_k"), r.get("returned_iterate")):
        if v is not None:
            return int(v)
    return None


def load_pair(weights, npz):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    sd_pol, sd_cri = ck["policy_net"], ck["critic"]
    layers = sum(1 for k in sd_pol if k.endswith(".weight")) - 1
    hidden = sd_pol["net.0.weight"].shape[0]
    check = None
    if os.path.exists(npz):
        d = np.load(npz)
        if "cov_psi_hat" in d.files:
            check = (torch.tensor(np.stack([d["cov_t"], d["cov_phi"], d["cov_x"]], 1), dtype=torch.float32),
                     d["cov_psi_hat"])
    best = None
    for scale in (10.0, 1.0):
        net = za.MLP(hidden, layers, scale); net.load_state_dict(sd_pol); net.eval()
        pol = za.HamiltonianPolicy(net, KAPPA, DT, T, ck.get("improvement", "discrete"), constraint="sell")
        err = float(np.max(np.abs(pol(check[0]).numpy() - check[1]))) if check else 0.0
        if best is None or err < best[0]:
            best = (err, pol, scale)
        if check is None:
            break
    c_layers = sum(1 for k in sd_cri if k.endswith(".weight")) - 1
    critic = za.MLP(sd_cri["net.0.weight"].shape[0], c_layers, best[2])
    critic.load_state_dict(sd_cri); critic.eval()
    return best[1], critic, best[0]


def critic_derivs(critic, t, phi, x):
    S = torch.tensor(np.stack([t, phi, x], 1), dtype=torch.float32, requires_grad=True)
    g = torch.autograd.grad(critic(S).sum(), S, create_graph=True)[0][:, 1]
    gg = torch.autograd.grad(g.sum(), S)[0][:, 1]
    return g.detach().numpy().astype(float), gg.detach().numpy().astype(float)


def ref_slope(t, phi, x):
    t, phi, x = (np.atleast_1d(np.asarray(a, float)) for a in (t, phi, x))
    return (REF.value(t, phi + REF.dphi, x) - REF.value(t, phi - REF.dphi, x)) / (2 * REF.dphi)


# ---- frozen-policy value by paired rollouts -----------------------------------------------------
def terminal_cost(phi, x, chunk=1000):
    """jump-averaged terminal cost P[(phi - m1)^2 + m2 - m1^2], in chunks (the quadrature has
    4001 nodes per point, so all paths at once would need too much memory)"""
    shape = phi.shape
    phi, x = phi.ravel(), x.ravel()
    out = np.empty_like(phi)
    for i in range(0, phi.size, chunk):
        out[i:i + chunk] = M.terminal_value(phi[i:i + chunk], x[i:i + chunk])
    return out.reshape(shape)


def grad_x(t, phi, x, critic):
    """G = d/dx of the control-variate function at the current states (any adapted G keeps the
    estimator unbiased, because E[X_{n+1} - X_n | F_n] = 0 for the exact log-normal step)."""
    if args.cv == "critic":
        S = torch.tensor(np.stack([t, phi, x], 1), dtype=torch.float32, requires_grad=True)
        return torch.autograd.grad(critic(S).sum(), S)[0][:, 2].numpy().astype(float)
    h = 1e-3
    return (REF.value(t, phi, x * (1 + h)) - REF.value(t, phi, x * (1 - h))) / (2 * h * x)


def frozen_costs(pol, t0, phi_starts, x0, Z, critic):
    """Per-path cost-to-go of the frozen policy from (t0, phi, x0) for every phi in phi_starts,
    on the SAME normals Z (common random numbers). Returns (raw, with control variate), each of
    shape (len(phi_starts), n_paths)."""
    n0 = int(round(t0 / DT))
    K, n = len(phi_starts), Z.shape[1]
    phi = np.repeat(np.asarray(phi_starts, float)[:, None], n, 1)
    x = np.full((K, n), float(x0))
    cost = np.zeros((K, n)); cv = np.zeros((K, n))
    for j, step in enumerate(range(n0, N)):
        tn = step * DT
        S = torch.tensor(np.stack([np.full(K * n, tn), phi.ravel(), x.ravel()], 1), dtype=torch.float32)
        psi = np.maximum(pol(S).numpy().astype(float).reshape(K, n), 0.0)
        cost += (phi * M.mu + 0.5 * KAPPA * psi ** 2) * DT
        v = V_STEP[step]                       # diffusion only; the jump is in the terminal cost
        xn = x * np.exp(-0.5 * v + np.sqrt(v) * Z[j][None, :])
        if args.cv != "none" and v > 0:
            G = grad_x(np.full(K * n, tn), phi.ravel(), x.ravel(), critic).reshape(K, n)
            cv += G * (xn - x)
        x = xn
        phi = phi + psi * DT
    raw = cost + terminal_cost(phi, x)
    return raw, raw - cv


def frozen_slope(pol, critic, t0, phi0, x0, rng):
    d = args.d
    starts = [phi0 - d, phi0 - d / 2, phi0, phi0 + d / 2, phi0 + d]
    Z = rng.standard_normal((N - int(round(t0 / DT)), args.n_paths))
    raw, C = frozen_costs(pol, t0, starts, x0, Z, critic)
    out = {"raw_halfwidth": float(1.96 * ((raw[4] - raw[0]) / (2 * d)).std(ddof=1) / np.sqrt(raw.shape[1]))}
    for name, (a, b, h) in {"central_d": (4, 0, 2 * d), "central_d2": (3, 1, d),
                            "forward_d2": (3, 2, d / 2), "backward_d2": (2, 1, d / 2)}.items():
        diff = (C[a] - C[b]) / h
        out[name] = (float(diff.mean()), float(1.96 * diff.std(ddof=1) / np.sqrt(diff.size)))
    return out


def implied(p, vpp):
    """sale implied by a slope p with the update's denominator (critic curvature at that state)"""
    return np.maximum(-p / (KAPPA + DT * np.maximum(vpp, 0.0)), 0.0)


# ---- main --------------------------------------------------------------------------------------
all_rows = []
for seed in args.seeds:
    fn, r = find_run(seed)
    if r is None:
        log(f"no {args.loss} run with N={N}, seed={seed}; skipped"); continue
    outer = outer_list(r)
    kb = returned_iterate(r)
    k_last = len(outer) - 1 if outer else None
    if kb is not None and k_last is not None:
        ok = (kb == k_last)
        log(f"\n=== seed {seed}: returned iterate pi_{kb}, last critic evaluated pi_{k_last} -> "
            + ("a matching pair" if ok else "NOT a matching pair"))
        if not ok and not args.force:
            log("    skipped (use --force to run anyway)"); continue
    else:
        log(f"\n=== seed {seed}: returned iterate not found in the json; assuming the pair matches "
            f"(true for N=144 seeds 0 and 2)")
    pol, critic, chk = load_pair(fn[:-5] + "_weights.pt", fn[:-5] + ".npz")
    log(f"    rebuild check {chk:.1e}")
    rng = np.random.default_rng(1000 + seed)

    # states: day-1 points, plus sampled missed / material / no-trade states of the frozen panel
    t_, p_, x_, ref_ = occ_t[SUB], occ_phi[SUB], occ_x[SUB], psiR_occ[SUB]
    hat_ = pol(torch.tensor(np.stack([t_, p_, x_], 1), dtype=torch.float32)).numpy().astype(float)
    groups = {"missed": (ref_ > TH) & (hat_ <= TH), "material": (ref_ > TH) & (hat_ > TH), "no-trade": ref_ <= TH}
    states = [("day 1", 0.0, ph, 1.0) for ph in (-0.05, 0.0, 0.02, 0.05)]
    for g, m in groups.items():
        idx = np.flatnonzero(m)
        for i in rng.choice(idx, size=min(args.n_per_group, idx.size), replace=False):
            states.append((g, float(t_[i]), float(p_[i]), float(x_[i])))

    T_ = np.array([s[1] for s in states]); P_ = np.array([s[2] for s in states]); X_ = np.array([s[3] for s in states])
    p_th, vpp = critic_derivs(critic, T_, P_, X_)
    p_rf = ref_slope(T_, P_, X_)
    psi_hat = pol(torch.tensor(np.stack([T_, P_, X_], 1), dtype=torch.float32)).numpy().astype(float)
    psi_ref = np.maximum(REF.psi(T_, P_, X_), 0.0)
    for i, (g, t0, ph, x0) in enumerate(states):
        fs = frozen_slope(pol, critic, t0, ph, x0, rng)
        p_pi, ci = fs["central_d"]
        row = dict(seed=seed, group=g, t=t0, phi=ph, x=x0, p_theta=float(p_th[i]), p_pi=p_pi, p_pi_ci=ci, p_pi_ci_raw=fs["raw_halfwidth"],
                   p_pi_d2=fs["central_d2"][0], p_pi_fwd=fs["forward_d2"][0], p_pi_bwd=fs["backward_d2"][0],
                   p_ref=float(p_rf[i]), psi_hat=float(psi_hat[i]), psi_ref=float(psi_ref[i]),
                   sale_from_p_theta=float(implied(p_th[i], vpp[i])),
                   sale_from_p_pi=float(implied(p_pi, vpp[i])), sale_from_p_ref=float(implied(p_rf[i], vpp[i])))
        all_rows.append(row)
        if g == "day 1" or i % 10 == 0:
            log(f"    {g:9s} t={t0:5.1f} phi={ph:+.3f} x={x0:.3f}: p_theta {row['p_theta']:+.3f}  "
                f"p_pi {p_pi:+.3f} +- {ci:.3f} (d/2: {row['p_pi_d2']:+.3f}; one-sided {row['p_pi_bwd']:+.3f} / "
                f"{row['p_pi_fwd']:+.3f}; half-width without CV {row['p_pi_ci_raw']:.3f})  p_ref {row['p_ref']:+.3f} | psi_hat {row['psi_hat']:.2e}  "
                f"psi_REF {row['psi_ref']:.2e}")

with open(os.path.join(args.out, "states.json"), "w") as f:
    json.dump(all_rows, f, indent=1)

# ---- per group: the decomposition and the implied sales ------------------------------------------
log("\n" + "=" * 78 + "\nDecomposition p_theta - p_ref = (p_theta - p_pi) + (p_pi - p_ref), per group "
    "(all seeds pooled)\n" + "=" * 78)
tex = []
rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if len(v) else float("nan")
for g in ("day 1", "missed", "material", "no-trade"):
    R = [r for r in all_rows if r["group"] == g]
    if not R:
        continue
    a = np.array([r["p_theta"] - r["p_pi"] for r in R]); b = np.array([r["p_pi"] - r["p_ref"] for r in R])
    c = np.array([r["p_theta"] - r["p_ref"] for r in R])
    ci = np.median([r["p_pi_ci"] for r in R])
    d2 = np.array([r["p_pi"] - r["p_pi_d2"] for r in R])
    s = lambda k: float(np.mean([r[k] for r in R]))
    log(f"{g:9s} ({len(R)} states): critic evaluation p_theta - p_pi: RMS {rms(a):.3f}, mean {a.mean():+.3f} | "
        f"policy vs ref p_pi - p_ref: RMS {rms(b):.3f}, mean {b.mean():+.3f} | total: RMS {rms(c):.3f}, mean "
        f"{c.mean():+.3f} | median MC half-width of p_pi {ci:.3f}, RMS change d -> d/2 {rms(d2):.3f}")
    log(f"          mean sales: psi_hat {s('psi_hat'):.2e}, from p_theta {s('sale_from_p_theta'):.2e}, from p_pi "
        f"{s('sale_from_p_pi'):.2e}, from p_ref {s('sale_from_p_ref'):.2e}, psi_REF {s('psi_ref'):.2e}")
    tex.append(f"{g} & {len(R)} & ${rms(a):.3f}$ & ${a.mean():+.3f}$ & ${rms(b):.3f}$ & ${b.mean():+.3f}$ & "
               f"${rms(c):.3f}$ & ${ci:.3f}$ & ${1e4 * s('psi_hat'):.1f}$ & ${1e4 * s('sale_from_p_pi'):.1f}$ & "
               f"${1e4 * s('psi_ref'):.1f}$ \\\\")
with open(os.path.join(args.out, "table.tex"), "w") as f:
    f.write("% group & states & RMS(p_theta-p_pi) & mean & RMS(p_pi-p_ref) & mean & RMS(p_theta-p_ref) & "
            "median MC half-width of p_pi & mean psi_hat [1e-4] & mean sale from p_pi [1e-4] & mean psi_REF [1e-4]\n"
            + "\n".join(tex) + "\n")
log(f"\nwritten {args.out}/summary.txt, states.json, table.tex")
