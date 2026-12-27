"""
zhl_B_paths_costs.py
====================
ZHL version of "figB_paths_costs" (Benchmark B, sell-only), with the reference in it:
  left : three paths with the same noise -- forecast F_t (grey), the reference policy psi_REF
         (orange) and ZHL (green); line style = path
  right: realised cost of 20000 paths from (0,0,1) for psi_REF and ZHL (one run), with the means
         and their 95% intervals, and the paired mean difference (the gap) in the title.

Both policies act on the SAME N-grid as ZHL (rate held constant between grid times) and on the
same random numbers, so the comparison is the paired one of the tables. The paths are the fine
1152-step paths observed at the N grid times (as in reevaluate_zhl_B.py), so the forecast can be
drawn on the fine grid. ZHL is rebuilt from policy_net (the network the returned policy uses).
Optional: --with_A adds the buy/sell optimum psi_A of Benchmark A for context.

Run in the folder where you ran reevaluate_zhl_B.py:
    python -u zhl_B_paths_costs.py                         (VR, N=144, seed 0)
    python -u zhl_B_paths_costs.py --N 72 --seed 1 --with_A
Output: zhl_B_paths_costs/figB_zhl_paths_costs_<loss>_N<N>_seed<seed>.png/.pdf
"""
import os
import sys
import glob
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--runs_dir", default=os.path.join("sweep_results_zhl_pi_B", "runs"))
ap.add_argument("--study_dir", default="convergence_study")
ap.add_argument("--out", default="zhl_B_paths_costs")
ap.add_argument("--loss", default="VR")
ap.add_argument("--N", type=int, default=144)
ap.add_argument("--seed", type=int, default=0, help="training seed of the ZHL run")
ap.add_argument("--n_paths", type=int, default=20000, help="paths for the histogram")
ap.add_argument("--path_seed", type=int, default=11, help="random numbers of the three shown paths")
ap.add_argument("--cost_seed", type=int, default=2026, help="random numbers of the histogram paths")
ap.add_argument("--with_A", action="store_true", help="also show the buy/sell optimum psi_A")
ap.add_argument("--diff", action="store_true",
                help="third panel: histogram of the per-path difference ZHL - REF (the paired gap)")
args = ap.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zhl_pi_agent as za
from benchmark_B_reference import Model, HJBSolver2D

M = Model()
T, KAPPA = M.T, M.kappa
FINE_M = 1152
C_F, C_REF, C_ZHL, C_A = "0.35", "#E8602C", "#1b7837", "#2b7bdc"
os.makedirs(args.out, exist_ok=True)


# ---- the same coupled rollout as reevaluate_zhl_B.py ---------------------------------------
def fine_var():
    tf = np.linspace(0, T, FINE_M + 1)
    v = np.array([float(M.sigma2_integral(tf[i], tf[i + 1])) for i in range(FINE_M)])
    v[-1] += M.b ** 2
    return tf, v


def coarse_normals(Zf, Nc, v):
    r = FINE_M // Nc
    sv = np.sqrt(v)[:, None] * Zf
    V = v.reshape(Nc, r).sum(1)
    S = sv.reshape(Nc, r, -1).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(V[:, None] > 0, S / np.sqrt(np.maximum(V, 1e-300))[:, None], 0.0)


def rollout(psi_fn, Z, N, keep=False, sell_only=True):
    """cost per path (and the positions if keep), N steps, rate held per step; sell_only clips
    the rate at 0 (psi_REF, ZHL); psi_A (buy/sell) is not clipped"""
    dt = T / N
    n = Z.shape[1]
    t = np.linspace(0, T, N + 1)
    phi = np.zeros(n); x = np.ones(n); cost = np.zeros(n)
    PH = [phi.copy()]
    for k in range(N):
        psi = np.asarray(psi_fn(t[k], phi, x), float)
        if sell_only:
            psi = np.maximum(psi, 0.0)
        cost += (phi * M.mu + 0.5 * KAPPA * psi ** 2) * dt
        v = float(M.sigma2_integral(t[k], t[k + 1])) + (M.b ** 2 if k == N - 1 else 0.0)
        x = x * np.exp(-0.5 * v + np.sqrt(v) * Z[k])
        phi = phi + psi * dt
        if keep:
            PH.append(phi.copy())
    cost += M.P * (M.fprod(x) - phi) ** 2
    return (cost, t, np.array(PH)) if keep else cost


# ---- ZHL policy from the saved weights (policy_net), as in zhl_B_figures_frozen.py ---------
def load_zhl():
    for fn in sorted(glob.glob(os.path.join(args.runs_dir, "*.json"))):
        with open(fn) as f:
            r = json.load(f)
        if r.get("critic_loss") == args.loss and int(r["N"]) == args.N and int(r["seed"]) == args.seed:
            ck = torch.load(fn[:-5] + "_weights.pt", map_location="cpu", weights_only=False)
            sd = ck["policy_net"] if ck.get("policy_net") is not None else ck["critic"]
            layers = sum(1 for k in sd if k.endswith(".weight")) - 1
            hidden = sd["net.0.weight"].shape[0]
            check = None
            if os.path.exists(fn[:-5] + ".npz"):
                d = np.load(fn[:-5] + ".npz")
                if "cov_psi_hat" in d.files:
                    check = (torch.tensor(np.stack([d["cov_t"], d["cov_phi"], d["cov_x"]], 1),
                                          dtype=torch.float32), d["cov_psi_hat"])
            best = None
            for scale in (10.0, 1.0):
                net = za.MLP(hidden, layers, scale)
                net.load_state_dict(sd)
                pol = za.HamiltonianPolicy(net, KAPPA, T / ck["N"], T, ck.get("improvement", "discrete"),
                                           constraint="sell")
                err = float(np.max(np.abs(pol(check[0]).numpy() - check[1]))) if check else 0.0
                if best is None or err < best[0]:
                    best = (err, pol)
                if check is None:
                    break
            print(f"ZHL run {os.path.basename(fn)[:-5]}: best_k = {r.get('best_k')}, rebuild check {best[0]:.1e}")
            return best[1]
    sys.exit(f"no {args.loss} run with N={args.N}, seed={args.seed} in {args.runs_dir}")


pol = load_zhl()


def zhl_fn(t, phi, x, batch=20000):
    out = np.empty(len(phi))
    for i in range(0, len(phi), batch):
        S = torch.tensor(np.stack([np.full(len(phi[i:i + batch]), t), phi[i:i + batch], x[i:i + batch]], 1),
                         dtype=torch.float32)
        out[i:i + batch] = pol(S).numpy().reshape(-1)
    return out


print("loading the reference with snapshots ...")
REF = HJBSolver2D.load(os.path.join(args.study_dir, "benchmarkB_reference_REF.npz"), M)
ref_fn = lambda t, phi, x: REF.psi(np.full_like(phi, t), phi, x)
POL = [("reference $\\psi_{\\rm REF}$ (sell-only)", ref_fn, C_REF, 2.0),
       (f"ZHL ({args.loss}, seed {args.seed})", zhl_fn, C_ZHL, 2.0)]
if args.with_A:
    from benchmark_B_reference import BenchmarkA
    bA = BenchmarkA(M)
    POL.insert(0, ("buy/sell optimum $\\psi_A$", lambda t, p, x: bA.psi(np.full_like(p, t), p, x), C_A, 1.5))

tf, v = fine_var()
N = args.N

# ---- left: three paths, same noise --------------------------------------------------------
Zf = np.random.default_rng(args.path_seed).standard_normal((FINE_M, 3))
ZN = coarse_normals(Zf, N, v)
Xf = np.ones((FINE_M + 1, 3))
for i in range(FINE_M):
    Xf[i + 1] = Xf[i] * np.exp(-0.5 * v[i] + np.sqrt(v[i]) * Zf[i])
fig, ax = plt.subplots(1, 3 if args.diff else 2, figsize=(18 if args.diff else 12, 4.4))
styles = ["-", "--", ":"]
for j, ls in enumerate(styles):
    ax[0].plot(tf[:-1] / 24, M.g_forecast(tf[:-1], Xf[:-1, j]), color=C_F, ls=ls, lw=1)
for lab, fn, c, lw in POL:
    _, t, PH = rollout(fn, ZN, N, keep=True, sell_only="psi_A" not in lab)
    for j, ls in enumerate(styles):
        ax[0].plot(t / 24, PH[:, j], color=c, ls=ls, lw=lw)
ax[0].plot([], [], color=C_F, label=r"forecast $F_t$")
for lab, fn, c, lw in POL:
    ax[0].plot([], [], color=c, lw=lw, label=lab)
ax[0].set_xlabel("t (days)"); ax[0].set_ylabel(r"$\varphi_t$")
ax[0].legend(fontsize=8, frameon=False, loc="upper left")
ax[0].set_title(f"Three paths, same noise (N = {N})")

# ---- right: realised cost, same paths for all policies ------------------------------------
Zc = coarse_normals(np.random.default_rng(args.cost_seed).standard_normal((FINE_M, args.n_paths)), N, v)
costs = {}
for lab, fn, c, lw in POL:
    costs[lab] = rollout(fn, Zc, N, sell_only="psi_A" not in lab)
    print(f"  {lab}: mean cost {costs[lab].mean():.4f}")
allc = np.concatenate(list(costs.values()))
bins = np.linspace(np.percentile(allc, 0.5), np.percentile(allc, 99.5), 60)
for lab, fn, c, lw in POL:
    cst = costs[lab]
    hw = 1.96 * cst.std(ddof=1) / np.sqrt(cst.size)
    ax[1].hist(cst, bins=bins, histtype="step", lw=2, color=c, label=f"{lab}: mean {cst.mean():.3f} $\\pm$ {hw:.3f}")
d = costs[POL[-1][0]] - costs[[l for l, *_ in POL if "REF" in l][0]]
gap, ghw = d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(d.size)
ax[1].set_xlabel("realised cost"); ax[1].set_ylabel("paths"); ax[1].legend(fontsize=8, frameon=False)
ax[1].set_title(f"Realised cost, {args.n_paths} paths from (0,0,1): paired gap ZHL $-$ REF = {gap:.3f} $\\pm$ {ghw:.3f}",
                fontsize=10)
if args.diff:
    lo, hi = np.percentile(d, [0.5, 99.5])
    ax[2].hist(d, bins=np.linspace(lo, hi, 60), color=C_ZHL, alpha=0.6)
    ax[2].axvline(0, color="k", lw=0.8)
    ax[2].axvline(gap, color=C_ZHL, lw=2, label=f"mean {gap:.3f} $\\pm$ {ghw:.3f}")
    ax[2].set_xlabel("cost of ZHL $-$ cost of $\\psi_{\\rm REF}$ on the same path"); ax[2].set_ylabel("paths")
    ax[2].legend(fontsize=8, frameon=False); ax[2].set_title("Per-path difference (paired gap)")
plt.tight_layout()
name = f"figB_zhl_paths_costs_{args.loss}_N{N}_seed{args.seed}"
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(args.out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"paired gap ZHL - REF on these paths: {gap:.4f} +- {ghw:.4f}")
print(f"written {args.out}/{name}.png/.pdf")

# ---- separate figure: histogram of the per-path difference ZHL - REF -----------------------
lo, hi = np.percentile(d, [0.5, 99.5])
outside = int(np.sum((d < lo) | (d > hi)))
cheaper = float(np.mean(d < 0))
med = float(np.median(d))
fig2, ax2 = plt.subplots(figsize=(7, 4.4))
ax2.hist(d, bins=np.linspace(lo, hi, 80), color=C_ZHL, alpha=0.6)
ax2.axvline(0, color="k", lw=0.8)
ax2.axvline(gap, color=C_ZHL, lw=2, label=f"mean {gap:.3f} $\\pm$ {ghw:.3f} (95%)")
ax2.axvline(med, color=C_ZHL, lw=1.5, ls="--", label=f"median {med:.3f}")
ax2.plot([], [], " ", label=f"ZHL cheaper on {100 * cheaper:.0f}% of the paths")
ax2.set_xlabel(r"cost of ZHL $-$ cost of $\psi_{\rm REF}$ on the same path")
ax2.set_ylabel("paths")
ax2.legend(fontsize=8, frameon=False)
ax2.set_title(f"Per-path cost difference, {args.n_paths} paths from (0,0,1)\n"
              f"ZHL ({args.loss}, N = {N}, seed {args.seed}); {outside} paths outside the 0.5-99.5% range not shown",
              fontsize=10)
plt.tight_layout()
name2 = f"figB_zhl_cost_diff_{args.loss}_N{N}_seed{args.seed}"
for ext in ("png", "pdf"):
    fig2.savefig(os.path.join(args.out, f"{name2}.{ext}"), dpi=200, bbox_inches="tight")
plt.close(fig2)
q = np.percentile(d, [5, 25, 75, 95])
print(f"per-path difference ZHL - REF: mean {gap:.4f} +- {ghw:.4f}, median {med:.4f}, "
      f"5/25/75/95% {q[0]:.4f}/{q[1]:.4f}/{q[2]:.4f}/{q[3]:.4f}, ZHL cheaper on {100 * cheaper:.1f}% of paths")
print(f"written {args.out}/{name2}.png/.pdf")

# ---- the same differences, split by the realised production f(X_T) ------------------------
# Hypothesis to test: ZHL under-sells, so it gains where production turns out low (the reference
# sold too much and cannot buy back) and loses where production turns out high (it has to catch
# up late). X_T is exogenous, so it is the same for both policies on a path.
tt = np.linspace(0, T, N + 1)
XT = np.ones(args.n_paths)
for k in range(N):
    vk = float(M.sigma2_integral(tt[k], tt[k + 1])) + (M.b ** 2 if k == N - 1 else 0.0)
    XT = XT * np.exp(-0.5 * vk + np.sqrt(vk) * Zc[k])
F = M.fprod(XT)
F_med = float(np.median(F))
low, high = F <= F_med, F > F_med
C_LOW, C_HIGH = "#2b7bdc", "#d6604d"
fig3, ax3 = plt.subplots(figsize=(7, 4.4))
bins3 = np.linspace(lo, hi, 80)
for m_, c_, lab_ in ((low, C_LOW, f"$f(X_T)\\leq$ median ({F_med:.3f})"),
                     (high, C_HIGH, f"$f(X_T)>$ median")):
    dm = d[m_]
    hw_ = 1.96 * dm.std(ddof=1) / np.sqrt(dm.size)
    # three short lines per entry, so the legend fits in the empty area on the right
    ax3.hist(dm, bins=bins3, histtype="stepfilled", alpha=0.45, color=c_,
             label=f"{lab_}\nmean {dm.mean():.3f} $\\pm$ {hw_:.3f}\nZHL cheaper on {100 * np.mean(dm < 0):.0f}%")
    ax3.axvline(dm.mean(), color=c_, lw=2)
ax3.axvline(0, color="k", lw=0.8)
ax3.set_xlabel(r"cost of ZHL $-$ cost of $\psi_{\rm REF}$ on the same path")
ax3.set_ylabel("paths")
ax3.legend(fontsize=8, frameon=False, loc="upper right", handlelength=1.2, labelspacing=1.0, borderaxespad=0.3)
ax3.set_title(f"Per-path cost difference by realised production, {args.n_paths} paths\n"
              f"ZHL ({args.loss}, N = {N}, seed {args.seed}); vertical lines: group means", fontsize=10)
plt.tight_layout()
name3 = f"figB_zhl_cost_diff_by_production_{args.loss}_N{N}_seed{args.seed}"
for ext in ("png", "pdf"):
    fig3.savefig(os.path.join(args.out, f"{name3}.{ext}"), dpi=200, bbox_inches="tight")
plt.close(fig3)
print(f"\nsplit by the realised production f(X_T) (median {F_med:.4f}; "
      f"{100 * np.mean(F == 0):.1f}% of paths have f = 0, {100 * np.mean(F == 1):.1f}% have f = 1):")
for lab_, m_ in (("f <= median", low), ("f >  median", high)):
    dm = d[m_]
    print(f"  {lab_}: {m_.sum()} paths, mean difference {dm.mean():+.4f} +- {1.96 * dm.std(ddof=1) / np.sqrt(dm.size):.4f}, "
          f"median {np.median(dm):+.4f}, ZHL cheaper on {100 * np.mean(dm < 0):.1f}%")
qs = np.quantile(F, [0, 0.25, 0.5, 0.75, 1.0])
for i in range(4):
    m_ = (F >= qs[i]) & (F <= qs[i + 1]) if i == 3 else (F >= qs[i]) & (F < qs[i + 1])
    if m_.any():
        print(f"  production quartile {i + 1} (f in [{qs[i]:.3f}, {qs[i + 1]:.3f}]): mean difference "
              f"{d[m_].mean():+.4f}, ZHL cheaper on {100 * np.mean(d[m_] < 0):.1f}%")
print(f"written {args.out}/{name3}.png/.pdf")
