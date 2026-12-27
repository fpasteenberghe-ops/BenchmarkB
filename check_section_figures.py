"""
check_section_figures.py
========================
Remakes Figures 1-4 of the Check section and the numbers of checks B2, B3, B4 on the NEW
reference grid (the REF level of reference_convergence_study.py):
    phi in [-2.5, 2.5], 1001 points (dphi = 0.005); xi in [-4.5, 4.5], 301 points (dxi = 0.03);
    graded time grid n_t = 720 + test/snapshot times, every step halved once.

Run it AFTER reference_convergence_study.py has finished the REF level for A and B; it loads
    convergence_study/benchmarkA_reference_REF.npz
    convergence_study/benchmarkB_reference_REF.npz
and does not re-solve them. Only check B2 (sigma0 = b = 0) needs two new solves.

    python -u check_section_figures.py            (about 1 hour on the laptop, mostly B2)

Outputs in check_section/:
    fig1_A_validation.png      policy psi(t,phi,x=1) solver vs closed form; |w - w_A| at t=0
    fig2_B_deterministic.png   sell-only, sigma0 = b = 0, x = 1: solver path vs Pontryagin
    fig3_B_paths_costs.png     three paths with the same noise; realised-cost histograms
    fig4_B_policy.png          psi_B(t,phi,x=1) map with no-trade boundary; psi_A vs psi_B
    check_section_summary.txt  B2 table, B3, B4 numbers
"""
import os
import sys
import time
import argparse
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_B_reference import (Model, Grid, BenchmarkA, HJBSolver2D, simulate_policy,
                                   deterministic_sell_only_value)

ap = argparse.ArgumentParser()
ap.add_argument("--study_dir", default="convergence_study")
ap.add_argument("--quick", action="store_true", help="small grids and few paths, smoke test only")
args = ap.parse_args()
warnings.filterwarnings("ignore", category=RuntimeWarning)   # std of a single simulated path

OUT = "check_section" + ("_quick" if args.quick else "")
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "check_section_summary.txt"), "w")
C_A, C_B, C_CLIP, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b66"
N_MC = 2000 if args.quick else 20000
N_STEPS = 1440


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


t_start = time.time()
m = Model()
bA = BenchmarkA(m)
fA = os.path.join(args.study_dir, "benchmarkA_reference_REF.npz")
fB = os.path.join(args.study_dir, "benchmarkB_reference_REF.npz")
for f in (fA, fB):
    if not os.path.exists(f):
        sys.exit(f"missing {f}: run reference_convergence_study.py (level REF) first")

PHI_BOX = np.linspace(-0.5, 1.5, 81)
X_BOX = np.exp(np.linspace(np.log(0.5), np.log(2.0), 61))
log("Check section on the REF grid: phi in [-2.5,2.5] (1001 pts), xi in [-4.5,4.5] (301 pts)")
log("closed-form w_A on the t=0 box (quadrature for C, takes a minute) ...")
C_box = np.array([float(np.ravel(bA.C(0.0, xx))[0]) for xx in X_BOX])   # one x at a time (memory)
W_A_BOX = 0.5 * bA.A(0.0) * PHI_BOX[:, None] ** 2 + bA.B(0.0, X_BOX[None, :]) * PHI_BOX[:, None] + C_box[None, :]
wA_start = float(bA.w(0.0, 0.0, 1.0, C=float(np.ravel(bA.C(0.0, 1.0))[0])))
log(f"w_A(0,0,1) = {wA_start:.6f}")

# ============================================================================
# Figure 1: Benchmark A
# ============================================================================
sA = HJBSolver2D.load(fA, m)
WA_num = sA.value0(PHI_BOX[:, None], X_BOX[None, :])
log(f"\nA: w(0,0,1) - w_A = {float(sA.value0(0.0, 1.0)) - wA_start:.2e},  "
    f"max |w - w_A| on phi in [-0.5,1.5], x in [0.5,2] at t=0: {np.abs(WA_num - W_A_BOX).max():.2e}")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
phis = np.linspace(-0.2, 0.6, 81)
for tt, ls in [(0.0, "-"), (96.0, "--"), (132.0, "-."), (142.0, ":")]:
    ax[0].plot(phis, bA.psi(tt, phis, 1.0), color=C_REF, ls=ls, lw=2, label=f"analytic, t={tt:.0f}h")
    ax[0].plot(phis[::5], sA.psi(tt, phis[::5], 1.0), "o", ms=5, color=C_A, mfc="none")
ax[0].plot([], [], "o", color=C_A, mfc="none", label="HJB solver (markers)")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set_xlabel(r"$\varphi$"); ax[0].set_ylabel(r"$\psi(t,\varphi,x=1)$  [1/h]")
ax[0].set_title("Benchmark A: policy, solver vs closed form"); ax[0].legend(fontsize=8, frameon=False)
im = ax[1].pcolormesh(X_BOX, PHI_BOX, np.abs(WA_num - W_A_BOX), shading="auto", cmap="Blues")
ax[1].set_xscale("log"); ax[1].set_xlabel("x"); ax[1].set_ylabel(r"$\varphi$")
ax[1].set_title(r"$|w_{num}(0,\varphi,x) - w_A(0,\varphi,x)|$  (REF grid)")
plt.colorbar(im, ax=ax[1]); plt.tight_layout()
plt.savefig(f"{OUT}/fig1_A_validation.png", dpi=150); plt.close()
del sA

# ============================================================================
# B3, B4 and Figures 3, 4: Benchmark B
# ============================================================================
ref = HJBSolver2D.load(fB, m)
wB_start = float(ref.value0(0.0, 1.0))
WB_box = ref.value0(PHI_BOX[:, None], X_BOX[None, :])
log(f"\nB: w_B(0,0,1) = {wB_start:.6f}")
log(f"B3  min over the box of w_B - w_A = {np.min(WB_box - W_A_BOX):.2e}  (must be >= 0 up to solver error)")
log(f"    max over the box of w_B - w_A = {np.max(WB_box - W_A_BOX):.3e}")
log(f"    w_B(0,0,1) - w_A(0,0,1) = {wB_start - wA_start:.4f}  (cost of irreversibility at the start state)")

log(f"\nB4  Monte Carlo from (t,phi,x)=(0,0,1), {N_MC} paths, {N_STEPS} steps, common random numbers")
Z = np.random.default_rng(2026).standard_normal((N_STEPS, N_MC))
psiB = lambda t, p, x: ref.psi(t, p, x)
mcB = simulate_policy(m, psiB, Z=Z, n_paths=N_MC, n_steps=N_STEPS, sell_only=True)
mcA = simulate_policy(m, bA.psi, Z=Z, n_paths=N_MC, n_steps=N_STEPS)
mcC = simulate_policy(m, lambda t, p, x: np.maximum(bA.psi(t, p, x), 0), Z=Z, n_paths=N_MC, n_steps=N_STEPS)
ci = lambda d: 1.96 * d.std(ddof=1) / np.sqrt(d.size)
log(f"    psi_B (sell-only)      : MC {mcB['mean']:.4f} +- {1.96 * mcB['se']:.4f}   vs PDE w_B = {wB_start:.4f}")
log(f"    psi_A (buy/sell)       : MC {mcA['mean']:.4f} +- {1.96 * mcA['se']:.4f}   vs exact w_A = {wA_start:.4f}")
log(f"    clipped max(psi_A, 0)  : MC {mcC['mean']:.4f} +- {1.96 * mcC['se']:.4f}")
d_BA = mcB["costs"] - mcA["costs"]; d_CB = mcC["costs"] - mcB["costs"]
log(f"    paired psi_B - psi_A   : {d_BA.mean():.4f} +- {ci(d_BA):.4f}   vs PDE w_B - w_A = {wB_start - wA_start:.4f}")
log(f"    paired clipped - psi_B : {d_CB.mean():.4f} +- {ci(d_CB):.4f}")

# Figure 4: policy map and slices
tg = np.linspace(0, m.T, 289); pg = np.linspace(-0.2, 0.6, 161)
TT, PP = np.meshgrid(tg, pg, indexing="ij")
psiB_map = ref.psi(TT, PP, 1.0); psiA_map = bA.psi(TT, PP, 1.0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
im = ax[0].pcolormesh(tg / 24, pg, psiB_map.T, shading="auto", cmap="Oranges", vmin=0, vmax=0.01)
ax[0].contour(tg / 24, pg, psiB_map.T, levels=[1e-7], colors="k", linewidths=2)
ax[0].contour(tg / 24, pg, psiA_map.T, levels=[0], colors=C_A, linewidths=2, linestyles="--")
ax[0].plot([], [], color="k", lw=2, label=r"no-trade boundary of $\psi_B$ (sell-only)")
ax[0].plot([], [], color=C_A, lw=2, ls="--", label=r"$\psi_A = 0$ (buy/sell)")
ax[0].legend(loc="upper right", fontsize=8, frameon=True)
ax[0].set_xlabel("t (days)"); ax[0].set_ylabel(r"$\varphi$")
ax[0].set_title(r"Benchmark B: $\psi_B(t,\varphi,x=1)$  [1/h]")
plt.colorbar(im, ax=ax[0], extend="max")
for tt, ls in [(0.0, "-"), (96.0, "--"), (132.0, "-.")]:
    ax[1].plot(pg, bA.psi(tt, pg, 1.0), color=C_A, ls=ls, lw=1.5)
    ax[1].plot(pg, ref.psi(tt, pg, 1.0), color=C_B, ls=ls, lw=2, label=f"t = {tt:.0f} h")
ax[1].plot([], [], color=C_A, label=r"$\psi_A$ buy/sell"); ax[1].plot([], [], color=C_B, label=r"$\psi_B$ sell-only")
ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylim(-0.01, 0.012)
ax[1].set_xlabel(r"$\varphi$"); ax[1].set_ylabel(r"$\psi$ at x=1"); ax[1].legend(fontsize=8, frameon=False)
ax[1].set_title(r"$\psi_B \neq \max(\psi_A,0)$: the constraint changes the policy")
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_B_policy.png", dpi=150); plt.close()

# Figure 3: paths and cost histograms
Zs = np.random.default_rng(11).standard_normal((N_STEPS, 3))
pB = simulate_policy(m, psiB, Z=Zs, n_paths=3, n_steps=N_STEPS, sell_only=True, return_paths=True)
pA = simulate_policy(m, bA.psi, Z=Zs, n_paths=3, n_steps=N_STEPS, return_paths=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for i, ls in enumerate(["-", "--", ":"]):
    td = pB["t"] / 24
    ax[0].plot(td, m.g_forecast(pB["t"], pB["x"][:, i]), color=C_REF, ls=ls, lw=1)
    ax[0].plot(td, pA["phi"][:, i], color=C_A, ls=ls, lw=1.5)
    ax[0].plot(td, pB["phi"][:, i], color=C_B, ls=ls, lw=2)
ax[0].plot([], [], color=C_REF, label=r"forecast $F_t$"); ax[0].plot([], [], color=C_A, label="buy/sell (A)")
ax[0].plot([], [], color=C_B, label="sell-only (B)")
ax[0].set_xlabel("t (days)"); ax[0].set_ylabel(r"$\varphi_t$"); ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title("Three paths, same noise")
bins = np.linspace(np.percentile(mcA["costs"], 0.5), np.percentile(mcC["costs"], 99.5), 60)
for mc, c, lab in [(mcA, C_A, "buy/sell optimal"), (mcB, C_B, "sell-only optimal"),
                   (mcC, C_CLIP, r"clipped $\max(\psi_A,0)$")]:
    ax[1].hist(mc["costs"], bins=bins, histtype="step", lw=2, color=c, label=f"{lab}: mean {mc['mean']:.3f}")
ax[1].set_xlabel("realised cost"); ax[1].set_ylabel("paths"); ax[1].legend(fontsize=8, frameon=False)
ax[1].set_title(f"Realised cost, {N_MC} paths from (0,0,1)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_B_paths_costs.png", dpi=150); plt.close()
del ref

# ============================================================================
# B2 and Figure 2: deterministic limit sigma0 = b = 0
# ============================================================================
# Without diffusion the xi-columns are independent, so a narrow xi-range with the REF spacing
# (dxi = 0.03, nodes coinciding with REF nodes) is the REF discretisation restricted to these x.
log("\nB2  deterministic limit sigma0 = b = 0 (X frozen, F_T = f(x) known) vs Pontryagin;")
log("    REF time grid and dxi; two phi-resolutions on [-2.5, 2.5]; values read at grid nodes")
md = Model(sigma0=0.0, b=0.0)
if args.quick:
    gd = Grid(phi_min=-2.5, phi_max=2.5, n_phi=201, xi_min=-0.75, xi_max=0.75, n_xi=51, n_t=90, t_refine=1)
    res = (101, 201)
else:
    gd = Grid(phi_min=-2.5, phi_max=2.5, n_phi=1001, xi_min=-0.75, xi_max=0.75, n_xi=51, n_t=720, t_refine=1)
    res = (501, 1001)
det = {}
for nphi in res:
    from dataclasses import replace
    det[nphi] = HJBSolver2D(md, replace(gd, n_phi=nphi), constraint="sell", verbose=False).solve()
sd = det[res[1]]
dphis = {n: 5.0 / (n - 1) for n in res}
log(f"{'x':>7s} {'F':>7s} {'phi0':>5s} {'w_PMP':>11s} " +
    " ".join(f"{'err dphi=' + format(dphis[n], 'g'):>15s}" for n in res) + f" {'psi_PDE(0)':>11s} {'psi_PMP(0)':>11s}")
det_err = []
for xq in (0.5, 0.67, 1.0, 1.5, 2.0):
    j = int(np.argmin(np.abs(sd.x - xq))); xx = sd.x[j]; F = float(md.fprod(xx))
    for p0 in (-0.5, 0.0, 0.3):
        cost, _, _, ps_ = deterministic_sell_only_value(md, F, phi0=p0, n=400001)
        e = [det[n].w0[np.argmin(abs(det[n].phi - p0)), j] - cost for n in res]
        det_err.append(e[1])
        i = np.argmin(abs(sd.phi - p0))
        log(f"{xx:7.3f} {F:7.4f} {p0:5.1f} {cost:11.6f} " + " ".join(f"{v:15.2e}" for v in e) +
            f" {sd.save_psi[0][i, j]:11.3e} {ps_[0]:11.3e}")
log(f"    max |error| (finest phi) = {np.max(np.abs(det_err)):.2e}")
j1 = int(np.argmin(np.abs(sd.x - 1.0)))
F_det = float(md.fprod(sd.x[j1]))
_, tt_d, ph_d, _ = deterministic_sell_only_value(md, F_det)
sim_d = simulate_policy(md, lambda t, p, x: sd.psi(t, p, x), n_paths=1, n_steps=N_STEPS,
                        return_paths=True, x0=float(sd.x[j1]))
log(f"    x=1 path: max |phi_PDE(t) - phi_PMP(t)| = "
    f"{np.abs(sim_d['phi'][:, 0] - np.interp(sim_d['t'], tt_d, ph_d)).max():.2e}")
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(tt_d / 24, ph_d, color=C_REF, lw=3, label="Pontryagin (exact)")
ax.plot(sim_d["t"] / 24, sim_d["phi"][:, 0], color=C_B, lw=1.5, ls="--", label="HJB solver policy")
ax.axhline(F_det, color="k", lw=0.5)
ax.set_xlabel("t (days)"); ax.set_ylabel(r"$\varphi_t$"); ax.legend(frameon=False)
ax.set_title(r"Sell-only, $\sigma_0=b=0$, x=1: trade then stop")
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_B_deterministic.png", dpi=150); plt.close()

log(f"\nfigures and summary in {OUT}/   (total {time.time() - t_start:.0f} s)")
