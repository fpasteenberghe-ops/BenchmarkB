"""
validate_reference_solver.py
============================
Feedback 2 Oct 2026, item 5:  "Begin the Benchmark-B reference solver: first verify
that the unconstrained version reproduces Benchmark A, and then impose psi >= 0."

Part A  -- unconstrained solver vs the analytical Benchmark-A value and policy,
           with a grid-convergence study (dt, dphi, dxi).
Part B  -- sell-only (psi >= 0) reference solution:
           B1 self-convergence of the value and the policy,
           B2 deterministic limit (sigma0 = b = 0) vs the exact Pontryagin solution,
           B3 ordering w_B >= w_A (constraint can only increase the cost),
           B4 Monte Carlo re-simulation of the reference policy (same transition
              as TanTankovEnv) vs the PDE value, plus the clipped Benchmark-A
              policy max(psi_A, 0) as the naive alternative,
           B5 figures.
Run:  python validate_reference_solver.py      (~15-20 min on a laptop)
Outputs: results/validation_summary.txt, results/*.png,
         results/benchmarkB_reference.npz  (policy/value snapshots for evaluation)
"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_B_reference import (Model, Grid, BenchmarkA, HJBSolver2D, ReferencePolicy,
                                   simulate_policy, deterministic_sell_only_value)

OUT = "results"
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "validation_summary.txt"), "w")
C_A, C_B, C_CLIP, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b66"


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


m = Model()
bA = BenchmarkA(m)

# ----------------------------------------------------------------------------
# Test sets (same definitions as benchmark_tantankov.py)
# ----------------------------------------------------------------------------
def coverage_set(n=20000, seed=123):
    r = np.random.default_rng(seed)
    return r.uniform(0, m.T, n), r.uniform(-1, 1, n), r.uniform(0.5, 1.5, n)


def occupancy_set(psi_fn, n_paths=2000, n_steps=144, n=20000, seed=7, sell_only=False):
    sim = simulate_policy(m, psi_fn, n_paths=n_paths, n_steps=n_steps, seed=seed,
                          sell_only=sell_only, return_paths=True)
    T_ = np.repeat(sim["t"][:-1, None], n_paths, 1)
    pts = np.stack([T_.ravel(), sim["phi"][:-1].ravel(), sim["x"][:-1].ravel()], 1)
    idx = np.random.default_rng(seed).choice(len(pts), n, replace=False)
    return pts[idx, 0], pts[idx, 1], pts[idx, 2]


def l2(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# value-comparison box at t = 0
PHI_BOX = np.linspace(-0.5, 1.5, 41)
X_BOX = np.exp(np.linspace(np.log(0.5), np.log(2.0), 25))
t0 = time.time()
C0 = bA.C(0.0, X_BOX)
W_A_BOX = bA.w(0.0, PHI_BOX[:, None], X_BOX[None, :], C0[None, :])
C_start = bA.C(0.0, np.array([m.x0]))[0]
wA_start = float(bA.w(0.0, m.phi0, m.x0, C_start))
log(f"analytic C quadrature: {time.time()-t0:.1f}s ;  w_A(0, 0, 1) = {wA_start:.6f}")

GRIDS = {  # name: Grid   (n_phi x n_xi; dphi = 0.005 for 601, dxi = 0.03 for 301)
    "coarse-t (601x301, n_t=720)": Grid(n_t=720),
    "REF      (601x301, n_t=1440)": Grid(n_t=1440),
    "fine-x   (601x601, n_t=1440)": Grid(n_t=1440, n_xi=601),
    "coarse-p (301x301, n_t=1440)": Grid(n_t=1440, n_phi=301),
}
BASE, REF = "coarse-t (601x301, n_t=720)", "REF      (601x301, n_t=1440)"

# ============================================================================
# PART A
# ============================================================================
log("\n" + "=" * 78 + "\nPART A: unconstrained solver vs analytical Benchmark A\n" + "=" * 78)
cov = coverage_set()
occA = occupancy_set(lambda t, p, x: bA.psi(t, p, x))
psiA_cov, psiA_occ = bA.psi(*cov), bA.psi(*occA)
log(f"RMS(psi*) occupancy = {np.sqrt(np.mean(psiA_occ**2)):.3e},  coverage = {np.sqrt(np.mean(psiA_cov**2)):.3e}")
log(f"{'grid':28s} {'w(0,0,1)-w_A':>13s} {'max|dw| box':>12s} {'L2_occ':>10s} {'rel_occ':>9s} {'L2_cov':>10s} {'rel_cov':>9s} {'cpu s':>7s}")
solA = {}
for name, gr in GRIDS.items():
    s = HJBSolver2D(m, gr, constraint="none", verbose=False).solve()
    solA[name] = s
    e0 = float(s.value0(m.phi0, m.x0)) - wA_start
    ebox = np.abs(s.value0(PHI_BOX[:, None], X_BOX[None, :]) - W_A_BOX).max()
    po, pc = s.psi(*occA), s.psi(*cov)
    log(f"{name:28s} {e0:13.2e} {ebox:12.2e} {l2(po, psiA_occ):10.2e} "
        f"{l2(po, psiA_occ)/np.sqrt(np.mean(psiA_occ**2)):9.2e} {l2(pc, psiA_cov):10.2e} "
        f"{l2(pc, psiA_cov)/np.sqrt(np.mean(psiA_cov**2)):9.2e} {s.cpu_time:7.0f}")

# Richardson in dt (first order): 2 w_{2N} - w_N
sb, sf = solA[BASE], solA[REF]
wR = 2 * sf.value0(PHI_BOX[:, None], X_BOX[None, :]) - sb.value0(PHI_BOX[:, None], X_BOX[None, :])
wR0 = 2 * float(sf.value0(m.phi0, m.x0)) - float(sb.value0(m.phi0, m.x0))
log(f"{'Richardson in dt (720/1440)':28s} {wR0 - wA_start:13.2e} {np.abs(wR - W_A_BOX).max():12.2e}")
log("Benchmark-A SAC base run for comparison (2 Oct feedback): L2_occ = 4.2e-3, RMS(psi*) = 3.1e-3")

# Fig A
sA = sf
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
phis = np.linspace(-0.2, 0.6, 81)
for tt, ls in [(0.0, "-"), (96.0, "--"), (132.0, "-."), (142.0, ":")]:
    ax[0].plot(phis, bA.psi(tt, phis, 1.0), color=C_REF, ls=ls, lw=2, label=f"analytic, t={tt:.0f}h")
    ax[0].plot(phis[::5], sA.psi(tt, phis[::5], 1.0), "o", ms=5, color=C_A, mfc="none")
ax[0].plot([], [], "o", color=C_A, mfc="none", label="HJB solver (markers)")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set_xlabel(r"$\varphi$"); ax[0].set_ylabel(r"$\psi(t,\varphi,x=1)$  [1/h]")
ax[0].set_title("Benchmark A: policy, solver vs closed form"); ax[0].legend(fontsize=8, frameon=False)
err = np.abs(sA.value0(PHI_BOX[:, None], X_BOX[None, :]) - W_A_BOX)
im = ax[1].pcolormesh(X_BOX, PHI_BOX, err, shading="auto", cmap="Blues")
ax[1].set_xscale("log"); ax[1].set_xlabel("x"); ax[1].set_ylabel(r"$\varphi$")
ax[1].set_title(r"$|w_{num}(0,\varphi,x) - w_A(0,\varphi,x)|$  (n_t=1440)")
plt.colorbar(im, ax=ax[1]); plt.tight_layout(); plt.savefig(f"{OUT}/figA_validation.png", dpi=150); plt.close()

# ============================================================================
# PART B
# ============================================================================
log("\n" + "=" * 78 + "\nPART B: sell-only reference solution (psi >= 0)\n" + "=" * 78)

# ---- B2 deterministic limit first (cheap, isolates the constraint handling) ----
log("\nB2  deterministic limit sigma0 = b = 0 (X frozen, F_T = f(x) known) vs Pontryagin;")
log("    values read at grid nodes (w is kinked in x when sigma=0, so no x-interpolation)")
md = Model(sigma0=0.0, b=0.0)
det_sol = {}
for nphi in (301, 601):
    det_sol[nphi] = HJBSolver2D(md, Grid(n_t=1440, n_phi=nphi, n_xi=41, xi_min=-1, xi_max=1),
                                constraint="sell", verbose=False).solve()
sd = det_sol[601]
log(f"{'x':>7s} {'F':>7s} {'phi0':>5s} {'w_PMP':>11s} {'err dphi=.01':>13s} {'err dphi=.005':>14s} {'psi_PDE(0)':>11s} {'psi_PMP(0)':>11s}")
det_err = []
for j in (6, 12, 20, 28, 34):
    xx = sd.x[j]; F = float(md.fprod(xx))
    for p0 in (-0.5, 0.0, 0.3):
        cost, _, _, ps_ = deterministic_sell_only_value(md, F, phi0=p0, n=400001)
        e = [det_sol[n].w0[np.argmin(abs(det_sol[n].phi - p0)), j] - cost for n in (301, 601)]
        det_err.append(e[1])
        i = np.argmin(abs(sd.phi - p0))
        log(f"{xx:7.3f} {F:7.4f} {p0:5.1f} {cost:11.6f} {e[0]:13.2e} {e[1]:14.2e} {sd.save_psi[0][i, j]:11.3e} {ps_[0]:11.3e}")
log(f"    max |error| (dphi=0.005) = {np.max(np.abs(det_err)):.2e}")
# deterministic trajectory comparison figure data
F_det = float(md.fprod(sd.x[20]))   # x = 1 is node 20
_, tt_d, ph_d, _ = deterministic_sell_only_value(md, F_det)
sim_d = simulate_policy(md, lambda t, p, x: sd.psi(t, p, x), n_paths=1, n_steps=1440, return_paths=True, x0=float(sd.x[20]))
log(f"   x=1 path: max |phi_PDE-policy(t) - phi_PMP(t)| = "
    f"{np.abs(sim_d['phi'][:,0] - np.interp(sim_d['t'], tt_d, ph_d)).max():.2e}")

# ---- B1 self-convergence ----
log("\nB1  self-convergence (no closed form exists for B)")
solB = {}
for name, gr in GRIDS.items():
    solB[name] = HJBSolver2D(m, gr, constraint="sell", verbose=False).solve()
ref = solB[REF]
occB = occupancy_set(lambda t, p, x: ref.psi(t, p, x), sell_only=True)
psi_ref_occ, psi_ref_cov = ref.psi(*occB), ref.psi(*cov)
log(f"RMS(psi_B) occupancy = {np.sqrt(np.mean(psi_ref_occ**2)):.3e}, coverage = {np.sqrt(np.mean(psi_ref_cov**2)):.3e}")
log(f"{'grid':28s} {'w_B(0,0,1)':>11s} {'L2_occ vs REF':>17s} {'L2_cov vs REF':>17s} {'cpu s':>7s}")
for name, s in solB.items():
    log(f"{name:28s} {float(s.value0(m.phi0, m.x0)):11.6f} {l2(s.psi(*occB), psi_ref_occ):17.2e} "
        f"{l2(s.psi(*cov), psi_ref_cov):17.2e} {s.cpu_time:7.0f}")
wB_R = 2 * float(ref.value0(m.phi0, m.x0)) - float(solB[BASE].value0(m.phi0, m.x0))
log(f"Richardson-in-dt value  w_B(0,0,1) = {wB_R:.6f}   (cf. w_A(0,0,1) = {wA_start:.6f})")

# ---- B3 ordering ----
WB_box = ref.value0(PHI_BOX[:, None], X_BOX[None, :])
log(f"\nB3  min over box of w_B - w_A = {np.min(WB_box - W_A_BOX):.2e}  (must be >= -solver error)")
log(f"    max over box of w_B - w_A = {np.max(WB_box - W_A_BOX):.3e}")

# ---- B4 Monte Carlo ----
log("\nB4  Monte Carlo from (t,phi,x)=(0,0,1), 20000 paths, 1440 steps, common random numbers")
Z = np.random.default_rng(2026).standard_normal((1440, 20000))
mcB = simulate_policy(m, lambda t, p, x: ref.psi(t, p, x), Z=Z, n_paths=20000, n_steps=1440, sell_only=True)
mcA = simulate_policy(m, lambda t, p, x: bA.psi(t, p, x), Z=Z, n_paths=20000, n_steps=1440)
mcC = simulate_policy(m, lambda t, p, x: np.maximum(bA.psi(t, p, x), 0), Z=Z, n_paths=20000, n_steps=1440)
d_BC = mcC["costs"] - mcB["costs"]
log(f"   reference policy psi_B : MC cost {mcB['mean']:.5f} +- {1.96*mcB['se']:.5f}  vs PDE w_B = {float(ref.value0(0,1)):.5f}")
log(f"   analytic psi_A (buy/sell): MC cost {mcA['mean']:.5f} +- {1.96*mcA['se']:.5f}  vs exact w_A = {wA_start:.5f}")
log(f"   clipped max(psi_A,0)   : MC cost {mcC['mean']:.5f} +- {1.96*mcC['se']:.5f}")
d_BA = mcB["costs"] - mcA["costs"]
log(f"   paired gap psi_B - psi_A = {d_BA.mean():.5f} +- {1.96*d_BA.std(ddof=1)/np.sqrt(d_BA.size):.5f}"
    f"   vs PDE w_B - w_A = {float(ref.value0(0,1)) - wA_start:.5f}")
log(f"   paired gap clipped - psi_B = {d_BC.mean():.5f} +- {1.96*d_BC.std(ddof=1)/np.sqrt(d_BC.size):.5f}")

# ---- save reference ----
ref.save(f"{OUT}/benchmarkB_reference.npz")
log(f"\nsaved {OUT}/benchmarkB_reference.npz  ({os.path.getsize(f'{OUT}/benchmarkB_reference.npz')/1e6:.0f} MB)")

# ---- B5 figures ----
# policy map at x = 1
tg = np.linspace(0, m.T, 289); pg = np.linspace(-0.2, 0.6, 161)
TT, PP = np.meshgrid(tg, pg, indexing="ij")
psiB_map = ref.psi(TT, PP, 1.0); psiA_map = bA.psi(TT, PP, 1.0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
vmax = np.percentile(psiB_map, 99)
im = ax[0].pcolormesh(tg / 24, pg, psiB_map.T, shading="auto", cmap="Oranges", vmin=0, vmax=0.01)
ax[0].contour(tg / 24, pg, psiB_map.T, levels=[1e-7], colors="k", linewidths=2)
ax[0].contour(tg / 24, pg, psiA_map.T, levels=[0], colors=C_A, linewidths=2, linestyles="--")
ax[0].plot([], [], color="k", lw=2, label=r"no-trade boundary of $\psi_B$ (sell-only)")
ax[0].plot([], [], color=C_A, lw=2, ls="--", label=r"$\psi_A = 0$ (buy/sell)")
ax[0].legend(loc="upper right", fontsize=8, frameon=True)
ax[0].set_xlabel("t (days)"); ax[0].set_ylabel(r"$\varphi$"); ax[0].set_title(r"Benchmark B: $\psi_B(t,\varphi,x=1)$  [1/h]")
plt.colorbar(im, ax=ax[0], extend="max")
for tt, ls in [(0.0, "-"), (96.0, "--"), (132.0, "-.")]:
    ax[1].plot(pg, bA.psi(tt, pg, 1.0), color=C_A, ls=ls, lw=1.5)
    ax[1].plot(pg, ref.psi(tt, pg, 1.0), color=C_B, ls=ls, lw=2, label=f"t = {tt:.0f} h")
ax[1].plot([], [], color=C_A, label=r"$\psi_A$ buy/sell"); ax[1].plot([], [], color=C_B, label=r"$\psi_B$ sell-only")
ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylim(-0.01, 0.012)
ax[1].set_xlabel(r"$\varphi$"); ax[1].set_ylabel(r"$\psi$ at x=1"); ax[1].legend(fontsize=8, frameon=False)
ax[1].set_title(r"$\psi_B \neq \max(\psi_A,0)$: the constraint changes the policy")
plt.tight_layout(); plt.savefig(f"{OUT}/figB_policy.png", dpi=150); plt.close()

# trajectories + cost histogram (cf. Tan-Tankov Fig. 10/11)
Zs = np.random.default_rng(11).standard_normal((1440, 3))
pB = simulate_policy(m, lambda t, p, x: ref.psi(t, p, x), Z=Zs, n_paths=3, n_steps=1440, sell_only=True, return_paths=True)
pA = simulate_policy(m, lambda t, p, x: bA.psi(t, p, x), Z=Zs, n_paths=3, n_steps=1440, return_paths=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for i, ls in enumerate(["-", "--", ":"]):
    tdays = pB["t"] / 24
    ax[0].plot(tdays, m.g_forecast(pB["t"], pB["x"][:, i]), color=C_REF, ls=ls, lw=1)
    ax[0].plot(tdays, pA["phi"][:, i], color=C_A, ls=ls, lw=1.5)
    ax[0].plot(tdays, pB["phi"][:, i], color=C_B, ls=ls, lw=2)
ax[0].plot([], [], color=C_REF, label=r"forecast $F_t$"); ax[0].plot([], [], color=C_A, label="buy/sell (A)")
ax[0].plot([], [], color=C_B, label="sell-only (B)")
ax[0].set_xlabel("t (days)"); ax[0].set_ylabel(r"$\varphi_t$"); ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title("Three paths, same noise")
bins = np.linspace(np.percentile(mcA["costs"], 0.5), np.percentile(mcC["costs"], 99.5), 60)
for mc, c, lab in [(mcA, C_A, "buy/sell optimal"), (mcB, C_B, "sell-only optimal"), (mcC, C_CLIP, r"clipped $\max(\psi_A,0)$")]:
    ax[1].hist(mc["costs"], bins=bins, histtype="step", lw=2, color=c, label=f"{lab}: mean {mc['mean']:.3f}")
ax[1].set_xlabel("realised cost"); ax[1].set_ylabel("paths"); ax[1].legend(fontsize=8, frameon=False)
ax[1].set_title("Realised cost, 20000 paths from (0,0,1)")
plt.tight_layout(); plt.savefig(f"{OUT}/figB_paths_costs.png", dpi=150); plt.close()

# deterministic check figure
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(tt_d / 24, ph_d, color=C_REF, lw=3, label="Pontryagin (exact)")
ax.plot(sim_d["t"] / 24, sim_d["phi"][:, 0], color=C_B, lw=1.5, ls="--", label="HJB solver policy")
ax.axhline(F_det, color="k", lw=0.5)
ax.set_xlabel("t (days)"); ax.set_ylabel(r"$\varphi_t$"); ax.legend(frameon=False)
ax.set_title(r"Sell-only, $\sigma_0=b=0$, x=1: trade then stop")
plt.tight_layout(); plt.savefig(f"{OUT}/figB_deterministic.png", dpi=150); plt.close()
log(f"\ntotal wall time {time.time()-t0:.0f}s")