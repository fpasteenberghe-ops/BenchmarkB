"""
exec_term_ci.py
===============
95% interval for the execution-grid term  J_N(psi_REF) - J_1152(psi_REF)  (row 2 of the
execution-grid table), for N = 72, 144, 288.

The grids are coupled (the coarse paths are the fine paths observed at fewer times), so the
sum of the successive steps telescopes to ONE paired difference per path:
    D_k = cost of path k on the N-grid - cost of path k on the 1152-grid,
    estimate = mean(D),  95% half-width = 1.96 * sd(D) / sqrt(n_paths).
This keeps the covariance between the steps automatically (adding the half-widths of the steps
would be too wide, adding them in quadrature would assume independence).

Same paths, random numbers and rollout as reevaluate_zhl_B.py (seed 789, 2000 paths, finest
grid 1152), so the means reproduce the numbers in reevaluation_B/summary.txt exactly; the
script prints the successive steps as a check.

Also printed (for the left-endpoint question, deliverable 3): the quadrature part of the cost,
Q = sum_k (-mu) psi_k dt^2 / 2 per path, i.e. how much the left-endpoint running cost overcharges
compared with the exact integral of phi*mu over each step, and the execution term with the
exact running cost.

Run in the folder where you ran reevaluate_zhl_B.py:
    python -u exec_term_ci.py
    python -u exec_term_ci.py --study_dir "...\\convergence_study"      (if it is elsewhere)
Output: exec_term_ci/summary.txt and table_row.tex
"""
import os
import sys
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--study_dir", default="convergence_study")
ap.add_argument("--out", default="exec_term_ci")
ap.add_argument("--n_paths", type=int, default=2000)
ap.add_argument("--Ns", nargs="*", type=int, default=[72, 144, 288])
args = ap.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_B_reference import Model, HJBSolver2D

M = Model()
T, KAPPA = M.T, M.kappa
FINE_M = 1152                 # as in reevaluate_zhl_B.py
SEED_PATHS = 789              # as in reevaluate_zhl_B.py
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "summary.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


# ---- identical to reevaluate_zhl_B.py --------------------------------------------------
def fine_normals(n_paths, seed):
    return np.random.default_rng(seed).standard_normal((FINE_M, n_paths))


def coarse_normals(Zf, Nc):
    r = FINE_M // Nc
    tf = np.linspace(0, T, FINE_M + 1)
    v = np.array([float(M.sigma2_integral(tf[i], tf[i + 1])) for i in range(FINE_M)])
    v[-1] += M.b ** 2
    sv = np.sqrt(v)[:, None] * Zf
    V = v.reshape(Nc, r).sum(1)
    S = sv.reshape(Nc, r, -1).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(V[:, None] > 0, S / np.sqrt(np.maximum(V, 1e-300))[:, None], 0.0)


def rollout(psi_fn, Z, N):
    """cost per path (left-endpoint running cost, as in the simulator) and the quadrature part
    Q = sum (-mu) psi dt^2/2 (left-endpoint minus exact integral of phi*mu over each step)"""
    dt = T / N
    n = Z.shape[1]
    t = np.linspace(0, T, N + 1)
    phi = np.zeros(n); x = np.ones(n); cost = np.zeros(n); quad = np.zeros(n)
    for k in range(N):
        psi = np.maximum(np.asarray(psi_fn(t[k], phi, x), float), 0.0)
        cost += (phi * M.mu + 0.5 * KAPPA * psi ** 2) * dt
        quad += -M.mu * psi * dt * dt / 2.0
        v = float(M.sigma2_integral(t[k], t[k + 1])) + (M.b ** 2 if k == N - 1 else 0.0)
        x = x * np.exp(-0.5 * v + np.sqrt(v) * Z[k])
        phi = phi + psi * dt
    cost += M.P * (M.fprod(x) - phi) ** 2
    return cost, quad
# -----------------------------------------------------------------------------------------


def ci(d):
    return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(d.size))


log("loading the reference with snapshots ...")
REF = HJBSolver2D.load(os.path.join(args.study_dir, "benchmarkB_reference_REF.npz"), M)
psi_ref_fn = lambda t, phi, x: REF.psi(np.full_like(phi, t), phi, x)
Zf = fine_normals(args.n_paths, SEED_PATHS)

# rollouts once per grid M = 72, 144, ..., 1152 (all on the same coupled paths)
grids = sorted({m for N in args.Ns for m in [N * 2 ** j for j in range(10)] if m <= FINE_M})
cost, quad = {}, {}
for m in grids:
    cost[m], quad[m] = rollout(psi_ref_fn, coarse_normals(Zf, m), m)
    log(f"  grid M = {m:5d}: J_M(psi_REF) = {cost[m].mean():.5f}  (quadrature part {quad[m].mean():.5f})")

log(f"\n{args.n_paths} coupled paths; all differences coarse minus fine, 95% half-widths\n")
tex = []
for N in args.Ns:
    log(f"N = {N}")
    m = N
    while 2 * m <= FINE_M:
        d = cost[m] - cost[2 * m]
        mu_, hw = ci(d)
        log(f"    step {m:4d} -> {2 * m:4d}: {mu_:+.5f} +- {hw:.5f}")
        m *= 2
    D = cost[N] - cost[FINE_M]
    est, hw = ci(D)
    steps = sum(ci(cost[m] - cost[2 * m])[1] for m in [N * 2 ** j for j in range(10)] if 2 * m <= FINE_M)
    log(f"  execution term J_{N} - J_{FINE_M} = {est:.5f} +- {hw:.5f}   (sd of D {D.std(ddof=1):.4f})")
    log(f"    for comparison: sum of the step half-widths {steps:.5f} (too wide, ignores the covariance)")
    Dq = quad[N] - quad[FINE_M]
    qe, qh = ci(Dq)
    De = D - Dq
    ee, eh = ci(De)
    log(f"    quadrature part of it: {qe:.5f} +- {qh:.5f};  with the exact running cost: {ee:.5f} +- {eh:.5f}\n")
    tex.append((N, est, hw, qe, ee, eh))

with open(os.path.join(args.out, "table_row.tex"), "w") as f:
    f.write("% execution term J_N(psi_REF) - J_1152(psi_REF), paired, 95% half-width (exec_term_ci.py)\n")
    f.write("execution term $J_N(\\psi_{\\rm REF})-J_{1152}(\\psi_{\\rm REF})$ & "
            + " & ".join(f"${e:.3f}\\pm{h:.3f}$" for _, e, h, *_ in tex) + " \\\\\n")
    f.write("\\quad of which left-endpoint quadrature & "
            + " & ".join(f"${q:.4f}$" for _, _, _, q, _, _ in tex) + " \\\\\n")
log(f"written {args.out}/summary.txt, table_row.tex")
