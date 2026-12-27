"""
convergence_by_region.py
========================
Where does the reduced policy order of Check B come from? The observed order p_obs of the
policy is computed separately for test points NEAR the no-trade boundary of the reference and
for points AWAY from it, per refinement direction (time, phi, xi), from the level files of the
convergence study (no new solves).

Hypothesis: the kink of psi_B at the boundary makes the error first order in the few grid cells
around it, so near the boundary p_obs ~ 1-1.5 and away from it p_obs ~ 2 (phi, xi) or 1 (time).

"Near" for a width delta: the boundary lies within [phi - delta, phi + delta], i.e.
    psi_REF(t, phi - delta, x) > thr  >=  psi_REF(t, phi + delta, x)
with thr = 1e-7 (the kink itself is at psi = 0; the trade threshold 1e-4 of the other tables
would put the band ~0.01 away from the kink). Several widths are used: the cells affected at
the coarse level (Delta phi = 0.01) lie within about 3 coarse cells = 0.03 of the boundary.

Inputs (same as reevaluate_zhl_B.py):
    testsets_AB.npz
    convergence_study/levels/B_{REF,t0,t2,p0,p2,x0,x2}.npz
    convergence_study/benchmarkB_reference_REF.npz     (only to evaluate psi_REF at phi +- delta)
Run:
    python -u convergence_by_region.py
    python -u convergence_by_region.py --test_file "...\\testsets_AB.npz" --study_dir "...\\convergence_study"
Output: convergence_by_region/summary.txt and table.tex
"""
import os
import sys
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--test_file", default="testsets_AB.npz")
ap.add_argument("--study_dir", default="convergence_study")
ap.add_argument("--out", default="convergence_by_region")
ap.add_argument("--N", type=int, default=144, help="occupancy subset (as in Check B)")
ap.add_argument("--widths", nargs="*", type=float, default=[0.01, 0.02, 0.04, 0.08])
ap.add_argument("--thr", type=float, default=1e-7)
args = ap.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_B_reference import Model, HJBSolver2D

os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "summary.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def rms(v):
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


M = Model()
T = M.T
TS = np.load(args.test_file)
lev = {}
for n in ("REF", "t0", "t2", "p0", "p2", "x0", "x2"):
    f = os.path.join(args.study_dir, "levels", f"B_{n}.npz")
    if not os.path.exists(f):
        sys.exit(f"missing {f}")
    lev[n] = np.load(f)
log("loading the reference with snapshots (only for psi_REF at phi +- delta) ...")
REF = HJBSolver2D.load(os.path.join(args.study_dir, "benchmarkB_reference_REF.npz"), M)

k = TS["occB_t"] / (T / args.N)
occ_mask = np.abs(k - np.round(k)) < 1e-6
SETS = {f"occupancy (N={args.N} subset)": ("occ", TS["occB_t"][occ_mask], TS["occB_phi"][occ_mask],
                                            TS["occB_x"][occ_mask], occ_mask),
        "coverage": ("cov", TS["cov_t"], TS["cov_phi"], TS["cov_x"], None)}
DIRS = [("time", "t0", "t2"), ("phi", "p0", "p2"), ("xi", "x0", "x2")]


def p_obs(d1, d2):
    return float(np.log2(d1 / d2)) if d1 > 0 and d2 > 0 else float("nan")


tex = []
for sname, (key, t, ph, x, msk) in SETS.items():
    get = lambda n: lev[n][f"{key}_psi"][msk] if msk is not None else lev[n][f"{key}_psi"]
    ref = get("REF")
    log(f"\n{sname}: {ref.size} points, RMS psi_REF {rms(ref):.3e}")
    near = {}
    for d in args.widths:
        lo = np.asarray(REF.psi(t, ph - d, x), float)
        hi = np.asarray(REF.psi(t, ph + d, x), float)
        near[d] = (lo > args.thr) & (hi <= args.thr)
    trade = ref > args.thr
    for dname, c, f in DIRS:
        e1, e2 = get(c) - ref, ref - get(f)
        d1, d2 = rms(e1), rms(e2)
        log(f"  {dname:4s}: all points  d1 {d1:.2e}  d2 {d2:.2e}  p_obs {p_obs(d1, d2):.2f}")
        for d in args.widths:
            m = near[d]
            a1, a2, b1, b2 = rms(e1[m]), rms(e2[m]), rms(e1[~m]), rms(e2[~m])
            share_err = float(np.sum(e2[m] ** 2) / max(np.sum(e2 ** 2), 1e-300))
            log(f"        width {d:.2f}: near {m.mean():5.1%} of points, p_obs {p_obs(a1, a2):5.2f} "
                f"(d2 {a2:.2e}) | away: p_obs {p_obs(b1, b2):5.2f} (d2 {b2:.2e}) | "
                f"share of the squared REF-fine difference near the boundary {share_err:5.1%}")
            tex.append(f"{key} & {dname} & {d:.2f} & {100 * m.mean():.0f}\\% & {p_obs(a1, a2):.2f} & "
                       f"{p_obs(b1, b2):.2f} & {100 * share_err:.0f}\\% \\\\")
        # away from the boundary, split into trading and no-trade states (widest band)
        m = ~near[max(args.widths)]
        for lab, sub in (("trading", m & trade), ("no-trade", m & ~trade)):
            s1, s2 = rms(e1[sub]), rms(e2[sub])
            log(f"        away (width {max(args.widths):.2f}), {lab:8s}: {sub.mean():5.1%} of points, "
                f"p_obs {p_obs(s1, s2):5.2f} (d1 {s1:.2e}, d2 {s2:.2e})")

with open(os.path.join(args.out, "table.tex"), "w") as fh:
    fh.write("% observed policy order near / away from the no-trade boundary (convergence_by_region.py)\n"
             "% set & direction & width & share near & p_obs near & p_obs away & share of squared error near\n"
             + "\n".join(tex) + "\n")
log(f"\nwritten {args.out}/summary.txt, table.tex")
