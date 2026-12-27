"""
reference_convergence_study.py
==============================
Convergence study of the HJB reference solver (feedback 29 Oct 2026, section 2-3 and
deliverable 2). Replaces the old Tables 1 (check A) and 2 (check B1).

What it does
  1. Builds ONE frozen test set (testsets_AB.npz), used for every grid and later for every
     method:
       occupancy : 300 paths simulated under the reference policy (B: psi_B, A: psi*),
                   observed at the physical times t = 0, 0.5, 1, ..., 143.5 h.
                   The subsets for the RL grids are t in {0,2,4,..} (N=72), t integer
                   (N=144) and all half-hours (N=288). Equal weights.
       coverage  : 20 000 points, t uniform on the same half-hour times, phi ~ U[-2,2],
                   x ~ U[0.3,4.2] (the coverage box of benchmark_tantankov.py).
       start     : the start state (t,phi,x) = (0,0,1).
       box0      : 7x7 points at t=0, phi in [-0.5,1.5], x in [0.5,2].
  2. Solves the HJB on a set of grids ("levels"). Each grid evaluates psi and w DIRECTLY at
     the test points: every test time is an exact node of the time grid, so there is no
     interpolation in t; in (phi, xi) it is bilinear.
  3. Writes per-level results to convergence_study/levels/*.npz (resumable: finished levels
     are skipped) and the summary + LaTeX tables to convergence_study/.

Levels (h = REF spacing; three nested levels per direction, one direction at a time):
  REF  : phi in [-2.5,2.5], 1001 pts (dphi=0.005);  xi in [-4.5,4.5], 301 pts (dxi=0.03);
         graded time grid with n_t=720 + all test/snapshot times as nodes, every step halved
         once (t_refine=1).
  t0/t2 : time steps x2 / x0.5      p0/p2 : dphi x2 / x0.5      x0/x2 : dxi x2 / x0.5
  J0    : all three directions coarsened together (joint check of additivity)
  domphi: phi in [-3.5,3.5] (same dphi)      domxi: xi in [-6,6] (same dxi)
  snap  : REF grid, extra test times t+0.25, to measure snapshot-interpolation error
  A only: o1_p0, o1 : first-order upwind stencils (phi_order=1) at dphi = 0.01 and 0.005
  optional (not in the default list): J2 = all directions refined (8x the cost of REF)
Terminal-moment quadrature: checked directly (n_z = 4001 vs 16001) without a solve; the
monotone scheme cannot amplify a terminal perturbation in max norm.

Usage (Anaconda Prompt, env sac_env, in the folder with benchmark_B_reference.py):
    python -u reference_convergence_study.py --bench B            (about 6-7 h on the laptop)
    python -u reference_convergence_study.py --bench A            (about 5 h)
    python -u reference_convergence_study.py --summary            (tables only, any time)
    python -u reference_convergence_study.py --bench B --levels REF t0 t2
    python -u reference_convergence_study.py --quick --bench both (2-minute smoke test)
Stopping it is safe: rerun the same command and it continues with the missing levels.
"""
import os
import sys
import json
import time
import argparse
from dataclasses import replace

import numpy as np

from benchmark_B_reference import Model, BenchmarkA, Grid, HJBSolver2D, simulate_policy

OUT = "convergence_study"
TEST_FILE = "testsets_AB.npz"
REF_NPZ_CANDIDATES = ["benchmarkB_reference_wide.npz", os.path.join("results", "benchmarkB_reference_wide.npz")]
N_PATHS, N_COV, SEED = 300, 20000, 2026
LEVELS_B = ["REF", "t0", "t2", "p0", "p2", "x0", "x2", "J0", "domphi", "domxi", "snap"]
LEVELS_A = ["REF", "t0", "t2", "p0", "p2", "x0", "x2", "J0", "o1_p0", "o1"]
DIRS = {"time": ("t0", "t2"), "phi": ("p0", "p2"), "xi": ("x0", "x2")}
BOUNDARY_X = (0.8, 1.0, 1.25)


# ============================================================================
# grids
# ============================================================================
def ref_grid(quick):
    if quick:
        return Grid(phi_min=-2.5, phi_max=2.5, n_phi=101, xi_min=-4.5, xi_max=4.5, n_xi=61,
                    n_t=90, t_refine=1, store_snapshots=False)
    return Grid(phi_min=-2.5, phi_max=2.5, n_phi=1001, xi_min=-4.5, xi_max=4.5, n_xi=301,
                n_t=720, t_refine=1, store_snapshots=False)


def coarser(n):
    return (n - 1) // 2 + 1


def finer(n):
    return 2 * (n - 1) + 1


def level_config(name, quick):
    """(Grid, solver kwargs, extra test times) for a level."""
    g = ref_grid(quick)
    kw = {}
    extra = False
    if name == "REF":
        g = replace(g, store_snapshots=True)          # also writes a new reference npz
    elif name == "t0":
        g = replace(g, t_refine=0)
    elif name == "t2":
        g = replace(g, t_refine=2)
    elif name == "p0":
        g = replace(g, n_phi=coarser(g.n_phi))
    elif name == "p2":
        g = replace(g, n_phi=finer(g.n_phi))
    elif name == "x0":
        g = replace(g, n_xi=coarser(g.n_xi))
    elif name == "x2":
        g = replace(g, n_xi=finer(g.n_xi))
    elif name == "J0":
        g = replace(g, t_refine=0, n_phi=coarser(g.n_phi), n_xi=coarser(g.n_xi))
    elif name == "J2":
        g = replace(g, t_refine=2, n_phi=finer(g.n_phi), n_xi=finer(g.n_xi))
    elif name == "domphi":
        dphi = (g.phi_max - g.phi_min) / (g.n_phi - 1)
        g = replace(g, phi_min=-3.5, phi_max=3.5, n_phi=int(round(7.0 / dphi)) + 1)
    elif name == "domxi":
        dxi = (g.xi_max - g.xi_min) / (g.n_xi - 1)
        g = replace(g, xi_min=-6.0, xi_max=6.0, n_xi=int(round(12.0 / dxi)) + 1)
    elif name == "snap":
        extra = True
    elif name == "o1_p0":
        g = replace(g, n_phi=coarser(g.n_phi)); kw["phi_order"] = 1
    elif name == "o1":
        kw["phi_order"] = 1
    else:
        raise ValueError(name)
    return g, kw, extra


# ============================================================================
# frozen test set
# ============================================================================
def half_hour_times(m):
    return np.arange(0.0, m.T - 1e-9, 0.5)                      # 0, 0.5, ..., 143.5


def occupancy(m, psi_fn, sell_only, seed):
    t_obs = half_hour_times(m)
    sim = simulate_policy(m, psi_fn, n_paths=N_PATHS, n_steps=int(round(m.T / 0.5)), seed=seed,
                          sell_only=sell_only, return_paths=True)
    t = np.repeat(t_obs, N_PATHS)
    phi = sim["phi"][:len(t_obs)].ravel()
    x = sim["x"][:len(t_obs)].ravel()
    return t, phi, x


def build_test_sets(m, quick, path):
    if os.path.exists(path):
        d = np.load(path)
        print(f"using the frozen test set {path}")
        return {k: d[k] for k in d.files}
    print("building the frozen test set ...")
    A = BenchmarkA(m)
    # policy that generates the B occupancy: the existing wide reference if present,
    # else a modest solve (the occupancy only has to be representative, not exact)
    src = next((p for p in REF_NPZ_CANDIDATES if os.path.exists(p)), None)
    if src is not None and not quick:
        print(f"  B occupancy simulated under {src}")
        refB = HJBSolver2D.load(src, m)
        psiB = refB.psi; srcB = src
    else:
        print("  B occupancy simulated under a coarse sell-only solve (301 x 151, n_t=360)")
        g = Grid(phi_min=-2.5, phi_max=2.5, n_phi=101 if quick else 301, n_xi=61 if quick else 151,
                 n_t=90 if quick else 360)
        refB = HJBSolver2D(m, g, constraint="sell", verbose=False).solve()
        psiB = refB.psi; srcB = "coarse solve"
    d = {}
    for b, fn, so in (("B", psiB, True), ("A", A.psi, False)):
        t, p, x = occupancy(m, fn, so, SEED)
        d[f"occ{b}_t"], d[f"occ{b}_phi"], d[f"occ{b}_x"] = t, p, x
    rng = np.random.default_rng(SEED + 1)
    tt = half_hour_times(m)
    d["cov_t"] = rng.choice(tt, N_COV)
    d["cov_phi"] = rng.uniform(-2.0, 2.0, N_COV)
    d["cov_x"] = rng.uniform(0.3, 4.2, N_COV)
    pg, xg = np.meshgrid(np.linspace(-0.5, 1.5, 7), np.linspace(0.5, 2.0, 7), indexing="ij")
    d["box0_t"], d["box0_phi"], d["box0_x"] = np.zeros(pg.size), pg.ravel(), xg.ravel()
    d["start_t"], d["start_phi"], d["start_x"] = np.zeros(1), np.zeros(1), np.ones(1)
    d["info"] = np.array(json.dumps(dict(n_paths=N_PATHS, n_cov=N_COV, seed=SEED, B_policy=srcB,
                                         times="0, 0.5, ..., 143.5 h", quick=quick)))
    np.savez_compressed(path, **d)
    print(f"  saved {path}")
    return d


def eval_sets_for(bench, ts, extra):
    sets = {}
    for name in ("occ", "cov", "box0", "start"):
        key = f"occ{bench}" if name == "occ" else name
        sets[name] = (ts[f"{key}_t"], ts[f"{key}_phi"], ts[f"{key}_x"])
    if extra:
        # snapshot check: occupancy states of the half-hour times, re-evaluated at the
        # neighbouring times k, k+0.25 (k+0.5 itself is in "occ")
        t, p, x = sets["occ"]
        sel = (np.abs(t - np.round(t)) > 0.25) & (t < 143.0)      # t = k + 0.5
        k = np.floor(t[sel])
        sets["snap_k"] = (k, p[sel], x[sel])
        sets["snap_k1"] = (k + 1.0, p[sel], x[sel])
        sets["snap_q"] = (k + 0.25, p[sel], x[sel])
        sets["snap_mid"] = (k + 0.5, p[sel], x[sel])
    return sets


# ============================================================================
# running one level
# ============================================================================
def level_file(bench, name):
    return os.path.join(OUT, "levels", f"{bench}_{name}.npz")


def run_level(bench, name, ts, quick):
    fn = level_file(bench, name)
    if os.path.exists(fn):
        print(f"[{bench} {name}] done already ({fn})")
        return
    m = Model()
    g, kw, extra = level_config(name, quick)
    print(f"[{bench} {name}] phi [{g.phi_min},{g.phi_max}] x {g.n_phi},  xi [{g.xi_min},{g.xi_max}] x {g.n_xi},"
          f"  n_t base {g.n_t}, t_refine {g.t_refine}, {kw or ''} ...", flush=True)
    solver = HJBSolver2D(m, g, constraint="sell" if bench == "B" else "none",
                         eval_sets=eval_sets_for(bench, ts, extra), boundary_x=BOUNDARY_X, **kw)
    solver.solve()
    out = {"diag": np.array(json.dumps(solver.diag)), "grid": np.array(json.dumps(g.__dict__)),
           "solver_kw": np.array(json.dumps(kw)), "n_t_effective": len(solver.t) - 1}
    for k, v in solver.eval_out.items():
        out[f"{k}_psi"], out[f"{k}_w"] = v["psi"], v["w"]
    tb = np.array(sorted(solver.eval_boundary))
    out["bnd_t"] = tb
    out["bnd_phi"] = np.array([solver.eval_boundary[t] for t in tb]) if tb.size else np.zeros((0, 3))
    if name == "REF":
        # interpolation through the stored snapshots (what an evaluation from the npz does)
        for s in ("occ", "cov"):
            t, p, x = eval_sets_for(bench, ts, False)[s]
            out[f"{s}_psi_snapinterp"] = solver.psi(t, p, x)
        refname = os.path.join(OUT, f"benchmark{bench}_reference_REF.npz")
        solver.save(refname)
        print(f"  saved the reference {refname}")
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez_compressed(fn, **out)
    print(f"  saved {fn}", flush=True)


# ============================================================================
# analysis
# ============================================================================
def load_level(bench, name):
    fn = level_file(bench, name)
    if not os.path.exists(fn):
        return None
    d = np.load(fn)
    out = {k: d[k] for k in d.files}
    out["diag"] = json.loads(str(d["diag"]))
    return out


def subsets(ts, bench):
    t = ts[f"occ{bench}_t"]
    frac = t - np.floor(t)
    return {"occ (N=72)": (np.mod(t, 2.0) < 1e-9), "occ (N=144)": frac < 1e-9,
            "occ (N=288)": np.ones_like(t, bool)}


def l2(a, b=None, mask=None):
    d = a if b is None else a - b
    if mask is not None:
        d = d[mask]
    return float(np.sqrt(np.mean(d ** 2)))


def p_and_eps(d1, d2):
    """observed order and empirical error of the middle (REF) and finest level."""
    if max(d1, d2) < 1e-12:                                     # round-off: no detectable error
        return np.inf, 0.0, 0.0
    if not (d1 > 0 and d2 > 0) or d1 <= d2:
        return np.nan, np.nan, np.nan
    p = np.log2(d1 / d2)
    eps_fine = d2 / (2 ** p - 1)
    return p, eps_fine * 2 ** p, eps_fine


def fmt(v, digits=2):
    if v is None or not np.isfinite(v):
        return "--"
    return f"{v:.{digits}e}"


def tex(v, digits=2):
    s = fmt(v, digits)
    if "e" in s:
        a, e = s.split("e")
        return f"${a}\\cdot10^{{{int(e)}}}$"
    return s if s != "--" else "--"


def analyse(bench, ts, lines, texlines):
    m = Model()
    L = {n: load_level(bench, n) for n in (LEVELS_B if bench == "B" else LEVELS_A) + ["J2"]}
    ref = L["REF"]
    if ref is None:
        lines.append(f"\n=== Benchmark {bench}: REF not run yet ===")
        return
    sub = subsets(ts, bench)
    norms = {**{k: ("occ", v) for k, v in sub.items()}, "coverage": ("cov", None)}
    rms_ref = {k: l2(ref[f"{s}_psi"], mask=msk) for k, (s, msk) in norms.items()}
    lines.append(f"\n{'=' * 78}\nBenchmark {bench}: reference-solver convergence study\n{'=' * 78}")
    lines.append("RMS of psi_REF on the frozen test set: " +
                 ", ".join(f"{k} {fmt(v)}" for k, v in rms_ref.items()))

    # ---- diagnostics
    lines.append("\nSolver diagnostics (policy iteration and Crank-Nicolson):")
    lines.append(f"{'level':8s} {'n_t':>6s} {'cpu s':>8s} {'PI its mean/max':>16s} {'maxit hits':>10s} "
                 f"{'final |dpsi|':>12s} {'rel. resid':>10s} {'CN a raw':>9s} {'substeps':>8s}")
    for n, d in L.items():
        if d is None:
            continue
        g = d["diag"]
        lines.append(f"{n:8s} {g['n_t_effective']:6d} {g['cpu_s']:8.0f} "
                     f"{g['pi_its_mean']:7.2f}/{g['pi_its_max']:<8d} {g['pi_maxit_hits']:10d} "
                     f"{g['pi_final_change_max']:12.1e} {g['pi_rel_residual_max']:10.1e} "
                     f"{g['cn_max_a_raw']:9.3f} {g['cn_max_substeps']:8d}")

    exact = None
    if bench == "A":
        A = BenchmarkA(m)
        exact = {"occ": A.psi(ts["occA_t"], ts["occA_phi"], ts["occA_x"]),
                 "cov": A.psi(ts["cov_t"], ts["cov_phi"], ts["cov_x"])}
        C0 = A.C(0.0, np.unique(ts["box0_x"]))
        Cmap = dict(zip(np.unique(ts["box0_x"]), C0))
        exact["box0_w"] = np.array([A.w(0.0, p, x, C=Cmap[x]) for p, x in zip(ts["box0_phi"], ts["box0_x"])])
        exact["start_w"] = float(A.w(0.0, 0.0, 1.0, C=float(np.ravel(A.C(0.0, 1.0))[0])))
        lines.append(f"\nExact Benchmark A: w_A(0,0,1) = {exact['start_w']:.8f}")
        lines.append("\nErrors against the closed form (policy L2 on the frozen test set, value at t=0):")
        lines.append(f"{'level':8s} {'w-w_A (0,0,1)':>14s} {'max|w-w_A| box':>15s} " +
                     " ".join(f"{k:>12s}" for k in norms))
        texlines.append(f"% Benchmark A against the closed form, w_A(0,0,1)={exact['start_w']:.6f}")
        texlines.append("% level & w-w_A(0,0,1) & max box & " + " & ".join(norms) + r" \\")
        for n, d in L.items():
            if d is None:
                continue
            e_start = float(d["start_w"][0] - exact["start_w"])
            e_box = float(np.max(np.abs(d["box0_w"] - exact["box0_w"])))
            errs = [l2(d[f"{s}_psi"], exact[s], msk) for k, (s, msk) in norms.items()]
            lines.append(f"{n:8s} {e_start:14.3e} {e_box:15.3e} " + " ".join(f"{e:12.3e}" for e in errs))
            texlines.append(f"{n} & {tex(e_start)} & {tex(e_box)} & " + " & ".join(tex(e) for e in errs) + r" \\")

    # ---- self-convergence per direction
    lines.append("\nSelf-convergence per direction (three nested levels: coarse, REF, fine).")
    lines.append("d1 = ||psi_coarse - psi_REF||, d2 = ||psi_REF - psi_fine||, p_obs = log2(d1/d2),")
    lines.append("eps_REF = d2 2^p/(2^p - 1) = empirical error estimate of REF, eps_fine = d2/(2^p - 1).")
    lines.append("Only meaningful if p_obs is positive and stable across the norms.")
    texlines.append(f"% Benchmark {bench}: self-convergence, columns per norm: d1, d2, p_obs, eps_REF")
    tot = {k: 0.0 for k in norms}
    complete = True
    for dname, (c, f) in DIRS.items():
        dc, df = L[c], L[f]
        lines.append(f"\n  direction {dname}:  {c} / REF / {f}")
        if dc is None or df is None:
            lines.append("    (missing level)"); complete = False
            continue
        row = []
        for k, (s, msk) in norms.items():
            d1 = l2(dc[f"{s}_psi"], ref[f"{s}_psi"], msk)
            d2 = l2(ref[f"{s}_psi"], df[f"{s}_psi"], msk)
            p, eref, efine = p_and_eps(d1, d2)
            tot[k] += eref if np.isfinite(eref) else np.nan
            if eref == 0.0:
                lines.append(f"    {k:12s} d1 {d1:9.3e}  d2 {d2:9.3e}  round-off level: no error detectable")
                row.append(f"{tex(d1)} & {tex(d2)} & -- & 0")
                continue
            lines.append(f"    {k:12s} d1 {d1:9.3e}  d2 {d2:9.3e}  p_obs {p:5.2f}  eps_REF {eref:9.3e}"
                         f"  ({100 * eref / rms_ref[k]:5.2f}% of RMS psi_REF)" if np.isfinite(eref) else
                         f"    {k:12s} d1 {d1:9.3e}  d2 {d2:9.3e}  no positive order")
            row.append(f"{tex(d1)} & {tex(d2)} & {f'{p:.2f}' if np.isfinite(p) else '--'} & {tex(eref)}")
        w1 = float(dc["start_w"][0] - ref["start_w"][0]); w2 = float(ref["start_w"][0] - df["start_w"][0])
        pw = np.log2(abs(w1 / w2)) if w2 != 0 and w1 * w2 > 0 and abs(w1) > abs(w2) else np.nan
        ew = w2 * 2 ** pw / (2 ** pw - 1) if np.isfinite(pw) else np.nan
        lines.append(f"    value w(0,0,1): coarse {dc['start_w'][0]:.7f}  REF {ref['start_w'][0]:.7f}  "
                     f"fine {df['start_w'][0]:.7f}  p_obs {pw:5.2f}  REF - limit ~ {ew:+.2e}")
        texlines.append(f"{dname} & " + " & ".join(row) + r" \\")
        b1 = np.nanmax(np.abs(dc["bnd_phi"] - ref["bnd_phi"])) if dc["bnd_phi"].shape == ref["bnd_phi"].shape else np.nan
        b2 = np.nanmax(np.abs(ref["bnd_phi"] - df["bnd_phi"])) if df["bnd_phi"].shape == ref["bnd_phi"].shape else np.nan
        if bench == "B":
            lines.append(f"    switching boundary phi_b(t,x), x in {BOUNDARY_X}: max |coarse - REF| {b1:.2e},"
                         f" max |REF - fine| {b2:.2e}")
    if complete:
        lines.append("\n  Sum of the directional estimates eps_REF (triangle inequality, if the errors add):")
        for k in norms:
            lines.append(f"    {k:12s} {tot[k]:9.3e}  ({100 * tot[k] / rms_ref[k]:5.2f}% of RMS psi_REF)")

    # ---- joint check
    for jn in ("J0", "J2"):
        dj = L.get(jn)
        if dj is None:
            continue
        lines.append(f"\n  joint check {jn} (all directions at once) vs the sum of the single-direction differences:")
        for k, (s, msk) in norms.items():
            dd = l2(dj[f"{s}_psi"], ref[f"{s}_psi"], msk)
            parts = [L[c if jn == "J0" else f] for c, f in DIRS.values()]
            if any(p_ is None for p_ in parts):
                continue
            summ = sum(p_[f"{s}_psi"] - ref[f"{s}_psi"] for p_ in parts)
            add = l2(summ, mask=msk)
            resid = l2(dj[f"{s}_psi"] - ref[f"{s}_psi"] - summ, mask=msk)
            lines.append(f"    {k:12s} ||{jn}-REF|| {dd:9.3e}   ||sum of parts|| {add:9.3e}   "
                         f"||{jn}-REF - sum|| {resid:9.3e}")
        lines.append(f"    value w(0,0,1): {jn} {dj['start_w'][0]:.7f}")

    # ---- domain checks
    for dn in ("domphi", "domxi"):
        dd = L.get(dn)
        if dd is None:
            continue
        lines.append(f"\n  domain check {dn}: " + ", ".join(
            f"{k} {l2(dd[f'{s}_psi'], ref[f'{s}_psi'], msk):.2e}" for k, (s, msk) in norms.items()) +
            f";  |dw(0,0,1)| {abs(dd['start_w'][0] - ref['start_w'][0]):.2e};  max |dw| box "
            f"{np.max(np.abs(dd['box0_w'] - ref['box0_w'])):.2e}")

    # ---- order-1 stencil (A)
    if bench == "A" and L.get("o1") is not None:
        lines.append("\n  first-order upwind stencils in phi (phi_order=1) against the closed form:")
        for n in ("o1_p0", "o1"):
            d = L.get(n)
            if d is not None:
                lines.append(f"    {n:6s} w-w_A(0,0,1) {d['start_w'][0] - exact['start_w']:+.3e}   occ (N=144) "
                             f"{l2(d['occ_psi'], exact['occ'], sub['occ (N=144)']):.3e}")

    # ---- snapshot interpolation
    if "occ_psi_snapinterp" in ref:
        lines.append("\n  interpolation through the stored REF snapshots (hourly, every 0.1 h in the last 4 h),"
                     "\n  as in an evaluation that loads the npz, vs direct evaluation:")
        for k, (s, msk) in norms.items():
            e = l2(ref[f"{s}_psi_snapinterp"], ref[f"{s}_psi"], msk)
            lines.append(f"    {k:12s} {e:9.3e}  ({100 * e / rms_ref[k]:5.2f}% of RMS psi_REF)")
    ds = L.get("snap")
    if ds is not None and "snap_k_psi" in ds:
        tk = eval_sets_for(bench, ts, True)["snap_k"][0]
        lines.append("\n  snapshot spacing test (linear interpolation in t, error at the mid-point between snapshots):")
        for lab, msk in (("t < 140 h", tk < 140), ("t >= 140 h", tk >= 140), ("all", tk >= 0)):
            e1 = l2(0.5 * (ds["snap_k_psi"] + ds["snap_k1_psi"]), ds["snap_mid_psi"], msk)
            e05 = l2(0.5 * (ds["snap_k_psi"] + ds["snap_mid_psi"]), ds["snap_q_psi"], msk)
            lines.append(f"    {lab:11s} spacing 1 h: {e1:.3e}   spacing 0.5 h: {e05:.3e}   ratio {e1 / max(e05, 1e-300):.2f}")


def terminal_quadrature_check(lines):
    m = Model()
    x = np.exp(np.linspace(-6, 6, 2001))
    a1, a2 = m.terminal_moments(x, n_z=4001)
    b1, b2 = m.terminal_moments(x, n_z=16001)
    phi = np.linspace(-3.5, 3.5, 15)[:, None]
    wa = m.P * ((phi - a1) ** 2 + a2 - a1 ** 2)
    wb = m.P * ((phi - b1) ** 2 + b2 - b1 ** 2)
    lines.append(f"\nTerminal-moment quadrature (n_z 4001 vs 16001, zmax 8): max|dm1| {np.max(np.abs(a1 - b1)):.1e}, "
                 f"max|dm2| {np.max(np.abs(a2 - b2)):.1e}, max|dw(T-)| {np.max(np.abs(wa - wb)):.1e}"
                 "\n  (the scheme is monotone, so the value error it causes is at most this in max norm)")


def summary(ts):
    lines, texlines = [], []
    for b in ("A", "B"):
        analyse(b, ts, lines, texlines)
    terminal_quadrature_check(lines)
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "convergence_summary.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "convergence_rows.tex"), "w") as f:
        f.write("\n".join(texlines) + "\n")
    print(f"\nwritten {OUT}/convergence_summary.txt and {OUT}/convergence_rows.tex")


# ============================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["A", "B", "both"], default=None)
    ap.add_argument("--levels", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true", help="tiny grids, for a smoke test only")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.quick:
        OUT = "convergence_study_quick"; TEST_FILE = os.path.join(OUT, "testsets_AB_quick.npz")
        N_PATHS, N_COV = 40, 2000
    os.makedirs(os.path.join(OUT, "levels"), exist_ok=True)
    m = Model()
    ts = build_test_sets(m, a.quick, TEST_FILE)
    if a.bench:
        for b in (["B", "A"] if a.bench == "both" else [a.bench]):
            for name in (a.levels or (LEVELS_B if b == "B" else LEVELS_A)):
                t0 = time.time()
                run_level(b, name, ts, a.quick)
    summary(ts)
