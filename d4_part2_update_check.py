"""
d4_part2_update_check.py
========================
Deliverable 4, Part 2 (feedback 29 Oct 2026, section 4): what does ZHL's stabilised policy
update approximate, and does the approximation matter?

For a FIXED trained critic V, the selling rate at a state (t_n, phi, x) is computed with four
rules (h = T/N, t_{n+1} = t_n + h, X_{n+1} = x exp(-v/2 + sqrt(v) Z), v = int sigma^2 over the step):

  stabilised  (as in ZHL)   psi = ( -V_phi / (kappa + h [V_phiphi]^+) )^+        at (t_{n+1}, phi, x)
  quad+E                    psi = ( -E V_phi / (kappa + h [E V_phiphi]^+) )^+   expectation over X_{n+1}
  exact one-step            psi = argmin_{a>=0} h(phi mu + kappa a^2/2) + E[V(t_{n+1}, phi+ha, X_{n+1})]
  continuous                psi = ( -V_phi / kappa )^+                            (limit h -> 0)

  stabilised -> quad+E isolates dropping the expectation over X_{n+1};
  quad+E -> exact isolates the curvature clipping and the Taylor truncation.
Each rule is compared with the others and with the reference psi_REF (error, mean signed error,
missed and false trades). The share of states with V_phiphi < 0 (clipped) is logged on the
frozen occupancy set, the coverage set and on the policy's own paths.

No training. Needs:
  - the ZHL B runs with weights (sweep_results_zhl_pi_B/runs/*_weights.pt)
  - the per-point files from zhl_B_figures_frozen.py (zhl_B_figures_frozen/points/*.npz)
  - zhl_pi_agent.py, benchmark_B_reference.py in the same folder
  - optional: convergence_study/benchmarkB_reference_REF.npz (only for psi_REF in the figure)

Test states: a stratified sample of the frozen occupancy subset of each N (trading / no-trade x
early (t < 24 h) / middle / late (t >= 120 h)), the SAME states for all seeds of an N, with
weights so that aggregated RMS values represent the whole occupancy subset; plus a sample of the
coverage set. The last decision time (t_{n+1} = T) is excluded, because there the continuation
value is the terminal condition rather than the critic.

Run (Anaconda Prompt, sac_env, folder with zhl_pi_agent.py and the result folders):
    python -u d4_part2_update_check.py
Outputs in d4_part2/: summary.txt, results.json, tables.tex, fig_update_slices.png/.pdf,
states_<tag>.npz (all per-state rates).
"""
import os
import sys
import json
import glob
import time
import argparse

import numpy as np
import torch
from numpy.polynomial.hermite_e import hermegauss

ap = argparse.ArgumentParser()
ap.add_argument("--runs_dir", default=os.path.join("sweep_results_zhl_pi_B", "runs"))
ap.add_argument("--points_dir", default=os.path.join("zhl_B_figures_frozen", "points"))
ap.add_argument("--study_dir", default="convergence_study")
ap.add_argument("--out", default="d4_part2")
ap.add_argument("--losses", nargs="*", default=["VR"])
ap.add_argument("--n_per_stratum", type=int, default=100, help="occupancy states per stratum")
ap.add_argument("--n_cov", type=int, default=200, help="coverage states")
ap.add_argument("--n_quad", type=int, default=20, help="Gauss-Hermite nodes for E over X_{n+1}")
ap.add_argument("--n_grid", type=int, default=201, help="a-grid points per refinement pass")
ap.add_argument("--n_own", type=int, default=200, help="own-path rollouts for the clipping share")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--slice_N", type=int, default=144, help="N of the run used for the figure")
ap.add_argument("--critic_source", choices=["policy", "final"], default="policy",
                help="network used as V: 'policy' = the network the returned policy is built from "
                     "(checkpoint key policy_net), 'final' = the last critic of the run (key critic)")
args = ap.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zhl_pi_agent as za
from benchmark_B_reference import Model

M = Model()
T, KAPPA, MU = float(M.T), float(M.kappa), float(M.mu)
DELTA = 1e-4                                        # trade threshold, as in reevaluate_zhl_B.py
ZQ, WQ = hermegauss(args.n_quad)
WQ = WQ / np.sqrt(2 * np.pi)                        # weights for E[g(Z)], Z ~ N(0,1)
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "summary.txt"), "w")
torch.set_grad_enabled(True)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def wrms(v, w=None):
    v = np.asarray(v, float)
    if v.size == 0:
        return float("nan")
    w = np.ones_like(v) if w is None else np.asarray(w, float)
    m = np.isfinite(v)
    return float(np.sqrt(np.sum(w[m] * v[m] ** 2) / np.sum(w[m]))) if m.any() else float("nan")


def wmean(v, w=None):
    v = np.asarray(v, float)
    w = np.ones_like(v) if w is None else np.asarray(w, float)
    m = np.isfinite(v)
    return float(np.sum(w[m] * v[m]) / np.sum(w[m])) if m.any() else float("nan")


def var_step(t0, h):
    """integrated variance of ln X over [t0, t0 + h], per state"""
    return np.array([float(M.sigma2_integral(a, a + h)) for a in np.atleast_1d(t0)])


# ============================================================================
# runs and networks (same rebuild as reevaluate_zhl_B.py)
# ============================================================================
def load_runs():
    out = []
    for fn in sorted(glob.glob(os.path.join(args.runs_dir, "*.json"))):
        with open(fn) as f:
            r = json.load(f)
        if r.get("critic_loss") not in args.losses:
            continue
        w = fn[:-5] + "_weights.pt"
        if not os.path.exists(w):
            continue
        out.append(dict(weights=w, npz=fn[:-5] + ".npz", loss=r["critic_loss"],
                        N=int(r["N"]), seed=int(r["seed"])))
    return sorted(out, key=lambda r: (r["loss"], r["N"], r["seed"]))


def rebuild(run):
    ck = torch.load(run["weights"], map_location="cpu", weights_only=False)
    sd = ck["policy_net"] if ck.get("policy_net") is not None else ck["critic"]
    layers = sum(1 for k in sd if k.endswith(".weight")) - 1
    hidden = sd["net.0.weight"].shape[0]
    dt = T / ck["N"]
    check = None
    if os.path.exists(run["npz"]):
        d = np.load(run["npz"])
        if "cov_psi_hat" in d.files:
            check = (torch.tensor(np.stack([d["cov_t"], d["cov_phi"], d["cov_x"]], 1),
                                  dtype=torch.float32), d["cov_psi_hat"])
    best = None
    for scale in (10.0, 1.0):
        net = za.MLP(hidden, layers, scale)
        net.load_state_dict(sd)
        pol = za.HamiltonianPolicy(net, KAPPA, dt, T, ck.get("improvement", "discrete"),
                                   constraint="sell")
        err = float(np.max(np.abs(pol(check[0]).detach().numpy() - check[1]))) if check else 0.0
        if best is None or err < best[0]:
            best = (err, pol, scale)
        if check is None:
            break
    # V must be the network the returned policy is built from: the checkpoint's "critic" is the
    # LAST critic of the run, which differs from it when the returned iterate is not the last one
    src = sd if args.critic_source == "policy" else ck["critic"]
    c_layers = sum(1 for k in src if k.endswith(".weight")) - 1
    critic = za.MLP(src["net.0.weight"].shape[0], c_layers, best[2])
    critic.load_state_dict(src)
    critic = critic.double()                    # float64: the exact step compares values of V
    critic.eval()                               # that differ by ~1e-6, below float32 resolution
    return best[1], critic, best[0]


def pol_np(pol, t, phi, x, batch=20000):
    out = np.empty(len(phi))
    t = np.broadcast_to(np.asarray(t, float), np.shape(phi))
    for i in range(0, len(phi), batch):
        S = torch.tensor(np.stack([t[i:i + batch], phi[i:i + batch], x[i:i + batch]], 1),
                         dtype=torch.float32)
        out[i:i + batch] = pol(S).detach().numpy().reshape(-1)
    return out


def V_np(critic, t, phi, x, batch=400000):
    out = np.empty(len(phi))
    with torch.no_grad():
        for i in range(0, len(phi), batch):
            S = torch.tensor(np.stack([t[i:i + batch], phi[i:i + batch], x[i:i + batch]], 1),
                             dtype=torch.float64)
            out[i:i + batch] = critic(S).reshape(-1).numpy()
    return out


def V_derivs(critic, t, phi, x, batch=20000):
    """V_phi and V_phiphi (autograd, float64)"""
    g1 = np.empty(len(phi)); g2 = np.empty(len(phi))
    for i in range(0, len(phi), batch):
        S = torch.tensor(np.stack([t[i:i + batch], phi[i:i + batch], x[i:i + batch]], 1),
                         dtype=torch.float64, requires_grad=True)
        V = critic(S).reshape(-1)
        gp = torch.autograd.grad(V.sum(), S, create_graph=True)[0][:, 1]
        gpp = torch.autograd.grad(gp.sum(), S)[0][:, 1]
        g1[i:i + batch] = gp.detach().numpy(); g2[i:i + batch] = gpp.numpy()
    return g1, g2


# ============================================================================
# the four rules
# ============================================================================
def rules(critic, t, phi, x, h, a_scale):
    """all rates at states (t, phi, x); a_scale (per state) sets the search range of the exact step"""
    t1 = t + h
    v = var_step(t, h)
    Vp, Vpp = V_derivs(critic, t1, phi, x)
    stab = np.maximum(0.0, -Vp / (KAPPA + h * np.maximum(Vpp, 0.0)))
    den = KAPPA + h * Vpp
    noclip = np.where(den > 0, np.maximum(0.0, -Vp / np.where(den > 0, den, 1.0)), np.nan)
    cont = np.maximum(0.0, -Vp / KAPPA)
    # quadratic with the expectation over X_{n+1}
    S, Q = len(t), len(ZQ)
    xq = x[:, None] * np.exp(-0.5 * v[:, None] + np.sqrt(v)[:, None] * ZQ[None, :])
    Gp, Gpp = V_derivs(critic, np.repeat(t1, Q), np.repeat(phi, Q), xq.ravel())
    EVp = (Gp.reshape(S, Q) * WQ).sum(1); EVpp = (Gpp.reshape(S, Q) * WQ).sum(1)
    quadE = np.maximum(0.0, -EVp / (KAPPA + h * np.maximum(EVpp, 0.0)))
    exact, edge = exact_step(critic, t1, phi, xq, h, np.maximum(a_scale, 1e-4))
    return dict(stab=stab, noclip=noclip, cont=cont, quadE=quadE, exact=exact,
                Vp=Vp, Vpp=Vpp, EVpp=EVpp, clipped=(Vpp < 0), edge=edge)


def exact_step(critic, t1, phi, xq, h, amax, chunk_elems=2_000_000):
    """argmin over a in [0, amax] of h kappa a^2/2 + sum_q w_q V(t1, phi + h a, xq), two grid
    passes (the phi mu term does not depend on a); amax is enlarged where the minimum is at the
    upper end of the range."""
    S, Q, A = len(phi), xq.shape[1], args.n_grid
    best = np.zeros(S); edge = np.zeros(S, bool)

    def obj(idx, a):                                        # a: (s, A)
        s = len(idx)
        P_ = (phi[idx, None] + h * a)[:, :, None] * np.ones((1, 1, Q))
        X_ = np.broadcast_to(xq[idx, None, :], (s, A, Q))
        T_ = np.full(P_.size, t1[idx[0]]) if np.all(t1[idx] == t1[idx[0]]) else \
            np.broadcast_to(t1[idx, None, None], (s, A, Q)).ravel()
        Vv = V_np(critic, np.asarray(T_, float), P_.ravel(), np.asarray(X_, float).ravel())
        return 0.5 * h * KAPPA * a ** 2 + (Vv.reshape(s, A, Q) * WQ).sum(-1)

    step_s = max(1, chunk_elems // (A * Q))
    for i0 in range(0, S, step_s):
        idx = np.arange(i0, min(S, i0 + step_s))
        am = amax[idx].copy()
        for _ in range(4):                                 # enlarge the range if needed
            a1 = am[:, None] * np.linspace(0.0, 1.0, A)[None, :]
            k = np.argmin(obj(idx, a1), 1)
            at_edge = k == A - 1
            if not at_edge.any():
                break
            am = np.where(at_edge, 4 * am, am)
        da = am / (A - 1)
        ab = a1[np.arange(len(idx)), k]
        lo = np.maximum(0.0, ab - da); hi = ab + da
        a2 = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, A)[None, :]
        k2 = np.argmin(obj(idx, a2), 1)
        best[idx] = a2[np.arange(len(idx)), k2]
        edge[idx] = at_edge
    return best, edge


# ============================================================================
# states
# ============================================================================
def strata(t, ref):
    win = np.where(t < 24, 0, np.where(t < 120, 1, 2))
    return win * 2 + (ref > DELTA).astype(int)            # 0..5


STRATUM_NAMES = ["early no-trade", "early trade", "middle no-trade", "middle trade",
                 "late no-trade", "late trade"]


def sample_states(P, N, rng):
    """stratified occupancy sample (same for all seeds of an N) with representativeness weights"""
    h = T / N
    t, ref = P["occ_t"], P["psi_ref_occ"]
    ok = t + h < T - 1e-9
    st = strata(t, ref)
    idx, wts, lab = [], [], []
    for s in range(6):
        pool = np.flatnonzero(ok & (st == s))
        if pool.size == 0:
            continue
        pick = rng.choice(pool, size=min(args.n_per_stratum, pool.size), replace=False)
        idx.append(pick); wts.append(np.full(pick.size, pool.size / pick.size)); lab.append(np.full(pick.size, s))
    idx, wts, lab = np.concatenate(idx), np.concatenate(wts), np.concatenate(lab)
    tc = P["cov_t"]
    okc = np.flatnonzero(tc + h < T - 1e-9)
    cidx = rng.choice(okc, size=min(args.n_cov, okc.size), replace=False)
    return idx, wts, lab, cidx


def own_path_states(pol, N, n_paths, rng):
    """states visited by the policy itself (from (0,0,1)), excluding the last decision time"""
    h = T / N
    phi = np.zeros(n_paths); x = np.ones(n_paths)
    St, Sp, Sx = [], [], []
    for k in range(N - 1):
        t = k * h
        psi = np.maximum(pol_np(pol, t, phi, x), 0.0)
        St.append(np.full(n_paths, t)); Sp.append(phi.copy()); Sx.append(x.copy())
        v = float(M.sigma2_integral(t, t + h))
        x = x * np.exp(-0.5 * v + np.sqrt(v) * rng.standard_normal(n_paths))
        phi = phi + psi * h
    return np.concatenate(St), np.concatenate(Sp), np.concatenate(Sx)


# ============================================================================
# metrics
# ============================================================================
RULES = ["stab", "quadE", "exact", "cont"]
PAIRS = [("stab", "exact"), ("stab", "quadE"), ("quadE", "exact"), ("stab", "cont"),
         ("exact", "cont"), ("stab", "noclip")]


def metrics(R, ref, w=None):
    out = dict(n=int(len(ref)), rms_ref=wrms(ref, w))
    for a, b in PAIRS:
        out[f"d_{a}_{b}"] = wrms(R[a] - R[b], w)
    tr, nt = ref > DELTA, ref <= DELTA
    ww = np.ones_like(ref) if w is None else w
    for r in RULES:
        out[f"err_{r}"] = wrms(R[r] - ref, w)
        out[f"bias_{r}"] = wmean(R[r] - ref, w)
        out[f"missed_{r}"] = float(np.sum(ww[tr] * (R[r][tr] <= DELTA)) / np.sum(ww[tr])) if tr.any() else float("nan")
        out[f"false_{r}"] = float(np.sum(ww[nt] * (R[r][nt] > DELTA)) / np.sum(ww[nt])) if nt.any() else float("nan")
    out["clipped"] = float(np.sum(ww * R["clipped"]) / np.sum(ww))
    return out


def fmt_block(name, m):
    s = m["rms_ref"] if np.isfinite(m["rms_ref"]) and m["rms_ref"] > 0 else np.nan
    lines = [f"    {name}: n={m['n']}, RMS psi_REF {m['rms_ref']:.3e}, V_phiphi<0 at {m['clipped']:.1%} of states"]
    lines.append("      rule differences (RMS, and / RMS psi_REF): " + ", ".join(
        f"{a}-{b} {m[f'd_{a}_{b}']:.2e} ({m[f'd_{a}_{b}'] / s:.1%})" for a, b in PAIRS))
    lines.append("      vs psi_REF:  " + " | ".join(
        f"{r}: err {m[f'err_{r}']:.2e}, mean {m[f'bias_{r}']:+.1e}, missed {m[f'missed_{r}']:.0%}, false {m[f'false_{r}']:.0%}"
        for r in RULES))
    return lines


# ============================================================================
# main
# ============================================================================
t_start = time.time()
runs = load_runs()
log(f"{len(runs)} runs ({', '.join(args.losses)}) in {args.runs_dir}; Gauss-Hermite {args.n_quad} nodes, "
    f"a-grid {args.n_grid} x 2 passes; V = {args.critic_source} network")
if not runs:
    sys.exit("no runs with weights found")
samples, rows, keep_for_fig = {}, [], None
for run in runs:
    N = run["N"]; h = T / N
    tag = f"{run['loss']}_N{N}_seed{run['seed']}"
    pf = os.path.join(args.points_dir, tag + ".npz")
    if not os.path.exists(pf):
        log(f"\n{tag}: no per-point file {pf} (run zhl_B_figures_frozen.py first), skipped")
        continue
    P = {k: v for k, v in np.load(pf).items()}
    if N not in samples:
        samples[N] = sample_states(P, N, np.random.default_rng(args.seed + N))
    idx, wts, lab, cidx = samples[N]
    pol, critic, chk = rebuild(run)
    t0 = time.time()
    t, phi, x, ref = P["occ_t"][idx], P["occ_phi"][idx], P["occ_x"][idx], P["psi_ref_occ"][idx]
    impl = pol_np(pol, t, phi, x)
    Ro = rules(critic, t, phi, x, h, 5 * np.maximum.reduce([ref, impl, np.full_like(ref, 1e-3)]))
    tc, pc, xc, rc = P["cov_t"][cidx], P["cov_phi"][cidx], P["cov_x"][cidx], P["psi_ref_cov"][cidx]
    implc = pol_np(pol, tc, pc, xc)
    Rc = rules(critic, tc, pc, xc, h, 5 * np.maximum.reduce([rc, implc, np.full_like(rc, 1e-3)]))
    # the stabilised rule recomputed here must equal the implemented policy
    impl_diff = float(np.max(np.abs(impl - Ro["stab"])))
    # clipping share on the full sets and on the policy's own paths
    okf = P["occ_t"] + h < T - 1e-9
    _, Vpp_occ = V_derivs(critic, P["occ_t"][okf] + h, P["occ_phi"][okf], P["occ_x"][okf])
    win = np.where(P["occ_t"][okf] < 24, 0, np.where(P["occ_t"][okf] < 120, 1, 2))
    okc = P["cov_t"] + h < T - 1e-9
    _, Vpp_cov = V_derivs(critic, P["cov_t"][okc] + h, P["cov_phi"][okc], P["cov_x"][okc])
    ot, op, ox = own_path_states(pol, N, args.n_own, np.random.default_rng(args.seed + 7))
    _, Vpp_own = V_derivs(critic, ot + h, op, ox)
    row = dict(tag=tag, loss=run["loss"], N=N, seed=run["seed"], rebuild_check=chk, impl_vs_stab=impl_diff,
               occ=metrics(Ro, ref, wts), cov=metrics(Rc, rc),
               strata={STRATUM_NAMES[s]: metrics({k: v[lab == s] for k, v in Ro.items()}, ref[lab == s])
                       for s in range(6) if (lab == s).any()},
               clip_occ=float(np.mean(Vpp_occ < 0)),
               clip_occ_win=[float(np.mean(Vpp_occ[win == k] < 0)) if (win == k).any() else float("nan") for k in range(3)],
               clip_cov=float(np.mean(Vpp_cov < 0)), clip_own=float(np.mean(Vpp_own < 0)),
               edge_hits=int(Ro["edge"].sum() + Rc["edge"].sum()))
    rows.append(row)
    np.savez_compressed(os.path.join(args.out, f"states_{tag}.npz"), occ_idx=idx, occ_w=wts, occ_stratum=lab,
                        cov_idx=cidx, occ_ref=ref, occ_impl=impl, cov_ref=rc, cov_impl=implc,
                        **{f"occ_{k}": v for k, v in Ro.items()}, **{f"cov_{k}": v for k, v in Rc.items()})
    log(f"\n{tag}  (rebuild check {chk:.1e}; implemented policy vs recomputed stabilised rule: max "
        f"abs. diff {impl_diff:.1e}; {time.time() - t0:.0f} s)")
    if impl_diff > 1e-6:
        log("  WARNING: the recomputed stabilised rule does not reproduce the implemented policy; check how "
            "HamiltonianPolicy evaluates V (time t+dt? clipping?) before reading the comparisons")
    log(f"  V_phiphi < 0 (clipped): occupancy {row['clip_occ']:.1%} (early/middle/late "
        + "/".join(f"{c:.1%}" for c in row['clip_occ_win']) + f"), coverage {row['clip_cov']:.1%}, "
        f"own paths {row['clip_own']:.1%}")
    for line in fmt_block("occupancy (weighted to the whole subset)", row["occ"]):
        log(line)
    for line in fmt_block("coverage", row["cov"]):
        log(line)
    log("    per stratum (unweighted): RMS stab-exact (and / RMS psi_REF; meaningless in no-trade strata, "
        "where psi_REF ~ 0), err stab -> err exact, missed stab -> exact")
    for name, m in row["strata"].items():
        s = m["rms_ref"] if m["rms_ref"] > 0 else np.nan
        log(f"      {name:16s} n={m['n']:4d}  {m['d_stab_exact']:.2e} ({m['d_stab_exact'] / s:6.1%})   "
            f"{m['err_stab']:.2e} -> {m['err_exact']:.2e}   {m['missed_stab']:.0%} -> {m['missed_exact']:.0%}")
    if row["edge_hits"]:
        log(f"  note: {row['edge_hits']} states needed an enlarged search range for the exact step")
    if keep_for_fig is None and N == args.slice_N:
        keep_for_fig = (run, critic, pol)

with open(os.path.join(args.out, "results.json"), "w") as f:
    json.dump(rows, f, indent=1, default=float)

# ---- seed aggregation ----
log("\n" + "=" * 78 + "\nSeed means (+- seed s.d.), occupancy weighted to the whole subset\n" + "=" * 78)
tex = []
for loss in args.losses:
    for N in sorted({r["N"] for r in rows if r["loss"] == loss}):
        R = [r for r in rows if r["loss"] == loss and r["N"] == N]
        def ms(f):
            v = np.array([f(r) for r in R], float)
            return v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan"))
        rel = lambda a, b: (lambda r: r["occ"][f"d_{a}_{b}"] / r["occ"]["rms_ref"])
        q = {k: ms(f) for k, f in dict(
            se=rel("stab", "exact"), sq=rel("stab", "quadE"), qe=rel("quadE", "exact"),
            sc=rel("stab", "cont"), es=lambda r: r["occ"]["err_stab"], ee=lambda r: r["occ"]["err_exact"],
            bs=lambda r: r["occ"]["bias_stab"], be=lambda r: r["occ"]["bias_exact"],
            ms_=lambda r: r["occ"]["missed_stab"], me=lambda r: r["occ"]["missed_exact"],
            co=lambda r: r["clip_occ"], cc=lambda r: r["clip_cov"], cw=lambda r: r["clip_own"]).items()}
        log(f"{loss} N={N} ({len(R)} seeds): stab-exact {q['se'][0]:.1%}+-{q['se'][1]:.1%} of RMS psi_REF "
            f"(stab-quadE {q['sq'][0]:.1%}, quadE-exact {q['qe'][0]:.1%}, stab-cont {q['sc'][0]:.1%}); "
            f"error vs psi_REF stab {q['es'][0]:.2e} -> exact {q['ee'][0]:.2e}; mean signed {q['bs'][0]:+.1e} -> "
            f"{q['be'][0]:+.1e}; missed {q['ms_'][0]:.0%} -> {q['me'][0]:.0%}; clipped occ/cov/own "
            f"{q['co'][0]:.1%}/{q['cc'][0]:.1%}/{q['cw'][0]:.1%}")
        tex.append(f"{loss} & {N} & {100 * q['se'][0]:.1f}\\% & {100 * q['sq'][0]:.1f}\\% & {100 * q['qe'][0]:.1f}\\% & "
                   f"{100 * q['sc'][0]:.1f}\\% & {1e4 * q['es'][0]:.2f} & {1e4 * q['ee'][0]:.2f} & "
                   f"{100 * q['ms_'][0]:.0f}\\% & {100 * q['me'][0]:.0f}\\% & {100 * q['co'][0]:.1f}\\% & "
                   f"{100 * q['cw'][0]:.1f}\\% \\\\")
with open(os.path.join(args.out, "tables.tex"), "w") as f:
    f.write("% D4 part 2: stabilised update vs exact one-step minimisation (seed means, occupancy)\n"
            "% loss & N & stab-exact & stab-quadE & quadE-exact & stab-cont (all / RMS psi_REF) & "
            "err stab [1e-4] & err exact [1e-4] & missed stab & missed exact & clipped occ & clipped own\n"
            + "\n".join(tex) + "\n")

# ---- figure: slices psi(phi) at fixed (t, x) ----
if keep_for_fig is not None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run, critic, pol = keep_for_fig
    h = T / run["N"]
    REF = None
    rp = os.path.join(args.study_dir, "benchmarkB_reference_REF.npz")
    if os.path.exists(rp):
        from benchmark_B_reference import HJBSolver2D
        REF = HJBSolver2D.load(rp, M)
    pg = np.linspace(-0.2, 0.6, 81)
    times = [12.0, 72.0, 132.0]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    for a, tt in zip(ax, times):
        t_ = np.full(pg.size, tt); x_ = np.ones(pg.size)
        ref_ = REF.psi(t_, pg, x_) if REF is not None else None
        R = rules(critic, t_, pg, x_, h, np.full(pg.size, 0.02))
        if ref_ is not None:
            a.plot(pg, ref_, color="0.2", lw=3, alpha=0.5, label=r"$\psi_{\rm REF}$")
        for k, c, ls, lab in (("stab", "#1b7837", "-", "stabilised (ZHL)"), ("quadE", "#2166ac", "--", "quadratic with E"),
                              ("exact", "#b2182b", ":", "exact one-step"), ("cont", "#999999", "-.", r"continuous $(-V_\varphi/\kappa)^+$")):
            a.plot(pg, R[k], color=c, ls=ls, lw=1.8, label=lab)
        a.set_title(f"t = {tt:.0f} h, x = 1"); a.set_xlabel(r"$\varphi$"); a.axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel(r"selling rate $\psi$ [1/h]"); ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"ZHL ({run['loss']}), N = {run['N']}, seed {run['seed']}: four update rules from the same critic",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"fig_update_slices.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"\nwrote {args.out}/fig_update_slices.png/.pdf")
log(f"written {args.out}/summary.txt, results.json, tables.tex  (total {time.time() - t_start:.0f} s)")
