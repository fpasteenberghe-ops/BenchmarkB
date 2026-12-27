"""
reevaluate_zhl_B.py
===================
Re-evaluates the finished ZHL runs on Benchmark B against the NEW reference, on the FROZEN
test set (feedback 29 Oct 2026, section 3 and deliverable 3). No retraining: each run's
policy is rebuilt from its saved weights (sweep_results_zhl_pi_B/runs/<run>_weights.pt) and
checked against the psi_hat values the sweep saved.

Inputs (paths can be changed with the options below):
    sweep_results_zhl_pi_B/runs/                      the ZHL B runs (.json, .npz, _weights.pt)
    testsets_AB.npz                                   frozen test set (reference_convergence_study.py)
    convergence_study/levels/B_REF.npz                psi_REF and w_REF evaluated directly at the
                                                      test points (no interpolation)
    convergence_study/levels/B_{t0,t2,p0,p2,x0,x2}.npz   to recompute eps_REF per subset
    convergence_study/benchmarkB_reference_REF.npz    new reference with snapshots (own
                                                      trajectories, paired gaps, band masks)

What it computes, per run:
  1. Frozen occupancy set, the subset of the run's N (t = n T/N): e = ||psi_hat - psi_REF||,
     relative error, and the empirical interval
         max(0, e - eps_REF) <= ||psi_hat - psi*|| <= e + eps_REF      (same points, same norm)
  2. Coverage set: the same.
  3. The learned policy's OWN trajectories (2000 paths from (0,0,1) on its N-grid):
     ||psi_hat - psi_REF|| along them. eps_REF is not measured on these points (they differ
     per run), so no interval is given; for N=288, psi_REF there uses the hourly snapshots
     (interpolation error ~5.6e-6, see Table 4).
  4. Trade / no-trade / boundary band on the frozen occupancy set (same definitions as
     before: psi_REF > 1e-4 is "trade", band = within +-0.02 in phi of the no-trade
     boundary), with false and missed trades.
  5. Paired cost gap J_N(psi_hat) - J_N(psi_REF), 2000 common paths on the run's N-grid
     (Monte Carlo 95% interval).
  6. Critic: value and d/dphi against w_REF on the frozen occupancy subset.
Once per N (no learned policy involved):
  7. Reference execution-grid sensitivity: J_M(psi_REF) - w_REF(0,0,1) for M = N, 2N, ...,
     1152 on COUPLED paths (the coarse paths are the fine paths observed at the coarse times),
     so the differences between grids are not Monte Carlo noise.
Across seeds: mean and seed standard deviation, separately from the Monte Carlo intervals.

Run (Anaconda Prompt, sac_env, in the folder with zhl_pi_agent.py and the reference files):
    python -u reevaluate_zhl_B.py                  (about 10-30 min, mostly the paired gaps)
Outputs in reevaluation_B/: summary.txt, runs.json, tables.tex
"""
import os
import sys
import json
import glob
import time
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zhl_pi_agent as za
from benchmark_B_reference import Model, HJBSolver2D

ap = argparse.ArgumentParser()
ap.add_argument("--runs_dir", default=os.path.join("sweep_results_zhl_pi_B", "runs"))
ap.add_argument("--test_file", default="testsets_AB.npz")
ap.add_argument("--study_dir", default="convergence_study")
ap.add_argument("--out", default="reevaluation_B")
ap.add_argument("--n_paths", type=int, default=2000, help="paths for own trajectories and paired gaps")
ap.add_argument("--losses", nargs="*", default=["VR", "TD"])
args = ap.parse_args()

t_start = time.time()
M = Model()
T, KAPPA = M.T, M.kappa
DELTA_TRADE, BAND_PHI = 1e-4, 0.02
FINE_M = 1152                                   # finest rollout grid: 16*72 = 8*144 = 4*288
SEED_PATHS = 789
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "summary.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def rms(v):
    v = np.asarray(v)
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


# ============================================================================
# reference, test set, eps_REF
# ============================================================================
for p in (args.test_file, os.path.join(args.study_dir, "levels", "B_REF.npz"),
          os.path.join(args.study_dir, "benchmarkB_reference_REF.npz")):
    if not os.path.exists(p):
        sys.exit(f"missing {p}")
TS = np.load(args.test_file)
LREF = np.load(os.path.join(args.study_dir, "levels", "B_REF.npz"))
occ_t, occ_phi, occ_x = TS["occB_t"], TS["occB_phi"], TS["occB_x"]
cov_t, cov_phi, cov_x = TS["cov_t"], TS["cov_phi"], TS["cov_x"]
psiR_occ, wR_occ, psiR_cov = LREF["occ_psi"], LREF["occ_w"], LREF["cov_psi"]
log("loading the reference with snapshots ...")
REF = HJBSolver2D.load(os.path.join(args.study_dir, "benchmarkB_reference_REF.npz"), M)
W_REF0 = float(LREF["start_w"][0])


def subset(N):
    """frozen occupancy points at the times t = n T/N of an N-step environment"""
    k = occ_t / (T / N)
    return np.abs(k - np.round(k)) < 1e-6


def eps_ref():
    """empirical REF error per subset (Table 3), recomputed from the level files"""
    fallback = {72: 6.63e-5, 144: 6.90e-5, 288: 7.15e-5, "cov": 2.58e-4}
    L = {}
    for n in ("t0", "t2", "p0", "p2", "x0", "x2"):
        f = os.path.join(args.study_dir, "levels", f"B_{n}.npz")
        if not os.path.exists(f):
            log(f"  level {n} missing: using the eps_REF values of Table 3")
            return fallback
        L[n] = np.load(f)
    out = {}
    for key, (s, msk) in {72: ("occ", subset(72)), 144: ("occ", subset(144)),
                          288: ("occ", subset(288)), "cov": ("cov", None)}.items():
        tot = 0.0
        for c, f in (("t0", "t2"), ("p0", "p2"), ("x0", "x2")):
            a, r, b = L[c][f"{s}_psi"], LREF[f"{s}_psi"], L[f][f"{s}_psi"]
            if msk is not None:
                a, r, b = a[msk], r[msk], b[msk]
            d1, d2 = rms(a - r), rms(r - b)
            if max(d1, d2) < 1e-12:
                continue
            p = np.log2(d1 / d2)
            tot += d2 * 2 ** p / (2 ** p - 1)
        out[key] = tot
    return out


EPS = eps_ref()
log("eps_REF per subset: " + ", ".join(f"{k}: {v:.3e}" for k, v in EPS.items()))


# ============================================================================
# coupled rollouts (same transition as TanTankovEnv / simulate_policy)
# ============================================================================
def fine_normals(n_paths, seed):
    return np.random.default_rng(seed).standard_normal((FINE_M, n_paths))


def coarse_normals(Zf, Nc):
    """normals of an Nc-step grid such that the path is the fine path observed at the coarse
    times: Z_c = sum sqrt(v_i) Z_i / sqrt(sum v_i) over the fine steps i in the coarse step."""
    r = FINE_M // Nc
    tf = np.linspace(0, T, FINE_M + 1)
    v = np.array([float(M.sigma2_integral(tf[i], tf[i + 1])) for i in range(FINE_M)])
    v[-1] += M.b ** 2                                       # terminal jump on the last step
    sv = np.sqrt(v)[:, None] * Zf
    V = v.reshape(Nc, r).sum(1)
    S = sv.reshape(Nc, r, -1).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(V[:, None] > 0, S / np.sqrt(np.maximum(V, 1e-300))[:, None], 0.0)


def rollout(psi_fn, Z, N, record=False):
    """cost per path and (optionally) the visited states, N steps, psi held per step"""
    dt = T / N
    n = Z.shape[1]
    t = np.linspace(0, T, N + 1)
    phi = np.zeros(n); x = np.ones(n); cost = np.zeros(n)
    St = []
    for k in range(N):
        psi = np.maximum(np.asarray(psi_fn(t[k], phi, x), float), 0.0)
        if record:
            St.append((np.full(n, t[k]), phi.copy(), x.copy(), psi.copy()))
        cost += (phi * M.mu + 0.5 * KAPPA * psi ** 2) * dt
        v = float(M.sigma2_integral(t[k], t[k + 1])) + (M.b ** 2 if k == N - 1 else 0.0)
        x = x * np.exp(-0.5 * v + np.sqrt(v) * Z[k])
        phi = phi + psi * dt
    cost += M.P * (M.fprod(x) - phi) ** 2
    if record:
        return cost, [np.concatenate(c) for c in zip(*St)]
    return cost


def psi_ref_fn(t, phi, x):
    return REF.psi(np.full_like(phi, t), phi, x)


# ============================================================================
# learned policies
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
            log(f"  {os.path.basename(fn)}: no weights file, skipped")
            continue
        out.append(dict(json=fn, weights=w, npz=fn[:-5] + ".npz", loss=r["critic_loss"],
                        N=int(r["N"]), seed=int(r["seed"])))
    return out


def rebuild(run):
    """Hamiltonian policy and critic from the saved weights, checked against the saved psi_hat."""
    ck = torch.load(run["weights"], map_location="cpu", weights_only=False)
    sd = ck["policy_net"] if ck.get("policy_net") is not None else ck["critic"]
    layers = sum(1 for k in sd if k.endswith(".weight")) - 1
    hidden = sd["net.0.weight"].shape[0]
    dt = T / ck["N"]
    check = None
    if os.path.exists(run["npz"]):
        d = np.load(run["npz"])
        if "cov_psi_hat" in d.files:
            check = (torch.tensor(np.stack([d["cov_t"], d["cov_phi"], d["cov_x"]], 1), dtype=torch.float32),
                     d["cov_psi_hat"])
    best = None
    for scale in (10.0, 1.0):
        net = za.MLP(hidden, layers, scale)
        net.load_state_dict(sd)
        pol = za.HamiltonianPolicy(net, KAPPA, dt, T, ck.get("improvement", "discrete"), constraint="sell")
        err = float(np.max(np.abs(pol(check[0]).numpy() - check[1]))) if check else 0.0
        if best is None or err < best[0]:
            best = (err, pol, scale)
        if check is None:
            break
    if check is not None and best[0] > 1e-5:
        log(f"  WARNING {os.path.basename(run['weights'])}: rebuilt policy differs from the saved "
            f"psi_hat by {best[0]:.1e}")
    critic = None
    if ck.get("critic") is not None:
        src = sd                                   # policy_net: the network the returned policy is built from
        c_layers = sum(1 for k in src if k.endswith(".weight")) - 1
        critic = za.MLP(src["net.0.weight"].shape[0], c_layers, best[2])
        critic.load_state_dict(src)
    return best[1], critic, best[0]


def policy_np(pol, t, phi, x, batch=20000):
    out = np.empty(len(phi))
    t = np.broadcast_to(np.asarray(t, float), np.shape(phi))
    for i in range(0, len(phi), batch):
        S = torch.tensor(np.stack([t[i:i + batch], phi[i:i + batch], x[i:i + batch]], 1), dtype=torch.float32)
        out[i:i + batch] = pol(S).numpy()
    return out


def critic_np(critic, t, phi, x):
    S = torch.tensor(np.stack([t, phi, x], 1), dtype=torch.float32, requires_grad=True)
    V = critic(S)
    g = torch.autograd.grad(V.sum(), S)[0][:, 1]
    return V.detach().numpy(), g.numpy()


def interval(e, eps):
    return max(0.0, e - eps), e + eps


# ============================================================================
# main
# ============================================================================
runs = load_runs()
log(f"{len(runs)} runs found in {args.runs_dir}")
if not runs:
    sys.exit("no runs with weights found")
Zf = fine_normals(args.n_paths, SEED_PATHS)

# ---- once per N: masks, the reference on the N-grid, execution-grid sensitivity ----
perN = {}
for N in sorted({r["N"] for r in runs}):
    msk = subset(N)
    t_, p_, x_ = occ_t[msk], occ_phi[msk], occ_x[msk]
    ref_ = psiR_occ[msk]
    lo = REF.psi(t_, p_ - BAND_PHI, x_) > DELTA_TRADE
    hi = REF.psi(t_, p_ + BAND_PHI, x_) > DELTA_TRADE
    trade = ref_ > DELTA_TRADE
    band = lo & ~hi
    wphi = (REF.value(t_, p_ + REF.dphi, x_) - REF.value(t_, p_ - REF.dphi, x_)) / (2 * REF.dphi)
    ZN = coarse_normals(Zf, N)
    cost_ref = rollout(psi_ref_fn, ZN, N)
    sens, costs = [], []
    Mg = N
    while Mg <= FINE_M:
        c = rollout(psi_ref_fn, coarse_normals(Zf, Mg), Mg) if Mg != N else cost_ref
        costs.append(c)
        dprev = c - costs[-2] if len(costs) > 1 else None
        sens.append((Mg, float(c.mean()), float(1.96 * c.std(ddof=1) / np.sqrt(c.size)),
                     float(dprev.mean()) if dprev is not None else float("nan"),
                     float(1.96 * dprev.std(ddof=1) / np.sqrt(dprev.size)) if dprev is not None else float("nan")))
        Mg *= 2
    perN[N] = dict(msk=msk, trade=trade, band=band, wphi=wphi, ZN=ZN, cost_ref=cost_ref, sens=sens)
    log(f"\nN={N}: frozen occupancy subset {msk.sum()} points, RMS psi_REF {rms(ref_):.3e}, "
        f"trade {trade.mean():.1%}, band {band.mean():.1%}")
    log(f"  reference execution-grid sensitivity, coupled paths ({args.n_paths}), w_REF(0,0,1) = {W_REF0:.5f}:")
    for Mg, mc, ci, dd, dci in sens:
        log(f"    M = {Mg:5d}: J_M(psi_REF) = {mc:.5f} +- {ci:.5f}   J_M - w_REF = {mc - W_REF0:+.5f}" +
            (f"   paired J_M - J_(M/2) = {dd:+.5f} +- {dci:.5f}" if np.isfinite(dd) else ""))
    log("    (J_M - w_REF carries the Monte Carlo noise of J_M; the paired differences between grids,"
        "\n     on the same coupled paths, are much more precise)")

# ---- per run ----
rows = []
for run in sorted(runs, key=lambda r: (r["loss"], r["N"], r["seed"])):
    N = run["N"]; P_ = perN[N]
    tag = f"{run['loss']}_N{N}_seed{run['seed']}"
    pol, critic, chk = rebuild(run)
    msk = P_["msk"]
    t_, p_, x_ = occ_t[msk], occ_phi[msk], occ_x[msk]
    ref_o = psiR_occ[msk]
    hat_o = policy_np(pol, t_, p_, x_)
    hat_c = policy_np(pol, cov_t, cov_phi, cov_x)
    e_o, e_c = rms(hat_o - ref_o), rms(hat_c - psiR_cov)
    lo_o, hi_o = interval(e_o, EPS[N] if N in EPS else EPS[144])
    lo_c, hi_c = interval(e_c, EPS["cov"])
    trade, band = P_["trade"], P_["band"]
    notrade = ~trade
    # own trajectories and paired gap on the same coupled paths
    hat_fn = lambda t, phi, x: policy_np(pol, np.full_like(phi, t), phi, x)
    cost_hat, (ot, ophi, ox, opsi) = rollout(hat_fn, P_["ZN"], N, record=True)
    own_ref = np.maximum(REF.psi(ot, ophi, ox), 0.0)
    e_own = rms(opsi - own_ref)
    gap = cost_hat - P_["cost_ref"]
    row = dict(tag=tag, loss=run["loss"], N=N, seed=run["seed"], rebuild_check=chk,
               l2_occ=e_o, l2_occ_lo=lo_o, l2_occ_hi=hi_o, eps_occ=EPS.get(N, float("nan")),
               rel_occ=float(np.sqrt(np.sum((hat_o - ref_o) ** 2) / np.sum(ref_o ** 2))),
               rms_ref_occ=rms(ref_o),
               l2_cov=e_c, l2_cov_lo=lo_c, l2_cov_hi=hi_c,
               l2_own=e_own, rms_ref_own=rms(own_ref), rms_hat_own=rms(opsi),
               l2_trade=rms((hat_o - ref_o)[trade]), l2_notrade=rms((hat_o - ref_o)[notrade]),
               l2_band=rms((hat_o - ref_o)[band]), l2_outside_band=rms((hat_o - ref_o)[~band]),
               false_trade=float(np.mean(hat_o[notrade] > DELTA_TRADE)) if notrade.any() else float("nan"),
               missed_trade=float(np.mean(hat_o[trade] <= DELTA_TRADE)) if trade.any() else float("nan"),
               mean_signed_occ=float(np.mean(hat_o - ref_o)),
               gap=float(gap.mean()), gap_ci95=float(1.96 * gap.std(ddof=1) / np.sqrt(gap.size)),
               J_hat=float(cost_hat.mean()), J_ref=float(P_["cost_ref"].mean()))
    if critic is not None:
        V, Vphi = critic_np(critic, t_, p_, x_)
        row.update(critic_value_l2=rms(V - wR_occ[msk]), critic_grad_l2=rms(Vphi - P_["wphi"]),
                   rms_w=rms(wR_occ[msk]), rms_wphi=rms(P_["wphi"]),
                   critic_w0=float(critic(torch.tensor([[0.0, 0.0, 1.0]])).item()), w_REF0=W_REF0)
    rows.append(row)
    log(f"\n{tag}  (rebuild check {chk:.1e})")
    log(f"  frozen occupancy: L2 {e_o:.3e}  in [{lo_o:.3e}, {hi_o:.3e}]  rel {row['rel_occ']:.3f}  "
        f"(eps_REF/e = {EPS.get(N, np.nan) / e_o:.1%})  mean signed {row['mean_signed_occ']:+.2e}")
    log(f"  coverage:         L2 {e_c:.3e}  in [{lo_c:.3e}, {hi_c:.3e}]")
    log(f"  own trajectories: L2 {e_own:.3e}  (RMS psi_REF there {row['rms_ref_own']:.3e}, "
        f"RMS psi_hat {row['rms_hat_own']:.3e}; no eps_REF on these points)")
    log(f"  regions: trade {row['l2_trade']:.2e}, no-trade {row['l2_notrade']:.2e}, band {row['l2_band']:.2e}, "
        f"outside band {row['l2_outside_band']:.2e};  false trades {row['false_trade']:.1%}, "
        f"missed {row['missed_trade']:.1%}")
    log(f"  paired gap J_N(psi_hat) - J_N(psi_REF) = {row['gap']:.4f} +- {row['gap_ci95']:.4f}  "
        f"(J_N(psi_hat) {row['J_hat']:.4f}, J_N(psi_REF) {row['J_ref']:.4f})")
    if critic is not None:
        log(f"  critic: value L2 {row['critic_value_l2']:.3e} (RMS w {row['rms_w']:.3e}), d/dphi L2 "
            f"{row['critic_grad_l2']:.3e} (RMS w_phi {row['rms_wphi']:.3e}), V(0,0,1) {row['critic_w0']:.4f} "
            f"vs w_REF {W_REF0:.4f}")

with open(os.path.join(args.out, "runs.json"), "w") as f:
    json.dump(dict(rows=rows, eps=EPS, sensitivity={N: v["sens"] for N, v in perN.items()}), f, indent=1,
              default=float)

# ---- seed aggregation: seed spread separately from Monte Carlo ----
log("\n" + "=" * 78 + "\nSeed means (+- seed standard deviation); Monte Carlo interval of the gap = mean "
    "of the per-run intervals\n" + "=" * 78)
tex = []
keys = [("l2_occ", "L2 occ"), ("rel_occ", "rel"), ("l2_own", "L2 own"), ("l2_cov", "L2 cov"),
        ("false_trade", "false"), ("missed_trade", "missed"), ("gap", "gap")]
for loss in args.losses:
    for N in sorted({r["N"] for r in rows if r["loss"] == loss}):
        R = [r for r in rows if r["loss"] == loss and r["N"] == N]
        def ms(k):
            v = np.array([r[k] for r in R], float)
            return v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan"))
        parts = []
        for k, lab in keys:
            m_, s_ = ms(k)
            parts.append(f"{lab} {m_:.3e}+-{s_:.1e}" if "l2" in k else
                         (f"{lab} {m_:.1%}" if k in ("false_trade", "missed_trade") else f"{lab} {m_:.4f}+-{s_:.4f}"))
        mc = np.mean([r["gap_ci95"] for r in R])
        lo = np.mean([r["l2_occ_lo"] for r in R]); hi = np.mean([r["l2_occ_hi"] for r in R])
        log(f"{loss} N={N} ({len(R)} seeds): " + ", ".join(parts) + f", gap MC +-{mc:.4f}")
        log(f"    L2 occ interval (seed mean of bounds): [{lo:.3e}, {hi:.3e}],  eps_REF {EPS.get(N, np.nan):.2e}")
        m_o, s_o = ms("l2_occ"); m_r, s_r = ms("rel_occ"); m_w, s_w = ms("l2_own"); m_c, s_c = ms("l2_cov")
        m_g, s_g = ms("gap")
        f_, _ = ms("false_trade"); mi, _ = ms("missed_trade")
        e = lambda v: f"${v / 10 ** np.floor(np.log10(v)):.2f}\\cdot10^{{{int(np.floor(np.log10(v)))}}}$" if v > 0 else "0"
        tex.append(f"{loss} & {N} & {len(R)} & {e(m_o)} & [{e(lo)}, {e(hi)}] & {m_r:.2f} & {e(m_w)} & {e(m_c)} & "
                   f"{100 * f_:.1f}\\% & {100 * mi:.1f}\\% & ${m_g:.4f}" + (f"\\pm{s_g:.4f}$ " if np.isfinite(s_g) else "$ ") +
                   f"($\\pm{mc:.4f}$) \\\\")

with open(os.path.join(args.out, "tables.tex"), "w") as f:
    f.write("% ZHL on Benchmark B, re-evaluated on the frozen test set against the new reference\n"
            "% loss & N & seeds & L2 occ & interval for ||psi_hat-psi*|| & rel & L2 own traj & L2 cov & "
            "false & missed & gap +- seed sd (+- MC)\n" + "\n".join(tex) + "\n")
log(f"\nwritten {args.out}/summary.txt, runs.json, tables.tex  (total {time.time() - t_start:.0f} s)")
