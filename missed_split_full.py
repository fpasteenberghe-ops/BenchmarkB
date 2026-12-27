"""
missed_split_full.py
====================
Exhibit 2 for the meeting (feedback 3 Dec 2026, pp. 1 and 5), on the FROZEN occupancy panel of
Tables 8 and 11 (the same points, the same returned policies, the same reference as
reevaluate_zhl_B.py). No training, no rollouts: about a minute.

Per run (VR, N = 72, 144, 288, seeds 0-2), on the trade states (psi_REF > threshold):
  * missed sales split into
        (i)   non-selling numerator: -d_phi V <= 0, so psi_hat = 0 exactly
        (ii)  positive sale below the threshold: 0 < psi_hat <= threshold
    and (iii) material sales: psi_hat > threshold (of which: how many sell less than psi_REF)
    for the thresholds 1e-5, 1e-4, 5e-4
  * lost sales volume: sum over trade states of (psi_REF - psi_hat)^+, as a share of the
    reference volume sum psi_REF, per group
  * share of the squared rate error per group
  * numerator -d_phi V and denominator kappa + dt [d_phiphi V]^+ of the implemented update (at
    t + dt, as in HamiltonianPolicy), the unclipped and the clipped rate, for the missed states
  * slope error of the policy network d_phi V against d_phi w_REF, per region (trade / no-trade),
    raw and normalised by kappa * RMS(psi_REF | trade)
The policy network is the critic the returned policy is built from; it evaluates the previous
iterate, not w_B, so its slope error is the left-hand side p_theta - p_ref of the decomposition
on p. 6 of the feedback.

Run (Anaconda Prompt, sac_env, folder 'Benchmark B reference solver'):
    python -u missed_split_full.py
Outputs in missed_split/: summary.txt, per_run.json, table.tex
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
ap.add_argument("--runs_dir", default=os.path.join("sweep_results_zhl_pi_B", "runs"))
ap.add_argument("--test_file", default="testsets_AB.npz")
ap.add_argument("--study_dir", default="convergence_study")
ap.add_argument("--out", default="missed_split")
ap.add_argument("--loss", default="VR")
ap.add_argument("--thresholds", type=float, nargs="+", default=[1e-5, 1e-4, 5e-4])
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "summary.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def rms(v):
    v = np.asarray(v)
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


M = Model()
T, KAPPA = M.T, M.kappa
MAIN_TH = 1e-4
TS = np.load(args.test_file)
LREF = np.load(os.path.join(args.study_dir, "levels", "B_REF.npz"))
REF = HJBSolver2D.load(os.path.join(args.study_dir, "benchmarkB_reference_REF.npz"), M)
occ_t, occ_phi, occ_x = TS["occB_t"], TS["occB_phi"], TS["occB_x"]
psiR_occ = LREF["occ_psi"]


def subset(N):
    k = occ_t / (T / N)
    return np.abs(k - np.round(k)) < 1e-6


# ---- the returned policy network of a run (as rebuild() in reevaluate_zhl_B.py) ----------
def load_policy_net(weights, npz):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    sd = ck["policy_net"] if ck.get("policy_net") is not None else ck["critic"]
    layers = sum(1 for k in sd if k.endswith(".weight")) - 1
    hidden = sd["net.0.weight"].shape[0]
    dt = T / ck["N"]
    check = None
    if os.path.exists(npz):
        d = np.load(npz)
        if "cov_psi_hat" in d.files:
            check = (torch.tensor(np.stack([d["cov_t"], d["cov_phi"], d["cov_x"]], 1), dtype=torch.float32),
                     d["cov_psi_hat"])
    best = None
    for scale in (10.0, 1.0):
        net = za.MLP(hidden, layers, scale)
        net.load_state_dict(sd)
        net.eval()
        pol = za.HamiltonianPolicy(net, KAPPA, dt, T, ck.get("improvement", "discrete"), constraint="sell")
        err = float(np.max(np.abs(pol(check[0]).numpy() - check[1]))) if check else 0.0
        if best is None or err < best[0]:
            best = (err, net, pol)
        if check is None:
            break
    return best[1], best[2], dt, best[0]


def derivs(net, t, phi, x):
    """d_phi V and d_phiphi V by autograd at the given states."""
    S = torch.tensor(np.stack([t, phi, x], 1), dtype=torch.float32, requires_grad=True)
    g = torch.autograd.grad(net(S).sum(), S, create_graph=True)[0][:, 1]
    gg = torch.autograd.grad(g.sum(), S)[0][:, 1]
    return g.detach().numpy().astype(float), gg.detach().numpy().astype(float)


# ---- runs ----------------------------------------------------------------------------------
runs = []
for fn in sorted(glob.glob(os.path.join(args.runs_dir, "*.json"))):
    with open(fn) as f:
        r = json.load(f)
    if r.get("critic_loss") != args.loss:
        continue
    w = fn[:-5] + "_weights.pt"
    if os.path.exists(w):
        runs.append(dict(json=fn, weights=w, npz=fn[:-5] + ".npz", N=int(r["N"]), seed=int(r["seed"])))
runs.sort(key=lambda r: (r["N"], r["seed"]))
log(f"{len(runs)} {args.loss} runs found")

rows = []
for run in runs:
    N, seed = run["N"], run["seed"]
    net, pol, dt, chk = load_policy_net(run["weights"], run["npz"])
    msk = subset(N)
    t_, p_, x_ = occ_t[msk], occ_phi[msk], occ_x[msk]
    ref = psiR_occ[msk]
    S = torch.tensor(np.stack([t_, p_, x_], 1), dtype=torch.float32)
    hat = pol(S).numpy().astype(float)                           # implemented (clipped) rate
    # numerator and denominator of the implemented update, at t + dt (HamiltonianPolicy)
    t1 = np.minimum(t_ + dt, T)
    vp1, vpp1 = derivs(net, t1, p_, x_)
    num = -vp1
    den = KAPPA + dt * np.maximum(vpp1, 0.0)
    unclipped = num / den
    recheck = float(np.max(np.abs(np.maximum(unclipped, 0.0) - hat)))
    # slope of the policy network at t against the reference slope at t
    vp0, _ = derivs(net, t_, p_, x_)
    wphi = (REF.value(t_, p_ + REF.dphi, x_) - REF.value(t_, p_ - REF.dphi, x_)) / (2 * REF.dphi)

    row = dict(N=N, seed=seed, n_points=int(msk.sum()), rebuild_check=chk, update_recheck=recheck)
    vol_ref = None
    for th in args.thresholds:
        trade = ref > th
        zero = trade & (num <= 0.0)                              # (i)  non-selling numerator
        small = trade & (num > 0.0) & (hat <= th)                # (ii) positive sale below th
        material = trade & (hat > th)                            # (iii)
        vol_ref = ref[trade].sum()
        lost = np.maximum(ref - hat, 0.0)
        sq = (hat - ref) ** 2
        key = f"{th:g}"
        row[key] = dict(
            trade_share=float(trade.mean()),
            missed=float((zero | small).sum() / trade.sum()),
            zero=float(zero.sum() / trade.sum()), small=float(small.sum() / trade.sum()),
            material=float(material.sum() / trade.sum()),
            material_too_little=float((material & (hat < ref)).sum() / max(material.sum(), 1)),
            lost_volume_zero=float(lost[zero].sum() / vol_ref), lost_volume_small=float(lost[small].sum() / vol_ref),
            lost_volume_material=float(lost[material].sum() / vol_ref),
            sq_share_zero=float(sq[zero].sum() / sq[trade].sum()),
            sq_share_small=float(sq[small].sum() / sq[trade].sum()),
            sq_share_material=float(sq[material].sum() / sq[trade].sum()))
    # numerator / denominator on the missed states at the main threshold
    trade = ref > MAIN_TH
    missed = trade & (hat <= MAIN_TH)
    row["missed_states"] = dict(
        numerator_median=float(np.median(num[missed])) if missed.any() else float("nan"),
        numerator_q10_q90=[float(v) for v in np.quantile(num[missed], [0.1, 0.9])] if missed.any() else None,
        denominator_median=float(np.median(den[missed])) if missed.any() else float("nan"),
        denominator_over_kappa_max=float(np.max(den[missed]) / KAPPA) if missed.any() else float("nan"),
        unclipped_median=float(np.median(unclipped[missed])) if missed.any() else float("nan"),
        psi_ref_median=float(np.median(ref[missed])) if missed.any() else float("nan"),
        needed_numerator_median=float(np.median(KAPPA * ref[missed])) if missed.any() else float("nan"))
    # slope error per region, raw and normalised by kappa * RMS(psi_REF | trade)
    scale = KAPPA * rms(ref[trade])
    e = vp0 - wphi
    row["slope"] = dict(scale=scale,
                        raw_trade=rms(e[trade]), raw_notrade=rms(e[~trade]),
                        norm_trade=rms(e[trade]) / scale, norm_notrade=rms(e[~trade]) / scale,
                        signed_mean_trade=float(np.mean(e[trade])),
                        sq_share_notrade=float(np.sum(e[~trade] ** 2) / np.sum(e ** 2)))
    rows.append(row)

    r = row[f"{MAIN_TH:g}"]; ms = row["missed_states"]; sl = row["slope"]
    log(f"\nVR N={N} seed={seed}: {row['n_points']} points, rebuild check {chk:.1e}, "
        f"update recheck {recheck:.1e}")
    for th in args.thresholds:
        q = row[f"{th:g}"]
        log(f"  threshold {th:g}: missed {q['missed']:.1%} = (i) zero {q['zero']:.1%} + (ii) small "
            f"{q['small']:.1%};  (iii) material {q['material']:.1%} (sells too little in "
            f"{q['material_too_little']:.0%});  lost volume zero/small/material {q['lost_volume_zero']:.1%} / "
            f"{q['lost_volume_small']:.1%} / {q['lost_volume_material']:.1%};  squared error "
            f"{q['sq_share_zero']:.0%} / {q['sq_share_small']:.1%} / {q['sq_share_material']:.0%}")
    log(f"  missed states: numerator -V_phi median {ms['numerator_median']:.3f} "
        f"(10-90%: {ms['numerator_q10_q90']}), needed kappa*psi_REF median {ms['needed_numerator_median']:.3f}; "
        f"denominator median {ms['denominator_median']:.1f} (max/kappa {ms['denominator_over_kappa_max']:.2f})")
    log(f"  slope error vs d_phi w_REF: trade {sl['raw_trade']:.3f} ({sl['norm_trade']:.2f} x kappa RMS psi_REF), "
        f"no-trade {sl['raw_notrade']:.3f} ({sl['norm_notrade']:.2f} x); mean signed in trade "
        f"{sl['signed_mean_trade']:+.3f}; {sl['sq_share_notrade']:.0%} of the squared slope error is on no-trade states")

with open(os.path.join(args.out, "per_run.json"), "w") as f:
    json.dump(rows, f, indent=1, default=float)

# ---- seed means for the table (main threshold) and the threshold check ----------------------
log("\n" + "=" * 78 + "\nSeed means +- seed s.d.\n" + "=" * 78)
tex = []
for N in sorted({r["N"] for r in rows}):
    R = [r for r in rows if r["N"] == N]

    def ms_(f):
        v = np.array([f(r) for r in R], float)
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan"))

    q = lambda k, th=MAIN_TH: (lambda r: r[f"{th:g}"][k])
    cells = []
    for k in ("missed", "zero", "small", "lost_volume_zero", "lost_volume_material", "sq_share_zero",
              "sq_share_material"):
        m, s = ms_(q(k))
        cells.append(f"${100 * m:.1f} \\pm {100 * s:.1f}$")
    m_s, s_s = ms_(lambda r: r["slope"]["norm_trade"])
    m_n, s_n = ms_(lambda r: r["slope"]["norm_notrade"])
    cells += [f"${m_s:.2f} \\pm {s_s:.2f}$", f"${m_n:.2f} \\pm {s_n:.2f}$"]
    tex.append(f"{N} & " + " & ".join(cells) + " \\\\")
    log(f"N={N}: " + "  ".join(f"th {th:g}: zero {100 * ms_(q('zero', th))[0]:.1f}% small "
                                f"{100 * ms_(q('small', th))[0]:.1f}%" for th in args.thresholds))

with open(os.path.join(args.out, "table.tex"), "w") as f:
    f.write("% frozen occupancy panel, threshold 1e-4, seed means +- s.d. (all in % except the slope columns)\n"
            "% N & missed & (i) zero & (ii) small & lost vol. zero & lost vol. material & sq.err zero & "
            "sq.err material & slope err trade / (kappa RMS psi_REF|trade) & same, no-trade\n"
            + "\n".join(tex) + "\n")
log(f"\nwritten {args.out}/summary.txt, per_run.json, table.tex")
