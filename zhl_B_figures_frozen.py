"""
zhl_B_figures_frozen.py
=======================
Remakes the Section 3 figures for ZHL on Benchmark B (Figures 5-8 in the thesis) on the FROZEN
test set against the new reference REF, as asked in the feedback of 29 Oct 2026:
  - Figures 5-7 from per-point errors on the frozen test set (same points and same reference
    as Table 1 / reevaluation_B/summary.txt), instead of the old per-run evaluation arrays;
  - empty heatmap bins (fewer than --min_count test points) in grey, so they can no longer be
    confused with bins of almost zero error;
  - Figure 8 as J(pi_k) - J(psi_B) on a linear, zoomed axis instead of J(pi_k) on a log axis.

No retraining. Step 1 rebuilds every run's policy and critic from its saved weights (exactly as
reevaluate_zhl_B.py does, with the same rebuild check) and SAVES THE PER-POINT ARRAYS in
<out>/points/<tag>.npz. Step 2 makes the figures from those files. With --plot_only only
step 2 runs (a few seconds), e.g. after changing the layout.

Figures (in <out>/, as .png and .pdf):
  figB1_heatmaps_occ   mean |psi_hat - psi_REF| (top) and mean signed error (bottom) over (t, X),
                       frozen occupancy subset of N (default 144), seeds pooled, 24 x 20 bins
  figB2_heatmaps_cov   the same on the coverage set, 12 x 10 bins
  figB3_error_over_time  signed mean error and RMS error per time on the occupancy subset of N,
                       seed mean with the seed range shaded; dashed: RMS psi_REF (the error of
                       not trading at all)
  figB4_training       J(pi_k) - J(psi_B) per policy iteration, per seed, one panel per N,
                       with the 95% interval from the training-time validation (200 paths),
                       zoomed from iteration --zoom_from on; the returned iterate is a star

Per-point file contents (one per run):
  occ_idx, occ_t, occ_phi, occ_x      the frozen occupancy points of the run's N
  psi_ref_occ, psi_hat_occ            reference and learned policy there
  w_ref_occ, wphi_ref_occ             reference value and d/dphi (central difference, as in
                                      reevaluate_zhl_B.py)
  V_occ, Vphi_occ                     value and d/dphi (autograd) of the network the returned
                                      policy is built from (policy_net, the critic of pi_{k*-1})
  cov_t, cov_phi, cov_x, psi_ref_cov, psi_hat_cov    coverage set
  meta: tag, loss, N, seed, rebuild_check
These are also the inputs for the gradient diagnostic (critic d/dphi near the no-trade boundary).

Run (Anaconda Prompt, sac_env, in the folder where you ran reevaluate_zhl_B.py):
    python -u zhl_B_figures_frozen.py
    python -u zhl_B_figures_frozen.py --test_file "...\\testsets_AB.npz" --study_dir "...\\convergence_study"
    python -u zhl_B_figures_frozen.py --plot_only          (figures only, from saved points)
Figure 8 reads the training history from --summary_json (default
sweep_results_zhl_pi_B/summary.json) or, if that file is missing, from the run .json files.
"""
import os
import sys
import json
import glob
import time
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ap = argparse.ArgumentParser()
ap.add_argument("--runs_dir", default=os.path.join("sweep_results_zhl_pi_B", "runs"))
ap.add_argument("--summary_json", default=os.path.join("sweep_results_zhl_pi_B", "summary.json"))
ap.add_argument("--test_file", default="testsets_AB.npz")
ap.add_argument("--study_dir", default="convergence_study")
ap.add_argument("--out", default="zhl_B_figures_frozen")
ap.add_argument("--losses", nargs="*", default=["VR", "TD"], help="runs to rebuild in step 1")
ap.add_argument("--loss", default="VR", help="critic loss shown in the figures")
ap.add_argument("--N", type=int, default=144, help="N for Figures 5-7 (base configuration)")
ap.add_argument("--min_count", type=int, default=3, help="bins with fewer test points are grey")
ap.add_argument("--zoom_from", type=int, default=4, help="first policy iteration shown in Fig. 8")
ap.add_argument("--plot_only", action="store_true")
args = ap.parse_args()

T_H = 144.0                                  # horizon in hours
DELTA_TRADE = 1e-4
POINTS = os.path.join(args.out, "points")
os.makedirs(POINTS, exist_ok=True)

C_ZHL = ["#1b7837", "#5aae61", "#a6dba0"]   # ZHL green, one shade per seed
C_REF = "0.25"
GREY = "#c8c8c8"


def log(*a):
    print(" ".join(str(x) for x in a), flush=True)


def rms(v):
    v = np.asarray(v)
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


# ============================================================================
# step 1: rebuild the runs and save the per-point arrays
# ============================================================================
def compute():
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import zhl_pi_agent as za
    from benchmark_B_reference import Model, HJBSolver2D

    M = Model()
    T, KAPPA = M.T, M.kappa
    lref_path = os.path.join(args.study_dir, "levels", "B_REF.npz")
    for p in (args.test_file, lref_path):
        if not os.path.exists(p):
            sys.exit(f"missing {p}")
    TS = np.load(args.test_file)
    LREF = np.load(lref_path)
    occ_t, occ_phi, occ_x = TS["occB_t"], TS["occB_phi"], TS["occB_x"]
    cov_t, cov_phi, cov_x = TS["cov_t"], TS["cov_phi"], TS["cov_x"]
    psiR_occ, wR_occ, psiR_cov = LREF["occ_psi"], LREF["occ_w"], LREF["cov_psi"]

    ref_path = os.path.join(args.study_dir, "benchmarkB_reference_REF.npz")
    REF = None
    if os.path.exists(ref_path):
        log("loading the reference with snapshots (for d/dphi w_REF) ...")
        REF = HJBSolver2D.load(ref_path, M)
    else:
        log(f"  {ref_path} not found: wphi_ref_occ is saved as NaN (figures are not affected)")

    def subset(N):
        k = occ_t / (T / N)
        return np.abs(k - np.round(k)) < 1e-6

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
            out.append(dict(weights=w, npz=fn[:-5] + ".npz", loss=r["critic_loss"],
                            N=int(r["N"]), seed=int(r["seed"])))
        return out

    def rebuild(run):
        """same as reevaluate_zhl_B.py: policy and critic from the weights, checked against
        the psi_hat values the sweep saved"""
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
            err = float(np.max(np.abs(pol(check[0]).numpy() - check[1]))) if check else 0.0
            if best is None or err < best[0]:
                best = (err, pol, scale)
            if check is None:
                break
        if check is not None and best[0] > 1e-5:
            log(f"  WARNING {os.path.basename(run['weights'])}: rebuilt policy differs from the "
                f"saved psi_hat by {best[0]:.1e}")
        # The critic must be the network the returned policy is built from (policy_net = the
        # critic trained on pi_{k*-1}); ck["critic"] is the LAST critic of the run, which is a
        # different network unless the returned iterate is the last one (best_k = 10).
        critic = za.MLP(hidden, layers, best[2])
        critic.load_state_dict(sd)
        return best[1], critic, best[0]

    def policy_np(pol, t, phi, x, batch=20000):
        out = np.empty(len(phi))
        t = np.broadcast_to(np.asarray(t, float), np.shape(phi))
        for i in range(0, len(phi), batch):
            S = torch.tensor(np.stack([t[i:i + batch], phi[i:i + batch], x[i:i + batch]], 1),
                             dtype=torch.float32)
            out[i:i + batch] = pol(S).numpy()
        return out

    def critic_np(critic, t, phi, x, batch=20000):
        V = np.empty(len(phi)); G = np.empty(len(phi))
        for i in range(0, len(phi), batch):
            S = torch.tensor(np.stack([t[i:i + batch], phi[i:i + batch], x[i:i + batch]], 1),
                             dtype=torch.float32, requires_grad=True)
            v = critic(S)
            g = torch.autograd.grad(v.sum(), S)[0][:, 1]
            V[i:i + batch] = v.detach().numpy().ravel(); G[i:i + batch] = g.numpy()
        return V, G

    runs = load_runs()
    log(f"{len(runs)} runs found in {args.runs_dir}")
    if not runs:
        sys.exit("no runs with weights found")
    wphi_cache = {}
    for run in sorted(runs, key=lambda r: (r["loss"], r["N"], r["seed"])):
        N = run["N"]
        tag = f"{run['loss']}_N{N}_seed{run['seed']}"
        pol, critic, chk = rebuild(run)
        msk = subset(N)
        idx = np.flatnonzero(msk)
        t_, p_, x_ = occ_t[msk], occ_phi[msk], occ_x[msk]
        if N not in wphi_cache:
            if REF is not None:
                wphi_cache[N] = (REF.value(t_, p_ + REF.dphi, x_)
                                 - REF.value(t_, p_ - REF.dphi, x_)) / (2 * REF.dphi)
            else:
                wphi_cache[N] = np.full(len(idx), np.nan)
        hat_o = policy_np(pol, t_, p_, x_)
        hat_c = policy_np(pol, cov_t, cov_phi, cov_x)
        if critic is not None:
            V, Vphi = critic_np(critic, t_, p_, x_)
        else:
            V = Vphi = np.full(len(idx), np.nan)
        np.savez_compressed(
            os.path.join(POINTS, tag + ".npz"),
            tag=tag, loss=run["loss"], N=N, seed=run["seed"], rebuild_check=chk,
            occ_idx=idx, occ_t=t_, occ_phi=p_, occ_x=x_,
            psi_ref_occ=psiR_occ[msk], psi_hat_occ=hat_o,
            w_ref_occ=wR_occ[msk], wphi_ref_occ=wphi_cache[N], V_occ=V, Vphi_occ=Vphi,
            cov_t=cov_t, cov_phi=cov_phi, cov_x=cov_x, psi_ref_cov=psiR_cov, psi_hat_cov=hat_c)
        # same numbers as reevaluation_B/summary.txt, as a check that the points are right
        log(f"  {tag}: L2 occ {rms(hat_o - psiR_occ[msk]):.3e}, L2 cov {rms(hat_c - psiR_cov):.3e}, "
            f"rebuild check {chk:.1e}  -> points/{tag}.npz")


# ============================================================================
# step 2: figures
# ============================================================================
def load_points(loss, N):
    out = []
    for fn in sorted(glob.glob(os.path.join(POINTS, f"{loss}_N{N}_seed*.npz"))):
        d = np.load(fn)
        out.append({k: d[k] for k in d.files})
    return out


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {args.out}/{name}.png/.pdf")


def binned_means(t, x, vals, tb, xb):
    """per-bin count of test points, and the per-bin mean of each array in vals averaged over
    the arrays (= pooled over seeds, since every seed is evaluated on the same points)"""
    cnt = np.histogram2d(t, x, bins=[tb, xb])[0]
    means = [np.histogram2d(t, x, bins=[tb, xb], weights=v)[0] / np.maximum(cnt, 1) for v in vals]
    return cnt, np.mean(means, axis=0)


def fig_heatmaps(kind):
    P = load_points(args.loss, args.N)
    if not P:
        log(f"  no points for {args.loss}, N={args.N}: figure {kind} skipped")
        return
    if kind == "occ":
        t, x = P[0]["occ_t"], P[0]["occ_x"]
        err = [p["psi_hat_occ"] - p["psi_ref_occ"] for p in P]
        lo, hi = np.quantile(x, [0.001, 0.999])        # drop the 0.2% outermost X values
        tb, xb, name, what = np.linspace(0, T_H, 25), np.linspace(lo, hi, 21), "figB1_heatmaps_occ", "occupancy"
    else:
        t, x = P[0]["cov_t"], P[0]["cov_x"]
        err = [p["psi_hat_cov"] - p["psi_ref_cov"] for p in P]
        tb, xb, name, what = (np.linspace(0, T_H, 13), np.linspace(x.min(), x.max() + 1e-12, 11),
                              "figB2_heatmaps_cov", "coverage")
    keep = (x >= xb[0]) & (x <= xb[-1])
    t, x, err = t[keep], x[keep], [e[keep] for e in err]
    cnt, mabs = binned_means(t, x, [np.abs(e) for e in err], tb, xb)
    _, msgn = binned_means(t, x, err, tb, xb)
    empty = cnt < args.min_count
    mabs, msgn = np.ma.masked_where(empty, mabs), np.ma.masked_where(empty, msgn)

    fig, ax = plt.subplots(2, 1, figsize=(7.2, 7.4), sharex=True)
    cm_abs = plt.get_cmap("Reds").copy(); cm_abs.set_bad(GREY)
    cm_sgn = plt.get_cmap("RdBu_r").copy(); cm_sgn.set_bad(GREY)
    vmax = float(np.percentile(mabs.compressed(), 99)) if mabs.count() else 1.0
    im0 = ax[0].pcolormesh(tb / 24, xb, mabs.T, cmap=cm_abs, vmin=0, vmax=vmax, shading="flat")
    plt.colorbar(im0, ax=ax[0], extend="max").set_label(r"mean $|\hat\psi-\psi_{\rm REF}|$  [1/h]")
    v = float(np.percentile(np.abs(msgn.compressed()), 99)) if msgn.count() else 1.0
    im1 = ax[1].pcolormesh(tb / 24, xb, msgn.T, cmap=cm_sgn, vmin=-v, vmax=v, shading="flat")
    plt.colorbar(im1, ax=ax[1], extend="both").set_label(
        r"mean $\hat\psi-\psi_{\rm REF}$  [1/h]  (blue: sells too little)")
    for a in ax:
        a.set_ylabel("X"); a.set_facecolor(GREY)
    ax[1].set_xlabel("t (days)")
    ax[0].set_title(f"ZHL ({args.loss}), N = {args.N}, {what} set, {len(P)} seeds pooled")
    ax[1].legend(handles=[Patch(facecolor=GREY, edgecolor="0.5",
                                label=f"fewer than {args.min_count} test points")],
                 loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    save(fig, name)
    log(f"    {what}: {int((~empty).sum())} of {empty.size} bins shown, "
        f"{int(cnt[~empty].sum())} points per seed in shown bins")


def fig_error_over_time():
    P = load_points(args.loss, args.N)
    if not P:
        log(f"  no points for {args.loss}, N={args.N}: figure B3 skipped")
        return
    t = P[0]["occ_t"]
    ts, inv = np.unique(np.round(t, 9), return_inverse=True)
    cnt = np.bincount(inv)
    def per_t(v):
        return np.bincount(inv, weights=v) / cnt
    bias = np.array([per_t(p["psi_hat_occ"] - p["psi_ref_occ"]) for p in P])
    rmse = np.sqrt(np.array([per_t((p["psi_hat_occ"] - p["psi_ref_occ"]) ** 2) for p in P]))
    rref = np.sqrt(per_t(P[0]["psi_ref_occ"] ** 2))

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
    for a, Y, lab in ((ax[0], bias, r"mean $\hat\psi-\psi_{\rm REF}$  [1/h]"),
                      (ax[1], rmse, r"RMS $\hat\psi-\psi_{\rm REF}$  [1/h]")):
        a.fill_between(ts / 24, Y.min(0), Y.max(0), color=C_ZHL[1], alpha=0.3, lw=0,
                       label="range over seeds")
        a.plot(ts / 24, Y.mean(0), color=C_ZHL[0], lw=2, label=f"ZHL ({args.loss}), seed mean")
        a.set_xlabel("t (days)"); a.set_ylabel(lab)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[1].plot(ts / 24, rref, color=C_REF, ls="--", lw=1.5,
               label=r"RMS $\psi_{\rm REF}$ (error of not trading)")
    ax[1].set_ylim(bottom=0)
    ax[0].set_title("bias (negative: sells too little)")
    ax[1].set_title("RMS error")
    for a in ax:
        a.legend(fontsize=8, frameon=False)
    fig.suptitle(f"ZHL ({args.loss}) on Benchmark B, N = {args.N}, frozen occupancy set "
                 f"({cnt[0]} points per time, {len(P)} seeds)", fontsize=10)
    fig.tight_layout()
    save(fig, "figB3_error_over_time")


def load_history():
    """training history (outer_iterations) per run: from summary.json or the run .json files"""
    if os.path.exists(args.summary_json):
        with open(args.summary_json) as f:
            R = json.load(f)
        src = args.summary_json
    else:
        R = []
        for fn in sorted(glob.glob(os.path.join(args.runs_dir, "*.json"))):
            with open(fn) as f:
                R.append(json.load(f))
        src = args.runs_dir
    R = [r for r in R if r.get("outer_iterations") and r.get("critic_loss") == args.loss]
    log(f"  training history of {len(R)} {args.loss} runs from {src}")
    return R


def fig_training():
    R = load_history()
    if not R:
        log("  no training history found: figure B4 skipped")
        return
    Ns = sorted({int(r["N"]) for r in R})
    fig, ax = plt.subplots(1, len(Ns), figsize=(4.3 * len(Ns), 3.8), sharey=True, squeeze=False)
    ax = ax[0]
    for a, N in zip(ax, Ns):
        RN = sorted([r for r in R if int(r["N"]) == N], key=lambda r: r["seed"])
        off_lo, off_hi = np.inf, -np.inf
        for i, r in enumerate(RN):
            it = r["outer_iterations"]
            k = np.array([o["k"] + 1 for o in it])           # row k evaluates pi_{k+1}
            g = np.array([o["gap"] for o in it])
            ci = np.array([o.get("gap_ci95", np.nan) for o in it])
            shown = k >= args.zoom_from
            if (~shown).any():
                off_lo, off_hi = min(off_lo, g[~shown].min()), max(off_hi, g[~shown].max())
            dx = (i - (len(RN) - 1) / 2) * 0.12
            c = C_ZHL[i % len(C_ZHL)]
            a.errorbar(k[shown] + dx, g[shown], yerr=ci[shown], color=c, marker="o", ms=4, lw=1.2,
                       capsize=2, label=f"seed {r['seed']}")
            b = int(r.get("best_k", -1))
            if b in set(k[shown]):
                a.plot(b + dx, g[k == b][0], marker="*", ms=13, color=c, mec="k", mew=0.6, ls="none")
        a.axhline(0, color=C_REF, ls="--", lw=1)
        a.set_xlabel("policy iteration k")
        a.set_title(f"N = {N}")
        a.set_xticks(range(args.zoom_from, max(o["k"] + 1 for o in RN[0]["outer_iterations"]) + 1))
        if np.isfinite(off_lo):
            a.text(0.98, 0.97, f"k < {args.zoom_from}: {off_lo:.2f}–{off_hi:.2f} (off scale)",
                   transform=a.transAxes, ha="right", va="top", fontsize=7.5, color="0.3")
    ax[0].set_ylabel(r"$J(\pi_k)-J(\psi_{\rm REF})$")
    ax[0].plot([], [], marker="*", ms=11, color="w", mec="k", ls="none", label="returned iterate")
    ax[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(f"ZHL ({args.loss}) policy iteration on Benchmark B: cost above the reference "
                 "(200 validation paths, 95% intervals)", fontsize=10)
    fig.tight_layout()
    save(fig, "figB4_training")


if __name__ == "__main__":
    t0 = time.time()
    if not args.plot_only:
        compute()
    log("figures:")
    fig_heatmaps("occ")
    fig_heatmaps("cov")
    fig_error_over_time()
    fig_training()
    log(f"done ({time.time() - t0:.0f} s)")
