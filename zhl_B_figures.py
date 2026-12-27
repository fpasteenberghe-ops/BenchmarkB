"""
zhl_B_figures.py
================
Figures for ZHL (A2: VR critic + Hamiltonian policy iteration) on BENCHMARK B (sell only),
in the same style as compare_figures.py for Benchmark A, but for ZHL alone (no comparisons).
Errors are against the PDE reference policy psi_B. Uses only saved results (no retraining).

Figures (written to zhl_B_figures/):
  figB1_heatmaps_occ.png      |psi_hat - psi_B| (top) and signed error (bottom) over (t, X),
                              occupancy test set (states visited by psi_B), seeds pooled
  figB2_heatmaps_cov.png      the same on the coverage test set
  figB3_error_over_time.png   mean signed error and RMS error over t (occupancy), with the
                              RMS of psi_B as the scale (dashed)
  figB4_training.png          policy iteration: cost J(pi_k) of the deterministic policy on the
                              200 fixed validation paths, per seed, one panel per N; dashed:
                              J(psi_B) on the same paths

Base configuration: N = 144, VR critic, all finished seeds pooled (as for Benchmark A).
Run from the folder that contains sweep_results_zhl_pi_B/:   %run zhl_B_figures.py
"""
import os
import glob
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ============================================================================
# CONFIG
# ============================================================================
B_DIR = os.path.join("sweep_results_zhl_pi_B", "runs")
OUT_DIR = "zhl_B_figures"
BASE_N = 144
LOSS = "VR"
T_HORIZON = 144.0
# ============================================================================

# same colours and style as compare_figures.py
COL = "#1baf7a"                     # ZHL colour in the Benchmark-A figures
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f3a5a4", "#e34948", "#9b2423"])
SEQ.set_bad("#ffffff")
DIV.set_bad("#ffffff")
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2,
})
os.makedirs(OUT_DIR, exist_ok=True)
WHICH_NAME = {"occ": "occupancy", "cov": "coverage"}
BINS = {"occ": (24, 20), "cov": (12, 10)}        # same bins as compare_figures.py


def load_runs():
    out = []
    for fn in sorted(glob.glob(os.path.join(B_DIR, "*.json"))):
        with open(fn) as f:
            r = json.load(f)
        if r.get("critic_loss") != LOSS:
            continue
        out.append(dict(N=r["N"], seed=r["seed"], npz=fn[:-5] + ".npz",
                        outer=r.get("outer_iterations", []), best_k=r.get("best_k")))
    print(f"ZHL ({LOSS}) on Benchmark B: {len(out)} runs from {B_DIR}")
    return out


def pooled(runs, which):
    t, x, err, ps, n = [], [], [], [], 0
    for r in sorted([r for r in runs if r["N"] == BASE_N], key=lambda r: r["seed"]):
        if not os.path.exists(r["npz"]):
            continue
        d = np.load(r["npz"])
        if f"{which}_t" not in d.files:
            continue
        t.append(d[f"{which}_t"]); x.append(d[f"{which}_x"])
        err.append(d[f"{which}_psi_hat"] - d[f"{which}_psi_star"]); ps.append(d[f"{which}_psi_star"])
        n += 1
    if not t:
        return None
    return dict(t=np.concatenate(t), x=np.concatenate(x), err=np.concatenate(err),
                psi=np.concatenate(ps), n_seeds=n)


def _save(fig, name):
    p = os.path.join(OUT_DIR, name)
    try:
        fig.savefig(p, dpi=170, bbox_inches="tight")
    except OSError:          # Windows: file open in a viewer
        import time
        p = os.path.join(OUT_DIR, name.replace(".png", time.strftime("_%H%M%S.png")))
        fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {p}")


def _binned(t, x, v, t_edges, x_edges, min_count=3):
    s, _, _ = np.histogram2d(t, x, bins=[t_edges, x_edges], weights=v)
    c, _, _ = np.histogram2d(t, x, bins=[t_edges, x_edges])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c >= min_count, s / c, np.nan)


# ============================================================================
# Heatmaps: |error| (top) and signed error (bottom)
# ============================================================================
def fig_heatmaps(d, which):
    if d is None:
        print(f"no {which} test arrays found for N={BASE_N}")
        return
    nt, nx = BINS[which]
    t_edges = np.linspace(0, T_HORIZON, nt + 1)
    x_edges = np.linspace(np.percentile(d["x"], 1), np.percentile(d["x"], 99), nx + 1)
    absm = _binned(d["t"], d["x"], np.abs(d["err"]), t_edges, x_edges)
    sgn = _binned(d["t"], d["x"], d["err"], t_edges, x_edges)
    vmax_abs = np.nanpercentile(absm[np.isfinite(absm)], 99)
    vmax_sgn = np.nanpercentile(np.abs(sgn[np.isfinite(sgn)]), 99)

    fig, axes = plt.subplots(2, 1, figsize=(5.6, 7.4), sharex=True)
    im0 = axes[0].pcolormesh(t_edges, x_edges, absm.T, cmap=SEQ, vmin=0, vmax=vmax_abs, shading="flat")
    im1 = axes[1].pcolormesh(t_edges, x_edges, sgn.T, cmap=DIV, vmin=-vmax_sgn, vmax=vmax_sgn, shading="flat")
    for ax in axes:
        ax.grid(False)
        ax.set_ylabel("X (stylized wind)")
    axes[1].set_xlabel("t (hours)")
    ns = d["n_seeds"]
    axes[0].set_title(f"ZHL (VR), Benchmark B\n({ns} seed{'s' if ns > 1 else ''}, N={BASE_N})")
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.05, pad=0.03)
    cb0.set_label(r"mean $|\hat\psi-\psi_B|$", color=INK2)
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.05, pad=0.03)
    cb1.set_label(r"mean $\hat\psi-\psi_B$  (red: above $\psi_B$)", color=INK2)
    fig.suptitle(f"Policy error over (t, X) on the {WHICH_NAME[which]} test set", color=INK, y=1.0)
    _save(fig, f"figB{1 if which == 'occ' else 2}_heatmaps_{which}.png")


# ============================================================================
# Error over time
# ============================================================================
def fig_error_over_time(d):
    if d is None:
        return
    edges = np.linspace(0, T_HORIZON, 25)
    mid = 0.5 * (edges[1:] + edges[:-1])
    idx = np.clip(np.digitize(d["t"], edges) - 1, 0, len(mid) - 1)
    mean = np.array([d["err"][idx == k].mean() if np.any(idx == k) else np.nan for k in range(len(mid))])
    rms = np.array([np.sqrt(np.mean(d["err"][idx == k] ** 2)) if np.any(idx == k) else np.nan
                    for k in range(len(mid))])
    rms_ref = np.array([np.sqrt(np.mean(d["psi"][idx == k] ** 2)) if np.any(idx == k) else np.nan
                        for k in range(len(mid))])
    pos = lambda v: np.where(v > 0, v, np.nan)       # log axis: hide exact zeros
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(mid, mean, "-o", ms=3.5, color=COL, label="ZHL (VR)")
    ax[0].axhline(0, color=AXIS, lw=1)
    ax[0].set_title(r"mean signed error $\hat\psi-\psi_B$ (bias)")
    ax[1].plot(mid, pos(rms), "-o", ms=3.5, color=COL, label="ZHL (VR)")
    ax[1].plot(mid, pos(rms_ref), "--", color=INK, lw=1.4, label=r"RMS of $\psi_B$ (scale)")
    ax[1].set_yscale("log")
    ax[1].set_title(r"RMS error $|\hat\psi-\psi_B|$")
    for a in ax:
        a.set_xlabel("t (hours)")
        a.legend(fontsize=8.5)
    fig.suptitle(f"Policy error over time, occupancy test set, Benchmark B, N={BASE_N} "
                 f"({d['n_seeds']} seeds pooled)", color=INK)
    fig.tight_layout()
    _save(fig, "figB3_error_over_time.png")


# ============================================================================
# Policy-iteration curves (training)
# ============================================================================
def fig_training(runs):
    Ns = sorted({r["N"] for r in runs})
    if not Ns:
        return
    fig, axes = plt.subplots(1, len(Ns), figsize=(4.6 * len(Ns), 3.8), squeeze=False)
    shades = [1.0, 0.6, 0.35]
    for ax, N in zip(axes[0], Ns):
        rs = sorted([r for r in runs if r["N"] == N and r["outer"]], key=lambda r: r["seed"])
        j_ref = []
        for k_, r in enumerate(rs):
            c = np.array([o["cost_pi_k"] for o in r["outer"]], dtype=float)   # J(pi_0), ..., J(pi_{K-1})
            ax.plot(np.arange(len(c)), c, "-o", ms=4, color=COL, alpha=shades[k_ % 3], label=f"seed {r['seed']}")
            j_ref += [o["cost"] - o["gap"] for o in r["outer"]]              # J(psi_B) on the same paths
        if j_ref:
            ax.axhline(float(np.mean(j_ref)), color=INK, ls="--", lw=1.2, label=r"$J(\psi_B)$")
        ax.set_yscale("log")
        ax.set_xlabel("policy iteration k")
        ax.set_ylabel("cost (log)")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.set_title(f"N = {N}")
        ax.legend(fontsize=8)
    fig.suptitle(r"ZHL (VR) on Benchmark B: cost $J(\pi_k)$ of the deterministic policy on 200 fixed paths",
                 color=INK, y=1.03)
    fig.tight_layout()
    _save(fig, "figB4_training.png")


if __name__ == "__main__":
    runs = load_runs()
    d_occ, d_cov = pooled(runs, "occ"), pooled(runs, "cov")
    fig_heatmaps(d_occ, "occ")
    fig_heatmaps(d_cov, "cov")
    fig_error_over_time(d_occ)
    fig_training(runs)
