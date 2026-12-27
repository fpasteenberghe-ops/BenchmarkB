"""
gradient_norms.py
=================
Size of the reference gradient d/dphi w_REF (RMS and supremum) and of the critic's gradient
error d/dphi V - d/dphi w_REF, on the frozen occupancy points, split by time window and by
trading / no-trade region. Uses the per-point files of zhl_B_figures_frozen.py (no new runs).

Question: where is the critic's gradient error, and is it large where the reference gradient
itself is large (near T, where w_phiphi grows towards 2P)? The policy is
psi = (-V_phi / (kappa + dt [V_phiphi]^+))^+, so a gradient error e gives at most a policy
error e / kappa; the last column compares RMS(e)/kappa with the policy error on the same points.

    python -u gradient_norms.py                 (all VR runs)
    python -u gradient_norms.py --loss TD
Output: gradient_norms/summary.txt
"""
import os
import glob
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--points_dir", default=os.path.join("zhl_B_figures_frozen", "points"))
ap.add_argument("--loss", default="VR")
ap.add_argument("--out", default="gradient_norms")
ap.add_argument("--kappa", type=float, default=199.92)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "summary.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


rms = lambda v: float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")
sup = lambda v: float(np.max(np.abs(v))) if v.size else float("nan")

files = sorted(glob.glob(os.path.join(args.points_dir, f"{args.loss}_N*_seed*.npz")))
if not files:
    raise SystemExit(f"no per-point files for {args.loss} in {args.points_dir}")
log("columns: share of points | d/dphi w_REF: RMS, sup | critic gradient error: RMS, sup, share of "
    "the squared error | RMS(error)/kappa vs policy error RMS(psi_hat - psi_REF)\n")
for fn in files:
    d = np.load(fn)
    t, wphi, Vphi = d["occ_t"], d["wphi_ref_occ"], d["Vphi_occ"]
    psi_r, psi_h = d["psi_ref_occ"], d["psi_hat_occ"]
    e = Vphi - wphi
    tot = np.sum(e ** 2)
    trade = psi_r > 1e-4
    subsets = [("all", np.ones_like(t, bool)),
               ("t < 24 h", t < 24), ("24 <= t < 120 h", (t >= 24) & (t < 120)),
               ("120 <= t < 140 h", (t >= 120) & (t < 140)), ("t >= 140 h (last 4 h)", t >= 140),
               ("trading", trade), ("no-trade", ~trade)]
    log(f"{os.path.basename(fn)[:-4]}  ({t.size} points)")
    for name, m in subsets:
        log(f"  {name:22s} {m.mean():6.1%} | w_phi RMS {rms(wphi[m]):8.3f} sup {sup(wphi[m]):8.3f} | "
            f"error RMS {rms(e[m]):7.3f} sup {sup(e[m]):8.3f} share {np.sum(e[m] ** 2) / tot:6.1%} | "
            f"RMS err/kappa {rms(e[m]) / args.kappa:.2e} vs policy err {rms(psi_h[m] - psi_r[m]):.2e}")
    log("")
log(f"written {args.out}/summary.txt")
