"""
day1_initial_critic_slope.py
============================
Exhibit 1 for the meeting: on the FIRST DAY (X frozen, t < 24 h), compare the inventory slope
d/dphi V of the INITIAL critic (policy iteration k = 0, which evaluates pi_0 = 0, "never sell")
with the slope of the value of that no-trade policy, which is known in closed form:

    V^{pi_0}(t, phi, x) = phi * mu * (T - t) + P * [ (phi - m1(t, x))^2 + m2 - m1^2 ],
    d/dphi V^{pi_0}     = mu * (T - t) + 2 P (phi - m1(t, x)),      d2/dphi2 V^{pi_0} = 2 P,

with m1(t, x) = E[f_prod(X_T) | X_t = x] = Model.g_forecast(t, x) (the terminal jump included).
Under pi_0 nothing is traded, so phi stays constant and the running cost is exactly
phi * mu * (T - t), also on the N-grid. (Checked against Monte Carlo: -33.19 +- 0.17 vs -33.13 at
t = 0, phi = 0, x = 1.)

Panel (a): slope of the k = 0 critic (one line per seed) against the known slope.
Panel (b): the first improved policy pi_1(t) that ZHL's update makes from that critic at t + dt,
           (-V_phi / (kappa + dt [V_phiphi]^+))^+, against the same update applied to the known
           V^{pi_0} (for a quadratic V^{pi_0} this is the exact one-step minimiser), and psi_REF.
Reading it:
  * critic slope far from the known slope        -> investigate critic fitting;
  * slope right, but pi_1 far from psi_REF        -> the first improvement step itself (the
                                                     scale of the update) is the issue;
  * slope right and pi_1 reasonable               -> look at later policy iterations.

Run (from the folder with your ZHL B runs):
    python -u day1_initial_critic_slope.py --N 144 --seeds 0 1 2
    python -u day1_initial_critic_slope.py --demo      (tests the plot with a stand-in critic)

The k = 0 critic is not saved by the sweep (train() overwrites its checkpoint every iteration),
so first recreate it with   python -u make_initial_critics.py --N 144 --seeds 0 1 2
(one outer iteration per seed; it checks that it reproduces the original run).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

from benchmark_B_reference import Model, HJBSolver2D

M = Model()
DAY1_TIMES = (0.0, 12.0, 23.0)          # hours; X is frozen for t <= T - tau* = 24 h
X_DAY1 = 1.0                            # all paths sit at X = 1 on the first day
PHI = np.linspace(-0.3, 0.6, 181)
REF_PATH = "benchmarkB_reference_REF.npz"


# ---------------------------------------------------------------------------------------------
# closed form for the no-trade policy pi_0 = 0
# ---------------------------------------------------------------------------------------------
def known_slope(t, phi, x=X_DAY1):
    return M.mu * (M.T - t) + 2.0 * M.P * (np.asarray(phi) - M.g_forecast(t, x))


def known_curvature(t, phi, x=X_DAY1):
    return np.full_like(np.asarray(phi, float), 2.0 * M.P)


def stabilised_update(vphi, vphiphi, dt):
    """ZHL's policy-improvement rule on Benchmark B."""
    return np.maximum(-vphi / (M.kappa + dt * np.maximum(vphiphi, 0.0)), 0.0)


# ---------------------------------------------------------------------------------------------
# critic: TO FILL IN
# ---------------------------------------------------------------------------------------------
def load_initial_critic(N, seed, folder="initial_critics", loss="VR"):
    """The k = 0 critic recreated by make_initial_critics.py, as V(t, phi, x) -> array.
    V.grads(t, phi, x) returns (d/dphi V, d2/dphi2 V) by autograd, as in HamiltonianPolicy."""
    import torch
    import zhl_pi_agent as za
    path = os.path.join(folder, f"{loss}_N{N}_seed{seed}_k0.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run  python -u make_initial_critics.py --N {N}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = za.MLP(ck["hidden"], ck["layers"], ck["value_scale"])
    net.load_state_dict(ck["critic"]); net.eval()

    def S_of(t, phi, x):
        return torch.as_tensor(np.stack(np.broadcast_arrays(t, phi, x), -1), dtype=torch.float32)

    def V(t, phi, x):
        with torch.no_grad():
            return net(S_of(t, phi, x)).numpy().astype(float)

    def grads(t, phi, x):
        S = S_of(t, phi, x).requires_grad_(True)
        g = torch.autograd.grad(net(S).sum(), S, create_graph=True)[0][..., 1]
        gg = torch.autograd.grad(g.sum(), S)[0][..., 1]
        return g.detach().numpy().astype(float), gg.numpy().astype(float)

    V.grads = grads
    return V


def demo_critic(N, seed):
    """Stand-in for testing the plot: the known V^{pi_0} with a seed-dependent error."""
    rng = np.random.default_rng(seed)
    a, b = 1.0 + 0.15 * rng.standard_normal(), 2.0 * rng.standard_normal()

    def V(t, phi, x):
        phi = np.asarray(phi, float)
        m1 = M.g_forecast(t, x)
        return a * (phi * M.mu * (M.T - t) + M.P * (phi - m1) ** 2) + b * phi
    return V


def slope_and_curvature(V, t, phi, x=X_DAY1, h=1e-3):
    """Autograd if the critic provides it, otherwise central differences."""
    t = np.full_like(phi, t); x = np.full_like(phi, x)
    if hasattr(V, "grads"):
        return V.grads(t, phi, x)
    vp, v0, vm = V(t, phi + h, x), V(t, phi, x), V(t, phi - h, x)
    return (vp - vm) / (2 * h), (vp - 2 * v0 + vm) / h ** 2


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=144)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default="fig_day1_initial_critic_slope")
    args = ap.parse_args()
    dt = M.T / args.N
    loader = demo_critic if args.demo else load_initial_critic

    ref = HJBSolver2D.load(REF_PATH) if os.path.exists(REF_PATH) else None
    if ref is None:
        print(f"note: {REF_PATH} not found, psi_REF is left out of panel (b)")

    critics = {s: loader(args.N, s) for s in args.seeds}
    fig, ax = plt.subplots(2, len(DAY1_TIMES), figsize=(4.2 * len(DAY1_TIMES), 7.2), sharex=True)
    colours = ["#1f6fb4", "#e3742f", "#2a9d5b", "#8e5bb5"]
    rows = []
    for j, t in enumerate(DAY1_TIMES):
        # panel (a) at t; panel (b) uses V at the NEXT time node t + dt, as ZHL's update does
        ks = known_slope(t, PHI)
        pi1_known = stabilised_update(known_slope(t + dt, PHI), known_curvature(t + dt, PHI), dt)
        ax[0, j].plot(PHI, ks, color="0.25", lw=2.2, label=r"known $\partial_\varphi V^{\pi_0}$")
        ax[1, j].plot(PHI, pi1_known, color="0.25", lw=2.2, label=r"update on known $V^{\pi_0}$")
        if ref is not None:
            ax[1, j].plot(PHI, ref.psi(np.full_like(PHI, t), PHI, np.full_like(PHI, X_DAY1)),
                          color="0.6", lw=2.2, ls="--", label=r"$\psi_{\rm REF}$")
        for i, (s, V) in enumerate(critics.items()):
            vphi, vphiphi = slope_and_curvature(V, t, PHI)
            vphi1, vphiphi1 = slope_and_curvature(V, t + dt, PHI)
            pi1 = stabilised_update(vphi1, vphiphi1, dt)
            c = colours[i % len(colours)]
            ax[0, j].plot(PHI, vphi, color=c, lw=1.2, label=f"critic $k=0$, seed {s}")
            ax[1, j].plot(PHI, pi1, color=c, lw=1.2, label=rf"$\pi_1$, seed {s}")
            i0 = np.argmin(np.abs(PHI))       # phi = 0, where the pi_0 paths are
            rows.append((t, s, vphi[i0], ks[i0], vphiphi[i0], pi1[i0], pi1_known[i0]))  # pi_1 uses t + dt
        ax[0, j].axhline(0, color="k", lw=0.6)
        ax[0, j].set_title(f"t = {t:g} h, x = {X_DAY1:g}")
        ax[1, j].set_xlabel(r"$\varphi$")
    ax[0, 0].set_ylabel(r"inventory slope $\partial_\varphi V$")
    ax[1, 0].set_ylabel(r"first improved policy $\pi_1$ [1/h]")
    ax[0, 0].legend(fontsize=8); ax[1, 0].legend(fontsize=8)
    fig.suptitle(f"First day, initial critic (k = 0) vs the known no-trade value, N = {args.N}"
                 + ("  [DEMO critic]" if args.demo else ""))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=150)
    print(f"wrote {args.out}.png/.pdf")

    print("\nat phi = 0 (the pi_0 paths):")
    print("  t[h] seed   critic V_phi   known V_phi   critic V_phiphi (known 2P = 200)   pi_1 critic   pi_1 known")
    for t, s, a, b, c, d, e in rows:
        print(f"  {t:4g} {s:4d}   {a:12.3f}   {b:11.3f}   {c:14.1f}                    {d:11.3e}   {e:10.3e}")


if __name__ == "__main__":
    main()
