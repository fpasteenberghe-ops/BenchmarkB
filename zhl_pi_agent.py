"""
A2 for Benchmark A: ZHL-inspired variance-reduced critic + analytical Hamiltonian
policy iteration (feedback of 6 September 2026, Sections 2-3; thesis Section 4).

There is NO actor network. The Tan-Tankov Hamiltonian min_psi {kappa/2 psi^2 + psi w_phi}
has the explicit minimizer psi = -w_phi / kappa, so policy improvement is a formula:

    pi_0 = 0
    for k = 0, 1, ..., K-1:
        policy evaluation : train w_xi (and G_zeta ~ d_x w) on the LOCAL loss for the
                            FIXED policy pi_k (critic_steps Adam steps)
        policy improvement: pi_{k+1} = Hamiltonian minimizer of the critic (autodiff of a
                            frozen copy). On the grid (default, "discrete"):
              pi_{k+1}(t_n,phi,x) = -d_phi w(t_{n+1},phi,x) / (kappa + dt d_phiphi w(t_{n+1},phi,x)),
                            the same structure as the discrete optimum psi^{*,N}; it becomes
                            -d_phi w / kappa as dt -> 0 ("continuous" option). The continuous
                            formula does not converge on a grid from pi_0 = 0 (see HamiltonianPolicy).
        stop when pi_{k+1} hardly differs from pi_k

Local critic loss (thesis eq. LVR / LTD), on the time grid t_n = n dt:
    start: n ~ uniform{0..N-1},  (phi, x) ~ nu^train_{t_n} = states visited by pi_k from
           (0, 0, X0) with phi perturbed by N(0, phi_noise^2)
    window of m = min(h0, N - n) steps simulated under pi_k:
    TD^VR = sum_j c_j - sum_j G_zeta(s_j)(X_{j+1} - X_j) + R - w_xi(s_n)
    TD    = the same without the G_zeta term
    R = w_xi(s_{n+m}) if n + m < N, and R = Gamma(phi_N, X_N) (realized terminal cost,
        after the simulated jump) if the window reaches T
    + eta * (w_xi(T, phi, X_{T-}) - Gamma(phi, X_T))^2  with X_T = X_{T-} e^{bZ - b^2/2}
      sampled: the minimizer is the terminal condition w(T-, .) = E_Z[Gamma] of the
      policy PDE (thesis Section 4.1).
    c_j = (phi_j mu_j + kappa/2 pi_j^2) dt;  X_{j+1} - X_j discretizes sigma X dW (and
    contains the jump on the last step).

Validation after every outer iteration, against the closed forms (Benchmark A):
    * critic: w_xi(0,0,X0) vs the Monte Carlo cost J(pi_k) of the policy it evaluates
    * policy: relative L2 error of pi_{k+1} vs psi* on states visited by psi*, and the
      paired cost gap J(pi_{k+1}) - J(psi*) on common paths
    * k = 0: pi_1 vs its closed form, the greedy improvement of pi_0 = 0:
      w^{pi_0} = phi sum_{j>=n} mu_j dt + P E[(f(X_N)-phi)^2], so ("discrete")
      pi_1(t_n,phi,x) = (2P(g_{n+1}(x) - phi) - sum_{j>=n+1} mu_j dt) / (kappa + 2P dt),
      with g_{n+1}(x) = E[f(X_N) | X_{n+1} = x] by Monte Carlo
    * policy iteration converges to the discrete optimum psi^{*,N}; the comparison with the
      continuous psi* therefore includes the (small) discretization error

Benchmark B (sell-only, psi >= 0): train(..., constraint="sell"). The Hamiltonian minimizer
is then clipped at zero, max(0, .), which is exact for the one-step problem (a convex quadratic
in psi, so the minimizer over psi >= 0 is the unconstrained one clipped at 0). There is no
closed form for B, so the Validator uses the PDE reference policy psi_B from
benchmark_B_reference.py (file benchmarkB_reference_wide.npz) wherever Benchmark A uses psi*.
constraint="none" (default) is Benchmark A, unchanged.

Deliverable 4, part 1 (feedback 29 Oct 2026): train(..., sampling="mixed") draws the start
states of the critic's training windows from a MIXTURE instead of only from the paths of pi_k:
    trajectory states of pi_k (phi perturbed, as before)       share mix[0]
    coverage states: t_n uniform, phi ~ U(cov_phi), x ~ U(cov_x)  share mix[1]
    switching-region states: phi near the no-trade boundary of the CURRENT critic's
        greedy policy (bisection in phi for random (t_n, x) taken from the bank of pi_k),
        plus N(0, band_sd^2) noise; the pool is refreshed every pool_refresh critic steps
                                                                 share mix[2]
The batch size, window length and number of critic steps are unchanged, so the number of
simulated transitions is the same as for sampling="trajectory" (the default, identical to the
earlier code, including its random-number stream). No reference or test data is used.

Shared with SAC and Jia-Zhou: benchmark_tantankov.py is imported UNCHANGED and the
interface is the same (train -> (agent, env, episode_rewards); agent.select_action,
agent.count_parameters, agent.critic_value_estimate), so every evaluation function in
benchmark_tantankov works.
"""

import copy
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn

import benchmark_tantankov as bm
from benchmark_tantankov import TanTankovEnv, T_HORIZON

device = torch.device("cpu")     # small networks: CPU is fast and fully reproducible

PHI_SCALE = 2.0
X_SCALE = 4.0
ACTION_SCALE = 0.1               # same as SAC / Jia-Zhou actor mean
STATE_SCALE = torch.tensor([T_HORIZON, PHI_SCALE, X_SCALE], dtype=torch.float32)


def _normalize_state(s):
    return s / STATE_SCALE


# ============================================================================
# 1. PROBLEM ADAPTER: reads mu, f_prod, u and the X dynamics from
#    benchmark_tantankov and CHECKS them against the environment itself.
# ============================================================================
def _get_mu():
    if callable(getattr(bm, "mu", None)):
        return lambda t: float(np.asarray(bm.mu(t)))
    for name in ("MU", "MU_CONST", "MU0"):
        if hasattr(bm, name):
            val = float(getattr(bm, name))
            return lambda t: val
    raise AttributeError("benchmark_tantankov has no 'mu' function or MU constant; "
                         "edit _get_mu() in zhl_agent.py to point to the price drift.")


FPROD_INFO = ""      # how f_prod is evaluated (printed at start-up)


def _get_fprod():
    """Vectorized production curve f_prod.

    The training needs f_prod for thousands of values per step, so a scalar-only
    benchmark function must not be called element by element. In order of preference:
      1. the benchmark's fprod itself, if it accepts arrays;
      2. the exact call spread ((x - a)^+ - (x - b)^+) / (b - a), with the kinks a, b read
         off the benchmark's fprod by bisection, if it matches fprod to 1e-6 (this allows
         for fprod computing in float32);
      3. a lookup table of the benchmark's fprod on 20001 points with linear interpolation.
    The choice and its largest deviation from fprod are printed at start-up."""
    global FPROD_INFO
    f = None
    for name in ("fprod", "f_prod"):
        if callable(getattr(bm, name, None)):
            f = getattr(bm, name)
            break
    if f is None:
        raise AttributeError("benchmark_tantankov has no 'fprod' function; "
                             "edit _get_fprod() in zhl_pi_agent.py.")

    def scalar(v):
        return float(np.asarray(f(float(v))).reshape(-1)[0])

    rng = np.random.default_rng(0)
    test = np.concatenate([np.linspace(0.01, 6.0, 300), rng.uniform(0.01, 6.0, 300)])
    ref = np.array([scalar(v) for v in test])

    # 1. benchmark fprod on arrays
    try:
        out = np.asarray(f(test), dtype=np.float64)
        if out.shape == test.shape and np.max(np.abs(out - ref)) < 1e-9:
            FPROD_INFO = "benchmark fprod (accepts arrays)"
            return lambda x: np.asarray(f(np.asarray(x, dtype=np.float64)), dtype=np.float64)
    except Exception:
        pass

    # 2. exact call spread with kinks found by bisection
    def bisect(target_fn, lo, hi):
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if target_fn(mid):
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    try:
        lo_x, hi_x = 1e-4, 50.0
        if scalar(lo_x) <= 1e-12 and scalar(hi_x) >= 1.0 - 1e-12:
            a = bisect(lambda v: scalar(v) > 1e-12, lo_x, hi_x)
            b = bisect(lambda v: scalar(v) >= 1.0 - 1e-7, a, hi_x)

            def fast(x):
                x = np.asarray(x, dtype=np.float64)
                return (np.clip(x, a, b) - a) / (b - a)

            dev = float(np.max(np.abs(fast(test) - ref)))
            if dev < 1e-6:
                FPROD_INFO = (f"exact call spread with kinks {a:.5f}, {b:.5f} read from fprod "
                              f"(max deviation from fprod {dev:.1e})")
                return fast
    except Exception:
        pass

    # 3. lookup table of the benchmark's fprod
    grid = np.linspace(0.0, 6.0, 20001)
    table = np.array([scalar(v) for v in grid])

    def interp(x):
        x = np.asarray(x, dtype=np.float64)
        return np.interp(x, grid, table)

    dev = float(np.max(np.abs(interp(test) - ref)))
    FPROD_INFO = f"lookup table of fprod, 20001 points (max deviation from fprod {dev:.1e})"
    return interp


def _get_penalty_coefficient():
    """Infers P in u(z) = P z^2 from terminal_penalty(F_T, phi) and checks the form."""
    tp = getattr(bm, "terminal_penalty", None)
    if not callable(tp):
        raise AttributeError("benchmark_tantankov has no 'terminal_penalty' function; "
                             "edit _get_penalty_coefficient() in zhl_agent.py.")
    P = float(np.asarray(tp(1.0, 0.0)))
    for F, ph in ((0.7, 0.2), (0.1, 0.9), (0.5, -1.0)):
        if abs(float(np.asarray(tp(F, ph))) - P * (F - ph) ** 2) > 1e-9 * max(1.0, P):
            raise ValueError("terminal_penalty is not of the form P*(F_T - phi)^2; "
                             "zhl_agent.py assumes the quadratic Benchmark A penalty.")
    return P


class _ScriptedNormal:
    """Stands in for env.rng to feed the environment known normal draws."""

    def __init__(self, values):
        self.values = list(values)
        self.i = 0

    def standard_normal(self, size=None):
        if size is not None:
            n = int(np.prod(size))
            out = np.array(self.values[self.i:self.i + n], dtype=np.float64).reshape(size)
            self.i += n
            return out
        v = self.values[self.i]
        self.i += 1
        return v

    def normal(self, loc=0.0, scale=1.0, size=None):
        return loc + scale * self.standard_normal(size)


class Problem:
    """Everything the algorithm needs from the benchmark, for one grid size N."""

    X_CLIP = (0.01, 4.5)    # same numerical safety clip as the environment

    def __init__(self, N, verbose=True):
        env = TanTankovEnv(N=N, seed=0)
        self.N, self.dt, self.kappa = N, float(env.dt), float(env.kappa)
        self.t_grid = np.arange(N + 1) * self.dt
        mu_fn = _get_mu()
        self.mu = np.array([mu_fn(t) for t in self.t_grid[:-1]])
        self.fprod = _get_fprod()
        self.P = _get_penalty_coefficient()
        self._extract_x_dynamics()
        self._check_against_env()
        if verbose:
            print(f"[problem] N={N}, dt={self.dt:g}, kappa={self.kappa:g}, P={self.P:g}, "
                  f"mu in [{self.mu.min():.4g}, {self.mu.max():.4g}], X0={self.x0:g}; "
                  f"cost and X dynamics match the environment.", flush=True)
            print(f"[problem] f_prod: {FPROD_INFO}", flush=True)

    # --- X dynamics: X_{n+1} = X_n exp(-v_n/2 + sqrt(v_n) xi_n), clipped like the env ---
    def _env_x_path(self, xis):
        env = TanTankovEnv(N=self.N, seed=0)
        env.rng = _ScriptedNormal(xis)
        s = env.reset()
        xs = [self._env_x(env, s)]
        for _ in range(self.N):
            s, _, _ = env.step(0.0)
            xs.append(self._env_x(env, s))
        return np.array(xs), env.rng.i

    @staticmethod
    def _env_x(env, s):
        """X from the environment in full precision (the returned state is float32)."""
        x = getattr(env, "x", None)
        return float(x) if isinstance(x, (float, np.floating)) else float(s[2])

    def _extract_x_dynamics(self):
        xs, used = self._env_x_path(np.zeros(4 * self.N + 10))
        if used != self.N:
            raise RuntimeError(f"Expected the environment to draw one normal per step, it drew "
                               f"{used} for {self.N} steps; zhl_agent.Problem cannot read the "
                               f"X dynamics.")
        self.x0 = xs[0]
        self.v = np.maximum(-2.0 * np.log(xs[1:] / xs[:-1]), 0.0)    # per-step variance

    def simulate_x(self, M, rng, xis=None):
        if xis is None:
            xis = rng.standard_normal((M, self.N))
        X = np.empty((M, self.N + 1))
        X[:, 0] = self.x0
        for n in range(self.N):
            X[:, n + 1] = np.clip(X[:, n] * np.exp(-0.5 * self.v[n] + np.sqrt(self.v[n]) * xis[:, n]),
                                  *self.X_CLIP)
        return X

    def path_cost_np(self, phi, psi, X):
        """phi (N+1,), psi (N,), X (N+1,) -> total cost of one path (float64)."""
        run = np.sum((phi[:-1] * self.mu + 0.5 * self.kappa * psi ** 2) * self.dt)
        return run + self.P * (self.fprod(X[-1]) - phi[-1]) ** 2

    def _check_against_env(self):
        """Replays random episodes in the real environment and checks that the X path and
        the cost computed here are identical to the environment's."""
        rng = np.random.default_rng(12345)
        for _ in range(3):
            xis = rng.standard_normal(self.N)
            psi = rng.normal(0.0, 0.003, self.N)
            env = TanTankovEnv(N=self.N, seed=0)
            env.rng = _ScriptedNormal(xis)
            s = env.reset()
            phis, xs, total = [float(s[1])], [self._env_x(env, s)], 0.0
            for n in range(self.N):
                s, r, _ = env.step(float(psi[n]))
                total -= r
                phis.append(float(s[1]))
                xs.append(self._env_x(env, s))
            X_here = self.simulate_x(1, None, xis=xis[None, :])[0]
            if not np.allclose(X_here, xs, rtol=1e-6, atol=1e-9):
                raise RuntimeError("zhl_agent: simulated X path differs from the environment's.")
            phi_here = np.concatenate([[float(phis[0])], float(phis[0]) + np.cumsum(psi) * self.dt])
            cost_here = self.path_cost_np(phi_here, psi, X_here)
            if abs(cost_here - total) > 1e-6 * max(1.0, abs(total)):
                raise RuntimeError(f"zhl_agent: cost here {cost_here:.8f} differs from the "
                                   f"environment's {total:.8f}; check mu / fprod / penalty.")

    def u_torch(self, z):
        return self.P * z ** 2


    # --- extra pieces needed by policy iteration -------------------------------
    def finish_setup(self, verbose=True):
        """Terminal-jump variance b^2, the diffusion part of the last step, and the tail
        sums of the drift (for the closed-form pi_1 check)."""
        self.b2 = _get_jump_variance(self)
        self.v_diff_last = max(self.v[-1] - self.b2, 0.0)
        self.mu_tail = np.concatenate([np.cumsum(self.mu[::-1])[::-1] * self.dt, [0.0]])
        self.v_t = torch.as_tensor(self.v, dtype=torch.float32)
        self.mu_t = torch.as_tensor(self.mu, dtype=torch.float32)
        self.tg_t = torch.as_tensor(self.t_grid, dtype=torch.float32)
        if verbose:
            print(f"[problem] terminal jump variance b^2 = {self.b2:.6f} "
                  f"(last-step variance {self.v[-1]:.6f} = diffusion {self.v_diff_last:.6f} + jump)",
                  flush=True)

    def gamma_torch(self, phi, X):
        """Terminal cost Gamma(phi, x) = u(f_prod(x) - phi) with u(z) = P z^2."""
        F = torch.as_tensor(self.fprod(X.detach().numpy()), dtype=torch.float32)
        return self.P * (F - phi) ** 2

    def gamma_bar_torch(self, phi, X_pre, n_nodes=64):
        """Expected terminal cost over the jump, Gamma_bar(phi, x) = E_Z[Gamma(phi, x e^{bZ-b^2/2})],
        by Gauss-Hermite quadrature (exact up to quadrature error; no Monte Carlo noise)."""
        if not hasattr(self, "_gh"):
            z, w = np.polynomial.hermite_e.hermegauss(n_nodes)
            self._gh = (z, w / w.sum())
        z, w = self._gh
        x = X_pre.detach().numpy().astype(np.float64)
        XT = np.clip(x[:, None] * np.exp(math.sqrt(self.b2) * z[None, :] - 0.5 * self.b2), *self.X_CLIP)
        f = self.fprod(XT.reshape(-1)).reshape(XT.shape)
        Ef = torch.as_tensor(f @ w, dtype=torch.float32)
        Ef2 = torch.as_tensor((f ** 2) @ w, dtype=torch.float32)
        return self.P * (Ef2 - 2.0 * phi * Ef + phi ** 2)

    def step_x_torch(self, X, idx, xi):
        v = self.v_t[idx]
        return torch.clamp(X * torch.exp(-0.5 * v + torch.sqrt(v) * xi), *self.X_CLIP)

    def g_mc(self, n_idx, x, n_mc, rng):
        """E[f_prod(X_N) | X_n = x] by Monte Carlo (used only for the pi_1 check)."""
        out = np.empty(len(x))
        for i, (n, x0) in enumerate(zip(n_idx, x)):
            X = np.full(n_mc, float(x0))
            if int(n) >= self.N:          # at T^- only the jump is left
                X = np.clip(X * np.exp(math.sqrt(self.b2) * rng.standard_normal(n_mc) - 0.5 * self.b2),
                            *self.X_CLIP)
            for j in range(int(n), self.N):
                X = np.clip(X * np.exp(-0.5 * self.v[j] + np.sqrt(self.v[j]) * rng.standard_normal(n_mc)),
                            *self.X_CLIP)
            out[i] = self.fprod(X).mean()
        return out


def _last_step_variance(N):
    env = TanTankovEnv(N=N, seed=0)
    env.rng = _ScriptedNormal(np.zeros(4 * N + 10))
    s = env.reset()
    xs = [Problem._env_x(env, s)]
    for _ in range(N):
        s, _, _ = env.step(0.0)
        xs.append(Problem._env_x(env, s))
    return -2.0 * np.log(xs[-1] / xs[-2])


def _get_jump_variance(pb):
    """b^2 of the terminal jump X_T = X_{T-} exp(bZ - b^2/2). Read from the benchmark if it
    exposes b, otherwise extrapolated from the last-step variance on finer grids
    (last step = diffusion over [T-dt, T] + b^2, diffusion ~ linear in dt near T)."""
    for name in ("B_JUMP", "B_TERM", "B_TERMINAL", "BJUMP", "b_jump", "B", "b"):
        val = getattr(bm, name, None)
        if isinstance(val, (int, float, np.floating)) and 0.0 <= float(val) < 5.0:
            b2 = float(val) ** 2
            if b2 <= pb.v[-1] + 1e-12:
                return b2
    v1, v2 = _last_step_variance(4 * pb.N), _last_step_variance(8 * pb.N)
    return float(min(max(2.0 * v2 - v1, 0.0), pb.v[-1]))


# ============================================================================
# 2. NETWORKS AND POLICIES
# ============================================================================
class MLP(nn.Module):
    """Smooth (tanh) network: the policy uses d w / d phi, so ReLU is not suitable."""

    def __init__(self, hidden=128, layers=2, out_scale=1.0):
        super().__init__()
        mods, d = [], 3
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        mods.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*mods)
        self.out_scale = out_scale

    def forward(self, s):
        return self.net(_normalize_state(s)).squeeze(-1) * self.out_scale


class HamiltonianPolicy:
    """Policy improvement from a FROZEN copy of the critic (Benchmark A).

    improvement="discrete" (default): the Hamiltonian minimizer for a control held constant
        on [t_n, t_n + dt], the same structure as the discrete optimum psi^{*,N}:
            pi(t_n, phi, x) = - d_phi w(t_{n+1}, phi, x) / (kappa + dt * d_phiphi w(t_{n+1}, phi, x))
        It reduces to -d_phi w / kappa as dt -> 0. (The expectation over X_{n+1} given x is
        replaced by x itself; the error is of order of the one-step variance of X.)
    improvement="continuous": pi = - d_phi w(t_n, phi, x) / kappa, the continuous-time formula.
        On a grid this can fail to converge from pi_0 = 0 (it diverges at N = 72 and stalls
        at N = 144 in the exact gain recursion), because pi_1 trades at rate ~ 2P/kappa per hour.
    critic=None gives pi_0 = 0.
    constraint="sell" (Benchmark B): the minimizer is clipped at zero, max(0, .)."""

    def __init__(self, critic, kappa, dt=None, T=None, improvement="discrete", constraint="none"):
        assert constraint in ("none", "sell")
        self.kappa, self.dt, self.T, self.improvement = kappa, dt, T, improvement
        self.constraint = constraint
        self.net = None
        if critic is not None:
            self.net = copy.deepcopy(critic)
            for p in self.net.parameters():
                p.requires_grad_(False)

    def __call__(self, S):
        if self.net is None:
            return torch.zeros(S.shape[:-1])
        with torch.enable_grad():
            S_ = S.detach().clone()
            if self.improvement == "discrete":
                S_[..., 0] = torch.clamp(S_[..., 0] + self.dt, max=self.T)     # evaluate at t_{n+1}
            S_.requires_grad_(True)
            dw = torch.autograd.grad(self.net(S_).sum(), S_, create_graph=(self.improvement == "discrete"))[0]
            w_phi = dw[..., 1]
            if self.improvement == "continuous":
                return self._constrain(-w_phi / self.kappa).detach()
            w_phiphi = torch.autograd.grad(w_phi.sum(), S_)[0][..., 1]
        denom = self.kappa + self.dt * torch.clamp(w_phiphi, min=0.0)
        return self._constrain(-w_phi / denom).detach()

    def _constrain(self, psi):
        return torch.clamp(psi, min=0.0) if self.constraint == "sell" else psi


# ============================================================================
# 3. AGENT
# ============================================================================
class ZHLPolicyIterationAgent:
    """Holds the critic w_xi, the gradient network G_zeta and the current policy."""

    def __init__(self, pb, critic_loss="VR", hidden=128, layers=2, lr=1e-3, eta=1.0,
                 value_scale=1.0, grad_clip=10.0, improvement="discrete", constraint="none"):
        assert critic_loss in ("VR", "TD")
        self.pb, self.critic_loss, self.eta, self.grad_clip = pb, critic_loss, eta, grad_clip
        self.critic = MLP(hidden, layers, value_scale)               # w_xi
        self.G = MLP(hidden, layers, 1.0)                            # G_zeta ~ d w / d x
        params = list(self.critic.parameters()) + (list(self.G.parameters()) if critic_loss == "VR" else [])
        self.opt = torch.optim.Adam(params, lr=lr)
        self.lr = lr
        self.improvement = improvement
        self.constraint = constraint
        self.policy = HamiltonianPolicy(None, pb.kappa)              # pi_0 = 0 (also sell-only)
        self.sampling = "trajectory"                                 # D4: see train(sampling=...)
        self.mix = (1.0, 0.0, 0.0)
        self.cov_phi, self.cov_x, self.band_sd = (-2.0, 2.0), (0.3, 4.2), 0.03
        self.pool = None                                             # switching-region pool

    def improve(self):
        """pi_{k+1} from the current critic."""
        self.policy = HamiltonianPolicy(self.critic, self.pb.kappa, self.pb.dt,
                                        float(self.pb.t_grid[-1]), self.improvement,
                                        self.constraint)

    # ---- interface shared with SAC / Jia-Zhou -----------------------------------
    def select_action(self, state, deterministic=True):
        s = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        return float(self.policy(s).item())

    def critic_value_estimate(self, state):
        s = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            return float(self.critic(s).item())

    def count_parameters(self):
        nets = [self.critic] + ([self.G] if self.critic_loss == "VR" else [])
        return sum(p.numel() for n in nets for p in n.parameters())

    def reset_optimizer(self, steps=None, lr_decay=1.0):
        """New Adam optimizer for a policy-evaluation phase; the learning rate decays
        geometrically from lr to lr * lr_decay over `steps` critic steps."""
        params = list(self.critic.parameters()) + (list(self.G.parameters()) if self.critic_loss == "VR" else [])
        self.opt = torch.optim.Adam(params, lr=self.lr)
        self.sched = None
        if steps and lr_decay < 1.0:
            gamma = lr_decay ** (1.0 / steps)
            self.sched = torch.optim.lr_scheduler.ExponentialLR(self.opt, gamma)

    # ---- simulation under the frozen policy -----------------------------------------
    def rollout_bank(self, n_paths, rng):
        """States visited by the current policy from (0, 0, X0): phi (M, N+1), X (M, N+1)."""
        pb = self.pb
        X = torch.as_tensor(pb.simulate_x(n_paths, rng), dtype=torch.float32)
        phi = torch.zeros(n_paths, pb.N + 1)
        for n in range(pb.N):
            S = torch.stack([torch.full((n_paths,), float(pb.t_grid[n])), phi[:, n], X[:, n]], -1)
            phi[:, n + 1] = phi[:, n] + self.policy(S) * pb.dt
        return phi, X

    def simulate_windows(self, n0, phi, X, h0, jump_expectation=True):
        """Simulate windows [t_n0, t_n0 + h], h = min(h0, N - n0) steps, under the frozen
        policy. Returns the visited states, Delta X, running costs, masks and the end
        value R (terminal cost Gamma if the window reaches T, else the end state)."""
        pb = self.pb
        B = len(n0)
        m = torch.clamp(pb.N - n0, max=h0)
        S_l, dX_l, c_l, a_l = [], [], [], []
        R_T = torch.zeros(B)
        for j in range(h0):
            act = j < m
            if not bool(act.any()):
                break
            idx = torch.clamp(n0 + j, max=pb.N - 1)
            actf = act.float()
            S = torch.stack([pb.tg_t[idx], phi, X], -1)
            psi = self.policy(S) * actf
            c = (phi * pb.mu_t[idx] + 0.5 * pb.kappa * psi ** 2) * pb.dt * actf
            xi = torch.randn(B)
            end_here = act & (n0 + j + 1 == pb.N)
            Xn = torch.where(act, pb.step_x_torch(X, idx, xi), X)
            if jump_expectation and bool(end_here.any()):
                # last step: diffusion only, up to T^- (the jump is integrated out in Gamma_bar)
                vd = pb.v_diff_last
                X_pre = torch.clamp(X * torch.exp(-0.5 * vd + math.sqrt(vd) * xi), *pb.X_CLIP)
                Xn = torch.where(end_here, X_pre, Xn)
            phin = phi + psi * pb.dt
            S_l.append(S); dX_l.append(Xn - X); c_l.append(c); a_l.append(actf)
            if bool(end_here.any()):
                R_end = pb.gamma_bar_torch(phin, Xn) if jump_expectation else pb.gamma_torch(phin, Xn)
                R_T = torch.where(end_here, R_end, R_T)
            phi, X = phin, Xn
        e = n0 + m
        S_end = torch.stack([pb.tg_t[torch.clamp(e, max=pb.N)], phi, X], -1)
        return (torch.stack(S_l, 1), torch.stack(dX_l, 1), torch.stack(c_l, 1),
                torch.stack(a_l, 1), S_end, e == pb.N, R_T)

    # ---- D4: switching-region pool, located with the CURRENT critic ----------------
    def update_switch_pool(self, bank_X, rng, n_cand=2048, n_bisect=30):
        """No-trade boundary of the greedy policy of the current critic: for random (t_n, x)
        (x taken from the bank of pi_k at time n), the phi in [cov_phi] where the rate drops
        below the trade threshold, by bisection. Uses no reference and no test data."""
        pb = self.pb
        pol = HamiltonianPolicy(self.critic, pb.kappa, pb.dt, float(pb.t_grid[-1]),
                                self.improvement, self.constraint)
        thr = 1e-4 if self.constraint == "sell" else 0.0
        M = bank_X.shape[0]
        rows = torch.as_tensor(rng.integers(0, M, n_cand))
        n = torch.as_tensor(rng.integers(0, pb.N, n_cand))
        x = bank_X[rows, n]
        t = pb.tg_t[n]
        lo = torch.full((n_cand,), float(self.cov_phi[0]))
        hi = torch.full((n_cand,), float(self.cov_phi[1]))
        rate = lambda ph: pol(torch.stack([t, ph, x], -1))
        valid = (rate(lo) > thr) & (rate(hi) <= thr)      # sells at the low end, not at the high end
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            sells = rate(mid) > thr
            lo = torch.where(sells, mid, lo)
            hi = torch.where(sells, hi, mid)
        phib = 0.5 * (lo + hi)
        self.pool = (n[valid], phib[valid], x[valid])
        return int(valid.sum()), n_cand

    def _mixed_starts(self, n0, phi0, X0, rng):
        """Replace part of the trajectory start states by coverage and switching states
        (same batch size, so the same number of simulated transitions)."""
        pb = self.pb
        B = len(n0)
        n_cov = int(round(self.mix[1] * B))
        n_sw = int(round(self.mix[2] * B))
        n_tr = B - n_cov - n_sw
        n0, phi0, X0 = n0.clone(), phi0.clone(), X0.clone()
        if self.pool is None or len(self.pool[0]) == 0:      # no boundary found yet: coverage
            n_cov, n_sw = n_cov + n_sw, 0
        if n_cov:
            sl = slice(n_tr, n_tr + n_cov)
            n0[sl] = torch.as_tensor(rng.integers(0, pb.N, n_cov))
            phi0[sl] = torch.as_tensor(rng.uniform(*self.cov_phi, n_cov), dtype=torch.float32)
            X0[sl] = torch.as_tensor(rng.uniform(*self.cov_x, n_cov), dtype=torch.float32)
        if n_sw:
            sl = slice(n_tr + n_cov, B)
            j = torch.as_tensor(rng.integers(0, len(self.pool[0]), n_sw))
            n0[sl] = self.pool[0][j]
            phi0[sl] = self.pool[1][j] + self.band_sd * torch.as_tensor(rng.standard_normal(n_sw),
                                                                       dtype=torch.float32)
            X0[sl] = self.pool[2][j]
        return n0, phi0, X0

    # ---- one critic step on the local loss (VR-TD or TD) + terminal penalty ------
    def critic_step(self, bank_phi, bank_X, rng, batch, h0, phi_noise, batch_T, semi_gradient=False,
                    jump_expectation=True):
        pb = self.pb
        M = bank_phi.shape[0]
        # start states (phi, x) ~ nu_t^train: visited by the current policy, phi perturbed
        rows = torch.as_tensor(rng.integers(0, M, batch))
        n0 = torch.as_tensor(rng.integers(0, pb.N, batch))
        phi0 = bank_phi[rows, n0] + phi_noise * torch.as_tensor(rng.standard_normal(batch), dtype=torch.float32)
        X0 = bank_X[rows, n0]
        if self.sampling == "mixed":
            n0, phi0, X0 = self._mixed_starts(n0, phi0, X0, rng)
        S, dX, c, act, S_end, at_T, R_T = self.simulate_windows(n0, phi0, X0, h0, jump_expectation)

        w0 = self.critic(S[:, 0])
        w_end = self.critic(S_end)
        if semi_gradient:                      # bootstrap value treated as a fixed target
            w_end = w_end.detach()
        R = torch.where(at_T, R_T, w_end)
        td = c.sum(1) + R - w0
        if self.critic_loss == "VR":
            td = td - (self.G(S) * dX * act).sum(1)
        loss_td = (td ** 2).mean()

        # terminal penalty at T^-: state just before the jump, target with a sampled jump
        rows = torch.as_tensor(rng.integers(0, M, batch_T))
        phiT = bank_phi[rows, -1] + phi_noise * torch.as_tensor(rng.standard_normal(batch_T), dtype=torch.float32)
        vd = pb.v_diff_last
        XTm = bank_X[rows, -2] * torch.exp(-0.5 * vd + math.sqrt(vd) * torch.randn(batch_T))
        XT = torch.clamp(XTm * torch.exp(-0.5 * pb.b2 + math.sqrt(pb.b2) * torch.randn(batch_T)), *pb.X_CLIP)
        ST = torch.stack([torch.full((batch_T,), float(pb.t_grid[-1])), phiT, XTm], -1)
        target_T = pb.gamma_bar_torch(phiT, XTm) if jump_expectation else pb.gamma_torch(phiT, XT)
        loss_T = ((self.critic(ST) - target_T) ** 2).mean()

        loss = loss_td + self.eta * loss_T
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(self.critic.parameters()) + list(self.G.parameters()), self.grad_clip)
        self.opt.step()
        if getattr(self, "sched", None) is not None:
            self.sched.step()
        return float(loss_td.detach()), float(loss_T.detach()), int(act.sum())


# ============================================================================
# 4. EVALUATION AGAINST THE CLOSED FORMS (Benchmark A)
# ============================================================================
class Validator:
    """Fixed evaluation paths, the states visited by the benchmark policy on them, and that
    policy itself: psi* (Benchmark A, closed form) or, if ref_psi is given, the PDE reference
    policy psi_B (Benchmark B). ref_psi(t, phi_array, x_array) -> psi_array (vectorized)."""

    def __init__(self, pb, n_paths=200, seed=2024, n_pi1_states=200, n_mc=2000, improvement="discrete",
                 ref_psi=None, constraint="none"):
        self.pb = pb
        rng = np.random.default_rng(seed)
        self.X = pb.simulate_x(n_paths, rng)
        phi = np.zeros((n_paths, pb.N + 1))
        psi = np.zeros((n_paths, pb.N))
        if ref_psi is None:
            for i in range(n_paths):
                for n in range(pb.N):
                    psi[i, n] = bm.analytical_policy_buy_sell(float(pb.t_grid[n]), float(phi[i, n]), float(self.X[i, n]))
                    phi[i, n + 1] = phi[i, n] + psi[i, n] * pb.dt
        else:
            for n in range(pb.N):
                psi[:, n] = np.asarray(ref_psi(float(pb.t_grid[n]), phi[:, n], self.X[:, n]), dtype=np.float64)
                phi[:, n + 1] = phi[:, n] + psi[:, n] * pb.dt
        self.S = np.stack([np.broadcast_to(pb.t_grid[:-1], (n_paths, pb.N)), phi[:, :-1], self.X[:, :-1]], -1)
        self.S_t = torch.as_tensor(self.S.reshape(-1, 3), dtype=torch.float32)
        self.psi_star = psi.reshape(-1)
        self.cost_star = self._cost_np(phi, psi)
        # states for the pi_1 check, with E[f_prod(X_N) | X_n = x] by Monte Carlo
        idx = rng.choice(len(self.psi_star), size=n_pi1_states, replace=False)
        n_idx = (idx % pb.N)
        self.pi1_S = self.S_t[idx]
        ph = self.S.reshape(-1, 3)[idx, 1]
        x = self.S.reshape(-1, 3)[idx, 2]
        # w^{pi_0}(t,phi,x) = phi * sum_{j>=n} mu_j dt + P E[(f(X_N) - phi)^2]
        #   => d_phi w = sum_{j>=n} mu_j dt - 2P (g - phi),  d_phiphi w = 2P
        if improvement == "discrete":      # evaluated at t_{n+1}
            g = pb.g_mc(n_idx + 1, x, n_mc, rng)
            self.pi1_ref = (2.0 * pb.P * (g - ph) - pb.mu_tail[n_idx + 1]) / (pb.kappa + 2.0 * pb.P * pb.dt)
        else:
            g = pb.g_mc(n_idx, x, n_mc, rng)
            self.pi1_ref = (2.0 * pb.P * (g - ph) - pb.mu_tail[n_idx]) / pb.kappa
        if constraint == "sell":
            # pi_0 = 0 is sell-only too, so w^{pi_0} is the same and pi_1 is the clipped formula
            self.pi1_ref = np.maximum(self.pi1_ref, 0.0)

    def _cost_np(self, phi, psi):
        pb = self.pb
        run = ((phi[:, :-1] * pb.mu + 0.5 * pb.kappa * psi ** 2) * pb.dt).sum(1)
        return run + pb.P * (pb.fprod(self.X[:, -1]) - phi[:, -1]) ** 2

    def policy_cost(self, policy):
        pb = self.pb
        X = torch.as_tensor(self.X, dtype=torch.float32)
        M = X.shape[0]
        phi = torch.zeros(M, pb.N + 1)
        psi = torch.zeros(M, pb.N)
        for n in range(pb.N):
            S = torch.stack([torch.full((M,), float(pb.t_grid[n])), phi[:, n], X[:, n]], -1)
            psi[:, n] = policy(S)
            phi[:, n + 1] = phi[:, n] + psi[:, n] * pb.dt
        return self._cost_np(phi.numpy().astype(np.float64), psi.numpy().astype(np.float64))

    def evaluate(self, policy, k):
        pi = policy(self.S_t).numpy()
        err = pi - self.psi_star
        out = {"l2_policy_error": float(np.sqrt(np.mean(err ** 2))),
               "rel_policy_error": float(np.sqrt(np.sum(err ** 2) / np.sum(self.psi_star ** 2)))}
        cost = self.policy_cost(policy)
        d = cost - self.cost_star
        out.update(cost=float(cost.mean()), gap=float(d.mean()),
                   gap_ci95=float(1.96 * d.std(ddof=1) / math.sqrt(len(d))))
        if k == 1:      # pi_1 = greedy improvement of pi_0 = 0, known in closed form
            e1 = policy(self.pi1_S).numpy() - self.pi1_ref
            out["pi1_rel_error"] = float(np.sqrt(np.sum(e1 ** 2) / np.sum(self.pi1_ref ** 2)))
        return out, pi


# ============================================================================
# 5. TRAINING: ZHL-inspired VR critic + analytical Hamiltonian policy iteration
# ============================================================================
def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(num_outer=10, critic_steps=6000, N=144, seed=0, critic_loss="VR", h0_hours=12.0,
          batch=64, batch_T=64, bank_paths=256, phi_noise=0.3, lr=1e-3, eta=1.0,
          hidden=128, layers=3, value_scale=10.0, warm_start=True, tol=0.02,
          eval_paths=200, semi_gradient=False, lr_decay=0.1, jump_expectation=True,
          improvement="discrete", phi_noise_final=0.05, keep_best=True, verbose=True,
          checkpoint_path=None, num_episodes=None, constraint="none", reference_path=None,
          sampling="trajectory", mix=(1/3, 1/3, 1/3), cov_phi=(-2.0, 2.0), cov_x=(0.3, 4.2),
          band_sd=0.03, pool_refresh=1000, n_pool=2048):
    """
    Policy iteration (Section 4.5):
      pi_0 = 0; for k = 0..K-1: train w_xi, G_zeta on the local loss for the FIXED pi_k
      (critic_steps Adam steps), then pi_{k+1} = -d_phi w_xi / kappa.

    num_outer    : K, number of policy-improvement steps
    critic_steps : critic updates per outer iteration (policy evaluation of pi_k)
    critic_loss  : "VR" = variance-reduced local TD (with G_zeta), "TD" = ordinary local TD
    h0_hours     : window length h_0 in hours; h = min(h_0, T - t)
    phi_noise    : std of the perturbation of phi in nu_t^train around the visited states
    warm_start   : start the critic of pi_{k+1} from the critic of pi_k
    semi_gradient: treat the bootstrap value w_xi(t+h) as a fixed target (standard TD);
                   False = full gradient of E[TD^2], as the loss is written
    lr_decay     : learning rate decays from lr to lr * lr_decay within each evaluation phase
    jump_expectation: windows that reach T stop at T^- and use the expected terminal cost
                   over the jump, Gamma_bar = E_Z[Gamma], computed by Gauss-Hermite
                   quadrature; the penalty target is Gamma_bar too. This removes the
                   irreducible jump noise from TD^VR (which is then 0 a.s. at the solution
                   for every window). False = use one sampled jump.
    improvement  : "discrete" (default) or "continuous" Hamiltonian minimizer, see
                   HamiltonianPolicy
    phi_noise_final: the phi spread of nu^train decreases geometrically from
                   phi_noise (k = 0) to phi_noise_final (last outer iteration); None = constant.
                   Wide early (the policy moves a lot), narrow late (precision of d_phi w)
    keep_best    : return the policy with the lowest SIMULATED cost on the evaluation paths
                   (uses no knowledge of psi*); False = return the last policy
    tol          : stop early when the relative change of the policy on the test states < tol
    constraint   : "none" = Benchmark A (buy and sell); "sell" = Benchmark B (psi >= 0)
    reference_path: Benchmark B only, the .npz of the PDE reference (default:
                   benchmarkB_reference_wide.npz, see benchmark_B_eval.py)
    sampling     : "trajectory" (default, unchanged) or "mixed" (D4 part 1): start states of the
                   critic windows from trajectory / coverage / switching region in shares mix;
                   coverage box cov_phi x cov_x; switching states = boundary of the current
                   critic's greedy policy + N(0, band_sd^2) in phi, pool of n_pool candidates
                   refreshed every pool_refresh critic steps. Same number of transitions.
    Returns (agent, env, episode_rewards); episode_rewards[k] = -mean cost of pi_k on the
    evaluation paths (one entry per outer iteration).
    """
    if num_episodes is not None:
        num_outer = int(num_episodes)
    _seed_everything(seed)
    pb = Problem(N, verbose=verbose)
    pb.finish_setup(verbose=verbose)
    env = TanTankovEnv(N=N, seed=seed)
    h0 = max(1, int(round(h0_hours / pb.dt)))
    assert constraint in ("none", "sell")
    agent = ZHLPolicyIterationAgent(pb, critic_loss, hidden, layers, lr, eta, value_scale,
                                    improvement=improvement, constraint=constraint)
    rng = np.random.default_rng(seed)
    assert sampling in ("trajectory", "mixed")
    agent.sampling = sampling
    if sampling == "mixed":
        assert abs(sum(mix) - 1.0) < 1e-9 and min(mix) >= 0.0
        agent.mix, agent.cov_phi, agent.cov_x, agent.band_sd = tuple(mix), tuple(cov_phi), tuple(cov_x), band_sd
    if constraint == "sell":
        import benchmark_B_eval as be
        ref = be.get_reference(reference_path)
        val = Validator(pb, n_paths=eval_paths, improvement=improvement,
                        ref_psi=ref.psi, constraint="sell")
        ref_name = "psi_B"
        if verbose:
            print(f"[problem] Benchmark B (sell-only): validating against the PDE reference "
                  f"{be.REFERENCE_PATH_USED}", flush=True)
    else:
        val = Validator(pb, n_paths=eval_paths, improvement=improvement)
        ref_name = "psi*"
    config = dict(num_outer=num_outer, critic_steps=critic_steps, N=N, seed=seed,
                  critic_loss=critic_loss, h0_hours=h0_hours, batch=batch, batch_T=batch_T,
                  bank_paths=bank_paths, phi_noise=phi_noise, lr=lr, eta=eta, hidden=hidden,
                  layers=layers, value_scale=value_scale, warm_start=warm_start, tol=tol,
                  eval_paths=eval_paths, semi_gradient=semi_gradient, lr_decay=lr_decay,
                  jump_expectation=jump_expectation, improvement=improvement,
                  phi_noise_final=phi_noise_final, keep_best=keep_best)
    if constraint != "none":      # only added for B, so Benchmark-A checkpoints stay valid
        config.update(constraint=constraint)
    if sampling != "trajectory":  # only added for D4, so earlier checkpoints stay valid
        config.update(sampling=sampling, mix=list(mix), cov_phi=list(cov_phi), cov_x=list(cov_x),
                      band_sd=band_sd, pool_refresh=pool_refresh, n_pool=n_pool)

    history = {"outer": [], "critic_td": [], "critic_terminal": [], "train_seconds": 0.0, "n_env": 0,
               "best_k": None, "best_cost": float("inf"), "best_policy_net": None,
               "pool_valid": [], "pool_seconds": 0.0}
    episode_rewards = []
    k_start = 0
    pi_prev_vals = val.evaluate(agent.policy, 0)[1]
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        ck = torch.load(checkpoint_path, weights_only=False)
        if ck["config"] != config:
            raise ValueError(f"Checkpoint {checkpoint_path} has different settings; delete it.")
        agent.critic.load_state_dict(ck["critic"])
        agent.G.load_state_dict(ck["G"])
        agent.opt.load_state_dict(ck["opt"])
        if ck["policy_net"] is not None:
            agent.improve()
            agent.policy.net.load_state_dict(ck["policy_net"])
        history, episode_rewards, k_start = ck["history"], ck["episode_rewards"], ck["k_done"]
        pi_prev_vals = ck["pi_prev_vals"]
        if ck.get("stopped"):
            k_start = num_outer
        random.setstate(ck["rng_python"]); np.random.set_state(ck["rng_numpy"])
        torch.set_rng_state(ck["rng_torch"]); rng.bit_generator.state = ck["rng_paths"]
        if verbose:
            print(f"[resume] continuing after outer iteration {k_start}", flush=True)

    for k in range(k_start, num_outer):
        t0 = time.time()
        noise_k = phi_noise
        if phi_noise_final is not None and num_outer > 1:
            noise_k = phi_noise * (phi_noise_final / phi_noise) ** (k / (num_outer - 1))
        # ---- policy evaluation of the fixed pi_k -----------------------------------
        if not warm_start:
            agent.critic = MLP(hidden, layers, value_scale)
            agent.G = MLP(hidden, layers, 1.0)
        agent.reset_optimizer(critic_steps, lr_decay)
        with torch.no_grad():
            bank_phi, bank_X = agent.rollout_bank(bank_paths, rng)
        history["n_env"] += bank_paths * N
        for i in range(critic_steps):
            if sampling == "mixed" and i % pool_refresh == 0:
                tp = time.time()
                if k == 0 and i == 0:        # untrained critic: no boundary yet, use coverage
                    agent.pool, nv, nc = None, 0, 1
                else:
                    nv, nc = agent.update_switch_pool(bank_X, rng, n_cand=n_pool)
                history.setdefault("pool_valid", []).append(nv / nc)
                history["pool_seconds"] = history.get("pool_seconds", 0.0) + time.time() - tp
            td, tl, n_tr = agent.critic_step(bank_phi, bank_X, rng, batch, h0, noise_k, batch_T,
                                             semi_gradient, jump_expectation)
            history["critic_td"].append(td)
            history["critic_terminal"].append(tl)
            history["n_env"] += n_tr
        cost_k = float(val.policy_cost(agent.policy).mean())          # true J(pi_k) on eval paths
        w0 = agent.critic_value_estimate([0.0, 0.0, pb.x0])
        episode_rewards.append(-cost_k)

        # ---- policy improvement: pi_{k+1} = -d_phi w_xi / kappa (clipped at 0 for B) ----
        agent.improve()
        res, pi_vals = val.evaluate(agent.policy, k + 1)
        change = float(np.sqrt(np.sum((pi_vals - pi_prev_vals) ** 2) / max(np.sum(pi_vals ** 2), 1e-30)))
        pi_prev_vals = pi_vals
        history["train_seconds"] += time.time() - t0
        if res["cost"] < history["best_cost"]:
            history["best_cost"], history["best_k"] = res["cost"], k + 1
            history["best_policy_net"] = copy.deepcopy(agent.policy.net.state_dict())
        row = dict(k=k, phi_noise=noise_k, critic_td=float(np.mean(history["critic_td"][-50:])),
                   critic_terminal=float(np.mean(history["critic_terminal"][-50:])),
                   w0_critic=w0, cost_pi_k=cost_k, policy_change=change, **res)
        history["outer"].append(row)
        if verbose:
            msg = (f"outer {k}: critic w(0,0,X0)={w0:.4f} vs J(pi_{k})={cost_k:.4f} | "
                   f"pi_{k+1}: rel.err vs {ref_name}={res['rel_policy_error']:.3f}, "
                   f"gap={res['gap']:.4f}+-{res['gap_ci95']:.4f}, change={change:.3f}")
            if "pi1_rel_error" in res:
                msg += f", rel.err vs closed-form pi_1={res['pi1_rel_error']:.3f}"
            if sampling == "mixed":
                pv = history["pool_valid"][-max(1, -(-critic_steps // pool_refresh)):]
                msg += f", boundary found for {100 * float(np.mean(pv)):.0f}% of the candidates"
            print(msg + f"  (J({ref_name})={val.cost_star.mean():.4f}, {time.time()-t0:.0f}s)", flush=True)

        if checkpoint_path is not None:
            _atomic_torch_save({
                "config": config, "k_done": k + 1, "critic": agent.critic.state_dict(),
                "G": agent.G.state_dict(), "opt": agent.opt.state_dict(),
                "policy_net": agent.policy.net.state_dict() if agent.policy.net is not None else None,
                "history": history, "episode_rewards": episode_rewards, "pi_prev_vals": pi_prev_vals,
                "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state(), "rng_paths": rng.bit_generator.state,
                "stopped": bool(k >= 1 and change < tol),
            }, checkpoint_path)
        if k >= 1 and change < tol:
            if verbose:
                print(f"[stop] policy changed by {change:.3f} < tol={tol}", flush=True)
            break

    if keep_best and history["best_policy_net"] is not None:
        agent.improve()
        agent.policy.net.load_state_dict(history["best_policy_net"])
        if verbose:
            print(f"[result] returning pi_{history['best_k']} (lowest simulated cost "
                  f"{history['best_cost']:.4f})", flush=True)
    agent.train_history = history
    return agent, env, episode_rewards