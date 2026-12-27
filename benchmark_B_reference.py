"""
benchmark_B_reference.py
========================
Reference (ground-truth) solver for Benchmark B of the Tan--Tankov wind-producer
problem: the SELL-ONLY case psi >= 0.

Feedback 2 Oct 2026, Section 3 / item 5:
    "build a small dedicated two-dimensional HJB solver ... first remove the
     constraint psi >= 0 and verify that the numerical solver reproduces the
     analytical Benchmark-A policy and value. Only then use it as ground truth
     for Benchmark B."

This file therefore contains
    1. the model, with EXACTLY the parameters/conventions of benchmark_tantankov.py
       (KAPPA = market impact ~200, P_TERM = 100, u(z) = P_TERM z^2, time in hours),
    2. the analytical Benchmark-A solution  w = 1/2 A phi^2 + B phi + C,  psi* = -w_phi/kappa,
    3. HJBSolver2D: one solver with a switch  constraint = "none" (Benchmark A)
                                              constraint = "sell" (Benchmark B, psi >= 0),
    4. a policy wrapper with  select_action(state, deterministic=True)  so the
       reference policy plugs straight into the shared evaluation functions,
    5. a Monte Carlo evaluator used for independent checks.

------------------------------------------------------------------------------
PROBLEM (cost minimisation, continuous time)
------------------------------------------------------------------------------
    dX_t = sigma_t X_t dW_t,     sigma_t = sigma_0 e^{eta (T-t)} 1{t > T - tau*}
    dphi_t = psi_t dt,           psi_t in R (A)   or   psi_t >= 0 (B)
    X_T = X_{T-} exp(b Z - b^2/2)                      (unforecastable terminal jump)
    w(t,phi,x) = inf E[ int_t^T (phi_s mu + kappa/2 psi_s^2) ds + P (f_prod(X_T) - phi_T)^2 ]

HJB on [0,T) x R x (0,inf):
    w_t + 1/2 sigma_t^2 x^2 w_xx + phi mu + H(w_phi) = 0,
    H(p) = min_{psi in A} {kappa/2 psi^2 + psi p}
         = -p^2/(2 kappa)              (A, psi* = -p/kappa)
         = -(p^-)^2/(2 kappa)          (B, psi* = (-p/kappa)^+ ,  p^- = max(-p,0))
Terminal condition (the jump is integrated out because it is not forecastable):
    w(T-,phi,x) = P E[(f(x e^{bZ-b^2/2}) - phi)^2] = P[(phi - m1(x))^2 + m2(x) - m1(x)^2]
    m1(x) = g(theta=b^2, x) (Black call spread),  m2(x) = E[f(x e^{bZ-b^2/2})^2].

Note: there is NO  phi * w_phi  transport term; phi only moves through the
control, so w_phi enters only through the Hamiltonian (feedback, Sec. 3).
This is a semilinear HJB with a non-smooth Hamiltonian and a free-boundary-like
no-trade region {w_phi >= 0}; it is NOT an obstacle problem.

------------------------------------------------------------------------------
NUMERICAL SCHEME
------------------------------------------------------------------------------
Variables (phi, xi = ln x) on a uniform rectangular grid; backward in time on a
grid graded towards T, t_n = T(1 - (1 - n/N)^3): the value and the policy change
fastest close to delivery, where A(t) goes from ~1.4 to 2P = 200 within hours.
One backward step t_{n+1} -> t_n (Strang splitting):

 (a) half step of X-diffusion in xi, Crank--Nicolson:
        u_s = 1/2 sigma_s^2 (u_xixi - u_xi),  using the EXACT integrated variance
        v = int sigma_s^2 ds over the half step (time-varying sigma and the cut-off
        at T - tau* handled exactly); zero-Neumann at the xi-boundaries (f_prod
        is flat there).
 (b) full step of the control part in phi, fully implicit:
        w^n - dt [psi^+ D^+ w^n + psi^- D^- w^n + kappa/2 psi^2] = W~ + dt phi mu
     psi^+ = (-D^+w/kappa)^+  (selling, forward difference),
     psi^- = -(D^-w/kappa)^+  (buying, backward difference; switched OFF for B);
     for A the branch with the smaller Hamiltonian is taken.  Upwinding follows
     the direction in which the control moves phi.  The nonlinear system is
     solved by policy iteration (Howard); each iteration is ONE banded solve for
     all x-columns together.  Implicit => no CFL restriction (the old explicit
     code needed dt * psi_max / dphi <= 1).
     phi_order = 1: first-order one-sided differences -> M-matrix, monotone scheme,
                    convergence to the viscosity solution (Barles--Souganidis).
     phi_order = 2 (default): second-order ENO differences (pick the smoother of
                    the one-sided and the centred 3-point stencil), because w_B is
                    only C^1 across the no-trade boundary.  First order costs
                    ~0.7% of the value at dphi = 0.01, ENO-2 ~1e-4.
 (c) second half step of (a).
Boundaries in phi: state constraint (no trading out of [phi_min, phi_max]); the
domain is wide enough that this does not matter in the region that is used.

The OUTPUT policy uses a central difference of w:
    psi = (-D^0 w / kappa)^+ (B)   or   -D^0 w / kappa (A).

Observed accuracy (validate_reference_solver.py, default grid 601 x 301, n_t = 1440):
  Benchmark A (unconstrained) vs closed form: value error at (0,0,1) 1.3e-4
  (0.014%), policy error L2_occ = 1.0e-5 (0.3% of RMS psi*), coverage 0.4%.
  Benchmark B, sigma=b=0 limit vs Pontryagin: value error <= 9e-4, policy to ~1e-5.
  Benchmark B self-convergence: w_B(0,0,1) = 1.0212 +- ~5e-4, policy changes
  <= 4e-5 under grid refinement.  The time step is the dominant error (first
  order: implicit control step), concentrated near T, hence the graded grid.

Author: Flore (with Claude), Oct 2026.
"""
from __future__ import annotations

import math
import time
import json
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve_banded
from scipy.interpolate import RegularGridInterpolator, RectBivariateSpline
from scipy.special import ndtr

# np.trapezoid exists from NumPy 2.0; older versions only have np.trapz
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# ============================================================================
# 1. MODEL  (identical values to benchmark_tantankov.py, Plant 1)
# ============================================================================
@dataclass(frozen=True)
class Model:
    T: float = 144.0                  # horizon (hours)
    kappa: float = 24 * 8.33          # market impact (~200)
    P: float = 100.0                  # terminal penalty u(z) = P z^2
    mu: float = -0.2 / 24.0           # forward drift per hour (constant)
    sigma0: float = 0.040113          # base vol of X (per sqrt-hour)
    eta: float = 0.004423             # vol growth (1/h)
    b: float = 0.308817               # terminal jump vol
    tau_star: float = 120.0           # X frozen for t <= T - tau_star
    x_min: float = 0.46129            # production call-spread strikes
    x_max: float = 3.94322
    x0: float = 1.0
    phi0: float = 0.0
    n_z_terminal: int = 4001          # quadrature nodes for the terminal moments m1, m2

    # ---- volatility ----
    def sigma2_integral(self, t0, t1):
        """int_{t0}^{t1} sigma_s^2 ds (vectorised, exact)."""
        t0 = np.asarray(t0, float); t1 = np.asarray(t1, float)
        a = np.maximum(t0, self.T - self.tau_star)
        val = (self.sigma0 ** 2 / (2 * self.eta)) * (
            np.exp(2 * self.eta * (self.T - a)) - np.exp(2 * self.eta * (self.T - t1)))
        return np.where(t1 > a, val, 0.0)

    def theta(self, t):
        """Remaining forecast variance from t to T, incl. terminal jump."""
        return self.sigma2_integral(t, self.T) + self.b ** 2

    # ---- production and forecast ----
    def fprod(self, x):
        x = np.asarray(x, float)
        return (np.clip(x, self.x_min, self.x_max) - self.x_min) / (self.x_max - self.x_min)

    def g_forecast(self, t, x):
        """g(t,x) = E[f_prod(X_T) | X_t = x]  (Black-76 call spread)."""
        th, x = np.broadcast_arrays(np.asarray(self.theta(t), float), np.asarray(x, float))
        return (_black_call(x, self.x_min, th) - _black_call(x, self.x_max, th)) / (self.x_max - self.x_min)

    def terminal_moments(self, x, n_z=None, zmax=8.0):
        """m1 = E[f(X_T)|X_{T-}=x], m2 = E[f(X_T)^2|X_{T-}=x] over the terminal jump."""
        x = np.asarray(x, float)
        if self.b <= 0:
            f = self.fprod(x); return f, f ** 2
        z = np.linspace(-zmax, zmax, n_z or self.n_z_terminal)
        wz = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
        wz = wz * (z[1] - z[0]); wz[0] *= 0.5; wz[-1] *= 0.5
        XT = x[..., None] * np.exp(self.b * z - 0.5 * self.b ** 2)
        f = self.fprod(XT)
        return (f * wz).sum(-1), (f ** 2 * wz).sum(-1)

    def terminal_value(self, phi, x):
        m1, m2 = self.terminal_moments(x)
        return self.P * ((phi - m1) ** 2 + (m2 - m1 ** 2))


def _black_call(F, K, v):
    F, K, v = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float), np.asarray(v, float))
    out = np.array(np.maximum(F - K, 0.0), dtype=float)
    m = v > 1e-14
    if np.any(m):
        sv = np.sqrt(v[m])
        d1 = (np.log(F[m] / K[m]) + 0.5 * v[m]) / sv
        out[m] = F[m] * ndtr(d1) - K[m] * ndtr(d1 - sv)
    return out


# ============================================================================
# 2. ANALYTICAL BENCHMARK A  (buy & sell)
# ============================================================================
class BenchmarkA:
    """w(t,phi,x) = 1/2 A(t) phi^2 + B(t,x) phi + C(t,x),  psi* = -(A phi + B)/kappa.
    D(t) = kappa + 2P(T-t),  A = 2 kappa P / D,
    B = [-2 kappa P g(t,x) + mu (kappa tau + P tau^2)] / D,   tau = T - t
    (int_t^T D(s) mu ds in closed form, mu constant), same as A_coeff/B_coeff in
    benchmark_tantankov.py."""

    def __init__(self, m: Model):
        self.m = m

    def D(self, t):
        return self.m.kappa + 2 * self.m.P * (self.m.T - np.asarray(t, float))

    def A(self, t):
        return 2 * self.m.kappa * self.m.P / self.D(t)

    def B(self, t, x):
        m = self.m; tau = m.T - np.asarray(t, float)
        return (-2 * m.kappa * m.P * m.g_forecast(t, x) + m.mu * (m.kappa * tau + m.P * tau ** 2)) / self.D(t)

    def psi(self, t, phi, x):
        return -(self.A(t) * phi + self.B(t, x)) / self.m.kappa

    def C(self, t, x, n_s=16001, n_z=801, zmax=8.0, grading=3):
        """C(t,x) = P E[f(X_T)^2] - 1/(2 kappa) int_t^T E[B(s,X_s)^2] ds,
        deterministic quadrature (graded s-grid, trapezoid in z). Vectorised in x.
        Converged to ~1e-6: the s-integral needs many nodes (n_s=2001 is off by
        ~3e-5 at x=1 and ~1e-4 at x=2)."""
        m = self.m
        x = np.atleast_1d(np.asarray(x, float))
        z = np.linspace(-zmax, zmax, n_z)
        wz = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi) * (z[1] - z[0])
        wz[0] *= 0.5; wz[-1] *= 0.5
        vT = float(m.sigma2_integral(t, m.T))
        XT = x[:, None] * np.exp(-0.5 * vT + math.sqrt(vT) * z)          # X_{T-}
        _, m2 = m.terminal_moments(XT)
        term = m.P * (m2 * wz).sum(-1)
        u = np.linspace(0, 1, n_s)
        s = t + (m.T - t) * (1 - (1 - u) ** grading)
        integ = np.empty((n_s, x.size))
        for k, sk in enumerate(s):
            v = float(m.sigma2_integral(t, sk))
            Xs = x[:, None] * np.exp(-0.5 * v + math.sqrt(v) * z)
            integ[k] = (self.B(sk, Xs) ** 2 * wz).sum(-1) / (2 * m.kappa)
        trap = _trapz
        return term - trap(integ, s, axis=0)

    def w(self, t, phi, x, C=None):
        if C is None:
            C = self.C(t, x)
        return 0.5 * self.A(t) * phi ** 2 + self.B(t, x) * phi + C


# ============================================================================
# 3. THE 2-D HJB SOLVER
# ============================================================================
@dataclass
class Grid:
    phi_min: float = -1.0
    phi_max: float = 2.0
    n_phi: int = 601
    xi_min: float = -4.5
    xi_max: float = 4.5
    n_xi: int = 301
    n_t: int = 1440
    t_grading: float = 3.0     # 1 = uniform; >1 refines near T (needed: see validation)
    save_every_hour: float = 1.0       # policy/value snapshots: hourly ...
    save_last_hours: float = 4.0       # ... and finer in the last few hours,
    save_last_every: float = 0.1       # where the policy changes fastest
    align_times: bool = True           # snapshot and evaluation times are exact time-grid nodes
    store_snapshots: bool = True       # False: keep only w at t=0 (+ evaluation sets), saves memory
    cn_max_a: float = 1.0              # Crank-Nicolson sub-stepping so that a = v/(2 dxi^2) <= cn_max_a
    t_refine: int = 0                  # halve every time step t_refine times (exactly nested time levels)


class HJBSolver2D:
    def __init__(self, model: Model = Model(), grid: Grid = Grid(), constraint: str = "sell",
                 phi_order: int = 2, time_scheme: str = "strang", eno_bias: float = 1.0,
                 pi_tol: float = 1e-10, pi_maxit: int = 30, verbose: bool = True,
                 eval_sets=None, boundary_x=(0.8, 1.0, 1.25)):
        """phi_order = 1: monotone first-order upwind (provably convergent, O(dphi)).
           phi_order = 2: second-order upwind differences (O(dphi^2), not strictly
                          monotone; validated against phi_order = 1 and Benchmark A)."""
        assert constraint in ("sell", "none") and phi_order in (1, 2)
        assert time_scheme in ("strang", "lie")
        self.m, self.g, self.constraint, self.phi_order = model, grid, constraint, phi_order
        self.time_scheme = time_scheme
        self.eno_bias = eno_bias
        self.pi_tol, self.pi_maxit, self.verbose = pi_tol, pi_maxit, verbose
        self.phi = np.linspace(grid.phi_min, grid.phi_max, grid.n_phi)
        self.xi = np.linspace(grid.xi_min, grid.xi_max, grid.n_xi)
        self.x = np.exp(self.xi)
        self.dphi = self.phi[1] - self.phi[0]
        self.dxi = self.xi[1] - self.xi[0]
        u = np.linspace(0.0, 1.0, grid.n_t + 1)
        t_graded = model.T * (1.0 - (1.0 - u) ** grid.t_grading)
        t_graded[-1] = model.T
        # snapshot times, and the times at which evaluation sets are evaluated directly
        self.snap_targets = np.unique(np.round(np.concatenate([
            np.arange(0.0, model.T + 1e-9, grid.save_every_hour),
            np.arange(model.T - grid.save_last_hours, model.T + 1e-9, grid.save_last_every)]), 9))
        self.eval_sets = {} if eval_sets is None else {
            k: tuple(np.asarray(a, float) for a in v) for k, v in eval_sets.items()}
        eval_times = (np.unique(np.round(np.concatenate([v[0] for v in self.eval_sets.values()]), 9))
                      if self.eval_sets else np.array([]))
        self.eval_times = eval_times
        self.boundary_x = np.asarray(boundary_x, float)
        if grid.align_times:
            # graded grid plus all snapshot/evaluation times as exact nodes (a graded node
            # closer than 1e-6 h to such a time is replaced by it)
            req = np.unique(np.concatenate([self.snap_targets, eval_times, [0.0, model.T]]))
            keep = np.array([np.min(np.abs(req - tt)) > 1e-6 for tt in t_graded])
            self.t = np.unique(np.concatenate([t_graded[keep], req]))
        else:
            self.t = t_graded
        for _ in range(grid.t_refine):
            self.t = np.sort(np.concatenate([self.t, 0.5 * (self.t[1:] + self.t[:-1])]))
        self.diag = {}

    # ---- (a) diffusion in xi, all phi rows at once ----
    def _diffuse(self, w, v, theta=1.0):
        """Solve u_s = 1/2 sigma^2 (u_xixi - u_xi) over a sub-interval with
        integrated variance v. theta = 1: implicit Euler, theta = 0.5: Crank-Nicolson."""
        if v <= 0.0:
            return w
        J, h = self.g.n_xi, self.dxi
        a = 0.5 * v / h ** 2
        self._max_a_raw = max(getattr(self, "_max_a_raw", 0.0), a)
        if theta < 1.0 and a > self.g.cn_max_a:
            # Crank-Nicolson is monotone only for a <= 1 (and a >= |c|, i.e. dxi <= 2):
            # split the sub-step into nsub equal CN steps with a/nsub <= cn_max_a
            nsub = int(np.ceil(a / self.g.cn_max_a))
            self._max_nsub = max(getattr(self, "_max_nsub", 1), nsub)
            for _ in range(nsub):
                w = self._diffuse_once(w, v / nsub, theta)
            return w
        return self._diffuse_once(w, v, theta)

    def _diffuse_once(self, w, v, theta):
        J, h = self.g.n_xi, self.dxi
        a = 0.5 * v / h ** 2
        c = 0.25 * v / h
        # L u = a (u_{j+1} - 2u_j + u_{j-1}) - c (u_{j+1} - u_{j-1});  mirror ghosts at the ends
        Lup = (a - c) * np.ones(J); Llo = (a + c) * np.ones(J); Ldi = -2 * a * np.ones(J)
        Lup[0] = 2 * a; Llo[-1] = 2 * a
        ab = np.zeros((3, J))
        ab[0, 1:] = -theta * Lup[:-1]; ab[1] = 1 - theta * Ldi; ab[2, :-1] = -theta * Llo[1:]
        rhs = w.T                                    # (J, I)
        if theta < 1.0:
            e = 1.0 - theta
            Lw = Ldi[:, None] * rhs
            Lw[:-1] += Lup[:-1, None] * rhs[1:]
            Lw[1:] += Llo[1:, None] * rhs[:-1]
            rhs = rhs + e * Lw
        return solve_banded((1, 1), ab, rhs).T

    # ---- one-sided differences: order 1, or second-order ENO ----
    def _one_sided(self, w):
        """Upwind approximations D^+w (for psi > 0) and D^-w (for psi < 0) and a
        stencil code per node: 0 = first order, 1 = one-sided second order,
        2 = centred.  phi_order = 2 uses second-order ENO: of the two second-order
        stencils containing the upwind cell, take the one with the smaller second
        difference.  This matters for B: w is only C^1 across the no-trade
        boundary (w_phiphi jumps there), and a fixed one-sided stencil that reaches
        across that kink costs O(dphi) accuracy (seen in the sigma=b=0 test)."""
        h = self.dphi
        I = w.shape[0]
        Dp = np.zeros_like(w); Dm = np.zeros_like(w)
        Dp[:-1] = (w[1:] - w[:-1]) / h
        Dm[1:] = (w[1:] - w[:-1]) / h
        cp = np.zeros(w.shape, np.int8); cm = np.zeros(w.shape, np.int8)
        if self.phi_order == 2:
            d2 = np.full_like(w, np.inf)
            d2[1:-1] = np.abs(w[2:] - 2 * w[1:-1] + w[:-2])
            cen = np.zeros_like(w); cen[1:-1] = (w[2:] - w[:-2]) / (2 * h)
            # forward: rows 0..I-3 may use one-sided (needs d2[i+1]); centred needs d2[i] (rows 1..I-2)
            fwd = np.zeros_like(w); fwd[:-2] = (-w[2:] + 4 * w[1:-1] - 3 * w[:-2]) / (2 * h)
            use1 = np.zeros(w.shape, bool); use1[:-2] = d2[1:-1] <= self.eno_bias * d2[:-2]
            use2 = np.zeros(w.shape, bool); use2[1:-2] = ~use1[1:-2]
            Dp = np.where(use1, fwd, np.where(use2, cen, Dp))
            cp = np.where(use1, 1, np.where(use2, 2, 0)).astype(np.int8)
            # backward: rows 2..I-1 one-sided (needs d2[i-1]); centred rows 1..I-2
            bwd = np.zeros_like(w); bwd[2:] = (3 * w[2:] - 4 * w[1:-1] + w[:-2]) / (2 * h)
            use1 = np.zeros(w.shape, bool); use1[2:] = d2[1:-1] <= self.eno_bias * d2[2:]
            use2 = np.zeros(w.shape, bool); use2[2:-1] = ~use1[2:-1]
            Dm = np.where(use1, bwd, np.where(use2, cen, Dm))
            cm = np.where(use1, 1, np.where(use2, 2, 0)).astype(np.int8)
        return Dp, Dm, cp, cm

    # ---- policy from w (upwind, used inside the scheme) ----
    def _upwind_policy(self, w):
        k = self.m.kappa
        Dp, Dm, cp, cm = self._one_sided(w)
        psi_p = np.maximum(-Dp / k, 0.0); psi_p[-1] = 0.0          # state constraint at phi_max
        if self.constraint == "sell":
            psi_m = np.zeros_like(w)
        else:
            psi_m = np.minimum(-Dm / k, 0.0); psi_m[0] = 0.0       # state constraint at phi_min
            take_p = psi_p ** 2 >= psi_m ** 2                      # smaller Hamiltonian
            psi_p = np.where(take_p, psi_p, 0.0)
            psi_m = np.where(take_p, 0.0, psi_m)
        return psi_p, psi_m, cp, cm

    # ---- (b) implicit control step via policy iteration ----
    def _assemble(self, psi_p, psi_m, sp, sm, dt, shape):
        """Banded matrix (2,2) of  w_i - dt [psi^+ D^+ w_i + psi^- D^- w_i]  for a fixed policy."""
        I, J = shape
        h = self.dphi
        cp, cm = dt * psi_p / h, dt * psi_m / h        # cp >= 0, cm <= 0
        di = np.ones(shape); u1 = np.zeros(shape); u2 = np.zeros(shape)
        l1 = np.zeros(shape); l2 = np.zeros(shape)
        m0, m1, m2 = sp == 0, sp == 1, sp == 2            # selling branch, w_i - cp*h*D^+w
        di += np.where(m0, cp, 0) + np.where(m1, 1.5 * cp, 0)
        u1 += np.where(m0, -cp, 0) + np.where(m1, -2 * cp, 0) + np.where(m2, -0.5 * cp, 0)
        u2 += np.where(m1, 0.5 * cp, 0)
        l1 += np.where(m2, 0.5 * cp, 0)
        m0, m1, m2 = sm == 0, sm == 1, sm == 2            # buying branch, w_i - cm*h*D^-w
        di += np.where(m0, -cm, 0) + np.where(m1, -1.5 * cm, 0)
        l1 += np.where(m0, cm, 0) + np.where(m1, 2 * cm, 0) + np.where(m2, 0.5 * cm, 0)
        l2 += np.where(m1, -0.5 * cm, 0)
        u1 += np.where(m2, -0.5 * cm, 0)
        # flatten columns (phi fastest): one long banded system, no coupling across columns
        f = lambda a: a.T.ravel()
        ab = np.zeros((5, I * J))
        ab[0, 2:] = f(u2)[:-2]; ab[1, 1:] = f(u1)[:-1]; ab[2] = f(di)
        ab[3, :-1] = f(l1)[1:]; ab[4, :-2] = f(l2)[2:]
        return ab

    @staticmethod
    def _banded_matvec(ab, v):
        y = ab[2] * v
        y[:-1] += ab[1, 1:] * v[1:]; y[:-2] += ab[0, 2:] * v[2:]
        y[1:] += ab[3, :-1] * v[:-1]; y[2:] += ab[4, :-2] * v[:-2]
        return y

    def _control(self, Wt, dt, w_guess):
        I, J = Wt.shape
        k, mu = self.m.kappa, self.m.mu
        src = Wt + dt * mu * self.phi[:, None]
        f = lambda a: a.T.ravel()
        w = w_guess
        psi_p, psi_m, sp, sm = self._upwind_policy(w)
        change = np.inf
        for it in range(self.pi_maxit):
            ab = self._assemble(psi_p, psi_m, sp, sm, dt, Wt.shape)
            rhs = src + dt * 0.5 * k * (psi_p + psi_m) ** 2
            w_new = solve_banded((2, 2), ab, f(rhs)).reshape(J, I).T
            psi_p_new, psi_m_new, sp, sm = self._upwind_policy(w_new)
            change = max(np.abs(psi_p_new - psi_p).max(), np.abs(psi_m_new - psi_m).max())
            w, psi_p, psi_m = w_new, psi_p_new, psi_m_new
            if change <= self.pi_tol:
                break
        # residual of the nonlinear discrete equation with the policy of the final w
        ab = self._assemble(psi_p, psi_m, sp, sm, dt, Wt.shape)
        rhs = f(src + dt * 0.5 * k * (psi_p + psi_m) ** 2)
        res = float(np.max(np.abs(self._banded_matvec(ab, f(w)) - rhs)) / max(np.max(np.abs(rhs)), 1e-300))
        return w, it + 1, float(change), res

    # ---- output policy (central difference) ----
    def policy_from_w(self, w):
        k, h = self.m.kappa, self.dphi
        wp = np.empty_like(w)
        wp[1:-1] = (w[2:] - w[:-2]) / (2 * h)
        wp[0] = (w[1] - w[0]) / h; wp[-1] = (w[-1] - w[-2]) / h
        psi = -wp / k
        return np.maximum(psi, 0.0) if self.constraint == "sell" else psi

    def _boundary(self, w):
        """phi_b(x) for x in boundary_x: lowest phi where the central w_phi changes sign from
        negative (trading) to non-negative (no trading), linear interpolation in phi and xi."""
        out = np.full(len(self.boundary_x), np.nan)
        for q, xq in enumerate(self.boundary_x):
            xq_ = np.log(xq)
            j = int(np.clip(np.searchsorted(self.xi, xq_) - 1, 0, len(self.xi) - 2))
            lam = (xq_ - self.xi[j]) / self.dxi
            col = (1 - lam) * w[:, j] + lam * w[:, j + 1]
            wp = np.gradient(col, self.dphi)
            idx = np.where((wp[:-1] < 0) & (wp[1:] >= 0))[0]
            if idx.size:
                i = idx[0]
                out[q] = self.phi[i] + self.dphi * (-wp[i]) / (wp[i + 1] - wp[i])
        return out

    def _evaluate_sets(self, tn, w):
        if not self.eval_sets or np.min(np.abs(self.eval_times - tn)) > 1e-6:
            return
        psi = self.policy_from_w(w)
        Iw = Ipsi = None
        for name, (te, pe, xe) in self.eval_sets.items():
            sel = np.abs(te - tn) <= 1e-6
            if not sel.any():
                continue
            if Iw is None:
                Iw = RegularGridInterpolator((self.phi, self.xi), w, bounds_error=False, fill_value=None)
                Ipsi = RegularGridInterpolator((self.phi, self.xi), psi, bounds_error=False, fill_value=None)
            P_ = np.stack([np.clip(pe[sel], self.phi[0], self.phi[-1]),
                           np.clip(np.log(xe[sel]), self.xi[0], self.xi[-1])], -1)
            out = self.eval_out[name]
            out["w"][sel] = Iw(P_)
            ps = Ipsi(P_)
            out["psi"][sel] = np.maximum(ps, 0.0) if self.constraint == "sell" else ps
        self.eval_boundary[round(float(tn), 6)] = self._boundary(w)

    def solve(self):
        m, g = self.m, self.g
        t0 = time.time()
        self._max_a_raw, self._max_nsub = 0.0, 1
        self.eval_out = {k: {"w": np.full(len(v[0]), np.nan), "psi": np.full(len(v[0]), np.nan)}
                         for k, v in self.eval_sets.items()}
        self.eval_boundary = {}
        w = m.terminal_value(self.phi[:, None], self.x[None, :])
        self._evaluate_sets(m.T, w)
        targets = self.snap_targets[::-1]
        keep = g.store_snapshots
        save_t, save_w, save_psi = ([m.T], [w.astype(np.float32)], [self.policy_from_w(w).astype(np.float32)]) \
            if keep else ([], [], [])
        k_target = 1                                   # targets[0] = T already stored
        pi_its, pi_change, pi_res = [], [], []
        n_t = len(self.t) - 1
        for n in range(n_t - 1, -1, -1):
            tn, tn1 = self.t[n], self.t[n + 1]
            dt = tn1 - tn
            if self.time_scheme == "strang":
                # Strang splitting: half diffusion (CN) - full control - half diffusion (CN)
                tm = 0.5 * (tn + tn1)
                w = self._diffuse(w, float(m.sigma2_integral(tm, tn1)), theta=0.5)
                w, its, ch, res = self._control(w, dt, w)
                w = self._diffuse(w, float(m.sigma2_integral(tn, tm)), theta=0.5)
            else:
                # Lie splitting, implicit Euler for both parts
                w = self._diffuse(w, float(m.sigma2_integral(tn, tn1)), theta=1.0)
                w, its, ch, res = self._control(w, dt, w)
            pi_its.append(its); pi_change.append(ch); pi_res.append(res)
            self._evaluate_sets(tn, w)
            if k_target < len(targets) and tn <= targets[k_target] + 1e-9:
                if keep:
                    save_t.append(tn); save_w.append(w.astype(np.float32))
                    save_psi.append(self.policy_from_w(w).astype(np.float32))
                while k_target < len(targets) and targets[k_target] >= tn - 1e-9:
                    k_target += 1
        self.w0 = w                                   # float64 value at t = 0
        if keep:
            if save_t[-1] > 0.0:
                save_t.append(0.0); save_w.append(w.astype(np.float32))
                save_psi.append(self.policy_from_w(w).astype(np.float32))
            self.save_t = np.array(save_t[::-1])
            self.save_w = np.stack(save_w[::-1])      # (n_save, I, J)
            self.save_psi = np.stack(save_psi[::-1])
            self._build_interpolators()
        else:
            self._Iw0 = RectBivariateSpline(self.phi, self.xi, self.w0, kx=3, ky=3, s=0)
        self.cpu_time = time.time() - t0
        self.mean_pi_its = float(np.mean(pi_its))
        self.diag = dict(n_t_effective=n_t, cpu_s=self.cpu_time, pi_its_mean=self.mean_pi_its,
                         pi_its_max=int(np.max(pi_its)), pi_maxit_hits=int(np.sum(np.array(pi_its) >= self.pi_maxit)),
                         pi_final_change_max=float(np.max(pi_change)), pi_rel_residual_max=float(np.max(pi_res)),
                         pi_tol=self.pi_tol, cn_max_a_raw=float(self._max_a_raw), cn_max_substeps=int(self._max_nsub))
        if self.verbose:
            print(f"[HJB {self.constraint}] grid {g.n_phi}x{g.n_xi}, n_t={n_t}: "
                  f"{self.cpu_time:.1f}s, policy iterations/step mean {self.mean_pi_its:.2f} "
                  f"(max {self.diag['pi_its_max']}), max rel. residual {self.diag['pi_rel_residual_max']:.1e}, "
                  f"max CN a {self._max_a_raw:.2f} (sub-steps {self._max_nsub})")
        return self

    def _build_interpolators(self):
        pts = (self.save_t, self.phi, self.xi)
        self._Ipsi = RegularGridInterpolator(pts, self.save_psi, bounds_error=False, fill_value=None)
        self._Iw = RegularGridInterpolator(pts, self.save_w, bounds_error=False, fill_value=None)
        # cubic tensor-product spline of the t=0 slice (light on memory; the cubic
        # RegularGridInterpolator builds one large sparse system on wide grids)
        self._Iw0 = RectBivariateSpline(self.phi, self.xi, self.w0, kx=3, ky=3, s=0)

    def _pts(self, t, phi, x):
        t, phi, x = np.broadcast_arrays(np.asarray(t, float), np.asarray(phi, float), np.asarray(x, float))
        tt = np.clip(t, 0, self.m.T)
        pp = np.clip(phi, self.phi[0], self.phi[-1])
        xx = np.clip(np.log(np.maximum(x, 1e-300)), self.xi[0], self.xi[-1])
        return np.stack([tt, pp, xx], -1)

    def psi(self, t, phi, x):
        """Reference feedback policy psi_ref(t,phi,x) (trilinear interpolation)."""
        P_ = self._pts(t, phi, x)
        out = self._Ipsi(P_.reshape(-1, 3)).reshape(P_.shape[:-1])
        return np.maximum(out, 0.0) if self.constraint == "sell" else out

    def value(self, t, phi, x):
        P_ = self._pts(t, phi, x)
        return self._Iw(P_.reshape(-1, 3)).reshape(P_.shape[:-1])

    def value0(self, phi, x):
        """w(0,phi,x), cubic interpolation of the float64 t=0 slice."""
        phi, x = np.broadcast_arrays(np.asarray(phi, float), np.asarray(x, float))
        pp = np.clip(phi, self.phi[0], self.phi[-1])
        xx = np.clip(np.log(np.maximum(x, 1e-300)), self.xi[0], self.xi[-1])
        return self._Iw0.ev(pp.ravel(), xx.ravel()).reshape(pp.shape)

    def save(self, path):
        np.savez_compressed(path, t=self.save_t, phi=self.phi, xi=self.xi, w=self.save_w,
                            psi=self.save_psi, w0=self.w0, constraint=self.constraint,
                            t_grid=self.t, diag=json.dumps(self.diag))

    @classmethod
    def load(cls, path, model: Model = Model()):
        """Rebuild a solved reference from save() without re-solving:
            refB = HJBSolver2D.load("benchmarkB_reference.npz")"""
        d = np.load(path)
        obj = cls.__new__(cls)
        obj.m, obj.constraint = model, str(d["constraint"])
        obj.phi, obj.xi = d["phi"], d["xi"]
        obj.x = np.exp(obj.xi); obj.dphi = obj.phi[1] - obj.phi[0]; obj.dxi = obj.xi[1] - obj.xi[0]
        obj.save_t, obj.save_w, obj.save_psi, obj.w0 = d["t"], d["w"], d["psi"], d["w0"]
        obj._build_interpolators()
        return obj


class ReferencePolicy:
    """Wrapper with the same contract as the RL agents:
        agent.select_action(state, deterministic=True) -> float,  state = [t, phi, x]."""

    def __init__(self, fn):
        self.fn = fn

    def select_action(self, state, deterministic=True):
        t, phi, x = state
        return float(np.asarray(self.fn(t, phi, x)).ravel()[0])


# ============================================================================
# 4. MONTE CARLO EVALUATION of a feedback policy (same transition as the env)
# ============================================================================
def simulate_policy(m: Model, psi_fn, n_paths=20000, n_steps=1440, seed=0, phi0=None, x0=None,
                    sell_only=False, return_paths=False, Z=None):
    """Exact log-normal X transitions (terminal jump on the last step), Euler for
    phi with psi held constant on each step, cost = sum (phi mu + kappa/2 psi^2) dt
    + P (f(X_T) - phi_T)^2.  psi_fn(t, phi_vec, x_vec) -> psi_vec."""
    rng = np.random.default_rng(seed)
    dt = m.T / n_steps
    t = np.linspace(0, m.T, n_steps + 1)
    phi = np.full(n_paths, m.phi0 if phi0 is None else phi0, float)
    x = np.full(n_paths, m.x0 if x0 is None else x0, float)
    if Z is None:
        Z = rng.standard_normal((n_steps, n_paths))
    cost = np.zeros(n_paths)
    if return_paths:
        PH = np.empty((n_steps + 1, n_paths)); XX = np.empty((n_steps + 1, n_paths))
        PH[0], XX[0] = phi, x
    for n in range(n_steps):
        psi = np.asarray(psi_fn(t[n], phi, x), float)
        if sell_only:
            psi = np.maximum(psi, 0.0)
        cost += (phi * m.mu + 0.5 * m.kappa * psi ** 2) * dt
        v = float(m.sigma2_integral(t[n], t[n + 1])) + (m.b ** 2 if n == n_steps - 1 else 0.0)
        x = x * np.exp(-0.5 * v + math.sqrt(v) * Z[n])
        phi = phi + psi * dt
        if return_paths:
            PH[n + 1], XX[n + 1] = phi, x
    cost += m.P * (m.fprod(x) - phi) ** 2
    out = {"mean": cost.mean(), "se": cost.std(ddof=1) / math.sqrt(n_paths), "costs": cost}
    if return_paths:
        out.update(t=t, phi=PH, x=XX)
    return out


# ============================================================================
# 5. DETERMINISTIC SELL-ONLY SOLUTION (sigma = b = 0) for an independent check
# ============================================================================
def deterministic_sell_only_value(m: Model, F: float, phi0: float = 0.0, n=200001):
    """Exact Pontryagin solution when X is frozen (F_T = F known):
    costate lambda(t) = lambda_T + mu (T - t),  lambda_T = 2P(phi_T - F),
    psi = (-lambda/kappa)^+ ; fixed point in lambda_T solved by bisection.
    (Convex problem => PMP is sufficient.) Returns (cost, t, phi(t), psi(t))."""
    from scipy.optimize import brentq
    t = np.linspace(0, m.T, n)

    def phiT_of(lamT):
        psi = np.maximum(-(lamT + m.mu * (m.T - t)) / m.kappa, 0.0)
        return phi0 + _trapz(psi, t), psi

    def res(lamT):
        return 2 * m.P * (phiT_of(lamT)[0] - F) - lamT

    lamT = brentq(res, -1e4, 1e4, xtol=1e-14)
    phiT, psi = phiT_of(lamT)
    from scipy.integrate import cumulative_trapezoid
    phi = phi0 + cumulative_trapezoid(psi, t, initial=0.0)
    cost = _trapz(phi * m.mu + 0.5 * m.kappa * psi ** 2, t) + m.P * (F - phi[-1]) ** 2
    return cost, t, phi, psi
