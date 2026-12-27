"""
Shared Tan-Tankov buy/sell benchmark: environment, problem placeholders,
exact policy, and evaluation metrics.

IMPORTANT: this module is meant to be imported, unchanged, by every
algorithm implementation (SAC, ZHL-inspired critic+Hamiltonian policy
iteration, Jia-Zhou continuous-time actor-critic). Keeping the environment,
placeholders, exact policy, and evaluation code in exactly one place is
what makes the three algorithms' results directly comparable -- per your
professor's requirement to "use exactly the same test set for all
algorithms" and to report a consistent reproducibility table.

Any agent object passed into the evaluation functions below only needs to
implement one method:

    agent.select_action(state, deterministic=True) -> float

This is the entire contract. Each algorithm module (sac_agent.py, and
whatever you build for ZHL / Jia-Zhou) should expose a class with this
method, wrapping whatever internal actor/critic structure that algorithm
actually uses -- the benchmark module does not need to know anything else
about how a given algorithm is implemented.

Notation used throughout (matches our chat derivation):
    t            : time
    phi_t        : inventory state  (d phi_t = psi_t dt)
    X_t          : wind/price factor state (dX_t = sigma_t X_t dW_t)
    psi_t        : the control / action (unconstrained: buy and sell allowed)
    s_t          : augmented state (t, phi_t, X_t)
    kappa        : market-impact coefficient (renamed from Zhou-Han-Lu's "gamma"
                   to avoid clashing with an RL discount factor)
"""

import numpy as np
import torch
import time
import math

# ============================================================================
# 0. PROBLEM DATA -- REAL, CALIBRATED Tan-Tankov model (Plant 1), taken from
#    your professor's own AC_Tenkov.py example. Time is in HOURS throughout
#    (T_HORIZON=144h = 6 days), replacing the earlier made-up placeholders.
#
#    NOTATION WARNING: AC_Tenkov.py uses "GAMMA" for the market-impact /
#    running-cost weight and "KAPPA" for the terminal-penalty weight -- the
#    OPPOSITE of the convention your professor's later letters standardized
#    on (kappa = market impact, to avoid clashing with an RL discount gamma).
#    Here: KAPPA = market impact (matches this file's earlier convention and
#    the letters), P_TERM = terminal-penalty weight (a NEW, separate
#    parameter our earlier derivation didn't have -- see A_coeff/B_coeff
#    below for the resulting generalization).
# ============================================================================
T_HORIZON = 144.0       # trading horizon T, in HOURS (6 days)
KAPPA = 24 * 8.33        # market-impact weight (AC_Tenkov.py's "GAMMA"), ~200
P_TERM = 100.0           # terminal-penalty weight: u(z) = P_TERM * z^2
                          # (AC_Tenkov.py's P_PEN; their "KAPPA" = 2*P_TERM)

SIGMA0 = 0.040113        # base volatility of X_t (per sqrt-hour)
ETA = 0.004423           # exponential growth rate of volatility (1/hour)
TERMINAL_JUMP_B = 0.308817   # b: terminal unforecastable jump volatility
TAU_STAR = 120.0         # cut-off lead time (hours): X_t is FROZEN
                          # (sigma_t = 0) for t <= T_HORIZON - TAU_STAR,
                          # only starts diffusing in the last TAU_STAR hours
NU_X2 = 0.66020 ** 2      # unconditional variance cap on X_T (sanity check
                          # only -- the sigma2_integral formula below
                          # saturates at this automatically via the cutoff)

X_MIN, X_MAX = 0.46129, 3.94322   # production-function (call-spread) strikes

MU_DRIFT_HR = -0.2 / 24.0   # forward price drift, EUR/MWh per hour (constant)


def mu(t):
    """Deterministic drift mu_t appearing in the running cost phi_s * mu_s.
    Real model: a CONSTANT per-hour drift (not t-dependent)."""
    return MU_DRIFT_HR


def sigma2_integral(t0, t1):
    """
    v = int_{t0}^{t1} sigma_s^2 ds, where sigma_t = sigma_0*exp(eta*(T-t))
    for t > T-tau_star, and sigma_t = 0 otherwise (X_t is frozen before the
    cutoff). Closed form via the antiderivative of sigma_0^2*exp(2*eta*(T-s)),
    restricted to the overlap of [t0,t1] with the "active" region
    (T-tau_star, T] -- this automatically reproduces the NU_X2 saturation
    for any t0 at or before the cutoff, with no separate capping needed.
    """
    cutoff = T_HORIZON - TAU_STAR
    a = max(t0, cutoff)
    b = t1
    if b <= a:
        return 0.0
    return (SIGMA0 ** 2 / (2 * ETA)) * (
        math.exp(2 * ETA * (T_HORIZON - a)) - math.exp(2 * ETA * (T_HORIZON - b))
    )


def _total_forecast_variance(t):
    """theta(t): total remaining variance from t to T (diffusion part via
    sigma2_integral, PLUS the terminal jump variance b^2) -- what g_forecast
    needs as the Black-76 "total variance" input. Note theta(T) = b^2 exactly
    (not 0): even an instant before delivery, the terminal jump's uncertainty
    hasn't resolved yet -- this is a real feature of the model, not a bug."""
    return sigma2_integral(t, T_HORIZON) + TERMINAL_JUMP_B ** 2


def _norm_cdf(z):
    """Standard normal CDF via math.erf (no scipy dependency needed)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _black_call(F, K, v):
    """Black-76 undiscounted call price, scalar. F=forward(=x here), K=strike,
    v=total variance (not annualized vol -- the actual integrated variance)."""
    if v <= 1e-14:
        return max(F - K, 0.0)
    sv = math.sqrt(v)
    d1 = (math.log(F / K) + 0.5 * v) / sv
    d2 = d1 - sv
    return F * _norm_cdf(d1) - K * _norm_cdf(d2)


def fprod(x):
    """
    Production function F_T = fprod(X_T): a call-SPREAD payoff (long call at
    X_MIN, short call at X_MAX, normalized) -- ramps linearly from 0 at
    X_MIN to 1 at X_MAX, flat outside. This is the REAL model's production
    curve (not the earlier sigmoid/linear placeholders).
    """
    x_ = float(x)
    val = (max(x_ - X_MIN, 0.0) - max(x_ - X_MAX, 0.0)) / (X_MAX - X_MIN)
    return torch.as_tensor(val, dtype=torch.float32)


def terminal_penalty(F_T, phi_T):
    """u(F_T - phi_T) = P_TERM * (F_T - phi_T)^2. Generalizes the earlier
    u(z)=(1/2)z^2 special case -- P_TERM is now an independent parameter
    from the market-impact weight KAPPA (see A_coeff/B_coeff)."""
    z = F_T - phi_T
    return P_TERM * z ** 2


def g_forecast(t, x):
    """
    g(theta(t), x) = E[fprod(X_T) | X_t=x]: since fprod is a call-spread
    payoff and X is (conditionally) log-normal with total variance
    theta(t) = _total_forecast_variance(t), this conditional expectation has
    an EXACT closed form via the Black-76 formula (this is the real,
    martingale-consistent forecast -- replacing the earlier linear-fprod
    hack, which was only ever a pipeline-validation stand-in).
    """
    theta = _total_forecast_variance(t)
    x_ = float(x)
    call_spread = (_black_call(x_, X_MIN, theta) - _black_call(x_, X_MAX, theta))
    return call_spread / (X_MAX - X_MIN)


def _mu_weighted_integral(t, weight_fn):
    """int_t^T weight_fn(s) * mu_s ds, via a 50-point trapezoidal rule.
    weight_fn depends on the general terminal-penalty weight P_TERM (see
    A_coeff/B_coeff below) -- factored out so analytical_policy_buy_sell and
    B_coeff share exactly one quadrature implementation."""
    s_grid = np.linspace(t, T_HORIZON, 50)
    integrand = np.array([weight_fn(s) * mu(s) for s in s_grid])
    if hasattr(np, "trapezoid"):
        return np.trapezoid(integrand, s_grid)
    return np.trapz(integrand, s_grid)


def analytical_policy_buy_sell(t, phi, x):
    """
    Closed-form optimal feedback for the unconstrained buy/sell case with a
    GENERAL terminal-penalty weight P_TERM independent of the market-impact
    weight KAPPA:

        psi*(t,phi,x) = [2*KAPPA*P_TERM*(g(theta(t),x)-phi)
                          - int_t^T D(s)*mu_s ds] / (KAPPA * D(t))

        D(s) := KAPPA + 2*P_TERM*(T-s)

    Derived from the same quadratic-ansatz HJB reduction as before, but
    solving the general Riccati equation A'(t)=A(t)^2/KAPPA with terminal
    condition A(T)=2*P_TERM (instead of assuming A(T)=1). VERIFIED to reduce
    EXACTLY to the "Proposition 7" closed-form policy already implemented in
    AC_Tenkov.py's make_presentation_plots (with their GAMMA=KAPPA here and
    their KAPPA=2*P_TERM here) -- checked by hand, not just asserted.

    Special case P_TERM=0.5 reduces to the earlier, simpler formula
        psi*(t,phi,x) = [g(theta(t),x) - phi - (1/kappa) int_t^T (kappa+T-s) mu_s ds]
                        / (kappa + T - t)
    which is a useful additional sanity check if you ever want it.
    """
    def D(s):
        return KAPPA + 2 * P_TERM * (T_HORIZON - s)

    numerator = 2 * KAPPA * P_TERM * (g_forecast(t, x) - phi) - _mu_weighted_integral(t, D)
    denominator = KAPPA * D(t)
    return numerator / denominator


# ============================================================================
# 0b. REFERENCE VALUE FUNCTION  w(t,phi,x) = (1/2)A(t)phi^2 + B(t,x)phi + C(t,x)
#     General terminal-penalty-weight version (Section 1.6 of the 6-Sep
#     feedback generalizes the same way as analytical_policy_buy_sell above).
#     Shared ground truth for the VALUE error metric.
# ============================================================================
def A_coeff(t):
    """A(t) = 2*KAPPA*P_TERM / D(t), D(t)=KAPPA+2*P_TERM*(T-t). Solves the
    Riccati ODE A'(t)=A(t)^2/KAPPA backward from A(T)=2*P_TERM (the general
    terminal condition; A(T)=1 was the P_TERM=0.5 special case)."""
    D_t = KAPPA + 2 * P_TERM * (T_HORIZON - t)
    return 2 * KAPPA * P_TERM / D_t


def B_coeff(t, x):
    """
    B(t,x) = [-2*KAPPA*P_TERM*g(theta(t),x) + int_t^T D(s)*mu_s ds] / D(t),
    D(s) = KAPPA + 2*P_TERM*(T-s).

    Derived via Feynman-Kac on the linear PDE B_t + (1/2)sigma^2x^2 B_xx -
    (A(t)/KAPPA)*B + mu = 0 (this reaction term, absent in the P_TERM=0.5
    special case's simplified formula, is what generalizes it -- solving it
    gives the deterministic integrating factor D(s)/D(t), which is why D(s)
    reappears inside the integral here, exactly as in A_coeff). Reuses
    _mu_weighted_integral with weight_fn=D, the SAME D(s) as
    analytical_policy_buy_sell, so A, B, and psi* stay consistent with each
    other (verified against AC_Tenkov.py's Proposition 7 formula).
    """
    def D(s):
        return KAPPA + 2 * P_TERM * (T_HORIZON - s)

    numerator = -2 * KAPPA * P_TERM * g_forecast(t, x) + _mu_weighted_integral(t, D)
    return numerator / D(t)


def reference_C(t, x, n_paths=2000, seed=2024):
    """
    Monte Carlo (Feynman-Kac) estimate of C(t,x), solving
        C_t + (1/2) sigma_t^2 x^2 C_xx - B(t,x)^2 / (2*kappa) = 0,
        C(T,x) = P_TERM * fprod(x)^2
    via
        C(t,x) = E_{t,x}[ P_TERM*fprod(X_T)^2 - int_t^T B(s,X_s)^2/(2*kappa) ds ].

    Generalizes the earlier (1/2)*fprod(x)^2 terminal condition to the real
    model's independent terminal-penalty weight P_TERM.

    Simulates n_paths independent copies of X from (t,x) to T using the
    SAME exact log-normal transition as TanTankovEnv.step (no control
    involved -- X's dynamics don't depend on psi), on an hourly grid.

    Returns (mean, se, ci95_halfwidth) -- report the CI so it's possible to
    tell "the value error is large because the critic is wrong" apart from
    "the reference C itself is still Monte-Carlo-noisy."
    """
    rng = np.random.default_rng(seed)
    # hourly grid from t to T (matches the natural resolution of this model;
    # T_HORIZON and t are already in hours)
    n_steps = max(1, int(round(T_HORIZON - t)))
    dt_local = (T_HORIZON - t) / n_steps
    time_grid = t + dt_local * np.arange(n_steps + 1)

    vals = np.empty(n_paths)
    for m in range(n_paths):
        x_cur = x
        running_integral = 0.0
        for k in range(n_steps):
            t_k, t_k1 = time_grid[k], time_grid[k + 1]
            # accumulate B(s,X_s)^2/(2 kappa) ds via a left-Riemann sum on
            # this sub-step (uses B_coeff, the SAME closed form as above)
            running_integral += (B_coeff(t_k, x_cur) ** 2) / (2 * KAPPA) * dt_local
            v = sigma2_integral(t_k, t_k1)
            xi = rng.standard_normal()
            x_cur = x_cur * np.exp(-0.5 * v + np.sqrt(v) * xi)
        F_T = fprod(x_cur).item()
        vals[m] = P_TERM * F_T ** 2 - running_integral

    mean = vals.mean()
    se = vals.std(ddof=1) / np.sqrt(n_paths)
    return mean, se, 1.96 * se


def reference_value_function(t, phi, x, n_paths=2000, seed=2024):
    """
    w(t,phi,x) = (1/2)A(t)phi^2 + B(t,x)phi + C(t,x), the TRUE, unregularized
    optimal value function -- ground truth for the value-error metric,
    exactly analogous to analytical_policy_buy_sell for the policy error.

    A(t), B(t,x) are exact closed forms (no Monte Carlo noise); only C(t,x)
    is estimated (Route 1, Feynman-Kac Monte Carlo). Returns (w_hat, se, ci95)
    -- se/ci95 are inherited directly from C's estimate, since A*phi^2/2 and
    B*phi are deterministic given (t,phi,x).
    """
    A = A_coeff(t)
    B = B_coeff(t, x)
    C_mean, C_se, C_ci95 = reference_C(t, x, n_paths=n_paths, seed=seed)
    w = 0.5 * A * phi ** 2 + B * phi + C_mean
    return w, C_se, C_ci95


# ============================================================================
# 1. ENVIRONMENT  (shared simulator, used to collect training data AND to
#    evaluate every algorithm)
# ============================================================================
class TanTankovEnv:
    """
    A minimal Gym-like simulator for the discretized Tan-Tankov buy/sell
    problem. One "episode" = one full trajectory from t=0 to t=T on a fixed
    time grid with step dt.

    State returned to the agent: s = (t, phi, x) -- the 3-dim input every
    algorithm's actor/critic (or equivalent) should be built around.
    """

    def __init__(self, T=T_HORIZON, N=144, kappa=KAPPA, sigma0=SIGMA0, seed=None):
        self.T = T
        self.N = N
        self.dt = T / N
        self.kappa = kappa
        self.sigma0 = sigma0
        self.rng = np.random.default_rng(seed)

    def reset(self, t0=None, phi0=None, x0=None):
        """
        Start an episode/rollout. With no arguments: t=0, phi=0, X_0=1.0
        (deterministic -- matches AC_Tenkov.py's WindTradingEnv.reset(),
        replacing the earlier random-X_0 placeholder). This is what train()
        and the existing evaluation functions rely on.

        Passing t0/phi0/x0 starts the simulated path from an ARBITRARY
        state instead -- needed for the value-error rollout estimator,
        which must simulate forward from whatever (t,phi,x) a test point
        specifies, not just from t=0. self.n is set consistently with t0 so
        that `done` still triggers exactly at t=T (assumes t0 lands exactly
        on the time grid t_n=n*dt).
        """
        if t0 is None:
            self.n = 0
            self.t = 0.0
            self.phi = 0.0
            self.x = 1.0   # X_0 = 1.0, deterministic (real model)
        else:
            self.n = int(round(t0 / self.dt))
            self.t = t0
            self.phi = 0.0 if phi0 is None else phi0
            self.x = 1.0 if x0 is None else x0
        return np.array([self.t, self.phi, self.x], dtype=np.float32)

    def step(self, psi):
        """
        Exact simulation of X (per your professor's correction) plus an exact
        Euler step of phi (exact here too, since psi is held constant over
        the interval so d(phi)=psi*dt integrates exactly), and the discretized
        reward. This implements:

            r_n = -(phi_n * mu_{t_n} + kappa/2 * psi_n^2) * dt
                  - done * u(F_T - phi_{n+1})

            v_n = int_{t_n}^{t_{n+1}} sigma_s^2 ds
            X_{n+1} = X_n * exp(-0.5*v_n + sqrt(v_n)*xi_n),  xi_n ~ N(0,1)

            On the LAST transition (to T), v_{N-1} is replaced by
            v_{N-1} + b^2, injecting the terminal variance b^2.

            phi_{n+1} = phi_n + psi_n * dt
            t_{n+1} = t_n + dt
        """
        psi = float(np.clip(psi, -1e6, 1e6))  # just a numerical safety clip

        # ---- running cost / reward, Delta-t scaled ----
        running_cost = (self.phi * mu(self.t) + 0.5 * self.kappa * psi ** 2) * self.dt
        reward = -running_cost

        # ---- exact simulation of X over [t_n, t_{n+1}] ----
        t_next = self.t + self.dt
        is_last_step = (self.n + 1) >= self.N  # this step lands exactly at T

        v_n = sigma2_integral(self.t, t_next)
        if is_last_step:
            v_n = v_n + TERMINAL_JUMP_B ** 2   # inject terminal jump variance b^2

        xi = self.rng.standard_normal()
        x_next = self.x * np.exp(-0.5 * v_n + np.sqrt(v_n) * xi)

        # ---- phi is exact given psi held constant over [t_n, t_{n+1}] ----
        phi_next = self.phi + psi * self.dt                    # dphi = psi dt

        # ---- numerical safety clips (NOT a model change): bounds match
        # AC_Tenkov.py's own WindTradingEnv exactly (phi in [-2,2], X in
        # [0.01,4.5]) -- these only ever bind for a clearly untrained/
        # still-exploring policy; a sensible trained policy stays well
        # inside them (phi should track F_t in roughly [0,1]). Their
        # purpose is purely to stop early-training divergence from
        # compounding through the terminal penalty P_TERM*(F_T-phi_T)^2,
        # not to change the economics of the problem.
        phi_next = float(np.clip(phi_next, -2.0, 2.0))
        x_next = float(np.clip(x_next, 0.01, 4.5))

        self.n += 1
        done = self.n >= self.N

        if done:
            F_T = fprod(x_next).item()
            reward -= terminal_penalty(F_T, phi_next)

        self.t, self.phi, self.x = t_next, phi_next, x_next
        next_state = np.array([self.t, self.phi, self.x], dtype=np.float32)

        return next_state, reward, done


# ============================================================================
# 2. EVALUATION  (Section 5.6 of the 6-Sep feedback: minimum validation).
#    Shared across every algorithm -- each only needs to expose
#    agent.select_action(state, deterministic=True) -> float
# ============================================================================
def _coverage_test_set(env, n_test_points=1000, seed=123):
    """(b) Coverage distribution nu: sample (t,phi,x) uniformly over a fixed
    range covering the relevant state domain -- checks generalization, not
    just accuracy where the optimal policy happens to spend time.

    Ranges updated to the real model's scales: t in [0,T_HORIZON] hours,
    x roughly spanning [X_MIN,X_MAX] (the production-relevant range of the
    latent wind factor, with a little slack either side), phi over a
    plausible inventory range (matching the +-2 clip used in
    AC_Tenkov.py's WindTradingEnv)."""
    rng = np.random.default_rng(seed)
    ts = rng.uniform(0, env.T, n_test_points)
    phis = rng.uniform(-2, 2, n_test_points)
    xs = rng.uniform(0.3, 4.2, n_test_points)
    return ts, phis, xs


def _occupancy_test_set(env, n_test_points=1000, seed=123):
    """(a) State-occupancy distribution nu: simulate many trajectories under
    the EXACT policy psi*, collect visited (t,phi,x), and use those as the
    test set. This is the economically relevant metric -- error where the
    controlled system actually spends time."""
    rng = np.random.default_rng(seed)
    ts_all, phis_all, xs_all = [], [], []
    n_paths = max(1, n_test_points // env.N + 1)
    local_env = TanTankovEnv(T=env.T, N=env.N, kappa=env.kappa, sigma0=env.sigma0,
                              seed=int(rng.integers(0, 2**31 - 1)))
    for _ in range(n_paths):
        s = local_env.reset()
        for _ in range(env.N):
            t, phi, x = s
            psi_star = analytical_policy_buy_sell(t, phi, x)
            ts_all.append(t); phis_all.append(phi); xs_all.append(x)
            s, _, done = local_env.step(psi_star)
            if done:
                break
    ts_all = np.array(ts_all[:n_test_points])
    phis_all = np.array(phis_all[:n_test_points])
    xs_all = np.array(xs_all[:n_test_points])
    return ts_all, phis_all, xs_all


def _policy_errors_on_test_set(agent, ts, phis, xs):
    """Returns (psi_hat array, psi_star array) on a given test set, using the
    actor's deterministic representative (Section 5.5, last bullet)."""
    psi_hat = np.empty_like(ts)
    psi_star = np.empty_like(ts)
    for i, (t, phi, x) in enumerate(zip(ts, phis, xs)):
        s = np.array([t, phi, x], dtype=np.float32)
        psi_hat[i] = agent.select_action(s, deterministic=True)
        psi_star[i] = analytical_policy_buy_sell(t, phi, x)
    return psi_hat, psi_star


def _rms(x):
    """Root-mean-square of an array: sqrt(mean(x^2)). Used to report the
    natural magnitude of psi* and psi_hat SEPARATELY (not just their
    difference) -- e.g. if rms(psi_hat) << rms(psi*), the agent is trading
    too conservatively; if >>, too aggressively."""
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def evaluate_policy_error(agent, env, n_test_points=1000, seed=123):
    """
    Reports BOTH required L^2 policy errors (Section 5.6):
      - occupancy-weighted L^2 error (principal metric)
      - coverage L^2 error (diagnostic of generalization)
    plus the relative empirical policy error (only when the denominator
    is not close to zero), and the RMS magnitude of psi* and psi_hat
    SEPARATELY on each test set (not just their difference) -- lets you see
    whether a small/large L^2 error corresponds to a genuinely small/large
    signal, addressing the same caveat as the relative-error guard.
    """
    ts_occ, phis_occ, xs_occ = _occupancy_test_set(env, n_test_points, seed)
    psi_hat_occ, psi_star_occ = _policy_errors_on_test_set(agent, ts_occ, phis_occ, xs_occ)
    l2_occupancy = np.sqrt(np.mean((psi_hat_occ - psi_star_occ) ** 2))

    ts_cov, phis_cov, xs_cov = _coverage_test_set(env, n_test_points, seed)
    psi_hat_cov, psi_star_cov = _policy_errors_on_test_set(agent, ts_cov, phis_cov, xs_cov)
    l2_coverage = np.sqrt(np.mean((psi_hat_cov - psi_star_cov) ** 2))

    denom = np.sqrt(np.sum(psi_star_occ ** 2))
    rel_error = None
    if denom > 1e-6:
        rel_error = np.sqrt(np.sum((psi_hat_occ - psi_star_occ) ** 2)) / denom

    return {
        "l2_occupancy": l2_occupancy,
        "l2_coverage": l2_coverage,
        "relative_error": rel_error,
        "rms_psi_star_occ": _rms(psi_star_occ),
        "rms_psi_hat_occ": _rms(psi_hat_occ),
        "rms_psi_star_cov": _rms(psi_star_cov),
        "rms_psi_hat_cov": _rms(psi_hat_cov),
    }


def evaluate_policy_error_detailed(agent, env, n_test_points=1000, seed=123):
    """
    Superset of evaluate_policy_error: ALSO returns the raw per-point arrays
    (t, phi, x, psi_hat, psi_star) for both the occupancy and coverage test
    sets. Save these (e.g. via np.savez) and you can later build a heatmap
    over (t,X), stratify error by region (e.g. near X_MIN/X_MAX or near
    t=0/T), or recompute any summary statistic -- all WITHOUT retraining or
    re-querying the agent, since everything needed is in these arrays.
    """
    summary = evaluate_policy_error(agent, env, n_test_points, seed)

    ts_occ, phis_occ, xs_occ = _occupancy_test_set(env, n_test_points, seed)
    psi_hat_occ, psi_star_occ = _policy_errors_on_test_set(agent, ts_occ, phis_occ, xs_occ)

    ts_cov, phis_cov, xs_cov = _coverage_test_set(env, n_test_points, seed)
    psi_hat_cov, psi_star_cov = _policy_errors_on_test_set(agent, ts_cov, phis_cov, xs_cov)

    summary.update({
        "occ_t": ts_occ, "occ_phi": phis_occ, "occ_x": xs_occ,
        "occ_psi_hat": psi_hat_occ, "occ_psi_star": psi_star_occ,
        "cov_t": ts_cov, "cov_phi": phis_cov, "cov_x": xs_cov,
        "cov_psi_hat": psi_hat_cov, "cov_psi_star": psi_star_cov,
    })
    return summary


def rollout_value_estimate(agent, env, t, phi, x, n_paths=200, seed=321):
    """
    V_hat(t,phi,x): Monte Carlo rollout under the agent's DETERMINISTIC
    policy, starting from an ARBITRARY state (t,phi,x) -- Option 1 from the
    value-error discussion. Reuses TanTankovEnv.reset(t0,phi0,x0) (added
    specifically for this) rather than the critic network directly, so this
    number has NO entropy contamination and is directly comparable to
    reference_value_function's w(t,phi,x), exactly mirroring how
    evaluate_unregularized_cost avoids using episode_reward.

    Only requires agent.select_action(state, deterministic=True) -- the
    same contract as every other evaluation function, so this works
    unchanged for SAC, the ZHL-inspired method, or Jia-Zhou once each
    exposes that method.

    Returns (mean, se, ci95_halfwidth).
    """
    rng = np.random.default_rng(seed)
    costs = np.empty(n_paths)
    for m in range(n_paths):
        local_env = TanTankovEnv(T=env.T, N=env.N, kappa=env.kappa, sigma0=env.sigma0,
                                  seed=int(rng.integers(0, 2**31 - 1)))
        s = local_env.reset(t0=t, phi0=phi, x0=x)
        total_cost = 0.0
        n_steps_remaining = local_env.N - local_env.n
        for _ in range(n_steps_remaining):
            t_, phi_, x_ = s
            psi = agent.select_action(s, deterministic=True)
            total_cost += (phi_ * mu(t_) + 0.5 * local_env.kappa * psi ** 2) * local_env.dt
            s, r, done = local_env.step(psi)
            if done:
                _, phi_next, x_next = s
                total_cost += terminal_penalty(fprod(x_next).item(), phi_next)
        costs[m] = total_cost
    mean = costs.mean()
    se = costs.std(ddof=1) / np.sqrt(n_paths)
    return mean, se, 1.96 * se


def evaluate_value_error(agent, env, n_test_points=100, n_ref_paths=1000,
                          n_rollout_paths=100, seed=123):
    """
    ||V_hat - w||_{L^2(nu)}, under BOTH the occupancy and coverage
    distributions -- the value-error analogue of evaluate_policy_error.

    NOTE ON COST: unlike the policy error (one forward pass per test point),
    this needs a full Monte Carlo rollout AND a full Monte Carlo reference
    estimate AT EVERY test point, so n_test_points is kept much smaller by
    default (100, not 1000) -- increase only if you can afford the runtime.
    """
    def _errors_on(ts, phis, xs):
        v_hat = np.empty_like(ts)
        w_ref = np.empty_like(ts)
        for i, (t, phi, x) in enumerate(zip(ts, phis, xs)):
            v_hat[i], _, _ = rollout_value_estimate(
                agent, env, t, phi, x, n_paths=n_rollout_paths, seed=seed + i)
            w_ref[i], _, _ = reference_value_function(
                t, phi, x, n_paths=n_ref_paths, seed=seed + 10_000 + i)
        return v_hat, w_ref

    ts_occ, phis_occ, xs_occ = _occupancy_test_set(env, n_test_points, seed)
    v_hat_occ, w_occ = _errors_on(ts_occ, phis_occ, xs_occ)
    l2_occupancy = np.sqrt(np.mean((v_hat_occ - w_occ) ** 2))

    ts_cov, phis_cov, xs_cov = _coverage_test_set(env, n_test_points, seed)
    v_hat_cov, w_cov = _errors_on(ts_cov, phis_cov, xs_cov)
    l2_coverage = np.sqrt(np.mean((v_hat_cov - w_cov) ** 2))

    return {"l2_occupancy": l2_occupancy, "l2_coverage": l2_coverage}


def evaluate_unregularized_cost(agent, env, n_episodes=200, seed=456):
    """
    Report the ORIGINAL, unregularized Tan-Tankov cost of the trained
    (deterministic) policy -- i.e. Eq. (1), with NO entropy term added
    (entropy is an SAC-specific training device; it must not leak into
    this comparison, and it is simply irrelevant for non-entropic
    algorithms like the ZHL-inspired or Jia-Zhou methods).
    Returns mean cost, standard error, and a 95% CI half-width.
    """
    rng = np.random.default_rng(seed)
    local_env = TanTankovEnv(T=env.T, N=env.N, kappa=env.kappa, sigma0=env.sigma0,
                              seed=int(rng.integers(0, 2**31 - 1)))
    costs = []
    for _ in range(n_episodes):
        s = local_env.reset()
        total_cost = 0.0
        for _ in range(local_env.N):
            t, phi, x = s
            psi = agent.select_action(s, deterministic=True)
            total_cost += (phi * mu(t) + 0.5 * local_env.kappa * psi ** 2) * local_env.dt
            s, r, done = local_env.step(psi)
            if done:
                t_next, phi_next, x_next = s
                F_T = fprod(x_next).item()
                total_cost += terminal_penalty(F_T, phi_next)
        costs.append(total_cost)
    costs = np.array(costs)
    mean_cost = costs.mean()
    se = costs.std(ddof=1) / np.sqrt(len(costs))
    ci95 = 1.96 * se
    return {"mean_cost": mean_cost, "se": se, "ci95_halfwidth": ci95}


def paired_cost_gap(agent, env, n_paths=200, seed=789, baseline="continuous", solver=None):
    """
    baseline="continuous" (default, unchanged): compare against the continuous-time
    psi*. baseline="discrete": compare against psi*,N, the exact optimum of the
    DISCRETE problem on this env's grid -- the mean paired difference is then
    exactly the RL error e_RL^N = J_N(psi_hat) - V^N_0 (solver is built once if
    not passed in).

    "Out-of-sample cost gap against the exact policy on common paths":
    simulate the SAME random seeds under both the learned (deterministic)
    policy and the exact psi* policy, so the only difference between the two
    cost realizations is the policy -- then report the paired mean
    difference, standard error, and 95% CI. A statistically significant
    NEGATIVE gap (learned policy beating psi*) signals a benchmark
    inconsistency, not a genuinely better policy -- see the fprod/g_forecast
    martingale-consistency note above.
    """
    if baseline == "discrete":
        if solver is None:
            solver = solve_discrete_exact_policy(env.N, x_grid=_make_x_grid(n_points=1921))
        baseline_policy = lambda t, phi, x: psi_star_discrete(solver, t, phi, x)
    elif baseline == "continuous":
        baseline_policy = lambda t, phi, x: analytical_policy_buy_sell(t, phi, x)
    else:
        raise ValueError("baseline must be 'continuous' or 'discrete'")

    diffs = []
    for k in range(n_paths):
        path_seed = seed + k
        env_learned = TanTankovEnv(T=env.T, N=env.N, kappa=env.kappa,
                                    sigma0=env.sigma0, seed=path_seed)
        s = env_learned.reset()
        cost_learned = 0.0
        for _ in range(env_learned.N):
            t, phi, x = s
            psi = agent.select_action(s, deterministic=True)
            cost_learned += (phi * mu(t) + 0.5 * env_learned.kappa * psi ** 2) * env_learned.dt
            s, r, done = env_learned.step(psi)
            if done:
                _, phi_next, x_next = s
                cost_learned += terminal_penalty(fprod(x_next).item(), phi_next)

        env_exact = TanTankovEnv(T=env.T, N=env.N, kappa=env.kappa,
                                  sigma0=env.sigma0, seed=path_seed)
        s = env_exact.reset()
        cost_exact = 0.0
        for _ in range(env_exact.N):
            t, phi, x = s
            psi = baseline_policy(float(t), float(phi), float(x))
            cost_exact += (phi * mu(t) + 0.5 * env_exact.kappa * psi ** 2) * env_exact.dt
            s, r, done = env_exact.step(psi)
            if done:
                _, phi_next, x_next = s
                cost_exact += terminal_penalty(fprod(x_next).item(), phi_next)

        diffs.append(cost_learned - cost_exact)

    diffs = np.array(diffs)
    mean_diff = diffs.mean()
    se = diffs.std(ddof=1) / np.sqrt(len(diffs))
    ci95 = 1.96 * se
    return {"mean_diff": mean_diff, "se": se, "ci95_halfwidth": ci95}


# ============================================================================
# DISCRETE-GRID EXACT POLICY  psi*_N(t_n, phi, x)
#
# The TRUE optimum achievable by any policy constrained to be piecewise
# constant on the N-step grid -- distinct from both psi* (continuous-time,
# unconstrained) and psi_hat (what SAC learned). Solved by backward dynamic
# programming (a discrete analogue of the continuous A(t),B(t,x) derivation),
# NOT by the continuous HJB PDE. This is what makes the RL-error /
# discretization-error decomposition possible:
#
#     psi_hat - psi*  =  (psi_hat - psi*_N)  +  (psi*_N - psi*)
#                          "RL error"            "discretization error"
#
# Derivation (quadratic ansatz w_n = (1/2)A_n phi^2 + B_n(x) phi + C_n(x),
# backward Bellman recursion over the grid):
#
#     A_n = kappa*A_{n+1} / (kappa + A_{n+1}*dt),         A_N = 2*P_TERM
#     B_n(x) = mu(t_n)*dt + (A_n/A_{n+1}) * Bbar_{n+1}(x), B_N(x) = -2*P_TERM*fprod(x)
#     Bbar_{n+1}(x) := E[B_{n+1}(X_{n+1}) | X_n=x]
#     psi*_N(t_n,phi,x) = -(A_{n+1}*phi + Bbar_{n+1}(x)) / (kappa + A_{n+1}*dt)
#
# As dt -> 0, this reduces to the continuous A(t), B(t,x), psi* exactly --
# verified numerically in verify_discrete_matches_continuous() below.
#
# B_n(x), C_n(x) are represented on a fixed grid in x (log-spaced, since X
# is log-normal) and conditional expectations E[B_{n+1}(X_{n+1})|X_n=x] are
# computed via Gauss-Hermite quadrature against the EXACT one-step
# log-normal transition (the same transition TanTankovEnv.step uses) --
# no Monte Carlo noise, no retraining, just numerical integration.
# ============================================================================

_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(20)
# Gauss-Hermite is for integrals of the form int f(z) exp(-z^2) dz; rescale
# nodes/weights once here so they integrate E[f(Z)] for Z~N(0,1) directly:
_GH_Z = _GH_NODES * np.sqrt(2.0)
_GH_W = _GH_WEIGHTS / np.sqrt(np.pi)


def _make_x_grid(n_points=241, x_min=0.02, x_max=12.0):
    """Log-spaced grid in x -- appropriate since X is log-normal and most
    of its mass concentrates over a few orders of magnitude around 1."""
    return np.exp(np.linspace(np.log(x_min), np.log(x_max), n_points))


def _conditional_expectation(values_on_grid, x_grid, x_query, v):
    """
    E[g(X_{n+1}) | X_n=x_query], where g is given by its values on x_grid
    (linearly interpolated in log-x, matching the grid spacing) and
    X_{n+1} = x_query * exp(-v/2 + sqrt(v)*Z), Z~N(0,1), v = sigma2_integral
    over this step (exactly TanTankovEnv's own one-step transition).

    v=0 (frozen region, before the forecast cutoff): no randomness, the
    conditional expectation is just g(x_query) itself.
    """
    x_query = np.asarray(x_query, dtype=float)
    if v <= 1e-14:
        return np.interp(np.log(x_query), np.log(x_grid), values_on_grid)
    # Gauss-Hermite quadrature over the 20 nodes, vectorized over x_query
    x_next = x_query[..., None] * np.exp(-0.5 * v + np.sqrt(v) * _GH_Z[None, :])
    vals = np.interp(np.log(x_next).ravel(), np.log(x_grid), values_on_grid).reshape(x_next.shape)
    return (vals * _GH_W[None, :]).sum(axis=-1)


def solve_discrete_exact_policy(N, x_grid=None):
    """
    Backward-solves the discrete-grid exact value function coefficients
    A_n (scalar), B_n(x), C_n(x) for n=0,...,N on a fixed x-grid, for a
    problem with T_HORIZON and N steps (dt = T_HORIZON/N).

    Returns a dict: {"N":N, "dt":dt, "x_grid":x_grid, "A":A (array, len N+1),
    "B":B (array, shape (N+1, len(x_grid))), "t_grid": array of t_n}.
    This is a genuine numerical PDE-style solve (backward induction with a
    function of x at every step) -- NOT Monte Carlo, no sampling noise.
    """
    if x_grid is None:
        x_grid = _make_x_grid()
    dt = T_HORIZON / N
    t_grid = dt * np.arange(N + 1)

    A = np.zeros(N + 1)
    B = np.zeros((N + 1, len(x_grid)))
    C = np.zeros((N + 1, len(x_grid)))

    fprod_grid = np.array([fprod(x).item() for x in x_grid])
    A[N] = 2 * P_TERM
    B[N] = -2 * P_TERM * fprod_grid
    C[N] = P_TERM * fprod_grid ** 2

    for n in range(N - 1, -1, -1):
        v = sigma2_integral(t_grid[n], t_grid[n + 1])
        if n + 1 == N:
            v += TERMINAL_JUMP_B ** 2  # terminal unforecastable jump -- only on
            # the very last step, exactly mirroring TanTankovEnv.step's
            # `if is_last_step: v_n += TERMINAL_JUMP_B**2`. Missing this was
            # the bug behind the ~0.001 residual that refused to shrink with
            # grid/quadrature refinement in verify_discrete_matches_continuous.
        B_next = B[n + 1]
        C_next = C[n + 1]
        Bbar = _conditional_expectation(B_next, x_grid, x_grid, v)
        Cbar = _conditional_expectation(C_next, x_grid, x_grid, v)

        A_next = A[n + 1]
        A[n] = KAPPA * A_next / (KAPPA + A_next * dt)
        B[n] = mu(t_grid[n]) * dt + (A[n] / A_next) * Bbar
        C[n] = Cbar - dt * Bbar ** 2 / (2 * (KAPPA + A_next * dt))

    return {"N": N, "dt": dt, "x_grid": x_grid, "t_grid": t_grid, "A": A, "B": B, "C": C}


def discrete_optimal_value(solver, phi=0.0, x=1.0, n=0):
    """
    V^N_n(phi, x) = (1/2) A_n phi^2 + B_n(x) phi + C_n(x): the optimal cost-to-go of the
    DISCRETE control problem (piecewise-constant psi on the N-step grid) that SAC solves
    in the limit of perfect learning. At the start (n=0, phi0=0, X0=1) this is V^N_0,
    the quantity needed for the RL / discretization error decomposition.
    """
    lx = np.log(solver["x_grid"])
    Bx = np.interp(np.log(x), lx, solver["B"][n])
    Cx = np.interp(np.log(x), lx, solver["C"][n])
    return 0.5 * solver["A"][n] * phi ** 2 + Bx * phi + Cx


def discrete_value_sequence(Ns, phi=0.0, x=1.0, x_grid_points=481):
    """V^N_0 for a list of grid sizes N (solves one backward recursion per N)."""
    out = {}
    for N in Ns:
        solver = solve_discrete_exact_policy(N, x_grid=_make_x_grid(n_points=x_grid_points))
        out[N] = float(discrete_optimal_value(solver, phi=phi, x=x, n=0))
    return out


def psi_star_discrete(solver, t, phi, x):
    """
    Query psi*_N(t,phi,x) from a solver dict built by solve_discrete_exact_policy.
    t should (approximately) land on the solver's grid; the nearest grid
    point is used.
    """
    N, dt = solver["N"], solver["dt"]
    n = int(round(t / dt))
    n = max(0, min(N - 1, n))
    v = sigma2_integral(solver["t_grid"][n], solver["t_grid"][n + 1])
    if n + 1 == N:
        v += TERMINAL_JUMP_B ** 2  # same fix as in solve_discrete_exact_policy
    Bbar = _conditional_expectation(solver["B"][n + 1], solver["x_grid"], np.array([x]), v)[0]
    A_next = solver["A"][n + 1]
    return -(A_next * phi + Bbar) / (KAPPA + A_next * dt)


def verify_discrete_matches_continuous(N=2000, n_checks=20, seed=0):
    """
    Sanity check: as N grows large (dt -> 0), psi*_N should converge to the
    continuous-time psi* (analytical_policy_buy_sell). Run this once before
    trusting solve_discrete_exact_policy -- if it doesn't pass, there is a
    bug in the discrete recursion, not just approximation error.
    """
    solver = solve_discrete_exact_policy(N)
    rng = np.random.default_rng(seed)
    max_diff = 0.0
    for _ in range(n_checks):
        t = rng.uniform(0, T_HORIZON * 0.95)
        phi = rng.uniform(-1, 1)
        x = rng.uniform(0.5, 3.5)
        p_discrete = psi_star_discrete(solver, t, phi, x)
        p_continuous = analytical_policy_buy_sell(t, phi, x)
        max_diff = max(max_diff, abs(p_discrete - p_continuous))
    print(f"N={N}: max |psi*_N - psi*| over {n_checks} random points = {max_diff:.4f}")
    return max_diff



# ============================================================================
# DETERMINISTIC continuous-time reference and the discretization-error table
#
# reference_C_quadrature computes C(t,x) = w(t,0,x) from the Feynman-Kac formula
#     C(t,x) = E[ P fprod(X_T)^2 - int_t^T B(s,X_s)^2 / (2 kappa) ds ]
# by DETERMINISTIC quadrature (normal density on a z-grid; time grid clustered
# near T, where B(s,x) varies on the short time scale kappa/(2P) ~ 1 hour). No
# Monte Carlo noise, unlike reference_C -- use this for value errors and for the
# discretization error e_disc = V^N_0 - w.
# ============================================================================
_verf = np.vectorize(math.erf)


def _Phi_vec(z):
    return 0.5 * (1.0 + _verf(z / np.sqrt(2.0)))


def _black_call_vec(F, K, v):
    sv = np.sqrt(v)
    d1 = (np.log(F / K) + 0.5 * v) / sv
    return F * _Phi_vec(d1) - K * _Phi_vec(d1 - sv)


def _fprod_vec(x):
    return (np.maximum(x - X_MIN, 0.0) - np.maximum(x - X_MAX, 0.0)) / (X_MAX - X_MIN)


def _B_vec(s, x):
    """B(s,x) for scalar s and array x (same formula as B_coeff)."""
    def D(u):
        return KAPPA + 2 * P_TERM * (T_HORIZON - u)
    theta = _total_forecast_variance(s)
    g = (_black_call_vec(x, X_MIN, theta) - _black_call_vec(x, X_MAX, theta)) / (X_MAX - X_MIN)
    return (-2 * KAPPA * P_TERM * g + _mu_weighted_integral(s, D)) / D(s)


def reference_C_quadrature(t=0.0, x=1.0, n_s=4001, n_z=1601, zmax=8.0, grading=3):
    """w(t, phi=0, x) = C(t,x) by deterministic quadrature (see block comment)."""
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    z = np.linspace(-zmax, zmax, n_z)
    pdf = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    vT = sigma2_integral(t, T_HORIZON) + TERMINAL_JUMP_B ** 2
    XT = x * np.exp(-0.5 * vT + np.sqrt(vT) * z)
    term_T = P_TERM * trap(_fprod_vec(XT) ** 2 * pdf, z)
    u = np.linspace(0.0, 1.0, n_s)
    s_grid = t + (T_HORIZON - t) * (1.0 - (1.0 - u) ** grading)
    integrand = np.empty(n_s)
    for i, s in enumerate(s_grid):
        v = sigma2_integral(t, s)
        Xs = x * np.exp(-0.5 * v + np.sqrt(v) * z) if v > 0 else np.full_like(z, x)
        integrand[i] = trap(_B_vec(s, Xs) ** 2 * pdf, z) / (2 * KAPPA)
    return term_T - trap(integrand, s_grid)


def discretization_error_table(Ns=(72, 144, 288), x0=1.0, grid_points=(1921, 3841)):
    """
    e_disc^N = V^N_0 - w(0,0,x0) for each N: V^N_0 from the discrete solver (the
    x-grid error, which is second order, is removed by Richardson extrapolation
    over the two grid sizes), w from reference_C_quadrature. Pure computation
    -- involves no training -- and the result depends only on N.
    Returns {N: {"V": V^N_0, "e_disc": e_disc, "w": w}}.
    """
    w = reference_C_quadrature(0.0, x0)
    out = {}
    for N in Ns:
        vals = []
        for p in grid_points:
            sol = solve_discrete_exact_policy(N, x_grid=_make_x_grid(n_points=p))
            vals.append(float(discrete_optimal_value(sol, 0.0, x0, 0)))
        V = vals[-1] - (vals[-2] - vals[-1]) / 3.0
        out[N] = {"V": V, "e_disc": V - w, "w": w}
    return out


def run_validation_sweep(train_fn, dts_N=(72, 144, 288), seeds=(0, 1, 2),
                          include_value_error=False, **train_kwargs):
    """
    "Results for at least two or three time steps dt" and "results over
    several random seeds" -- runs an algorithm-agnostic train+evaluate
    pipeline across a grid of (N, seed) combinations and returns a table
    of results. Also doubles as the reproducibility log (time step, seed,
    resulting metrics, wall-clock time, parameter count) requested for
    every algorithm.

    train_fn must have the signature train_fn(N=..., seed=..., **train_kwargs)
    and return (agent, env), where agent implements select_action(state,
    deterministic=True). Pass your algorithm's own train() function here --
    e.g. from sac_agent import train as sac_train, then
    run_validation_sweep(sac_train, ...).

    Default dts_N=(72,144,288) corresponds to 2-hour, 1-hour, and 30-minute
    grid steps over the 144-hour (6-day) horizon.

    include_value_error=True also runs evaluate_value_error -- OFF by
    default, since it is far more expensive (a full Monte Carlo rollout AND
    reference estimate per test point) than the other metrics.

    Computational/sample cost measures logged per run:
      - wall_clock_seconds: time.time() around the train_fn call
      - n_transitions: N * num_episodes, if num_episodes was passed in
        train_kwargs (the number of real environment steps collected)
      - n_parameters: agent.count_parameters() if the agent exposes it,
        else omitted (this is algorithm-specific bookkeeping, so it's
        optional here rather than part of the shared contract)
    """
    results = []
    for N in dts_N:
        for seed in seeds:
            t_start = time.time()
            train_result = train_fn(N=N, seed=seed, **train_kwargs)
            if len(train_result) == 3:
                agent, env, _episode_rewards = train_result  # extra history, unused here
            else:
                agent, env = train_result
            wall_clock = time.time() - t_start

            errs = evaluate_policy_error(agent, env)
            cost = evaluate_unregularized_cost(agent, env)
            gap = paired_cost_gap(agent, env)

            n_transitions = None
            if "num_episodes" in train_kwargs:
                n_transitions = N * train_kwargs["num_episodes"]

            n_parameters = None
            if hasattr(agent, "count_parameters"):
                n_parameters = agent.count_parameters()

            row = {
                "N": N, "dt": env.dt, "seed": seed,
                "l2_occupancy": errs["l2_occupancy"],
                "l2_coverage": errs["l2_coverage"],
                "relative_error": errs["relative_error"],
                "unregularized_cost_mean": cost["mean_cost"],
                "unregularized_cost_ci95": cost["ci95_halfwidth"],
                "paired_cost_gap_mean": gap["mean_diff"],
                "paired_cost_gap_ci95": gap["ci95_halfwidth"],
                "wall_clock_seconds": wall_clock,
                "n_transitions": n_transitions,
                "n_parameters": n_parameters,
            }

            if include_value_error:
                val_errs = evaluate_value_error(agent, env)
                row["value_l2_occupancy"] = val_errs["l2_occupancy"]
                row["value_l2_coverage"] = val_errs["l2_coverage"]

            results.append(row)
            rel_err_str = f"{errs['relative_error']:.4f}" if errs['relative_error'] is not None else "None"
            print(f"N={N:4d} (dt={env.dt:.4f})  seed={seed}  "
                  f"L2_occ={errs['l2_occupancy']:.4f}  L2_cov={errs['l2_coverage']:.4f}  "
                  f"rel_err={rel_err_str}  "
                  f"cost={cost['mean_cost']:.4f}+-{cost['ci95_halfwidth']:.4f}  "
                  f"gap={gap['mean_diff']:.4f}+-{gap['ci95_halfwidth']:.4f}  "
                  f"time={wall_clock:.1f}s")
    return results
