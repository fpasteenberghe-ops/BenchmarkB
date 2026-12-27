"""
benchmark_B_eval.py
===================
Evaluation for Benchmark B (sell-only, psi >= 0): the counterparts of the evaluation
functions in benchmark_tantankov.py, with the closed-form psi* replaced by the PDE
reference policy psi_B of benchmark_B_reference.py.

benchmark_tantankov.py is used UNCHANGED (same environment, same test-set seeds, same
cost definition). Every agent only needs  agent.select_action(state, deterministic=True).

Functions (same names as in benchmark_tantankov, with _B):
    get_reference(path)                 load the PDE reference once (cached)
    ReferenceAgent                      psi_B as an agent (select_action)
    evaluate_policy_error_B             L2 errors on occupancy and coverage sets, + raw arrays
    evaluate_policy_error_detailed_B    (alias, the arrays are always returned)
    paired_cost_gap_B                   J_N(psi_hat) - J_N(psi_B) on common paths
    reference_cost_terms_B              J_N(psi_B) and w_B(0,0,1): the discretisation of
                                        executing the reference on the N-grid
    evaluate_critic_error_B             critic value and d/dphi against the reference
    evaluate_unregularized_cost         reused from benchmark_tantankov (agent only)

Extra Benchmark-B metrics (returned by evaluate_policy_error_B):
    region split of the occupancy error: trade region / no-trade region / boundary band
    no-trade classification: false trades (agent trades where psi_B = 0) and missed trades

Error definitions (see the discussion of errors against an approximate reference):
    the reference error is eps_ref ~ 1-4e-5 (policy) and ~5e-4 (w_B(0,0,1)); errors below
    ~10 eps_ref cannot be resolved. The paired cost gap is only second-order sensitive to
    the reference error.
"""
import os
import numpy as np

import benchmark_tantankov as bm
from benchmark_tantankov import (TanTankovEnv, mu, fprod, terminal_penalty,
                                 _coverage_test_set, evaluate_unregularized_cost)
from benchmark_B_reference import HJBSolver2D

DEFAULT_REFERENCE = "benchmarkB_reference_wide.npz"
REFERENCE_PATH_USED = None
_REF = None

# thresholds for the Benchmark-B extra metrics
DELTA_TRADE = 1e-4      # psi <= DELTA_TRADE counts as "not trading" (~4% of RMS psi_B on occupancy)
BAND_PHI = 0.02         # boundary band: within +-BAND_PHI in phi of the no-trade boundary


# ============================================================================
# Reference
# ============================================================================
def get_reference(path=None):
    """Load the PDE reference (HJBSolver2D.load) once; later calls return the cached one."""
    global _REF, REFERENCE_PATH_USED
    path = path or os.environ.get("BENCHMARK_B_REFERENCE", DEFAULT_REFERENCE)
    if _REF is None or REFERENCE_PATH_USED != path:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Benchmark-B reference '{path}' not found. Put benchmarkB_reference_wide.npz in "
                f"this folder, or pass its path (get_reference(path) / reference_path=...).")
        ref = HJBSolver2D.load(path)
        if ref.constraint != "sell":
            raise ValueError(f"{path} is not a sell-only (Benchmark B) reference.")
        if ref.phi[0] > -2.0 + 1e-9 or ref.phi[-1] < 2.0 - 1e-9:
            print(f"WARNING: reference phi-domain [{ref.phi[0]:g}, {ref.phi[-1]:g}] does not cover "
                  f"the coverage set phi in [-2, 2]; use the wide reference.")
        _REF, REFERENCE_PATH_USED = ref, path
    return _REF


def psi_ref(t, phi, x):
    """psi_B(t, phi, x), vectorized."""
    return get_reference().psi(t, phi, x)


def _psi_ref_scalar(t, phi, x):
    return float(np.asarray(psi_ref(float(t), float(phi), float(x))).ravel()[0])


class ReferenceAgent:
    """The PDE reference policy with the agent interface."""

    def select_action(self, state, deterministic=True):
        t, phi, x = state
        return _psi_ref_scalar(t, phi, x)


# ============================================================================
# Test sets
# ============================================================================
def _occupancy_test_set_B(env, n_test_points=1000, seed=123):
    """States visited by the reference policy psi_B: the same construction (same seeds,
    same environment, same number of paths) as benchmark_tantankov._occupancy_test_set,
    with psi* replaced by psi_B."""
    rng = np.random.default_rng(seed)
    ts_all, phis_all, xs_all = [], [], []
    n_paths = max(1, n_test_points // env.N + 1)
    local_env = TanTankovEnv(T=env.T, N=env.N, kappa=env.kappa, sigma0=env.sigma0,
                             seed=int(rng.integers(0, 2**31 - 1)))
    for _ in range(n_paths):
        s = local_env.reset()
        for _ in range(env.N):
            t, phi, x = s
            ts_all.append(t); phis_all.append(phi); xs_all.append(x)
            s, _, done = local_env.step(_psi_ref_scalar(t, phi, x))
            if done:
                break
    return (np.array(ts_all[:n_test_points]), np.array(phis_all[:n_test_points]),
            np.array(xs_all[:n_test_points]))


def _psi_hat(agent, ts, phis, xs):
    out = np.empty(len(ts))
    for i, (t, phi, x) in enumerate(zip(ts, phis, xs)):
        out[i] = agent.select_action(np.array([t, phi, x], dtype=np.float32), deterministic=True)
    return out


def _rms(v):
    v = np.asarray(v)
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


def _regions(ts, phis, xs, psi_r):
    """Masks: trade region, no-trade region, boundary band around the no-trade boundary.
    psi_B is non-increasing in phi, so the band is where trading at phi - BAND_PHI but not
    at phi + BAND_PHI."""
    trade = psi_r > DELTA_TRADE
    lo = psi_ref(ts, phis - BAND_PHI, xs) > DELTA_TRADE
    hi = psi_ref(ts, phis + BAND_PHI, xs) > DELTA_TRADE
    band = lo & ~hi
    return trade, ~trade, band


# ============================================================================
# Policy errors
# ============================================================================
def evaluate_policy_error_B(agent, env, n_test_points=1000, seed=123):
    """L2 policy errors against psi_B on the occupancy set (states visited by psi_B) and on
    the coverage set (the same uniform set as Benchmark A), the relative error and RMS
    magnitudes (same keys as benchmark_tantankov.evaluate_policy_error), plus the
    Benchmark-B extras, plus the raw arrays (same keys as the _detailed version, with
    *_psi_star holding psi_B)."""
    ts_o, ph_o, xs_o = _occupancy_test_set_B(env, n_test_points, seed)
    ts_c, ph_c, xs_c = _coverage_test_set(env, n_test_points, seed)
    ref_o, ref_c = psi_ref(ts_o, ph_o, xs_o), psi_ref(ts_c, ph_c, xs_c)
    hat_o, hat_c = _psi_hat(agent, ts_o, ph_o, xs_o), _psi_hat(agent, ts_c, ph_c, xs_c)
    e_o, e_c = hat_o - ref_o, hat_c - ref_c

    out = {
        "l2_occupancy": _rms(e_o),
        "l2_coverage": _rms(e_c),
        "relative_error": (float(np.sqrt(np.sum(e_o ** 2) / np.sum(ref_o ** 2)))
                           if np.sqrt(np.sum(ref_o ** 2)) > 1e-6 else None),
        "rms_psi_star_occ": _rms(ref_o), "rms_psi_hat_occ": _rms(hat_o),
        "rms_psi_star_cov": _rms(ref_c), "rms_psi_hat_cov": _rms(hat_c),
    }
    # Benchmark-B extras on the occupancy set
    trade, notrade, band = _regions(ts_o, ph_o, xs_o, ref_o)
    out.update({
        "frac_trade_occ": float(trade.mean()), "frac_band_occ": float(band.mean()),
        "l2_occ_trade": _rms(e_o[trade]), "l2_occ_notrade": _rms(e_o[notrade]),
        "l2_occ_band": _rms(e_o[band]), "l2_occ_outside_band": _rms(e_o[~band]),
        "false_trade_rate": float(np.mean(hat_o[notrade] > DELTA_TRADE)) if notrade.any() else float("nan"),
        "missed_trade_rate": float(np.mean(hat_o[trade] <= DELTA_TRADE)) if trade.any() else float("nan"),
        "min_psi_hat_occ": float(hat_o.min()),       # < 0 would mean the agent buys
    })
    out.update({
        "occ_t": ts_o, "occ_phi": ph_o, "occ_x": xs_o, "occ_psi_hat": hat_o, "occ_psi_star": ref_o,
        "cov_t": ts_c, "cov_phi": ph_c, "cov_x": xs_c, "cov_psi_hat": hat_c, "cov_psi_star": ref_c,
        "occ_region": np.where(band, 2, np.where(trade, 1, 0)).astype(np.int8),  # 0 no-trade, 1 trade, 2 band
    })
    return out


evaluate_policy_error_detailed_B = evaluate_policy_error_B


# ============================================================================
# Costs
# ============================================================================
def _path_cost(policy_fn, env, path_seed):
    e = TanTankovEnv(T=env.T, N=env.N, kappa=env.kappa, sigma0=env.sigma0, seed=path_seed)
    s = e.reset()
    cost = 0.0
    for _ in range(e.N):
        t, phi, x = s
        psi = policy_fn(s)
        cost += (phi * mu(t) + 0.5 * e.kappa * psi ** 2) * e.dt
        s, _, done = e.step(psi)
        if done:
            _, phi_n, x_n = s
            cost += terminal_penalty(fprod(x_n).item(), phi_n)
    return cost


def paired_cost_gap_B(agent, env, n_paths=200, seed=789):
    """J_N(psi_hat) - J_N(psi_B) on common paths (same path seeds as
    benchmark_tantankov.paired_cost_gap), both executed on this env's N-grid.
    Its sensitivity to the reference error is second order. A significantly NEGATIVE gap
    means the agent beats the continuous-time reference executed on the grid; on a coarse
    grid this can be legitimate (the reference is not the discrete optimum)."""
    ref = ReferenceAgent()
    diffs = np.array([_path_cost(lambda s: agent.select_action(s, deterministic=True), env, seed + k)
                      - _path_cost(lambda s: ref.select_action(s), env, seed + k)
                      for k in range(n_paths)])
    se = diffs.std(ddof=1) / np.sqrt(len(diffs))
    return {"mean_diff": float(diffs.mean()), "se": float(se), "ci95_halfwidth": float(1.96 * se)}


def reference_cost_terms_B(env, n_paths=2000, seed=456):
    """J_N(psi_B) (Monte Carlo on the N-grid, same seeds as evaluate_unregularized_cost)
    and w_B(0,0,1) from the PDE. Their difference is the discretisation effect of executing
    the continuous-time reference on the grid; the decomposition of the agent's cost is
        J_N(psi_hat) - w_B = [J_N(psi_hat) - J_N(psi_B)] + [J_N(psi_B) - w_B]."""
    c = evaluate_unregularized_cost(ReferenceAgent(), env, n_episodes=n_paths, seed=seed)
    w = float(get_reference().value0(0.0, 1.0))
    return {"J_ref_mean": float(c["mean_cost"]), "J_ref_ci95": float(c["ci95_halfwidth"]), "w_B": w}


# ============================================================================
# Critic errors (ZHL, Jia-Zhou): value and d/dphi against the reference
# ============================================================================
def _wphi_ref(ts, phis, xs):
    """d/dphi of the reference value by a central difference of width 2*dphi."""
    ref = get_reference()
    h = ref.dphi
    return (ref.value(ts, phis + h, xs) - ref.value(ts, phis - h, xs)) / (2 * h)


def evaluate_critic_error_B(value_fn, env, n_test_points=1000, seed=123, h=1e-3):
    """value_fn(state) -> critic value (e.g. agent.critic_value_estimate). Compares the
    critic with w_B and its phi-derivative (central difference of width 2h on the critic)
    with d_phi w_B, on the occupancy set of psi_B. Note: a critic of a DISCRETE-time method
    approximates the discrete value, so part of the difference is the time discretisation."""
    ts, ph, xs = _occupancy_test_set_B(env, n_test_points, seed)
    ref = get_reference()
    w = ref.value(ts, ph, xs)
    wphi = _wphi_ref(ts, ph, xs)
    V = np.array([value_fn([t, p, x]) for t, p, x in zip(ts, ph, xs)])
    Vphi = np.array([(value_fn([t, p + h, x]) - value_fn([t, p - h, x])) / (2 * h)
                     for t, p, x in zip(ts, ph, xs)])
    return {"value_l2_occ": _rms(V - w), "value_rms_w_occ": _rms(w),
            "grad_l2_occ": _rms(Vphi - wphi), "grad_rms_wphi_occ": _rms(wphi),
            "critic_w0": float(value_fn([0.0, 0.0, 1.0])), "w_B0": float(ref.value0(0.0, 1.0))}
