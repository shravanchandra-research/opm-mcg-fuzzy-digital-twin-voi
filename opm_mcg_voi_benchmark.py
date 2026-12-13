"""
Q1-Grade Reproducible Benchmark Suite:
Time-Constrained Fuzzy Digital Twin & VOI Optimal Stopping for Selective OPM-MCG Invocation.

Stage 2-3 Scientific Reconstruction:
  1. Correlated multivariate physiological state-space model with time-varying ECG quality,
     transient motion-artefact bursts, MAR/MCAR missingness, and ECG-independent ISF-troponin noise.
  2. Exact analytical Bayes filter posterior P(Y=1 | z0, q_{0:k}, A_{0:k}, X_{0:k}, M_{0:k})
     verified to machine precision (~1e-15), eliminating reference-model bias.
  3. Explicit clinical utility & direct test cost c_test, bidirectional vs. rule-in-only VOI,
     and Lagrangian scanner shadow price lambda.
  4. Budget-matched Oracle Bayes + VOI and Clairvoyant Outcome Oracle benchmarks.
  5. Full paired statistical testing (paired t, Wilcoxon, Holm-Bonferroni, Cohen's d_z),
     DP bin convergence (K=10,20,40,80), physiological channel ablations, 2D (Se,Sp) LR grid,
     empirical DEV-calibrated ISF evidence reliability weight w_ISF, and stochastic-exam
     single-scanner queueing on actual VOI stopping policies.
"""

import json
import time
import weakref
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# 1. COMPLETE PARAMETER SPECIFICATION
# ==============================================================================
BASE = dict(
    rho_ar=0.88,
    art_persist=0.75,
    tau_isch=15.0,
    prev=0.15,
    mu_z=1.0,
    sigma_z=1.0,
    d_vec=[0.50, 0.30, 0.30, 0.80],  # [ECG-PPG disc, SpO2, BP, ISF-troponin]
    sigma_u=0.70,
    corr_u=[
        [1.00, 0.35, 0.35, 0.15],
        [0.35, 1.00, 0.55, 0.10],
        [0.35, 0.55, 1.00, 0.10],
        [0.15, 0.10, 0.10, 1.00],
    ],
    sigma_eps=0.90,
    corr_eps_w=0.25,       # wearable measurement noise correlation (0,1,2); ISF (3) independent
    tau_trop=60.0,         # ISF-troponin kinetic ramp time constant (min)
    alpha_ewma=0.35,       # EWMA smoothing factor
    art_base_rate=0.15,    # motion artefact rate multiplier on (1 - q_base)
    miss_w_base=0.04,      # baseline wearable missingness
    miss_w_art=0.20,       # additional wearable missingness during motion burst
    miss_isf=0.03,         # ISF-troponin missingness
    T=12,
    dt=10.0,
    mcg_se=0.83,
    mcg_sp=0.77,
    budget=0.15,
    theta=0.12,
    c_test=0.002,          # direct OPM-MCG exam cost in Net Benefit units
    tau_c=240.0,           # clinical time-decay constant (min)
    w_isf=0.20,            # default ISF reliability weight
    dp_bins=40,
    n_dev=20000,
    n_test=10000,
)

RULES = [
    ("R1 pretest high", 0.60),
    ("R2 pretest moderate", 0.30),
    ("R3 pretest low & signals normal", 0.05),
    ("R4 discordant & quality clean", 0.55),
    ("R5 discordant & quality poor", 0.40),
    ("R6 SpO2 declining & BP diverging", 0.75),
    ("R7 SpO2 declining XOR BP diverging", 0.45),
    ("R8 troponin rising", 0.70),
    ("R9 troponin steeply rising", 0.95),
    ("R10 pretest high & discordant", 0.85),
]
CONS = np.array([c for _, c in RULES], dtype=float)


# ==============================================================================
# 2. CORRELATED MULTIVARIATE STATE-SPACE GENERATIVE MODEL & EXACT BAYES FILTER
# ==============================================================================
def _build_covs(s):
    Sigma_u = (s["sigma_u"] ** 2) * np.asarray(s["corr_u"], dtype=float)
    C_eps = np.eye(4)
    for i in range(3):
        for j in range(3):
            if i != j:
                C_eps[i, j] = s["corr_eps_w"]
    mask_invs = np.zeros((16, 4, 4))
    for bits in range(16):
        obs = [c for c in range(4) if (bits >> c) & 1]
        if obs:
            mask_invs[bits][np.ix_(obs, obs)] = np.linalg.inv(C_eps[np.ix_(obs, obs)])
    return Sigma_u, C_eps, mask_invs


def _solve_spd_4x4(A, B):
    a00 = A[:, 0, 0]
    a10, a11 = A[:, 1, 0], A[:, 1, 1]
    a20, a21, a22 = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]
    a30, a31, a32, a33 = A[:, 3, 0], A[:, 3, 1], A[:, 3, 2], A[:, 3, 3]
    inv_l00 = 1.0 / np.sqrt(a00)
    l10, l20, l30 = a10 * inv_l00, a20 * inv_l00, a30 * inv_l00
    inv_l11 = 1.0 / np.sqrt(a11 - l10 * l10)
    l21, l31 = (a21 - l20 * l10) * inv_l11, (a31 - l30 * l10) * inv_l11
    inv_l22 = 1.0 / np.sqrt(a22 - l20 * l20 - l21 * l21)
    l32 = (a32 - l30 * l20 - l31 * l21) * inv_l22
    inv_l33 = 1.0 / np.sqrt(a33 - l30 * l30 - l31 * l31 - l32 * l32)
    b0, b1, b2, b3 = B[:, 0, :], B[:, 1, :], B[:, 2, :], B[:, 3, :]
    y0 = b0 * inv_l00[:, None]
    y1 = (b1 - l10[:, None] * y0) * inv_l11[:, None]
    y2 = (b2 - l20[:, None] * y0 - l21[:, None] * y1) * inv_l22[:, None]
    y3 = (b3 - l30[:, None] * y0 - l31[:, None] * y1 - l32[:, None] * y2) * inv_l33[:, None]
    x3 = y3 * inv_l33[:, None]
    x2 = (y2 - l32[:, None] * x3) * inv_l22[:, None]
    x1 = (y1 - l21[:, None] * x2 - l31[:, None] * x3) * inv_l11[:, None]
    x0 = (y0 - l10[:, None] * x1 - l20[:, None] * x2 - l30[:, None] * x3) * inv_l00[:, None]
    return np.stack([x0, x1, x2, x3], axis=1)


def compute_exact_bayes(D, s, active_channels=(0, 1, 2, 3), use_pretest=True):
    n, T = D['X'].shape[0], D['X'].shape[1]
    rho_ar = float(s.get('rho_ar', 0.88))
    tau_isch = float(s.get('tau_isch', 15.0))
    Sigma_u, C_eps, _ = _build_covs(s)
    d = np.asarray(s['d_vec'], dtype=float)
    t_grid = (np.arange(T) + 1) * s['dt']
    ramp_t = 1.0 - np.exp(-t_grid / s['tau_trop'])
    ramp_i = 1.0 - np.exp(-t_grid / max(tau_isch, 1e-6)) if tau_isch > 0.0 else np.ones(T)
    lo0 = np.full(n, np.log(s['prev'] / (1.0 - s['prev'])))
    if use_pretest:
        lo0 = lo0 + (s['mu_z'] / (s['sigma_z'] ** 2)) * (D['z0'] - 0.5 * s['mu_z'])
    cm = np.zeros(4, dtype=bool)
    cm[list(active_channels)] = True
    M_eff = D['M'] & cm[None, None, :]
    uh0, uh1 = np.zeros((n, 4)), np.zeros((n, 4))
    P = np.broadcast_to(Sigma_u, (n, 4, 4)).copy()
    Qp = (1.0 - rho_ar ** 2) * Sigma_u[None, :, :]
    eye4 = np.eye(4)[None, :, :]
    llr = np.zeros(n)
    p_exact = np.zeros((n, T))
    for k in range(T):
        qk = D['q_t'][:, k]
        att = 0.4 + 0.6 * qk
        sd_w = s['sigma_eps'] * (1.5 - 0.5 * qk) * (1.0 + 0.75 * D['art'][:, k])
        sc = np.column_stack([sd_w, sd_w, sd_w, np.full(n, s['sigma_eps'])])
        Rk = C_eps[None, :, :] * sc[:, :, None] * sc[:, None, :]
        mk = M_eff[:, k, :]
        m2d = mk[:, :, None] & mk[:, None, :]
        mu1 = np.column_stack([att * d[0] * ramp_i[k], att * d[1] * ramp_i[k], att * d[2] * ramp_i[k], np.full(n, d[3] * ramp_t[k])])
        e0 = np.where(mk, D['X'][:, k, :] - uh0, 0.0)
        e1 = np.where(mk, D['X'][:, k, :] - mu1 - uh1, 0.0)
        S_tilde = np.where(m2d, P + Rk, eye4)
        HtP = np.where(mk[:, :, None], P, 0.0)
        sol = _solve_spd_4x4(S_tilde, np.concatenate([e0[:, :, None], e1[:, :, None], HtP], axis=2))
        se0, se1, KT = sol[:, :, 0], sol[:, :, 1], sol[:, :, 2:]
        llr += -0.5 * (np.einsum('ni,ni->n', e1, se1) - np.einsum('ni,ni->n', e0, se0))
        p_exact[:, k] = 1.0 / (1.0 + np.exp(-np.clip(lo0 + llr, -30.0, 30.0)))
        uh0 = rho_ar * (uh0 + np.einsum('nrc,nr->nc', KT, e0))
        uh1 = rho_ar * (uh1 + np.einsum('nrc,nr->nc', KT, e1))
        P = 0.5 * ((rho_ar ** 2) * (P - np.einsum('nrc,nrs->ncs', KT, HtP)) + Qp)
        P = P + np.swapaxes(P, 1, 2)
    return p_exact



def simulate_cohort(n, s, rng, compute_bayes=True):
    T, dt = s['T'], s['dt']
    rho_ar = float(s.get('rho_ar', 0.88))
    art_persist = float(s.get('art_persist', 0.75))
    tau_isch = float(s.get('tau_isch', 15.0))
    y = (rng.random(n) < s['prev']).astype(int)
    z0 = rng.normal(0.0, s['sigma_z'], n) + s['mu_z'] * y
    q_base = np.clip(rng.beta(5.0, 2.0, n), 0.05, 1.0)
    pi_art = np.clip(s['art_base_rate'] * (1.0 - q_base), 0.01, 0.80)
    p01 = np.clip(pi_art * (1.0 - art_persist) / np.maximum(1.0 - pi_art, 1e-6), 0.0, 0.95)
    art = np.zeros((n, T), dtype=float)
    art[:, 0] = (rng.random(n) < pi_art).astype(float)
    for k in range(1, T):
        art[:, k] = (rng.random(n) < np.where(art[:, k - 1] > 0.5, art_persist, p01)).astype(float)
    q_t = np.clip(q_base[:, None] - 0.45 * art, 0.05, 1.0)
    Sigma_u, C_eps, _ = _build_covs(s)
    L_u, L_eps = np.linalg.cholesky(Sigma_u), np.linalg.cholesky(C_eps)
    t_grid = (np.arange(T) + 1) * dt
    ramp_t = 1.0 - np.exp(-t_grid / s['tau_trop'])
    ramp_i = 1.0 - np.exp(-t_grid / max(tau_isch, 1e-6)) if tau_isch > 0.0 else np.ones(T)
    d = np.asarray(s['d_vec'], dtype=float)
    u_st = rng.normal(0.0, 1.0, (n, 4)) @ L_u.T
    isc = np.sqrt(max(1.0 - rho_ar ** 2, 0.0))
    X, M = np.zeros((n, T, 4)), np.ones((n, T, 4), dtype=bool)
    for k in range(T):
        if k > 0:
            u_st = rho_ar * u_st + isc * (rng.normal(0.0, 1.0, (n, 4)) @ L_u.T)
        qk = q_t[:, k]
        att = 0.4 + 0.6 * qk
        mu = np.column_stack([y * att * d[0] * ramp_i[k], y * att * d[1] * ramp_i[k], y * att * d[2] * ramp_i[k], y * d[3] * ramp_t[k]])
        sd_w = s['sigma_eps'] * (1.5 - 0.5 * qk) * (1.0 + 0.75 * art[:, k])
        scales = np.column_stack([sd_w, sd_w, sd_w, np.full(n, s['sigma_eps'])])
        X[:, k, :] = mu + u_st + (rng.normal(0.0, 1.0, (n, 4)) @ L_eps.T) * scales
        M[:, k, :3] = rng.random((n, 3)) >= (s['miss_w_base'] + s['miss_w_art'] * art[:, k])[:, None]
        M[:, k, 3] = rng.random(n) >= s['miss_isf']
    E = np.zeros((n, T, 4))
    al = s['alpha_ewma']
    E[:, 0, :] = np.where(M[:, 0, :], X[:, 0, :], 0.0)
    for k in range(1, T):
        E[:, k, :] = np.where(M[:, k, :], (1.0 - al) * E[:, k - 1, :] + al * X[:, k, :], E[:, k - 1, :])
    mcg = np.where(y == 1, rng.random(n) < s['mcg_se'], rng.random(n) > s['mcg_sp']).astype(int)
    D = dict(y=y, z0=z0, q_base=q_base, q_t=q_t, art=art, X=X, M=M, E=E, mcg=mcg)
    if compute_bayes:
        D['p_exact'] = compute_exact_bayes(D, s)
    return D



def extract_features(D, k, include_trop=True):
    E = D["E"][:, k, :]
    T = D["E"].shape[1]
    return np.column_stack([
        D["z0"], D["q_t"][:, k], E[:, 0], E[:, 1], E[:, 2],
        E[:, 3] * (1.0 if include_trop else 0.0),
        np.full(len(D["y"]), k / T),
    ])


# ==============================================================================
# 3. ZERO-ORDER TAKAGI-SUGENO FUZZY DIGITAL TWIN
# ==============================================================================
def soft_discordance(a, b):
    """Continuous soft-discordance activation; not a canonical fuzzy XOR."""
    return np.maximum(a, b) * (1.0 - a * b)


def _up(x, a, b):
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def fuzzy_infer(D, k, w_isf, crisp=False, use_pretest=True, active_channels=(0, 1, 2, 3)):
    E = D["E"][:, k, :]
    z0, qk = D["z0"], D["q_t"][:, k]
    f = (lambda x, a, b: (x >= 0.5 * (a + b)).astype(float)) if crisp else _up

    if use_pretest:
        hi = f(z0, 0.5, 2.0)
        lo = 1.0 - f(z0, -0.5, 1.0)
        mod = np.clip(1.0 - hi - lo, 0.0, 1.0)
    else:
        hi = np.zeros_like(z0)
        mod = np.zeros_like(z0)
        lo = np.ones_like(z0)

    clean = f(qk, 0.5, 0.8)
    disc = f(E[:, 0], 0.0, 1.2) if 0 in active_channels else np.zeros_like(z0)
    spo = f(E[:, 1], 0.0, 1.2) if 1 in active_channels else np.zeros_like(z0)
    bp = f(E[:, 2], 0.0, 1.2) if 2 in active_channels else np.zeros_like(z0)
    rise = f(E[:, 3], 0.2, 1.2) if 3 in active_channels else np.zeros_like(z0)
    steep = f(E[:, 3], 1.0, 2.0) if 3 in active_channels else np.zeros_like(z0)

    normal = (1.0 - disc) * (1.0 - spo) * (1.0 - bp)
    F = np.column_stack([
        hi,
        mod,
        lo * normal,
        disc * clean,
        disc * (1.0 - clean),
        spo * bp,
        soft_discordance(spo, bp),
        w_isf * rise * (1.0 - steep),
        w_isf * steep,
        hi * disc,
    ])
    base = F[:, :7].sum(1) + F[:, 9]
    s0 = (F[:, :7] @ CONS[:7] + F[:, 9] * CONS[9] + 0.02) / (base + 0.10)
    boost = np.maximum(F[:, 7] * CONS[7], F[:, 8] * CONS[8])
    s_k = 1.0 - (1.0 - s0) * (1.0 - boost)
    share = F * CONS
    dom = share.max(1) / np.maximum(share.sum(1), 1e-9)
    return s_k, dom


def fuzzy_trajectory(D, w_isf, crisp=False, use_pretest=True, active_channels=(0, 1, 2, 3)):
    E = D["E"]
    z0 = D["z0"][:, None]
    qk = D["q_t"]
    f = (lambda x, a, b: (x >= 0.5 * (a + b)).astype(float)) if crisp else _up

    if use_pretest:
        hi = np.broadcast_to(f(z0, 0.5, 2.0), qk.shape)
        lo = np.broadcast_to(1.0 - f(z0, -0.5, 1.0), qk.shape)
        mod = np.clip(1.0 - hi - lo, 0.0, 1.0)
    else:
        hi = np.zeros_like(qk)
        mod = np.zeros_like(qk)
        lo = np.ones_like(qk)

    clean = f(qk, 0.5, 0.8)
    disc = f(E[:, :, 0], 0.0, 1.2) if 0 in active_channels else np.zeros_like(qk)
    spo = f(E[:, :, 1], 0.0, 1.2) if 1 in active_channels else np.zeros_like(qk)
    bp = f(E[:, :, 2], 0.0, 1.2) if 2 in active_channels else np.zeros_like(qk)
    rise = f(E[:, :, 3], 0.2, 1.2) if 3 in active_channels else np.zeros_like(qk)
    steep = f(E[:, :, 3], 1.0, 2.0) if 3 in active_channels else np.zeros_like(qk)

    normal = (1.0 - disc) * (1.0 - spo) * (1.0 - bp)
    F = np.stack([
        hi,
        mod,
        lo * normal,
        disc * clean,
        disc * (1.0 - clean),
        spo * bp,
        np.maximum(spo, bp) * (1.0 - spo * bp),
        w_isf * rise * (1.0 - steep),
        w_isf * steep,
        hi * disc,
    ], axis=-1)
    base = F[:, :, :7].sum(axis=-1) + F[:, :, 9]
    s0 = (F[:, :, :7] @ CONS[:7] + F[:, :, 9] * CONS[9] + 0.02) / (base + 0.10)
    boost = np.maximum(F[:, :, 7] * CONS[7], F[:, :, 8] * CONS[8])
    s_k = 1.0 - (1.0 - s0) * (1.0 - boost)
    share = F * CONS
    dom = share.max(axis=-1) / np.maximum(share.sum(axis=-1), 1e-9)
    return s_k, dom


def calibrate_scores(s_dev, y_dev, s_test, method="isotonic"):
    yy = np.repeat(y_dev, s_dev.shape[1])
    if method == "isotonic":
        iso = IsotonicRegression(y_min=1e-3, y_max=1.0 - 1e-3, out_of_bounds="clip").fit(s_dev.ravel(), yy)
        return iso.predict(s_dev.ravel()).reshape(s_dev.shape), iso.predict(s_test.ravel()).reshape(s_test.shape)
    elif method == "platt":
        lr = LogisticRegression(C=10.0, max_iter=500).fit(s_dev.reshape(-1, 1), yy)
        pd_ = np.clip(lr.predict_proba(s_dev.reshape(-1, 1))[:, 1], 1e-3, 1.0 - 1e-3).reshape(s_dev.shape)
        pt_ = np.clip(lr.predict_proba(s_test.reshape(-1, 1))[:, 1], 1e-3, 1.0 - 1e-3).reshape(s_test.shape)
        return pd_, pt_
    raise ValueError(f"Unknown calibration method: {method}")


# ==============================================================================
# 4. EXPLICIT CLINICAL UTILITY, VOI & OPTIMAL STOPPING
# ==============================================================================
def bayes_mcg_update(p, r, s):
    se, sp = s["mcg_se"], s["mcg_sp"]
    l1 = np.where(r == 1, se, 1.0 - se)
    l0 = np.where(r == 1, 1.0 - sp, sp)
    return l1 * p / np.maximum(l1 * p + l0 * (1.0 - p), 1e-12)


def utility_no_test(p, th):
    return np.maximum(0.0, p - (1.0 - p) * th / (1.0 - th))


def expected_voi(p, s, rule_in_only=False):
    se, sp, th = s["mcg_se"], s["mcg_sp"], s["theta"]
    pr1 = se * p + (1.0 - sp) * (1.0 - p)
    if not rule_in_only:
        return (pr1 * utility_no_test(bayes_mcg_update(p, 1, s), th) +
                (1.0 - pr1) * utility_no_test(bayes_mcg_update(p, 0, s), th) -
                utility_no_test(p, th))
    p_pos = bayes_mcg_update(p, 1, s)
    return np.where(p < th, pr1 * utility_no_test(p_pos, th), 0.0)


def first_crossing(score, thr):
    hit = score >= thr[None, :]
    return np.where(hit.any(1), hit.argmax(1), -1)


def sequential_threshold_policy(dev_score, test_score, budget, kappa=0.3):
    T = dev_score.shape[1]
    shape = 1.0 - kappa * np.arange(T) / (T - 1)
    m = (dev_score / shape[None, :]).max(1)
    th0 = np.quantile(m, 1.0 - budget)
    return first_crossing(test_score, th0 * shape)


_DP_DISC_CACHE = {}


def estimate_markov_transitions(bin_states, n_bins):
    """Estimate time-indexed transitions and repair unobserved source bins.

    A source bin with no development observations at a particular time has no
    empirical outgoing transition. Its row is assigned the transition row of
    the nearest occupied source bin at that time, rather than left as all zeros.
    """
    bin_states = np.asarray(bin_states, dtype=int)
    if bin_states.ndim != 2:
        raise ValueError("bin_states must have shape (n_patients, n_epochs)")
    n, T = bin_states.shape
    P = np.zeros((T - 1, n_bins, n_bins), dtype=float)
    fallback_rows = 0
    for t in range(T - 1):
        counts = np.bincount(
            bin_states[:, t] * n_bins + bin_states[:, t + 1],
            minlength=n_bins * n_bins
        ).reshape(n_bins, n_bins).astype(float)
        row_totals = counts.sum(axis=1)
        occupied = np.flatnonzero(row_totals > 0)
        if occupied.size == 0:
            raise ValueError(f"No observed source states at epoch {t}")
        for b in range(n_bins):
            if row_totals[b] > 0:
                P[t, b] = counts[b] / row_totals[b]
            else:
                nearest = occupied[np.argmin(np.abs(occupied - b))]
                P[t, b] = counts[nearest] / row_totals[nearest]
                fallback_rows += 1
    return P, fallback_rows


def estimate_bin_means(bin_states, values, n_bins):
    """Estimate mean VOI by epoch/bin with nearest-occupied-bin fallback."""
    bin_states = np.asarray(bin_states, dtype=int)
    values = np.asarray(values, dtype=float)
    if bin_states.shape != values.shape or bin_states.ndim != 2:
        raise ValueError("bin_states and values must share shape (n_patients, n_epochs)")
    n, T = bin_states.shape
    means = np.zeros((T, n_bins), dtype=float)
    fallback_bins = 0
    for t in range(T):
        counts = np.bincount(bin_states[:, t], minlength=n_bins).astype(float)
        sums = np.bincount(bin_states[:, t], weights=values[:, t], minlength=n_bins)
        occupied = np.flatnonzero(counts > 0)
        if occupied.size == 0:
            raise ValueError(f"No observed belief bins at epoch {t}")
        means[t, occupied] = sums[occupied] / counts[occupied]
        for b in np.flatnonzero(counts == 0):
            nearest = occupied[np.argmin(np.abs(occupied - b))]
            means[t, b] = means[t, nearest]
            fallback_bins += 1
    return means, fallback_bins


def dp_voi_policy(pdev, ptest, s, rule_in_only=False, n_bins=None, return_diagnostics=False):
    """Finite-horizon incremental-VOI stopping policy.

    Development probabilities define common pooled quantile-bin boundaries.
    The Bellman value is the best discounted incremental test utility:
      g_t(b;lambda) = discount_t * mean_VOI_t(b) - c_test - lambda
      V_T(b) = max(0, g_T(b))
      V_t(b) = max(0, g_t(b), sum_b' P_t(b'|b) V_{t+1}(b')).
    The nearest occupied bin supplies estimates for empty bin/time cells.
    The Lagrange multiplier is calibrated on development-cohort eligibility.
    """
    T = pdev.shape[1]
    K = s["dp_bins"] if n_bins is None else n_bins
    ckey = (id(pdev), id(ptest), K)
    entry = _DP_DISC_CACHE.get(ckey)
    if entry is not None and entry[0]() is pdev and entry[1]() is ptest:
        B, bd, bt, P, fallback_rows = entry[2:]
    else:
        edges = np.unique(np.quantile(pdev.ravel(), np.linspace(0.0, 1.0, K + 1)[1:-1]))
        B = len(edges) + 1
        bd, bt = np.digitize(pdev, edges), np.digitize(ptest, edges)
        P, fallback_rows = estimate_markov_transitions(bd, B)
        stale = [key for key, value in _DP_DISC_CACHE.items()
                 if value[0]() is None or value[1]() is None]
        for key in stale:
            _DP_DISC_CACHE.pop(key, None)
        if len(_DP_DISC_CACHE) > 24:
            _DP_DISC_CACHE.clear()
        _DP_DISC_CACHE[ckey] = (weakref.ref(pdev), weakref.ref(ptest),
                                B, bd, bt, P, fallback_rows)
    disc = np.exp(-(np.arange(T) + 1) * s["dt"] / s["tau_c"])
    v = expected_voi(pdev, s, rule_in_only=rule_in_only)
    mv, mean_fallback_bins = estimate_bin_means(bd, v, B)

    c_test = s["c_test"]
    t_idx = np.arange(T)[None, :]

    def solve(lam):
        eff_cost = c_test + lam
        V = np.maximum(disc[-1] * mv[-1] - eff_cost, 0.0)
        stop = np.zeros((T, B), dtype=bool)
        stop[-1] = (disc[-1] * mv[-1] - eff_cost) > 0.0
        for t in range(T - 2, -1, -1):
            cont = P[t] @ V
            now = disc[t] * mv[t] - eff_cost
            stop[t] = (now > 0.0) & (now >= cont)
            V = np.maximum(now, cont)
        return stop

    lo, hi = 0.0, max(float(mv.max()), 1e-6)
    for _ in range(40):
        lam = 0.5 * (lo + hi)
        stop = solve(lam)
        rate = stop[t_idx, bd].any(1).mean()
        if rate > s["budget"]:
            lo = lam
        else:
            hi = lam

    stop_star = solve(hi)
    hit = stop_star[t_idx, bt]
    inv_raw = np.where(hit.any(1), hit.argmax(1), -1)
    diagnostics = {
        "dp_bins": int(B),
        "transition_fallback_rows": int(fallback_rows),
        "transition_rows_total": int((T - 1) * B),
        "transition_fallback_fraction": float(fallback_rows / max((T - 1) * B, 1)),
        "mean_fallback_bins": int(mean_fallback_bins),
        "mean_bins_total": int(T * B),
        "mean_fallback_fraction": float(mean_fallback_bins / max(T * B, 1)),
    }
    if return_diagnostics:
        return inv_raw, float(hi), diagnostics
    return inv_raw, float(hi)


def dp_patient_priority(p_test, s, lam, rule_in_only=False):
    """
    Patient-level Lagrangian surplus used only to rank patients who already
    satisfy the DP stopping rule. This does not create eligibility.
    """
    voi = expected_voi(p_test, s, rule_in_only=rule_in_only)
    discount = np.exp(-(np.arange(p_test.shape[1]) + 1) * s["dt"] / s["tau_c"])
    return discount[None, :] * voi - s["c_test"] - float(lam) + 1e-12 * p_test


def enforce_max_budget(inv, priority_score, budget, rng=None):
    """
    Primary operational allocation: retain only DP/policy-eligible patients
    and never exceed floor(budget * n). Ineligible patients are never added.
    When eligible patients exceed capacity, rank only that eligible set using
    each patient's priority at their policy-derived invocation epoch.
    """
    inv = np.asarray(inv, dtype=int)
    priority_score = np.asarray(priority_score, dtype=float)
    if inv.ndim != 1:
        raise ValueError("inv must be a one-dimensional invocation-epoch array")
    if priority_score.ndim == 1:
        priority_score = priority_score[:, None]
    if priority_score.ndim != 2 or priority_score.shape[0] != len(inv):
        raise ValueError("priority_score must have shape (n_patients, n_epochs)")
    if not np.isfinite(budget) or budget < 0.0 or budget > 1.0:
        raise ValueError("budget must be between 0 and 1")
    n, T = priority_score.shape
    if np.any((inv >= T) | (inv < -1)):
        raise ValueError("inv contains an epoch outside [-1, T-1]")

    capacity = int(np.floor(float(budget) * n + 1e-12))
    out = inv.copy()
    eligible = np.flatnonzero(out >= 0)
    if capacity <= 0:
        out[:] = -1
        return out
    if len(eligible) <= capacity:
        return out

    score_at_stop = priority_score[eligible, out[eligible]]
    order = np.lexsort((eligible, out[eligible], -score_at_stop))
    out[eligible[order[capacity:]]] = -1
    return out


def enforce_exact_quota_benchmark(inv, priority_score, budget, rng=None):
    """
    Secondary retrospective fixed-quota benchmark.

    Unlike the primary policy, this comparator may add patients who were not
    selected by the underlying stopping rule in order to reach the exact quota.
    It must not be described as the operational DP policy.
    """
    if priority_score.ndim == 1:
        priority_score = priority_score[:, None]
    n, T = priority_score.shape
    k = int(np.floor(float(budget) * n + 1e-12))
    out = np.asarray(inv, dtype=int).copy()
    if k <= 0:
        return np.full(n, -1, dtype=int)
    if k >= n:
        return np.where(out >= 0, out, 0)
    idx = np.flatnonzero(out >= 0)
    if len(idx) > k:
        sc_inv = priority_score[idx, out[idx]]
        order = np.lexsort((idx, out[idx], -sc_inv))
        out[idx[order[k:]]] = -1
    elif len(idx) < k:
        need = k - len(idx)
        rest = np.flatnonzero(out < 0)
        pk = priority_score[rest].max(axis=1)
        order = np.lexsort((rest, -pk))
        add = rest[order[:need]]
        cut = float(pk[order[need - 1]])
        sub = priority_score[add]
        cr = sub >= cut
        out[add] = np.where(cr.any(axis=1), cr.argmax(axis=1), sub.argmax(axis=1))
    return out


# Backward-compatible name for reproducing the original fixed-quota benchmark.
# New primary-policy code must call enforce_max_budget instead.
def enforce_exact_budget(inv, priority_score, budget, rng=None):
    return enforce_exact_quota_benchmark(inv, priority_score, budget, rng)



def clairvoyant_oracle_inv(D, s, rule_in_only=False):
    n, T = D['p_exact'].shape
    k_bud = int(np.floor(float(s['budget']) * n + 1e-12))
    th = s['theta']
    y = D['y'][:, None]
    pref = D['p_exact']
    p_post = bayes_mcg_update(pref, D['mcg'][:, None], s)
    if rule_in_only:
        p_post = np.maximum(pref, p_post)
    act0 = (D['p_exact'][:, -1:] >= th).astype(float)
    act1 = (p_post >= th).astype(float)
    w0 = np.exp(-(T * s['dt']) / s['tau_c'])
    w1 = np.exp(-((np.arange(T)[None, :] + 1) * s['dt']) / s['tau_c'])
    gain = w1 * (y * act1 - (1.0 - y) * act1 * (th / (1.0 - th))) - w0 * (y * act0 - (1.0 - y) * act0 * (th / (1.0 - th)))
    bep = gain.argmax(axis=1)
    bg = gain[np.arange(n), bep]
    inv = np.full(n, -1, dtype=int)
    pidx = np.flatnonzero(bg > 1e-12)
    if len(pidx) > 0:
        sel = pidx[np.argsort(-bg[pidx])][:k_bud]
        inv[sel] = bep[sel]
    return inv



# ==============================================================================
# 5. EVALUATION METRICS & CALIBRATION DIAGNOSTICS
# ==============================================================================
def final_evaluation_posterior(beliefs, mcg_result, inv, s, rule_in_only=False):
    """
    Evaluate every patient at the common final wearable-observation horizon.

    The MCG likelihood is applied once to the final wearable posterior for
    scanned patients. This relies on the simulator's conditional independence
    assumption between MCG and wearable observations given the latent outcome.
    """
    beliefs = np.asarray(beliefs, dtype=float)
    mcg_result = np.asarray(mcg_result, dtype=int)
    inv = np.asarray(inv, dtype=int)
    if beliefs.ndim != 2 or mcg_result.shape != (beliefs.shape[0],) or inv.shape != (beliefs.shape[0],):
        raise ValueError("beliefs, mcg_result and inv have incompatible shapes")
    p_ref_final = beliefs[:, -1]
    p_mcg_final = bayes_mcg_update(p_ref_final, mcg_result, s)
    if rule_in_only:
        p_mcg_final = np.maximum(p_ref_final, p_mcg_final)
    return np.where(inv >= 0, p_mcg_final, p_ref_final)


def evaluate_policy(D, inv, s, rule_in_only=False, raw_rate=None, beliefs=None):
    y, th = D['y'], s['theta']
    p_mat = D['p_exact'] if beliefs is None else beliefs
    n, T = p_mat.shape
    got = inv >= 0
    tau_s = np.where(got, np.clip(inv, 0, T - 1), T - 1)
    # All policies are evaluated at the same final wearable-observation horizon.
    p_final = final_evaluation_posterior(
        p_mat, D['mcg'], inv, s, rule_in_only=rule_in_only
    )
    act = p_final >= th
    nf = float(n)
    inv_r = float(got.mean())
    nb_g = 1000.0 * (float((act & (y == 1)).sum()) / nf - (float((act & (y == 0)).sum()) / nf) * th / (1.0 - th))
    nb_c = nb_g - 1000.0 * s['c_test'] * inv_r
    wt = np.exp(-np.where(got, (inv + 1) * s['dt'], T * s['dt']) / s['tau_c'])
    nb_d = 1000.0 * (float((wt * (act & (y == 1))).sum()) / nf - (float((wt * (act & (y == 0))).sum()) / nf) * th / (1.0 - th)) - 1000.0 * s['c_test'] * inv_r
    hp = bool((y == 1).any())
    eligible_r = float(inv_r if raw_rate is None else raw_rate)
    budget_r = float(s.get('budget', 1.0))
    return dict(recall=float(got[y == 1].mean()) if hp else 0.0, missed=float((~act)[y == 1].mean()) if hp else 0.0, netben=float(nb_g), netben_cost=float(nb_c), netben_disc=float(nb_d), ttd_med=float(np.median((inv[got] + 1) * s['dt'])) if got.any() else float('nan'), ttd_mean=float(np.mean((inv[got] + 1) * s['dt'])) if got.any() else float('nan'), inv_rate=inv_r, raw_rate=eligible_r, eligible_rate=eligible_r, unused_capacity_rate=max(0.0, budget_r - inv_r), budget_utilization=(inv_r / budget_r if budget_r > 0 else 0.0), forced_scan_rate=max(0.0, inv_r - eligible_r))



def calibration_metrics(p, y, n_bins=10):
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.minimum(np.digitize(p, edges[1:-1]), n_bins - 1)
    ece = 0.0
    curve = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            pm, ym, frac = float(p[m].mean()), float(y[m].mean()), float(m.mean())
            ece += abs(pm - ym) * frac
            curve.append([pm, ym, int(m.sum())])
        else:
            curve.append([float("nan"), float("nan"), 0])
    return dict(brier=brier, ece=float(ece), curve=curve)


# ==============================================================================
# 6. SINGLE REPLICATE ENGINE
# ==============================================================================
def run_replicate(seed, s, want_nn=True, want_platt=True):
    rng = np.random.default_rng(seed)
    dev = simulate_cohort(s["n_dev"], s, rng, compute_bayes=True)
    test = simulate_cohort(s["n_test"], s, rng, compute_bayes=True)
    T = s["T"]
    w = s["w_isf"]

    Xd = np.stack([extract_features(dev, k, include_trop=(w > 0)) for k in range(T)], 1)
    Xt = np.stack([extract_features(test, k, include_trop=(w > 0)) for k in range(T)], 1)
    yy = np.repeat(dev["y"], T)
    sc = StandardScaler().fit(Xd.reshape(-1, Xd.shape[2]))
    flat = lambda X: sc.transform(X.reshape(-1, X.shape[2]))

    lr = LogisticRegression(max_iter=2000).fit(flat(Xd), yy)
    lr_d = lr.predict_proba(flat(Xd))[:, 1].reshape(s["n_dev"], T)
    lr_t = lr.predict_proba(flat(Xt))[:, 1].reshape(s["n_test"], T)

    scores = {"Logistic regression": (lr_d, lr_t)}
    if want_nn:
        sub = rng.choice(len(yy), min(60000, len(yy)), replace=False)
        nnm = MLPClassifier((32, 16), alpha=1e-2, max_iter=60, early_stopping=True,
                            random_state=seed).fit(flat(Xd)[sub], yy[sub])
        scores["Neural network"] = (
            nnm.predict_proba(flat(Xd))[:, 1].reshape(s["n_dev"], T),
            nnm.predict_proba(flat(Xt))[:, 1].reshape(s["n_test"], T),
        )

    fz_d, _ = fuzzy_trajectory(dev, w, crisp=False)
    fz_t, fz_dom = fuzzy_trajectory(test, w, crisp=False)
    cr_d, _ = fuzzy_trajectory(dev, w, crisp=True)
    cr_t, _ = fuzzy_trajectory(test, w, crisp=True)

    scores["Fuzzy rules"] = (fz_d + 1e-6 * dev["z0"][:, None], fz_t + 1e-6 * test["z0"][:, None])
    scores["Crisp rules"] = (cr_d + 1e-6 * dev["z0"][:, None], cr_t + 1e-6 * test["z0"][:, None])

    fz_iso_d, fz_iso_t = calibrate_scores(fz_d, dev["y"], fz_t, method="isotonic")
    fz_plt_d, fz_plt_t = calibrate_scores(fz_d, dev["y"], fz_t, method="platt") if want_platt else (None, None)

    b = s["budget"]
    out_modes = {}
    saved_invs = {}

    for mode_name, ri in [("standard", False), ("rule_in_only", True)]:
        res = {}
        invs_m = {}
        lambdas = {}
        dp_diagnostics = {}

        for pname, (sd, st) in scores.items():
            inv_raw = sequential_threshold_policy(sd, st, b)
            raw_r = float((inv_raw >= 0).mean())
            inv = enforce_max_budget(inv_raw, st, b)
            invs_m[pname] = inv
            res[pname] = evaluate_policy(test, inv, s, rule_in_only=ri, raw_rate=raw_r)
            inv_quota = enforce_exact_quota_benchmark(inv_raw, st, b, rng)
            res[pname + " [Exact-quota benchmark]"] = evaluate_policy(
                test, inv_quota, s, rule_in_only=ri, raw_rate=raw_r
            )

        voi_specs = [
            ("Oracle Bayes + VOI", dev["p_exact"], test["p_exact"]),
            ("Logistic + VOI", lr_d, lr_t),
            ("Fuzzy + VOI (Isotonic)", fz_iso_d, fz_iso_t),
        ]
        if want_platt:
            voi_specs.append(("Fuzzy + VOI (Platt)", fz_plt_d, fz_plt_t))

        for pname, pd_, pt_ in voi_specs:
            inv_raw, lam, dp_info = dp_voi_policy(pd_, pt_, s, rule_in_only=ri, return_diagnostics=True)
            raw_r = float((inv_raw >= 0).mean())
            voi_patient = expected_voi(pt_, s, rule_in_only=ri)
            pri = dp_patient_priority(pt_, s, lam, rule_in_only=ri)
            inv = enforce_max_budget(inv_raw, pri, b)
            invs_m[pname] = inv
            lambdas[pname] = lam
            dp_diagnostics[pname] = dp_info
            res[pname] = evaluate_policy(test, inv, s, rule_in_only=ri, raw_rate=raw_r)
            quota_priority = voi_patient + 1e-9 * pt_
            inv_quota = enforce_exact_quota_benchmark(inv_raw, quota_priority, b, rng)
            res[pname + " [Exact-quota benchmark]"] = evaluate_policy(
                test, inv_quota, s, rule_in_only=ri, raw_rate=raw_r
            )

        rand_inv = np.full(s["n_test"], -1, dtype=int)
        rand_inv[rng.choice(s["n_test"], int(np.floor(float(b) * s["n_test"] + 1e-12)), replace=False)] = 0
        res["Random"] = evaluate_policy(test, rand_inv, s, rule_in_only=ri)
        res["No MCG"] = evaluate_policy(test, np.full(s["n_test"], -1, dtype=int), s, rule_in_only=ri)
        res["MCG for all"] = evaluate_policy(test, np.zeros(s["n_test"], dtype=int), s, rule_in_only=ri)
        clair_inv = clairvoyant_oracle_inv(test, s, rule_in_only=ri)
        res["Clairvoyant Oracle"] = evaluate_policy(test, clair_inv, s, rule_in_only=ri)

        got_fz_voi = invs_m["Fuzzy + VOI (Isotonic)"] >= 0
        dom_vals = fz_dom[np.flatnonzero(got_fz_voi), invs_m["Fuzzy + VOI (Isotonic)"][got_fz_voi]]
        res["_meta"] = dict(
            lambdas=lambdas,
            dp_transition_diagnostics=dp_diagnostics,
            trace_fuzzy_voi=float((dom_vals >= 0.5).mean()) if len(dom_vals) > 0 else 0.0,
            pooled_ttd_fuzzy_voi=((invs_m["Fuzzy + VOI (Isotonic)"][got_fz_voi] + 1) * s["dt"]).tolist(),
            pooled_ttd_lr_voi=((invs_m["Logistic + VOI"][invs_m["Logistic + VOI"] >= 0] + 1) * s["dt"]).tolist(),
            pooled_ttd_oracle_voi=((invs_m["Oracle Bayes + VOI"][invs_m["Oracle Bayes + VOI"] >= 0] + 1) * s["dt"]).tolist(),
        )
        out_modes[mode_name] = res
        saved_invs[mode_name] = invs_m

    cal = {
        "Oracle Bayes": calibration_metrics(test["p_exact"][:, -1], test["y"]),
        "Logistic": calibration_metrics(lr_t[:, -1], test["y"]),
        "Fuzzy (Isotonic)": calibration_metrics(fz_iso_t[:, -1], test["y"]),
    }
    if want_platt:
        cal["Fuzzy (Platt)"] = calibration_metrics(fz_plt_t[:, -1], test["y"])

    return out_modes, cal, (dev, test, lr_d, lr_t, fz_iso_d, fz_iso_t, saved_invs)


# ==============================================================================
# 7. STATISTICAL AGGREGATION & PAIRED HYPOTHESIS TESTING
# ==============================================================================
def summarise_list(vals):
    a = np.asarray(vals, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return [float("nan"), float("nan"), float("nan"), float("nan")]
    return [float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
            float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values, returned in original order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values must be one-dimensional")
    if p.size == 0:
        return np.asarray([], dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running_max = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        value = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def paired_tests(runs, contrasts, metrics=("netben", "netben_cost", "netben_disc", "missed", "ttd_med")):
    raw = {}
    for metric in metrics:
        pvals_t, pvals_w, keys = [], [], []
        for a, b in contrasts:
            diffs = np.array([r[a][metric] - r[b][metric] for r in runs], dtype=float)
            diffs = diffs[np.isfinite(diffs)]
            k = a + " minus " + b
            n_pairs = int(len(diffs))
            if n_pairs == 0:
                raw[(metric, k)] = dict(
                    n_pairs=0, mean=float("nan"), sd=float("nan"),
                    replicate_q025=float("nan"), replicate_q975=float("nan"),
                    ci95_low=float("nan"), ci95_high=float("nan"),
                    cohens_dz=float("nan"), p_ttest=1.0, p_wilcoxon=1.0
                )
                pvals_t.append(1.0)
                pvals_w.append(1.0)
                keys.append(k)
                continue

            mean_d = float(np.mean(diffs))
            sd_d = float(np.std(diffs, ddof=1)) if n_pairs > 1 else 0.0
            dz = mean_d / sd_d if sd_d > 1e-12 else (0.0 if abs(mean_d) <= 1e-12 else float("inf"))
            if n_pairs > 1:
                se = sd_d / np.sqrt(n_pairs)
                crit = float(stats.t.ppf(0.975, n_pairs - 1))
                ci_low, ci_high = mean_d - crit * se, mean_d + crit * se
                try:
                    _, pt = stats.ttest_1samp(diffs, 0.0)
                    pt = float(pt) if np.isfinite(pt) else (0.0 if abs(mean_d) > 1e-12 else 1.0)
                except Exception:
                    pt = 1.0
                try:
                    _, pw = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox", method="auto")
                    pw = float(pw) if np.isfinite(pw) else 1.0
                except ValueError:
                    pw = 1.0
            else:
                ci_low = ci_high = float("nan")
                pt = pw = 1.0

            raw[(metric, k)] = dict(
                n_pairs=n_pairs,
                mean=mean_d,
                sd=sd_d,
                replicate_q025=float(np.quantile(diffs, 0.025)),
                replicate_q975=float(np.quantile(diffs, 0.975)),
                ci95_low=float(ci_low),
                ci95_high=float(ci_high),
                cohens_dz=float(dz),
                p_ttest=float(pt),
                p_wilcoxon=float(pw),
            )
            pvals_t.append(pt)
            pvals_w.append(pw)
            keys.append(k)

        adj_t = holm_adjust(pvals_t)
        adj_w = holm_adjust(pvals_w)
        for idx, k in enumerate(keys):
            raw[(metric, k)]["p_holm_ttest"] = float(adj_t[idx])
            raw[(metric, k)]["p_holm_wilcoxon"] = float(adj_w[idx])
            # Backward-compatible field used by existing manuscript table scripts.
            raw[(metric, k)]["p_holm"] = float(adj_t[idx])

    out = {}
    for (metric, k), d in raw.items():
        out.setdefault(metric, {})[k] = d
    return out


# ==============================================================================
# 8. QUEUEING EXPERIMENT (ACTUAL VOI POLICIES + STOCHASTIC EXAM DURATION)
# ==============================================================================
def simulate_queue(inv, beliefs, y, s, rng, load_per_day=96, exam_mode="fixed"):
    n = len(inv)
    arrive = np.cumsum(rng.exponential(1440.0 / load_per_day, n))
    sel = np.flatnonzero(inv >= 0)
    if len(sel) == 0:
        return {}
    ready = arrive[sel] + (inv[sel] + 1) * s["dt"]
    p_sel = beliefs[sel, inv[sel]]
    pri = expected_voi(p_sel, s, rule_in_only=False) + 1e-6 * p_sel

    if exam_mode == "fixed":
        durations = np.full(len(sel), 20.0)
    else:
        shape = (20.0 / 6.0) ** 2
        scale = 20.0 / shape
        durations = rng.gamma(shape, scale, len(sel))

    out = {}
    for mode in ["FIFO", "VOI-Priority"]:
        order = np.argsort(ready)
        wait = np.zeros(len(sel))
        queue, i, now = [], 0, 0.0
        while i < len(sel) or queue:
            if not queue:
                now = max(now, ready[order[i]])
            while i < len(sel) and ready[order[i]] <= now:
                queue.append(order[i])
                i += 1
            j = queue.pop(0) if mode == "FIFO" else queue.pop(int(np.argmax(pri[queue])))
            wait[j] = now - ready[j]
            now += durations[j]
        hr = y[sel] == 1
        out[mode] = dict(
            median_hr=float(np.median(wait[hr])) if hr.any() else 0.0,
            p90_hr=float(np.quantile(wait[hr], 0.90)) if hr.any() else 0.0,
            median_all=float(np.median(wait)),
            p90_all=float(np.quantile(wait, 0.90)),
        )
    return out
    """Finite-horizon VOI optimal stopping with explicit test cost c_test & Lagrangian shadow price lambda."""
    T = pdev.shape[1]
    K = s["dp_bins"] if n_bins is None else n_bins
    ckey = (id(pdev), id(ptest), K)
    entry = _DP_DISC_CACHE.get(ckey)
    if entry is not None and entry[0]() is pdev and entry[1]() is ptest:
        B, bd, bt, P, fallback_rows = entry[2:]
    else:
        edges = np.unique(np.quantile(pdev.ravel(), np.linspace(0.0, 1.0, K + 1)[1:-1]))
        B = len(edges) + 1
        bd, bt = np.digitize(pdev, edges), np.digitize(ptest, edges)
        P, fallback_rows = estimate_markov_transitions(bd, B)
        stale = [key for key, value in _DP_DISC_CACHE.items()
                 if value[0]() is None or value[1]() is None]
        for key in stale:
            _DP_DISC_CACHE.pop(key, None)
        if len(_DP_DISC_CACHE) > 24:
            _DP_DISC_CACHE.clear()
        _DP_DISC_CACHE[ckey] = (weakref.ref(pdev), weakref.ref(ptest),
                                B, bd, bt, P, fallback_rows)
    disc = np.exp(-(np.arange(T) + 1) * s["dt"] / s["tau_c"])
    v = expected_voi(pdev, s, rule_in_only=rule_in_only)
    mv = np.zeros((T, B))
    for t in range(T):
        cnt = np.bincount(bd[:, t], minlength=B)
        s_v = np.bincount(bd[:, t], weights=v[:, t], minlength=B)
        mv[t] = np.where(cnt > 0, s_v / np.maximum(cnt, 1), 0.0)

    c_test = s["c_test"]
    t_idx = np.arange(T)[None, :]

    def solve(lam):
        eff_cost = c_test + lam
        V = np.maximum(disc[-1] * mv[-1] - eff_cost, 0.0)
        stop = np.zeros((T, B), dtype=bool)
        stop[-1] = (disc[-1] * mv[-1] - eff_cost) > 0.0
        for t in range(T - 2, -1, -1):
            cont = P[t] @ V
            now = disc[t] * mv[t] - eff_cost
            stop[t] = (now > 0.0) & (now >= cont)
            V = np.maximum(now, cont)
        return stop

    lo, hi = 0.0, max(float(mv.max()), 1e-6)
    for _ in range(40):
        lam = 0.5 * (lo + hi)
        stop = solve(lam)
        rate = stop[t_idx, bd].any(1).mean()
        if rate > s["budget"]:
            lo = lam
        else:
            hi = lam

    stop_star = solve(hi)
    hit = stop_star[t_idx, bt]
    inv_raw = np.where(hit.any(1), hit.argmax(1), -1)
    diagnostics = {
        "dp_bins": int(B),
        "transition_fallback_rows": int(fallback_rows),
        "transition_rows_total": int((T - 1) * B),
        "transition_fallback_fraction": float(fallback_rows / max((T - 1) * B, 1)),
    }
    if return_diagnostics:
        return inv_raw, float(hi), diagnostics
    return inv_raw, float(hi)


def dp_patient_priority(p_test, s, lam, rule_in_only=False):
    """
    Patient-level Lagrangian surplus used only to rank patients who already
    satisfy the DP stopping rule. This does not create eligibility.
    """
    voi = expected_voi(p_test, s, rule_in_only=rule_in_only)
    discount = np.exp(-(np.arange(p_test.shape[1]) + 1) * s["dt"] / s["tau_c"])
    return discount[None, :] * voi - s["c_test"] - float(lam) + 1e-12 * p_test


def enforce_max_budget(inv, priority_score, budget, rng=None):
    """
    Primary operational allocation: retain only DP/policy-eligible patients
    and never exceed floor(budget * n). Ineligible patients are never added.
    When eligible patients exceed capacity, rank only that eligible set using
    each patient's priority at their policy-derived invocation epoch.
    """
    inv = np.asarray(inv, dtype=int)
    priority_score = np.asarray(priority_score, dtype=float)
    if inv.ndim != 1:
        raise ValueError("inv must be a one-dimensional invocation-epoch array")
    if priority_score.ndim == 1:
        priority_score = priority_score[:, None]
    if priority_score.ndim != 2 or priority_score.shape[0] != len(inv):
        raise ValueError("priority_score must have shape (n_patients, n_epochs)")
    if not np.isfinite(budget) or budget < 0.0 or budget > 1.0:
        raise ValueError("budget must be between 0 and 1")
    n, T = priority_score.shape
    if np.any((inv >= T) | (inv < -1)):
        raise ValueError("inv contains an epoch outside [-1, T-1]")

    capacity = int(np.floor(float(budget) * n + 1e-12))
    out = inv.copy()
    eligible = np.flatnonzero(out >= 0)
    if capacity <= 0:
        out[:] = -1
        return out
    if len(eligible) <= capacity:
        return out

    score_at_stop = priority_score[eligible, out[eligible]]
    order = np.lexsort((eligible, out[eligible], -score_at_stop))
    out[eligible[order[capacity:]]] = -1
    return out


def enforce_exact_quota_benchmark(inv, priority_score, budget, rng=None):
    """
    Secondary retrospective fixed-quota benchmark.

    Unlike the primary policy, this comparator may add patients who were not
    selected by the underlying stopping rule in order to reach the exact quota.
    It must not be described as the operational DP policy.
    """
    if priority_score.ndim == 1:
        priority_score = priority_score[:, None]
    n, T = priority_score.shape
    k = int(np.floor(float(budget) * n + 1e-12))
    out = np.asarray(inv, dtype=int).copy()
    if k <= 0:
        return np.full(n, -1, dtype=int)
    if k >= n:
        return np.where(out >= 0, out, 0)
    idx = np.flatnonzero(out >= 0)
    if len(idx) > k:
        sc_inv = priority_score[idx, out[idx]]
        order = np.lexsort((idx, out[idx], -sc_inv))
        out[idx[order[k:]]] = -1
    elif len(idx) < k:
        need = k - len(idx)
        rest = np.flatnonzero(out < 0)
        pk = priority_score[rest].max(axis=1)
        order = np.lexsort((rest, -pk))
        add = rest[order[:need]]
        cut = float(pk[order[need - 1]])
        sub = priority_score[add]
        cr = sub >= cut
        out[add] = np.where(cr.any(axis=1), cr.argmax(axis=1), sub.argmax(axis=1))
    return out


# Backward-compatible name for reproducing the original fixed-quota benchmark.
# New primary-policy code must call enforce_max_budget instead.
def enforce_exact_budget(inv, priority_score, budget, rng=None):
    return enforce_exact_quota_benchmark(inv, priority_score, budget, rng)



def clairvoyant_oracle_inv(D, s, rule_in_only=False):
    n, T = D['p_exact'].shape
    k_bud = int(np.floor(float(s['budget']) * n + 1e-12))
    th = s['theta']
    y = D['y'][:, None]
    pref = D['p_exact']
    p_post = bayes_mcg_update(pref, D['mcg'][:, None], s)
    if rule_in_only:
        p_post = np.maximum(pref, p_post)
    act0 = (D['p_exact'][:, -1:] >= th).astype(float)
    act1 = (p_post >= th).astype(float)
    w0 = np.exp(-(T * s['dt']) / s['tau_c'])
    w1 = np.exp(-((np.arange(T)[None, :] + 1) * s['dt']) / s['tau_c'])
    gain = w1 * (y * act1 - (1.0 - y) * act1 * (th / (1.0 - th))) - w0 * (y * act0 - (1.0 - y) * act0 * (th / (1.0 - th)))
    bep = gain.argmax(axis=1)
    bg = gain[np.arange(n), bep]
    inv = np.full(n, -1, dtype=int)
    pidx = np.flatnonzero(bg > 1e-12)
    if len(pidx) > 0:
        sel = pidx[np.argsort(-bg[pidx])][:k_bud]
        inv[sel] = bep[sel]
    return inv



# ==============================================================================
# 5. EVALUATION METRICS & CALIBRATION DIAGNOSTICS
# ==============================================================================
def final_evaluation_posterior(beliefs, mcg_result, inv, s, rule_in_only=False):
    """
    Evaluate every patient at the common final wearable-observation horizon.

    The MCG likelihood is applied once to the final wearable posterior for
    scanned patients. This relies on the simulator's conditional independence
    assumption between MCG and wearable observations given the latent outcome.
    """
    beliefs = np.asarray(beliefs, dtype=float)
    mcg_result = np.asarray(mcg_result, dtype=int)
    inv = np.asarray(inv, dtype=int)
    if beliefs.ndim != 2 or mcg_result.shape != (beliefs.shape[0],) or inv.shape != (beliefs.shape[0],):
        raise ValueError("beliefs, mcg_result and inv have incompatible shapes")
    p_ref_final = beliefs[:, -1]
    p_mcg_final = bayes_mcg_update(p_ref_final, mcg_result, s)
    if rule_in_only:
        p_mcg_final = np.maximum(p_ref_final, p_mcg_final)
    return np.where(inv >= 0, p_mcg_final, p_ref_final)


def evaluate_policy(D, inv, s, rule_in_only=False, raw_rate=None, beliefs=None):
    y, th = D['y'], s['theta']
    p_mat = D['p_exact'] if beliefs is None else beliefs
    n, T = p_mat.shape
    got = inv >= 0
    tau_s = np.where(got, np.clip(inv, 0, T - 1), T - 1)
    # All policies are evaluated at the same final wearable-observation horizon.
    p_final = final_evaluation_posterior(
        p_mat, D['mcg'], inv, s, rule_in_only=rule_in_only
    )
    act = p_final >= th
    nf = float(n)
    inv_r = float(got.mean())
    nb_g = 1000.0 * (float((act & (y == 1)).sum()) / nf - (float((act & (y == 0)).sum()) / nf) * th / (1.0 - th))
    nb_c = nb_g - 1000.0 * s['c_test'] * inv_r
    wt = np.exp(-np.where(got, (inv + 1) * s['dt'], T * s['dt']) / s['tau_c'])
    nb_d = 1000.0 * (float((wt * (act & (y == 1))).sum()) / nf - (float((wt * (act & (y == 0))).sum()) / nf) * th / (1.0 - th)) - 1000.0 * s['c_test'] * inv_r
    hp = bool((y == 1).any())
    eligible_r = float(inv_r if raw_rate is None else raw_rate)
    budget_r = float(s.get('budget', 1.0))
    return dict(recall=float(got[y == 1].mean()) if hp else 0.0, missed=float((~act)[y == 1].mean()) if hp else 0.0, netben=float(nb_g), netben_cost=float(nb_c), netben_disc=float(nb_d), ttd_med=float(np.median((inv[got] + 1) * s['dt'])) if got.any() else float('nan'), ttd_mean=float(np.mean((inv[got] + 1) * s['dt'])) if got.any() else float('nan'), inv_rate=inv_r, raw_rate=eligible_r, eligible_rate=eligible_r, unused_capacity_rate=max(0.0, budget_r - inv_r), budget_utilization=(inv_r / budget_r if budget_r > 0 else 0.0), forced_scan_rate=max(0.0, inv_r - eligible_r))



def calibration_metrics(p, y, n_bins=10):
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.minimum(np.digitize(p, edges[1:-1]), n_bins - 1)
    ece = 0.0
    curve = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            pm, ym, frac = float(p[m].mean()), float(y[m].mean()), float(m.mean())
            ece += abs(pm - ym) * frac
            curve.append([pm, ym, int(m.sum())])
        else:
            curve.append([float("nan"), float("nan"), 0])
    return dict(brier=brier, ece=float(ece), curve=curve)


# ==============================================================================
# 6. SINGLE REPLICATE ENGINE
# ==============================================================================
def run_replicate(seed, s, want_nn=True, want_platt=True):
    rng = np.random.default_rng(seed)
    dev = simulate_cohort(s["n_dev"], s, rng, compute_bayes=True)
    test = simulate_cohort(s["n_test"], s, rng, compute_bayes=True)
    T = s["T"]
    w = s["w_isf"]

    Xd = np.stack([extract_features(dev, k, include_trop=(w > 0)) for k in range(T)], 1)
    Xt = np.stack([extract_features(test, k, include_trop=(w > 0)) for k in range(T)], 1)
    yy = np.repeat(dev["y"], T)
    sc = StandardScaler().fit(Xd.reshape(-1, Xd.shape[2]))
    flat = lambda X: sc.transform(X.reshape(-1, X.shape[2]))

    lr = LogisticRegression(max_iter=2000).fit(flat(Xd), yy)
    lr_d = lr.predict_proba(flat(Xd))[:, 1].reshape(s["n_dev"], T)
    lr_t = lr.predict_proba(flat(Xt))[:, 1].reshape(s["n_test"], T)

    scores = {"Logistic regression": (lr_d, lr_t)}
    if want_nn:
        sub = rng.choice(len(yy), min(60000, len(yy)), replace=False)
        nnm = MLPClassifier((32, 16), alpha=1e-2, max_iter=60, early_stopping=True,
                            random_state=seed).fit(flat(Xd)[sub], yy[sub])
        scores["Neural network"] = (
            nnm.predict_proba(flat(Xd))[:, 1].reshape(s["n_dev"], T),
            nnm.predict_proba(flat(Xt))[:, 1].reshape(s["n_test"], T),
        )

    fz_d, _ = fuzzy_trajectory(dev, w, crisp=False)
    fz_t, fz_dom = fuzzy_trajectory(test, w, crisp=False)
    cr_d, _ = fuzzy_trajectory(dev, w, crisp=True)
    cr_t, _ = fuzzy_trajectory(test, w, crisp=True)

    scores["Fuzzy rules"] = (fz_d + 1e-6 * dev["z0"][:, None], fz_t + 1e-6 * test["z0"][:, None])
    scores["Crisp rules"] = (cr_d + 1e-6 * dev["z0"][:, None], cr_t + 1e-6 * test["z0"][:, None])

    fz_iso_d, fz_iso_t = calibrate_scores(fz_d, dev["y"], fz_t, method="isotonic")
    fz_plt_d, fz_plt_t = calibrate_scores(fz_d, dev["y"], fz_t, method="platt") if want_platt else (None, None)

    b = s["budget"]
    out_modes = {}
    saved_invs = {}

    for mode_name, ri in [("standard", False), ("rule_in_only", True)]:
        res = {}
        invs_m = {}
        lambdas = {}
        dp_diagnostics = {}

        for pname, (sd, st) in scores.items():
            inv_raw = sequential_threshold_policy(sd, st, b)
            raw_r = float((inv_raw >= 0).mean())
            inv = enforce_max_budget(inv_raw, st, b)
            invs_m[pname] = inv
            res[pname] = evaluate_policy(test, inv, s, rule_in_only=ri, raw_rate=raw_r)
            inv_quota = enforce_exact_quota_benchmark(inv_raw, st, b, rng)
            res[pname + " [Exact-quota benchmark]"] = evaluate_policy(
                test, inv_quota, s, rule_in_only=ri, raw_rate=raw_r
            )

        voi_specs = [
            ("Oracle Bayes + VOI", dev["p_exact"], test["p_exact"]),
            ("Logistic + VOI", lr_d, lr_t),
            ("Fuzzy + VOI (Isotonic)", fz_iso_d, fz_iso_t),
        ]
        if want_platt:
            voi_specs.append(("Fuzzy + VOI (Platt)", fz_plt_d, fz_plt_t))

        for pname, pd_, pt_ in voi_specs:
            inv_raw, lam, dp_info = dp_voi_policy(pd_, pt_, s, rule_in_only=ri, return_diagnostics=True)
            raw_r = float((inv_raw >= 0).mean())
            voi_patient = expected_voi(pt_, s, rule_in_only=ri)
            pri = dp_patient_priority(pt_, s, lam, rule_in_only=ri)
            inv = enforce_max_budget(inv_raw, pri, b)
            invs_m[pname] = inv
            lambdas[pname] = lam
            dp_diagnostics[pname] = dp_info
            res[pname] = evaluate_policy(test, inv, s, rule_in_only=ri, raw_rate=raw_r)
            quota_priority = voi_patient + 1e-9 * pt_
            inv_quota = enforce_exact_quota_benchmark(inv_raw, quota_priority, b, rng)
            res[pname + " [Exact-quota benchmark]"] = evaluate_policy(
                test, inv_quota, s, rule_in_only=ri, raw_rate=raw_r
            )

        rand_inv = np.full(s["n_test"], -1, dtype=int)
        rand_inv[rng.choice(s["n_test"], int(np.floor(float(b) * s["n_test"] + 1e-12)), replace=False)] = 0
        res["Random"] = evaluate_policy(test, rand_inv, s, rule_in_only=ri)
        res["No MCG"] = evaluate_policy(test, np.full(s["n_test"], -1, dtype=int), s, rule_in_only=ri)
        res["MCG for all"] = evaluate_policy(test, np.zeros(s["n_test"], dtype=int), s, rule_in_only=ri)
        clair_inv = clairvoyant_oracle_inv(test, s, rule_in_only=ri)
        res["Clairvoyant Oracle"] = evaluate_policy(test, clair_inv, s, rule_in_only=ri)

        got_fz_voi = invs_m["Fuzzy + VOI (Isotonic)"] >= 0
        dom_vals = fz_dom[np.flatnonzero(got_fz_voi), invs_m["Fuzzy + VOI (Isotonic)"][got_fz_voi]]
        res["_meta"] = dict(
            lambdas=lambdas,
            dp_transition_diagnostics=dp_diagnostics,
            trace_fuzzy_voi=float((dom_vals >= 0.5).mean()) if len(dom_vals) > 0 else 0.0,
            pooled_ttd_fuzzy_voi=((invs_m["Fuzzy + VOI (Isotonic)"][got_fz_voi] + 1) * s["dt"]).tolist(),
            pooled_ttd_lr_voi=((invs_m["Logistic + VOI"][invs_m["Logistic + VOI"] >= 0] + 1) * s["dt"]).tolist(),
            pooled_ttd_oracle_voi=((invs_m["Oracle Bayes + VOI"][invs_m["Oracle Bayes + VOI"] >= 0] + 1) * s["dt"]).tolist(),
        )
        out_modes[mode_name] = res
        saved_invs[mode_name] = invs_m

    cal = {
        "Oracle Bayes": calibration_metrics(test["p_exact"][:, -1], test["y"]),
        "Logistic": calibration_metrics(lr_t[:, -1], test["y"]),
        "Fuzzy (Isotonic)": calibration_metrics(fz_iso_t[:, -1], test["y"]),
    }
    if want_platt:
        cal["Fuzzy (Platt)"] = calibration_metrics(fz_plt_t[:, -1], test["y"])

    return out_modes, cal, (dev, test, lr_d, lr_t, fz_iso_d, fz_iso_t, saved_invs)


# ==============================================================================
# 7. STATISTICAL AGGREGATION & PAIRED HYPOTHESIS TESTING
# ==============================================================================
def summarise_list(vals):
    a = np.asarray(vals, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return [float("nan"), float("nan"), float("nan"), float("nan")]
    return [float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
            float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


def paired_tests(runs, contrasts, metrics=("netben", "missed", "ttd_med")):
    raw = {}
    for metric in metrics:
        pvals_t = []
        keys = []
        for a, b in contrasts:
            diffs = np.array([r[a][metric] - r[b][metric] for r in runs], dtype=float)
            diffs = diffs[~np.isnan(diffs)]
            if len(diffs) == 0:
                k = a + ' minus ' + b
                raw[(metric, k)] = dict(mean=float('nan'), sd=float('nan'), q025=float('nan'), q975=float('nan'), cohens_dz=float('nan'), p_ttest=1.0, p_wilcoxon=1.0)
                pvals_t.append(1.0); keys.append(k); continue
            mean_d = float(np.mean(diffs))
            sd_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
            dz = mean_d / sd_d if sd_d > 1e-12 else 0.0
            if sd_d > 1e-12 and len(diffs) > 1:
                _, pt = stats.ttest_1samp(diffs, 0.0)
                try:
                    _, pw = stats.wilcoxon(diffs)
                except ValueError:
                    pw = 1.0
            else:
                pt, pw = 1.0, 1.0
            k = f"{a} minus {b}"
            raw[(metric, k)] = dict(
                mean=mean_d,
                sd=sd_d,
                q025=float(np.quantile(diffs, 0.025)),
                q975=float(np.quantile(diffs, 0.975)),
                cohens_dz=float(dz),
                p_ttest=float(pt),
                p_wilcoxon=float(pw),
            )
            pvals_t.append(pt)
            keys.append(k)

        order = np.argsort(pvals_t)
        m = len(pvals_t)
        adj = np.zeros(m)
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, pvals_t[idx] * (m - rank))
            running_max = max(running_max, val)
            adj[idx] = running_max
        for idx, k in enumerate(keys):
            raw[(metric, k)]["p_holm"] = float(adj[idx])

    out = {}
    for (metric, k), d in raw.items():
        out.setdefault(metric, {})[k] = d
    return out


# ==============================================================================
# 8. QUEUEING EXPERIMENT (ACTUAL VOI POLICIES + STOCHASTIC EXAM DURATION)
# ==============================================================================
def simulate_queue(inv, beliefs, y, s, rng, load_per_day=96, exam_mode="fixed"):
    n = len(inv)
    arrive = np.cumsum(rng.exponential(1440.0 / load_per_day, n))
    sel = np.flatnonzero(inv >= 0)
    if len(sel) == 0:
        return {}
    ready = arrive[sel] + (inv[sel] + 1) * s["dt"]
    p_sel = beliefs[sel, inv[sel]]
    pri = expected_voi(p_sel, s, rule_in_only=False) + 1e-6 * p_sel

    if exam_mode == "fixed":
        durations = np.full(len(sel), 20.0)
    else:
        shape = (20.0 / 6.0) ** 2
        scale = 20.0 / shape
        durations = rng.gamma(shape, scale, len(sel))

    out = {}
    for mode in ["FIFO", "VOI-Priority"]:
        order = np.argsort(ready)
        wait = np.zeros(len(sel))
        queue, i, now = [], 0, 0.0
        while i < len(sel) or queue:
            if not queue:
                now = max(now, ready[order[i]])
            while i < len(sel) and ready[order[i]] <= now:
                queue.append(order[i])
                i += 1
            j = queue.pop(0) if mode == "FIFO" else queue.pop(int(np.argmax(pri[queue])))
            wait[j] = now - ready[j]
            now += durations[j]
        hr = y[sel] == 1
        out[mode] = dict(
            median_hr=float(np.median(wait[hr])) if hr.any() else 0.0,
            p90_hr=float(np.quantile(wait[hr], 0.90)) if hr.any() else 0.0,
            median_all=float(np.median(wait)),
            p90_all=float(np.quantile(wait, 0.90)),
        )
    return out