"""Extensions of the three-phase model (play/three_phase.py) for the IEEE figure book (play/run_ieee_figures.py).

1. Practical window-assignment rules, by Monte Carlo over transformers (customers on random phases, as connected):
     one          one window: every moderate and large customer at once;
     phase-aware  the DNSP places each phase's customers heaviest first, each in the lighter relief window (the
                  paper's rule); it reaches the lowest peak of three_phase.phase_peak, so the Monte Carlo checks the
                  exact model;
     circuit      the same rule over the whole circuit, without knowing the phases (phase records are often poor);
     coin         each moderate and large customer is put in a relief window at random, with no data at all;
     choice       each moderate and large customer chooses one of the three windows at random (free choice).
   A transformer needs action (phase change or upgrade) if some phase is over its limit.

2. Daily behaviour: each moderate and large customer uses its load on a given day with probability q, independently
   (q = 1: the all-on model). With 2025 rooftop PV at the weakest moment of the windows that carry the peak
   (three_phase.window_pv), the expected number of days a year the transformer is over its limit is
     E = sum_d [1 - prod_phases prod_windows P(extra current <= T - base + I_PV f_d)],
   and the DNSP acts when E > D (10 days). As connected: Monte Carlo over the phases. Phase change: the circuit's
   customers split by the same heaviest-first rule over phases (large ones round robin, moderate ones to the least
   loaded phase), then heaviest first over the relief windows; this split reaches the balanced peak of
   three_phase.balanced_peak (checked). Upgrade: even the balanced split has E > D (exact sum over compositions).
"""
import sys
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import binom

from play import three_phase as tp

D_M = tp.CURRENT[1] - tp.CURRENT[0]                     # A, extra current of a moderate customer (one unit)
BETA = (tp.CURRENT[2] - tp.CURRENT[0]) // D_M           # units of a large customer (4)


# ---------------------------------------------------------------- heaviest-first rules
def relief_split(m, l, beta=BETA):
    """(m_A, l_A, m_B, l_B) customers in the morning (A) and afternoon (B) relief windows when they are placed heaviest
    first, each in the lighter window: large ones alternate, moderate ones fill the gap, then alternate. Arrays."""
    m, l = np.asarray(m), np.asarray(l)
    l_a, l_b = (l + 1) // 2, l // 2
    gap = np.minimum(m, beta * (l_a - l_b))
    r = m - gap
    return r // 2, l_a, gap + (r + 1) // 2, l_b


def balanced_split(n_m, n_l, beta=BETA, n_phi=tp.N_PHI):
    """[(m, l)] * 3: the circuit's customers placed heaviest first over the phases (large round robin, moderate to the
    least loaded phase in units of 20 A), at most n_phi on a phase."""
    l = [n_l // 3 + (i < n_l % 3) for i in range(3)]
    m = [0, 0, 0]
    for _ in range(n_m):
        free = [i for i in range(3) if m[i] + l[i] < n_phi]
        i = min(free, key=lambda j: (beta * l[j] + m[j], j))
        m[i] += 1
    return list(zip(m, l))


def phase_extra(rule, m, l, rng, beta=BETA):
    """(samples, 3) extra current of each phase at its peak, in units of 20 A, under a window-assignment rule;
    m, l: (samples, 3) moderate and large customers on each phase."""
    if rule == "one":
        return m + beta * l
    if rule == "phase-aware":
        m_a, l_a, m_b, l_b = relief_split(m, l, beta)
        return np.maximum(m_a + beta * l_a, m_b + beta * l_b)
    if rule == "coin":
        m_a, l_a = rng.binomial(m, 0.5), rng.binomial(l, 0.5)
        return np.maximum(m_a + beta * l_a, (m - m_a) + beta * (l - l_a))
    if rule == "choice":                                 # morning, default (overlaps both), afternoon
        mm = rng.multinomial(m, [1 / 3] * 3)
        ll = rng.multinomial(l, [1 / 3] * 3)
        u = mm + beta * ll
        return np.maximum(u[..., 0] + u[..., 1], u[..., 1] + u[..., 2])
    if rule == "circuit":                                # heaviest first over the circuit, phases unknown
        n_l, n_m = l.sum(axis=1), m.sum(axis=1)
        l_a = (n_l + 1) // 2                             # large ones alternate
        gap = np.minimum(n_m, beta * (l_a - n_l // 2))
        m_a = (n_m - gap) // 2                           # moderate ones fill the gap, then alternate
        xl, xm = split_random(l, l_a, rng), split_random(m, m_a, rng)   # which of them sit on each phase
        return np.maximum(xm + beta * xl, (m - xm) + beta * (l - xl))
    raise ValueError(rule)


def split_random(counts, k, rng):
    """(samples, 3) how many of k customers drawn at random without replacement from three phases holding `counts`
    customers sit on each phase (sequential hypergeometric draws)."""
    out = np.zeros_like(counts)
    left = k.copy()
    for i in range(2):
        take = rng.hypergeometric(counts[:, i], counts[:, i + 1:].sum(axis=1), left)
        out[:, i], left = take, left - take
    out[:, 2] = left
    return out


def mix_row(p):
    """(p_S, p_M, p_L) of a share rho of moderate + large customers (the paper's 30 : 1), or of a given mix."""
    return tp.mix(p)[0] if np.ndim(p) == 0 else np.asarray(p, float).ravel()


def needs_action(rule, rho, samples=200_000, seed=7, chunk=50_000):
    """P(some phase is over its limit as connected) under a rule, by Monte Carlo (cloudy day, all-on); rho is a share
    of moderate + large customers or a mix (p_S, p_M, p_L)."""
    rng = np.random.default_rng(seed)
    p = mix_row(rho)
    head = tp.HEAD / D_M
    hits = 0
    for start in range(0, samples, chunk):
        n = min(chunk, samples - start)
        comp = rng.multinomial(tp.N_PHI, p, size=(n, 3))                      # (n, 3 phases, S M L)
        hits += (phase_extra(rule, comp[..., 1], comp[..., 2], rng) > head).any(axis=1).sum()
    return hits / samples


# ---------------------------------------------------------------- daily behaviour with PV
@lru_cache(maxsize=None)
def window_cdf(q, beta=BETA, n_max=tp.N_PHI):
    """{(m, l): cdf} of the extra current of a window (units of 20 A) holding m moderate and l large customers, each
    using its load with probability q."""
    out = {}
    for m in range(n_max + 1):
        pm = binom.pmf(np.arange(m + 1), m, q)
        for l in range(n_max + 1 - m):
            pl = binom.pmf(np.arange(l + 1), l, q)
            pmf = np.zeros(m + beta * l + 1)
            for j, w in enumerate(pl):
                pmf[beta * j: beta * j + m + 1] += w * pm
            out[(m, l)] = np.cumsum(pmf)
    return out


@lru_cache(maxsize=None)
def daily_over(k, q, days=None):
    """(n_phi + 1, n_phi + 1, 365) probability that a phase with m moderate and l large customers is over its limit on
    each day of 2025 (k windows; customers placed heaviest first in the relief windows)."""
    cdf = window_cdf(q)
    room = np.floor((tp.HEAD + tp.I_PV * tp.window_pv(k)) / D_M).astype(int)   # (365,) units of 20 A
    out = np.ones((tp.N_PHI + 1, tp.N_PHI + 1, len(room)))
    at = lambda key: cdf[key][np.minimum(room, len(cdf[key]) - 1)]
    for m in range(tp.N_PHI + 1):
        for l in range(tp.N_PHI + 1 - m):
            if k == 1:
                out[m, l] = 1 - at((m, l))
            else:
                m_a, l_a, m_b, l_b = (int(v) for v in relief_split(m, l))
                out[m, l] = 1 - at((m_a, l_a)) * at((m_b, l_b))
    return out


def expected_days(over, m, l):
    """(samples,) expected days a year the transformer is over its limit; m, l: (samples, 3)."""
    ok = np.ones((len(m), over.shape[2]))
    for i in range(3):
        ok *= 1 - over[m[:, i], l[:, i]]
    return (1 - ok).sum(axis=1)


def behaviour_steps(k, q, rho, tolerated=tp.TOLERATED_DAYS, samples=100_000, seed=11, chunk=10_000):
    """(overload, solved by phase change, upgrade) probabilities with daily behaviour q and 2025 PV: the DNSP acts
    when the expected days over the limit exceed `tolerated`. Overload by Monte Carlo over phases as connected;
    upgrade exact over circuit compositions (the balanced split)."""
    over = daily_over(k, q)
    p = mix_row(rho)[None, :]
    w = tp.pmf(tp.N, p)[0]
    up = 0.0
    for n_m, n_l in zip(*np.nonzero(w > 1e-12)):
        (m0, l0), (m1, l1), (m2, l2) = balanced_split(int(n_m), int(n_l))
        e = expected_days(over, np.array([[m0, m1, m2]]), np.array([[l0, l1, l2]]))[0]
        up += w[n_m, n_l] * (e > tolerated)
    rng, hits = np.random.default_rng(seed), 0
    for start in range(0, samples, chunk):
        n = min(chunk, samples - start)
        comp = rng.multinomial(tp.N_PHI, p[0], size=(n, 3))
        hits += (expected_days(over, comp[..., 1], comp[..., 2]) > tolerated).sum()
    o = hits / samples
    return o, max(o - up, 0.0), up


# ---------------------------------------------------------------- more non-overlapping windows
def steps_bins(bins, p, limit=tp.T, beta=BETA):
    """(overload, solved by phase change, upgrade) with `bins` non-overlapping windows per phase (1: one window; 2:
    the relief windows of the proposal; 3, 4: shorter windows). Heaviest first over B windows (or 3B phase-windows)
    gives the lowest peak max(ceil(U / B), beta ceil(l / B)) units of 20 A, U = m + beta l (the per-phase customer
    limit is ignored; it binds only when nearly everyone is flexible)."""
    head = (limit - tp.N_PHI * tp.CURRENT[0]) / D_M
    m, l = np.meshgrid(np.arange(tp.N + 1), np.arange(tp.N + 1), indexing="ij")
    units = lambda b: np.maximum(-(-(m + beta * l) // b), beta * -(-l // b))  # ceil divisions
    o = (tp.pmf(tp.N_PHI, p) * (units(bins)[: tp.N_PHI + 1, : tp.N_PHI + 1] > head)).sum(axis=(1, 2))
    up = (tp.pmf(tp.N, p) * (units(3 * bins) > head)).sum(axis=(1, 2))
    over = 1 - (1 - o) ** 3
    return over, over - up, up


# ---------------------------------------------------------------- checks
def check():
    """Heaviest-first placement reaches the exact lowest peaks; returns the number of failures."""
    fails = 0
    for k in (1, 3):
        peak = tp.phase_peak(k)
        for m in range(tp.N_PHI + 1):
            for l in range(tp.N_PHI + 1 - m):
                u = m + BETA * l if k == 1 else max(a + BETA * b for a, b in
                                                     zip(relief_split(m, l)[::2], relief_split(m, l)[1::2]))
                fails += tp.N_PHI * tp.CURRENT[0] + D_M * u != peak[m, l]
        star = tp.balanced_peak(k)
        for n_m in range(0, 91):
            for n_l in range(0, min(16, tp.N + 1 - n_m)):                      # feasible compositions only
                parts = balanced_split(n_m, n_l)
                fails += max(peak[a, b] for a, b in parts) != star[n_m, n_l]
    p = tp.mix(np.linspace(0, 0.5, 11))
    for bins, k in ((1, 1), (2, 3)):                    # the closed form against the exact model
        fails += not np.allclose(steps_bins(bins, p), tp.steps(k, p), atol=1e-12)
    print(f"three_phase_sim.check: {fails} failure(s)")
    return fails


if __name__ == "__main__":
    sys.exit(1 if check() else 0)
