"""Three-phase model: one distribution transformer feeds one circuit of N = 3 N_PHI customers, N_PHI on each phase.
Plain description: doc/draft/implementation.pdf. Figures: figures/draft.py.

Each phase is the paper's circuit (model/phase.py with N = N_PHI): its customers are small, moderate or
large (S, M, L) with probabilities p, independently, and draw I_j inside their free window and I_S outside (all-on,
the cloudy day). One window: every M and L customer is in it. Three windows: the DNSP assigns each phase's M and L
customers to the windows (lowest overload, then most soak, as in the paper). The DNSP answers an overload in sequence:
  overload       a phase, as connected, is over T          P(overload) = 1 - (1 - o)^3,   o = P(peak(m, l) > T)
  phase change   customers are moved between phases       P(phase change) = P(overload) - P(upgrade)
                 (N_PHI each); solved if they fit
  upgrade        the balanced phases are still over T     P(upgrade) = P(peak*(n_M, n_L) > T)
peak(m, l)   lowest peak current of a phase with m moderate and l large customers, over every window allocation;
peak*(n)     lowest peak of the fullest phase over every split of the circuit's customers into three phases.
The phases are independent multinomials Mult(N_PHI, p), so the circuit is Mult(N, p); an upgrade implies an overload
(the phases as connected are one of the splits), so P(phase change) is a difference.

Rooftop PV (draft Sec. 6): each phase has local PV I_PV f_d(t), f = VIC rooftop PV / its 2025 maximum, and the DNSP
acts when a trigger holds on more than D days of 2025. With the PV taken at the weakest moment of the windows that
carry the peak (the window; the two relief windows), a phase is over on day d iff peak > T + I_PV f_d, so the rule is
the cloudy-day test against effective_limit = T + I_PV f_(D+1), the PV of the (D + 1)-th cloudiest day.

Run from the repo root:  python -m model.three_phase   (prints the baseline and runs the brute-force checks)
"""
import sys
from functools import lru_cache
from itertools import product
from math import ceil
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.special import gammaln, xlogy

from model import config, data, phase
from model.phase import in_range, min_peak, splits

# ================================================================ INPUTS
N_PHI = config.N                                        # customers per phase: the paper's circuit (40)
N = 3 * N_PHI                                           # customers per circuit, one circuit per transformer (120)
T = config.T                                            # A, limit of each phase of the transformer (1,000 A)
CURRENT = (config.CURRENT["S"], config.CURRENT["M"], config.CURRENT["L"])   # A in the window: (20, 40, 100)
V = config.V                                            # V per phase
P_M_BASE, P_L_BASE = 0.15, 0.01                         # baseline mix of the draft: moderate 15%, large 1% (small 84%)
RHO = phase.TODAY                                       # baseline of the IEEE figure book: moderate + large 31%, 30 : 1
PV_SHARE, PV_KW = 0.3, 6.6                              # share of customers with rooftop PV; kW per system at the
                                                        # year's peak output (draft setting)
TOLERATED_DAYS = 0                                      # the DNSP acts when a trigger holds on more days than this
PV_AVERAGE = True                                       # 2025 PV (draft): average over every 5-minute step of the
                                                        # windows in 2025, not the tolerated-days rule
# ==================================================================================
BASE = N_PHI * CURRENT[0]                               # A per phase with nobody's extra current (800 A)
HEAD = T - BASE                                         # A of room per phase for extra current (200 A)
I_PV = N_PHI * PV_SHARE * PV_KW * 1000 / V              # A of local PV per phase at the year's peak output (330 A)
BASE_MIX = np.array([[1 - P_M_BASE - P_L_BASE, P_M_BASE, P_L_BASE]])   # the baseline mix row (S, M, L)


def mix_dict(p):
    """{S, M, L} shares of one mix row p."""
    return dict(zip("SML", (float(v) for v in np.ravel(p))))


def mix(rho):
    """(rows, 3) mixes (p_S, p_M, p_L) for shares rho of moderate + large customers, p_M : p_L = 30 : 1 (paper)."""
    rho = np.atleast_1d(np.asarray(rho, float))
    return np.stack([1 - rho, rho * phase.RATIO["M"], rho * phase.RATIO["L"]], axis=1)


def capped(cap):
    """Currents in the window when free power is capped at `cap` A per customer (None: no cap)."""
    return CURRENT if cap is None else tuple(min(i, max(cap, CURRENT[0])) for i in CURRENT)


RULES = ("optimal", "large")                            # window allocation with three windows (see phase_peak)


@lru_cache(maxsize=None)
def phase_peak(k, current=CURRENT, n_phi=N_PHI, rule="optimal"):
    """(n_phi + 1, n_phi + 1) lowest peak current (A) of a phase with m moderate and l large customers, inf where
    m + l > n_phi. One window: all of them at once. Two or three windows, rule "optimal": the middle window overlaps
    both relief windows, so the lowest peak leaves it empty and splits the customers between the relief windows, which
    do not overlap. Rule "large": the moderate customers stay in the middle window and only the large ones are placed;
    the middle window is open whenever a relief window peaks, so the lowest peak splits the large customers between
    the relief windows (check() compares both with every allocation of the paper's windows)."""
    dm, dl = current[1] - current[0], current[2] - current[0]
    m, l = np.meshgrid(np.arange(n_phi + 1), np.arange(n_phi + 1), indexing="ij")
    if isinstance(rule, float):                         # cap: at most floor(rule (m + l)) leave the middle window
        if k == 1 or not 0 <= rule <= 1:
            raise ValueError(f"a cap needs three windows and 0 <= cap <= 1, got k={k}, cap={rule}")
        relief = phase_peak(k, current, n_phi) - n_phi * current[0]     # lowest relief peak of the customers moved
        moved_max = np.floor(rule * (m + l) + 1e-9)
        best = np.full(m.shape, np.inf)
        for a, b in zip(*np.nonzero(np.isfinite(relief))):
            fits = (m >= a) & (l >= b) & (a + b <= moved_max)
            best = np.where(fits, np.minimum(best, dm * (m - a) + dl * (l - b) + relief[a, b]), best)
        return np.where(m + l <= n_phi, n_phi * current[0] + best, np.inf)
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    extra = (dm * m + dl * l).astype(float)
    if k > 1 and rule == "large":
        extra = (dm * m + dl * np.ceil(l / 2)).astype(float)
    elif k > 1:
        best = np.full(extra.shape, np.inf)
        for m1, l1 in product(range(n_phi + 1), repeat=2):          # (m1, l1) in the morning, the rest afternoon
            morning = dm * m1 + dl * l1
            best = np.where((m >= m1) & (l >= l1), np.minimum(best, np.maximum(morning, extra - morning)), best)
        extra = best
    return np.where(m + l <= n_phi, n_phi * current[0] + extra, np.inf)


@lru_cache(maxsize=None)
def balanced_peak(k, current=CURRENT, n_phi=N_PHI, rule="optimal"):
    """(3 n_phi + 1, 3 n_phi + 1) lowest peak of the fullest phase over every split of n_M moderate and n_L large
    customers into three phases of n_phi customers: peak*(n) = min over splits of max(phase peaks), one phase at a
    time, each phase allocated to the windows by `rule`."""
    peak = phase_peak(k, current, n_phi, rule)
    out = peak
    for _ in range(2):
        size = out.shape[0] + n_phi
        nxt = np.full((size, size), np.inf)
        for m1, l1 in product(range(n_phi + 1), repeat=2):
            if np.isfinite(peak[m1, l1]):
                block = nxt[m1:m1 + out.shape[0], l1:l1 + out.shape[1]]
                np.minimum(block, np.maximum(peak[m1, l1], out), out=block)
        out = nxt
    return out


ASSIGNMENTS = ("number", "load")                       # phase assignment: equal customer number, or equal load


@lru_cache(maxsize=None)
def load_capacity(k, limit=T, current=CURRENT, n_phi=N_PHI, rule="optimal"):
    """(3 n_phi + 1, 3 n_phi + 1) most small customers three phases can still carry when n_M moderate and n_L large
    customers are split between them with any number of customers per phase, every phase within `limit` (-inf where no
    split fits). A phase with m moderate and l large customers peaks at I_S (s + m + l) + extra(m, l), so it takes
    s = floor((limit - extra) / I_S) - m - l small customers at most; the circuit fits iff the most over every split
    is at least its N - n_M - n_L small customers."""
    cap = int(limit // current[0])                                  # customers of I_S a phase can carry
    extra = phase_peak(k, current, cap, rule) - cap * current[0]    # (cap + 1, cap + 1) extra current, inf past cap
    m, l = np.meshgrid(np.arange(cap + 1), np.arange(cap + 1), indexing="ij")
    with np.errstate(invalid="ignore"):
        slots = np.floor((limit - extra) / current[0]) - m - l
    slots = np.where(np.isfinite(slots) & (slots >= 0), slots, -np.inf)
    out = slots
    for _ in range(2):                                              # most over every split, one phase at a time
        nxt = np.full((out.shape[0] + cap, out.shape[1] + cap), -np.inf)
        for m1, l1 in zip(*np.nonzero(np.isfinite(slots))):
            block = nxt[m1:m1 + out.shape[0], l1:l1 + out.shape[1]]
            np.maximum(block, slots[m1, l1] + out, out=block)
        out = nxt
    full = np.full((3 * n_phi + 1, 3 * n_phi + 1), -np.inf)
    size = min(full.shape[0], out.shape[0])
    full[:size, :size] = out[:size, :size]
    return full


def pmf(n, p):
    """(rows, n + 1, n + 1) probability that n customers hold m moderate and l large ones, for each mix row p."""
    p = np.atleast_2d(p)[:, :, None, None]
    m, l = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    s = np.maximum(n - m - l, 0)
    logw = (gammaln(n + 1) - gammaln(s + 1) - gammaln(m + 1) - gammaln(l + 1)
            + xlogy(s, p[:, 0]) + xlogy(m, p[:, 1]) + xlogy(l, p[:, 2]))
    return np.where(m + l <= n, np.exp(logw), 0.0)


def steps(k, p, limit=T, current=CURRENT, n_phi=N_PHI, rule="optimal", assignment="number"):
    """(overload, solved by phase change, transformer upgrade) probabilities of one transformer, one per mix row of p,
    with k windows allocated by `rule`, phase limit `limit` (A), window currents `current` and n_phi customers per
    phase. Assignment "number": customers are connected n_phi per phase at random and a phase change moves them,
    keeping n_phi per phase. Assignment "load": customers are assigned to phases by load, any number per phase, so the
    phases are balanced from the start: no phase change, an upgrade when even then a phase is over."""
    if assignment not in ASSIGNMENTS:
        raise ValueError(f"unknown assignment {assignment!r}")
    if assignment == "load" and isinstance(limit, tuple):
        up = sum(w * steps(k, p, lim, current, n_phi, rule, assignment)[2] for lim, w in zip(*limit))
        return up, np.zeros_like(up), up
    if assignment == "load":
        n_m, n_l = np.meshgrid(np.arange(3 * n_phi + 1), np.arange(3 * n_phi + 1), indexing="ij")
        over_balanced = load_capacity(k, limit, current, n_phi, rule) < 3 * n_phi - n_m - n_l
        up = (pmf(3 * n_phi, p) * over_balanced).sum(axis=(1, 2))
        return up, np.zeros_like(up), up
    if isinstance(limit, tuple):                        # (limits, weights): average over the limits (pv_limits)
        limits, weights = limit
        o = exceed(pmf(n_phi, p), phase_peak(k, current, n_phi, rule), limits)
        up = exceed(pmf(3 * n_phi, p), balanced_peak(k, current, n_phi, rule), limits) @ weights
        over = (1 - (1 - o) ** 3) @ weights
        return over, over - up, up
    o = (pmf(n_phi, p) * (phase_peak(k, current, n_phi, rule) > limit)).sum(axis=(1, 2))
    up = (pmf(3 * n_phi, p) * (balanced_peak(k, current, n_phi, rule) > limit)).sum(axis=(1, 2))
    over = 1 - (1 - o) ** 3
    return over, over - up, up


def exceed(w, peak, limits):
    """(rows, len(limits)) P(peak > L) for each limit L, with w the pmf of each mix row over the cells of peak (nan:
    impossible cell)."""
    flat = np.where(np.isnan(peak), -np.inf, peak).ravel()
    order = np.argsort(flat, kind="stable")
    values, starts = np.unique(flat[order], return_index=True)
    mass = np.add.reduceat(w.reshape(len(w), -1)[:, order], starts, axis=1)
    tail = np.c_[mass[:, ::-1].cumsum(axis=1)[:, ::-1], np.zeros(len(w))]    # tail[:, i] = P(peak >= values[i])
    return tail[:, np.searchsorted(values, limits, side="right")]


def upgrade_size(k, p, sizes=(1, 2, 3, 4), rule="optimal", limit=T):
    """{size: probability per mix row} of the room for extra current per phase the transformer needs, in multiples of
    today's HEAD, with k windows allocated by `rule` and phase limit `limit` (T + local PV with rooftop PV): 1 = no
    upgrade; the last size means that many or more. A (limits, weights) limit averages over the limits."""
    if isinstance(limit, tuple):
        parts = [upgrade_size(k, p, sizes, rule, lim) for lim in limit[0]]
        return {s: sum(w * part[s] for part, w in zip(parts, limit[1])) for s in sizes}
    need = np.ceil((balanced_peak(k, rule=rule) - (limit - HEAD)) / HEAD)
    need = np.clip(np.where(np.isfinite(need), need, sizes[-1]), sizes[0], sizes[-1])
    w = pmf(N, p)
    return {s: (w * (need == s)).sum(axis=(1, 2)) for s in sizes}


# ---------------------------------------------------------------- rooftop PV
@lru_cache(maxsize=None)
def pv_year():
    """(days, slots) VIC rooftop PV of 2025 as a share of its maximum, and (days,) the season of each day."""
    mw, days = data.pv()
    months = np.array([int(d[5:7]) for d in days])
    season = np.empty(len(days), object)
    for name, ms in phase.SEASONS.items():
        season[np.isin(months, ms)] = name
    return mw / mw.max(), season


def peak_windows(k, season):
    """The windows that carry a phase's peak in a season: the window (one window); the two relief windows (three)."""
    design = phase.year_designs(k)[season]
    return design if k == 1 else (design[0], design[-1])


@lru_cache(maxsize=None)
def window_pv_steps(k):
    """(days, slots) PV share at each 5-minute step of 2025 inside the windows that carry the peak (peak_windows);
    nan outside them."""
    f, season = pv_year()
    out = np.full(f.shape, np.nan)
    for name in phase.SEASONS:
        mask = np.zeros(config.SLOTS, bool)
        for a, b in peak_windows(k, name):
            mask |= in_range(a, b)
        rows = season == name
        out[np.ix_(rows, mask)] = f[rows][:, mask]
    return out


@lru_cache(maxsize=None)
def window_pv(k):
    """(days,) lowest PV share inside the windows that carry the peak (peak_windows), on each day of 2025."""
    return np.nanmin(window_pv_steps(k), axis=1)


@lru_cache(maxsize=None)
def pv_limits(k, cancelled=0):
    """(limits, weights): the phase limit T + I_PV f (A, down to whole amps, as every peak is) at every 5-minute step
    of 2025 inside the windows that carry the peak, and the share of those steps at each; no limit (inf) on the
    `cancelled` days with the least PV in one window, when there is no free power."""
    f = window_pv_steps(k).copy()
    f[np.argsort(window_pv(1), kind="stable")[:cancelled]] = np.inf
    f = f[~np.isnan(f)]
    limits, counts = np.unique(np.floor(T + I_PV * f), return_counts=True)
    return limits, counts / counts.sum()


def pv_limit(k, cancelled=0):
    """Phase limit with 2025 PV: the average over the steps of 2025 (pv_limits) if PV_AVERAGE, else the limit of the
    tolerated-days rule (effective_limit)."""
    return pv_limits(k, cancelled) if PV_AVERAGE else effective_limit(k, TOLERATED_DAYS + cancelled)


def effective_limit(k, days=TOLERATED_DAYS):
    """Phase limit (A) equivalent to acting when T is exceeded on more than `days` days of 2025: T plus the local PV
    of the (days + 1)-th cloudiest day at the weakest moment of its windows; inf (never) if days >= 365."""
    pv = np.sort(window_pv(k))
    return T + I_PV * pv[days] if days < len(pv) else np.inf


# ---------------------------------------------------------------- soak (paper's definition: % of the PV in 08-16)
def soak_one_window(p, cap=None, cancelled=0):
    """Soak (%) of one window at one mix p: the tariff load counts while the window is open (paper: uptake, demand
    weight of the season); each customer draws its current, at most `cap` A; on the `cancelled` days with the least
    PV in the window there is no free power, so the tariff load soaks nothing."""
    mw, season = data.pv()[0], pv_year()[1]
    amps = float(np.dot(np.ravel(p), capped(cap)))                              # mean current per customer, A
    load = phase.UPTAKE * config.VIC_CUSTOMERS * V * amps / 1e6                    # MW of all tariff customers
    soaked = np.zeros(len(mw))
    for name in phase.SEASONS:
        rows, mask = season == name, phase.covered(phase.year_designs(1)[name])
        soaked[rows] = np.minimum(phase.load_weight(name)[mask] * load, mw[rows][:, mask]).sum(axis=1)
    soaked[np.argsort(window_pv(1), kind="stable")[:cancelled]] = 0.0
    return 100 * soaked.sum() / mw[:, in_range(*phase.SOAK_REFERENCE)].sum()


def soak_by_season(k, p=None):
    """(year soak %, {season: soak %}) of k windows at mix row p (the baseline if None): the paper's allocation on
    every phase, as connected (each phase is the paper's circuit)."""
    _, year, _, seasons, _ = phase.by_design(k, mix_dict(BASE_MIX if p is None else p))
    return year, seasons


def soak_three(p=None):
    """Year soak (%) of three windows at mix row p (the baseline if None; the paper's allocation)."""
    return phase.pct(phase.combine(phase.year_designs(3), mix_dict(BASE_MIX if p is None else p), "lowest overload")[1])


# ---------------------------------------------------------------- policies (draft Sec. 5)
def policies(cap_kw, cancelled, days=TOLERATED_DAYS, p=None):
    """{policy: (phase change, upgrade, soak %)} at mix row p (the baseline if None), with 2025 PV, acting on more than
    `days` days: one window; three windows assigned by the DNSP; one window with free power capped at cap_kw per
    customer; one window cancelled by the DNSP on the `cancelled` days with the least PV."""
    p, cap = BASE_MIX if p is None else p, cap_kw * 1000 / V
    row = lambda r: (r[1][0], r[2][0])
    lim = (lambda k, c=0: pv_limits(k, c)) if PV_AVERAGE else (lambda k, c=0: effective_limit(k, days + c))
    return {"one": (*row(steps(1, p, lim(1))), soak_one_window(p)),
            "three": (*row(steps(3, p, lim(3))), soak_three(p)),
            "cap": (*row(steps(1, p, lim(1), capped(cap))), soak_one_window(p, cap)),
            "days": (*row(steps(1, p, lim(1, cancelled))), soak_one_window(p, cancelled=cancelled))}


# ---------------------------------------------------------------- checks
def closed_form(k, n_m, n_l, current=CURRENT):
    """Balanced peak when the large extra current is beta times the moderate one d (paper: d = 20 A, beta = 4), in
    B = 3 or 6 bins (phases, or phases x relief windows): BASE + d max(ceil(U / B), beta ceil(n_L / B)),
    U = n_M + beta n_L; with n_M = 0 it is the heavy-only condition of doc/draft/draft.tex (ceil(n / 3), ceil(n / 6)
    large customers on the fullest phase)."""
    d = current[1] - current[0]
    beta = (current[2] - current[0]) // d
    b = 3 if k == 1 else 6
    return BASE + d * max(ceil((n_m + beta * n_l) / b), beta * ceil(n_l / b))


def large_only_peak(design, m, l, n=N_PHI, current=CURRENT):
    """Lowest peak current (A) of a phase over every placement of its l large customers in the windows of `design`,
    with its m moderate customers in the middle window (brute force for check())."""
    middle = len(design) // 2
    segs = phase.segments(list(design))
    return min(max(n * current[0] + (current[1] - current[0]) * m * (middle in cov)
                   + (current[2] - current[0]) * sum(place[c] for c in cov) for _, _, cov in segs)
               for place in splits(l, len(design)))


def check(max_l=6, max_m=30):
    """Brute-force checks of phase_peak, balanced_peak and soak_one_window; returns the number of failures."""
    fails = 0
    whole = (CURRENT[2] - CURRENT[0]) % (CURRENT[1] - CURRENT[0]) == 0         # closed form needs an integer beta
    for k, rule in ((1, "optimal"), (3, "optimal"), (3, "large")):
        peak, design = phase_peak(k, rule=rule), list(phase.year_designs(k)["Summer"])
        brute = ((lambda m, l: min_peak(design, m, l, n=N_PHI)[0]) if rule == "optimal"
                 else (lambda m, l: large_only_peak(design, m, l)))
        for m, l in product(range(max_m + 1), range(max_l + 1)):              # every allocation of the windows
            if m + l <= N_PHI:
                fails += peak[m, l] != brute(m, l)
        star = balanced_peak(k, rule=rule)
        for n_m, n_l in product(range(max_m + 1), range(max_l + 1)):          # every split into three phases
            direct = min(max(peak[a, b], peak[c, d], peak[n_m - a - c, n_l - b - d])
                         for a, c, _ in splits(n_m, 3) for b, d, _ in splits(n_l, 3))
            fails += star[n_m, n_l] != direct
            fails += rule == "optimal" and whole and star[n_m, n_l] != closed_form(k, n_m, n_l)
    design3 = list(phase.year_designs(3)["Summer"])                           # cap: every allocation of the windows
    segs = phase.segments(design3)
    for cap in (0.0, 0.3, 0.5, 1.0):
        peak = phase_peak(3, rule=cap)
        for m, l in product(range(13), range(5)):
            direct = min(max(N_PHI * CURRENT[0] + (CURRENT[1] - CURRENT[0]) * sum(mm[c] for c in cov)
                             + (CURRENT[2] - CURRENT[0]) * sum(ll[c] for c in cov) for _, _, cov in segs)
                         for mm in splits(m, 3) for ll in splits(l, 3)
                         if m + l - mm[1] - ll[1] <= np.floor(cap * (m + l) + 1e-9))
            fails += peak[m, l] != direct
    fails += not np.array_equal(phase_peak(3, rule=0.0), phase_peak(1))
    fails += not np.array_equal(phase_peak(3, rule=1.0), phase_peak(3))
    for k, rule in ((1, "optimal"), (3, "optimal"), (3, "large")):          # equal load: every split into phases
        cap = int(T // CURRENT[0])
        extra = phase_peak(k, CURRENT, cap, rule) - cap * CURRENT[0]
        def slots(m, l):
            s_max = np.floor((T - extra[m, l]) / CURRENT[0]) - m - l if np.isfinite(extra[m, l]) else -np.inf
            return s_max if s_max >= 0 else -np.inf
        g = load_capacity(k, rule=rule)
        for n_m, n_l in product(range(13), range(5)):
            direct = max(slots(a, b) + slots(c, d) + slots(n_m - a - c, n_l - b - d)
                         for a, c, _ in splits(n_m, 3) for b, d, _ in splits(n_l, 3))
            fails += g[n_m, n_l] != direct
        if k == 1 and whole:                                                  # one window: fits iff U <= 3 s
            n_m, n_l = np.meshgrid(np.arange(N + 1), np.arange(N + 1), indexing="ij")
            valid = n_m + n_l <= N
            units = (n_m * (CURRENT[1] - CURRENT[0]) + n_l * (CURRENT[2] - CURRENT[0])) / (CURRENT[1] - CURRENT[0])
            fits = g >= N - n_m - n_l
            fails += int(np.sum(valid & (fits != (units <= 3 * (HEAD // (CURRENT[1] - CURRENT[0]))))))
    one, paper = soak_one_window(BASE_MIX), soak_by_season(1)[0]              # same soak by two routes
    fails += abs(one - paper) > 0.05
    print(f"check: {fails} failure(s); soak of one window {one:.2f}% (paper's model {paper:.2f}%)")
    return fails


def main():
    p = BASE_MIX
    for k in (1, 3):
        for name, limit in (("cloudy day", T), (f"2025 PV, > {TOLERATED_DAYS} days", effective_limit(k))):
            over, pc, up = (v[0] for v in steps(k, p, limit))
            print(f"K={k} {name:<20} limit {limit:6.0f} A  overload {over:7.2%}  phase change {pc:7.2%}  "
                  f"upgrade {up:7.3%}")
    sys.exit(1 if check() else 0)


if __name__ == "__main__":
    main()
