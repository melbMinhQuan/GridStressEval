"""One phase: the paper's circuit of config.N customers with free windows, an allocation of its customers to them, and
the solar soak. All-On: each customer draws its window current I_j while its window is open and I_S outside.

Windows: 3 hours, starting every 0.5 h, inside 08:00-16:00, one set per season. For each season and K the set with
the highest solar sum S = sum_k sum_{t in I_k} mean solar(t) dt is chosen (ties: most solar covered by the union).
Structures: 1 window; 3 windows where the first and last do not overlap and the middle one overlaps both.

Allocation (lowest overload, kept in every season): every composition n chooses an allocation a in
C(n) = {peak <= T}, or the lowest-peak allocations if none; then most soak over the year (coordinate ascent over
compositions). A phase overloads if its allocation exceeds T in any season (full currents).
Soak, VIC totals with uptake u (share of circuits on the tariff):
    L(t) = gamma_s u (N_VIC / N) E_n[V A_a(n)(t)],  A = N I_S + added current      load of the tariff circuits
    soak = mean_d sum_{t in U} min(L(t), X_d(t)) dt                                X = VIC1 rooftop PV, MW
The load counts only while one of the design's windows is open (U); soak is a share of the rooftop PV in
SOAK_REFERENCE; gamma_s is the season's mean underlying demand in SOAK_REFERENCE over the year's (LOAD_WEIGHTS).
Uptake: u is calibrated so one window, everyone in it, at today's mix peaks at the midday peak of the average day
(calibrated_uptake() = 12.8%, rounded to UPTAKE = 13%).
"""
from functools import lru_cache
from itertools import combinations
from math import exp, lgamma, log

import numpy as np

from model import config, data

SEASONS = {"Summer": (12, 1, 2), "Autumn": (3, 4, 5), "Winter": (6, 7, 8), "Spring": (9, 10, 11)}
LENGTH = 3                                        # hours per free window
WINDOW = (8, 16)                                  # windows lie inside this span
STEP = 0.5                                        # hours between possible start times
SOAK_REFERENCE = (8, 16)                          # soak: % of the rooftop PV in these hours; demand weights average 1
TODAY = 0.31                                      # rho = p_M + p_L of today's mix (0.69 / 0.30 / 0.01)
RATIO = {"M": 30 / 31, "L": 1 / 31}               # p_M : p_L = 30 : 1
B = config.load_kw()["S"]                         # kW per tariff customer outside its extra draw (V I_S)
GRID = 1.0                                        # MW step of the soak curves
PASSES = 5                                        # coordinate-ascent passes (stops early when stable)
NET_SOAK = False                                  # report soaked - excess (load not covered by solar) = 2 soak - energy
SLOT = np.arange(config.SLOTS) * config.DT        # start hour of each slot


def in_range(a, b):
    return (SLOT >= a) & (SLOT < b)


def mix(rho):
    return {"S": 1 - rho, "M": RATIO["M"] * rho, "L": RATIO["L"] * rho}


# ---------------------------------------------------------------- windows and allocations
def segments(intervals):
    """[(start, end, covering window indices)] for time inside at least one window."""
    edges = sorted({t for iv in intervals for t in iv})
    segs = [(a, b, [k for k, (s, e) in enumerate(intervals) if s <= a and b <= e])
            for a, b in zip(edges, edges[1:])]
    return [seg for seg in segs if seg[2]]          # time outside every window is ignored


def splits(count, k):
    """Every way to put `count` identical customers into k windows."""
    if k == 1:
        return [(count,)]
    return [(first,) + rest for first in range(count + 1) for rest in splits(count - first, k - 1)]


def log_weight(n_s, n_m, n_l, p):
    """log w(n) (trinomial); -inf when a probability is 0 and its count is positive."""
    out = lgamma(n_s + n_m + n_l + 1) - lgamma(n_s + 1) - lgamma(n_m + 1) - lgamma(n_l + 1)
    for count, prob in ((n_s, p["S"]), (n_m, p["M"]), (n_l, p["L"])):
        if count:
            if prob <= 0:
                return -np.inf
            out += count * log(prob)
    return out


def weights(n, p, floor=1e-13):
    """{(n_M, n_L): w(n)} for compositions with w >= floor."""
    out = {}
    for n_m in range(n + 1):
        for n_l in range(n + 1 - n_m):
            lw = log_weight(n - n_m - n_l, n_m, n_l, p)
            if lw > log(floor):
                out[(n_m, n_l)] = exp(lw)
    return out


def min_peak(intervals, n_m, n_l, n=None, current=None):
    """Lowest peak current over all allocations, and that allocation (medium, large per window)."""
    n = n or config.N
    current = current or config.CURRENT
    k = len(intervals)
    medium, large = np.array(splits(n_m, k)), np.array(splits(n_l, k))
    peak = np.zeros((len(medium), len(large)))
    for _, _, cov in segments(intervals):
        m = medium[:, cov].sum(axis=1)[:, None]
        l = large[:, cov].sum(axis=1)[None, :]
        peak = np.maximum(peak, current["S"] * (n - m - l) + current["M"] * m + current["L"] * l)
    i, j = np.unravel_index(peak.argmin(), peak.shape)
    return peak[i, j], medium[i], large[j]


@lru_cache(maxsize=None)
def candidates(design, n_m, n_l):
    """Every allocation of composition (n_M, n_L), lowest peak first: added kW per segment, peak A, and the
    medium and large customers per window."""
    k, n, amps, kw = len(design), config.N, config.CURRENT, config.load_kw()
    medium, large = np.array(splits(n_m, k)), np.array(splits(n_l, k))
    i, j = (x.ravel() for x in np.meshgrid(range(len(medium)), range(len(large)), indexing="ij"))
    cov = [c for _, _, c in segments(list(design))]
    m = np.stack([medium[i][:, c].sum(axis=1) for c in cov], axis=1)            # (allocations, segments)
    l = np.stack([large[j][:, c].sum(axis=1) for c in cov], axis=1)
    peak = (amps["S"] * (n - m - l) + amps["M"] * m + amps["L"] * l).max(axis=1)
    order = np.argsort(peak, kind="stable")
    return ((kw["M"] - kw["S"]) * m + (kw["L"] - kw["S"]) * l)[order], peak[order], medium[i][order], large[j][order]


def placements(k):
    """Window sets of K 3-hour windows inside WINDOW, starts every STEP hours."""
    starts = np.arange(WINDOW[0], WINDOW[1] - LENGTH + 1e-9, STEP)
    for s in combinations(starts, k):
        if k == 2 and s[1] < s[0] + LENGTH:                                     # 2: no overlap
            continue
        if k == 3 and not (s[2] >= s[0] + LENGTH and s[1] < s[0] + LENGTH and s[1] + LENGTH > s[2]):
            continue                                                            # 3: middle overlaps both
        yield tuple((float(a), float(a + LENGTH)) for a in s)


def solar_sum(design, profile):
    """(sum over windows, sum over their union) of a mean daily profile, MWh/day."""
    inside = np.zeros(config.SLOTS, bool)
    for a, b in design:
        inside |= in_range(a, b)
    return sum(profile[in_range(a, b)].sum() for a, b in design) * config.DT, profile[inside].sum() * config.DT


@lru_cache(maxsize=None)
def choose(k, season):
    """Window set with the highest solar sum in this season (ties: largest union)."""
    profile = solar_season(season).mean(axis=0)
    return max(placements(k), key=lambda d: solar_sum(d, profile))


def year_designs(k):
    """The chosen K-window set of every season."""
    return {s: choose(k, s) for s in SEASONS}


def covered(design):
    """(slots,) mask of the hours the design's windows cover: where soak is counted."""
    mask = np.zeros(config.SLOTS, bool)
    for a, b in design:
        mask |= in_range(a, b)
    return mask


# ---------------------------------------------------------------- solar, demand weights and uptake
@lru_cache(maxsize=None)
def solar_season(season):
    mw, days = data.pv()                                                        # (days, slots) MW, all VIC
    months = np.array([int(d[5:7]) for d in days])
    return mw[np.isin(months, SEASONS[season])]


def demand_weights(demand):
    """{season: (slots,) gamma_s}: one constant per season, the season's mean demand over SOAK_REFERENCE divided by
    the year's, so the weights average 1 over those hours of the year."""
    months = np.array([int(d[5:7]) for d in data.pv()[1]])
    ref = in_range(*SOAK_REFERENCE)
    mean = demand[:, ref].mean()
    return {s: np.full(config.SLOTS, demand[np.isin(months, ms)][:, ref].mean() / mean)
            for s, ms in SEASONS.items()}


def load_weight(season, a=None, b=None):
    """LOAD_WEIGHTS of a season over its slots in [a, b) (all slots if a is None)."""
    return LOAD_WEIGHTS[season] if a is None else LOAD_WEIGHTS[season][in_range(a, b)]


def ideal(season=None):
    """Rooftop PV inside SOAK_REFERENCE, mean MWh/day over the season's days (the year if None): the unit soak is
    reported in."""
    days = [solar_season(season)] if season else [solar_season(s) for s in SEASONS]
    return np.vstack(days)[:, in_range(*SOAK_REFERENCE)].sum(axis=1).mean() * config.DT


def pct(soak, season=None):
    """Soak as % of the rooftop PV inside SOAK_REFERENCE."""
    return 100 * np.asarray(soak) / ideal(season)


def calibrated_uptake():
    """u such that the policy's load (everyone in one window, today's mix) peaks at the midday peak of the
    average day of the data (rooftop output averaged over all days at each time of day, at its highest)."""
    kw = config.load_kw()
    p = mix(TODAY)
    per_circuit = config.N * (B + p["M"] * (kw["M"] - kw["S"]) + p["L"] * (kw["L"] - kw["S"]))  # kW
    peak = np.vstack([solar_season(s) for s in SEASONS]).mean(axis=0).max()                   # MW
    return peak * 1000 / (config.VIC_CUSTOMERS / config.N * per_circuit)


def base_mw():
    """Normal load of all tariff customers counted for soak, VIC MW (before the demand weight)."""
    return UPTAKE * config.VIC_CUSTOMERS * B / 1000


UPTAKE = round(calibrated_uptake(), 2)            # 12.8% -> 13%
LOAD_WEIGHTS = demand_weights(data.underlying_demand())


# ---------------------------------------------------------------- soak
def soak_curve(solar, a, b, base, xmax, weight):
    """Grid X (MW) and f(X) = mean_d sum_{t in [a, b)} min(w(t) (base + X), solar_d(t)) dt (MWh/day), w the weight of
    each slot of [a, b)."""
    r = np.sort(solar[:, in_range(a, b)], axis=0)
    days = len(r)
    cum = np.vstack([np.zeros(r.shape[1]), np.cumsum(r, axis=0)])
    x = np.arange(0, xmax + GRID, GRID)
    f = np.zeros_like(x)
    for t in range(r.shape[1]):
        c = weight[t] * (base + x)
        below = np.searchsorted(r[:, t], c)                                     # days with solar < the load
        f += (cum[below, t] + c * (days - below)) / days
    return x, f * config.DT


def net(load, solar, design, season):
    """Soak of a (slots,) tariff load against (days, slots) solar over the hours the design covers, MWh/day: soaked,
    or soaked - excess if NET_SOAK."""
    own = covered(design)
    plan = np.broadcast_to(load * load_weight(season), solar.shape)
    soaked = np.minimum(plan[:, own], solar[:, own])
    return ((2 * soaked - plan[:, own]) if NET_SOAK else soaked).sum(axis=1).mean() * config.DT


def ascend(keys, full, limit, w, x, pick, soak, to_mw):
    """Coordinate ascent of soak: composition key may use its first limit[key] allocations (lowest peak
    first); equal soak goes to the lower peak."""
    for _ in range(PASSES):
        moved = False
        for key in keys:
            extra = full[key][0][: limit[key]]
            if len(extra) == 1:
                continue
            trial = x + to_mw * w[key] * (extra - extra[pick[key]])
            gain = soak(trial) - soak(x)
            best = np.flatnonzero(gain >= gain.max() - 1e-9)[0]
            if gain[best] > 1e-9 or (gain[best] > -1e-9 and best < pick[key]):
                x, pick[key], moved = trial[best], best, True
        if not moved:
            break
    return x, pick


@lru_cache(maxsize=64)
def year_allocation(k, rho_key, strategy, uptake, n, limit):
    """One lowest-overload allocation per composition, kept in every season, so the tariff load is the same all year:
    ({(n_M, n_L): overloads}, {(n_M, n_L): weight}, {(n_M, n_L): (medium, large) per window}, MW per segment). Soak is
    maximised over the year (seasons weighted by their days). The seasons' window sets share one structure (same
    segments), so an allocation means the same in every season."""
    if strategy != "lowest overload":
        raise ValueError(f"unknown strategy {strategy!r}")
    designs = year_designs(k)
    rho = dict(rho_key) if isinstance(rho_key, tuple) else rho_key
    kw = config.load_kw()
    to_mw = uptake * config.VIC_CUSTOMERS / n / 1000                           # added kW -> VIC MW
    days = {s: len(solar_season(s)) for s in SEASONS}
    share = {s: days[s] / sum(days.values()) for s in SEASONS}
    segs = {s: segments(list(d)) for s, d in designs.items()}
    pattern = {s: [tuple(np.atleast_1d(c).tolist()) for _, _, c in segs[s]] for s in SEASONS}
    ref = next(iter(SEASONS))
    assert all(pattern[s] == pattern[ref] for s in SEASONS), "seasons' window sets differ in structure"
    curves = {s: [soak_curve(solar_season(s), a, b, base_mw(), to_mw * n * (kw["L"] - kw["S"]),
                             load_weight(s, a, b)) for a, b, _ in segs[s]] for s in SEASONS}
    soak = lambda x: sum(share[s] * sum(np.interp(x[..., g], *curves[s][g]) for g in range(len(segs[s])))
                         for s in SEASONS)

    w = weights(n, rho if isinstance(rho, dict) else mix(rho))
    total = sum(w.values())
    w = {key: v / total for key, v in w.items()}
    keys = sorted(w, key=w.get, reverse=True)
    full = {key: candidates(designs[ref], *key) for key in keys}               # lowest peak first
    safe = {}
    for key in keys:                                                            # C(n): a prefix of full[key]
        peak = full[key][1]
        safe[key] = int((peak <= limit).sum()) or int((peak == peak[0]).sum())
    pick = {key: 0 for key in keys}
    x = sum(to_mw * w[key] * full[key][0][0] for key in keys)                   # added MW per segment
    x, pick = ascend(keys, full, safe, w, x, pick, soak, to_mw)
    over = {key: full[key][1][pick[key]] > limit for key in keys}
    alloc = {key: (full[key][2][pick[key]], full[key][3][pick[key]]) for key in keys}
    return over, w, alloc, x


def evaluate(design, season, rho, strategy):
    """({(n_M, n_L): overloads}, soak MWh/day over the season's days, {(n_M, n_L): weight},
    {(n_M, n_L): (medium, large) per window}) of the year's allocation (year_allocation). rho is a share
    of M + L customers or a mix {S, M, L}."""
    k = len(design)
    if year_designs(k)[season] != tuple(design):
        raise ValueError(f"{design} is not the chosen {k}-window set of {season}")
    key = tuple(sorted(rho.items())) if isinstance(rho, dict) else float(rho)
    over, w, alloc, x = year_allocation(k, key, strategy, UPTAKE, config.N, config.T)
    solar = solar_season(season)
    load = np.full(config.SLOTS, base_mw())
    for g, (a, b, _) in enumerate(segments(list(design))):
        load[in_range(a, b)] += x[g]
    return over, net(load, solar, design, season), w, alloc


def combine(designs, rho, strategy):
    """(overload %, soak MWh/day) of one window set per season: overload in any season, soak over the year."""
    days = {s: len(solar_season(s)) for s in SEASONS}
    res = {s: evaluate(designs[s], s, rho, strategy) for s in SEASONS}
    w = next(iter(res.values()))[2]
    over = sum(wi for key, wi in w.items() if any(res[s][0][key] for s in SEASONS))
    soak = sum(res[s][1] * days[s] for s in SEASONS) / sum(days.values())
    return over * 100, soak


def by_design(k, rho=TODAY):
    """(overload %, soak %, soak MWh/day, {season: soak %}, {season: excess %}) of the lowest-overload allocation at
    the calibrated uptake and the mix rho (a share of M + L customers or a mix {S, M, L}; default today's); seasons
    in % of their own rooftop PV in SOAK_REFERENCE."""
    global NET_SOAK
    designs = year_designs(k)
    over, soak = combine(designs, rho, "lowest overload")
    seasons, excess = {}, {}
    for s in SEASONS:
        soaked = evaluate(designs[s], s, rho, "lowest overload")[1]
        NET_SOAK = True
        net_soak = evaluate(designs[s], s, rho, "lowest overload")[1]
        NET_SOAK = False
        seasons[s], excess[s] = pct(soaked, s), pct(soaked - net_soak, s)
    return over, pct(soak), soak, seasons, excess
