"""Three-phase model: one distribution transformer feeds one circuit of N = 3 N_PHI customers, N_PHI on each phase.
Plain description: doc/draft/implementation.pdf. Figures: play/run_draft_figures.py.

Each phase is the paper's circuit (play/run_participation.py with N = N_PHI): its customers are small, moderate or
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

Run from the repo root:  python -m play.three_phase   (prints the baseline and runs the brute-force checks)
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

from play import config, solar
from play import run_paper_figures as paper   # the paper's data and soak settings (AEMO PV, demand weights, uptake)
from play.circuit import splits
from play.experiments.common import min_peak
from play.soak import in_range

rp = paper.rp

# ================================================================ INPUTS
N_PHI = config.N                                        # customers per phase: the paper's circuit (40)
N = 3 * N_PHI                                           # customers per circuit, one circuit per transformer (120)
T = config.T                                            # A, limit of each phase of the transformer (1,000 A)
CURRENT = (config.CURRENT["S"], config.CURRENT["M"], config.CURRENT["L"])   # A in the window: (20, 40, 100)
V = config.V                                            # V per phase
RHO = rp.TODAY                                          # baseline share of moderate + large customers (31%)
PV_SHARE, PV_KW = 0.3, 6.6                              # share of customers with rooftop PV; kW per system at the
                                                        # year's peak output (draft setting)
TOLERATED_DAYS = 10                                     # the DNSP acts when a trigger holds on more days than this
# ==================================================================================
BASE = N_PHI * CURRENT[0]                               # A per phase with nobody's extra current (800 A)
HEAD = T - BASE                                         # A of room per phase for extra current (200 A)
I_PV = N_PHI * PV_SHARE * PV_KW * 1000 / V              # A of local PV per phase at the year's peak output (330 A)


def mix(rho):
    """(rows, 3) mixes (p_S, p_M, p_L) for shares rho of moderate + large customers, p_M : p_L = 30 : 1 (paper)."""
    rho = np.atleast_1d(np.asarray(rho, float))
    return np.stack([1 - rho, rho * rp.RATIO["M"], rho * rp.RATIO["L"]], axis=1)


def capped(cap):
    """Currents in the window when free power is capped at `cap` A per customer (None: no cap)."""
    return CURRENT if cap is None else tuple(min(i, max(cap, CURRENT[0])) for i in CURRENT)


@lru_cache(maxsize=None)
def phase_peak(k, current=CURRENT, n_phi=N_PHI):
    """(n_phi + 1, n_phi + 1) lowest peak current (A) of a phase with m moderate and l large customers, inf where
    m + l > n_phi. One window: all of them at once. Two or three windows: the middle window overlaps both relief
    windows, so the lowest peak leaves it empty and splits the customers between the relief windows, which do not
    overlap (check() compares this with every allocation of the paper's windows)."""
    dm, dl = current[1] - current[0], current[2] - current[0]
    m, l = np.meshgrid(np.arange(n_phi + 1), np.arange(n_phi + 1), indexing="ij")
    extra = (dm * m + dl * l).astype(float)
    if k > 1:
        best = np.full(extra.shape, np.inf)
        for m1, l1 in product(range(n_phi + 1), repeat=2):          # (m1, l1) in the morning, the rest afternoon
            morning = dm * m1 + dl * l1
            best = np.where((m >= m1) & (l >= l1), np.minimum(best, np.maximum(morning, extra - morning)), best)
        extra = best
    return np.where(m + l <= n_phi, n_phi * current[0] + extra, np.inf)


@lru_cache(maxsize=None)
def balanced_peak(k, current=CURRENT, n_phi=N_PHI):
    """(3 n_phi + 1, 3 n_phi + 1) lowest peak of the fullest phase over every split of n_M moderate and n_L large
    customers into three phases of n_phi customers: peak*(n) = min over splits of max(phase peaks), one phase at a
    time."""
    peak = phase_peak(k, current, n_phi)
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


def pmf(n, p):
    """(rows, n + 1, n + 1) probability that n customers hold m moderate and l large ones, for each mix row p."""
    p = np.atleast_2d(p)[:, :, None, None]
    m, l = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    s = np.maximum(n - m - l, 0)
    logw = (gammaln(n + 1) - gammaln(s + 1) - gammaln(m + 1) - gammaln(l + 1)
            + xlogy(s, p[:, 0]) + xlogy(m, p[:, 1]) + xlogy(l, p[:, 2]))
    return np.where(m + l <= n, np.exp(logw), 0.0)


def steps(k, p, limit=T, current=CURRENT, n_phi=N_PHI):
    """(overload, solved by phase change, transformer upgrade) probabilities of one transformer, one per mix row of p,
    with k windows, phase limit `limit` (A), window currents `current` and n_phi customers per phase."""
    o = (pmf(n_phi, p) * (phase_peak(k, current, n_phi) > limit)).sum(axis=(1, 2))
    up = (pmf(3 * n_phi, p) * (balanced_peak(k, current, n_phi) > limit)).sum(axis=(1, 2))
    over = 1 - (1 - o) ** 3
    return over, over - up, up


def upgrade_size(k, p, sizes=(1, 2, 3, 4)):
    """{size: probability per mix row} of the room for extra current per phase the transformer needs, in multiples of
    today's HEAD: 1 = no upgrade; the last size means that many or more."""
    need = np.ceil((balanced_peak(k) - BASE) / HEAD)
    need = np.clip(np.where(np.isfinite(need), need, sizes[-1]), sizes[0], sizes[-1])
    w = pmf(N, p)
    return {s: (w * (need == s)).sum(axis=(1, 2)) for s in sizes}


# ---------------------------------------------------------------- rooftop PV
@lru_cache(maxsize=None)
def pv_year():
    """(days, slots) VIC rooftop PV of 2025 as a share of its maximum, and (days,) the season of each day."""
    mw, days = solar._profile_mw(None)                  # the paper's AEMO file (run_paper_figures.use_rooftop_csv)
    months = np.array([int(d[5:7]) for d in days])
    season = np.empty(len(days), object)
    for name, ms in rp.SEASONS.items():
        season[np.isin(months, ms)] = name
    return mw / mw.max(), season


def peak_windows(k, season):
    """The windows that carry a phase's peak in a season: the window (one window); the two relief windows (three)."""
    design = rp.year_designs(k)[season]
    return design if k == 1 else (design[0], design[-1])


@lru_cache(maxsize=None)
def window_pv(k):
    """(days,) lowest PV share inside the windows that carry the peak (peak_windows), on each day of 2025."""
    f, season = pv_year()
    out = np.empty(len(f))
    for name in rp.SEASONS:
        mask = np.zeros(config.SLOTS, bool)
        for a, b in peak_windows(k, name):
            mask |= in_range(a, b)
        out[season == name] = f[season == name][:, mask].min(axis=1)
    return out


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
    mw, season = solar._profile_mw(None)[0], pv_year()[1]
    amps = float(np.dot(np.ravel(p), capped(cap)))                              # mean current per customer, A
    load = rp.UPTAKE * config.VIC_CUSTOMERS * V * amps / 1e6                    # MW of all tariff customers
    soaked = np.zeros(len(mw))
    for name in rp.SEASONS:
        rows, mask = season == name, rp.covered(rp.year_designs(1)[name])
        soaked[rows] = np.minimum(rp.load_weight(name)[mask] * load, mw[rows][:, mask]).sum(axis=1)
    soaked[np.argsort(window_pv(1), kind="stable")[:cancelled]] = 0.0
    return 100 * soaked.sum() / mw[:, in_range(*paper.SOAK_REFERENCE)].sum()


def soak_by_season(k):
    """(year soak %, {season: soak %}) of k windows at the baseline mix: the paper's allocation on every phase, as
    connected (each phase is the paper's circuit)."""
    _, year, _, seasons, _ = paper.by_design(k)
    return year, seasons


def soak_three(rho=RHO):
    """Year soak (%) of three windows at a share rho of moderate + large customers (the paper's allocation)."""
    return rp.pct(rp.combine(rp.year_designs(3), float(rho), "lowest overload")[1])


# ---------------------------------------------------------------- policies (draft Sec. 5)
def policies(cap_kw, cancelled, days=TOLERATED_DAYS, rho=RHO):
    """{policy: (phase change, upgrade, soak %)} at one mix, with 2025 PV, acting on more than `days` days:
    one window; three windows assigned by the DNSP; one window with free power capped at cap_kw per customer; one
    window cancelled by the DNSP on the `cancelled` days with the least PV."""
    p, cap = mix(rho), cap_kw * 1000 / V
    row = lambda r: (r[1][0], r[2][0])
    return {"one": (*row(steps(1, p, effective_limit(1, days))), soak_one_window(p)),
            "three": (*row(steps(3, p, effective_limit(3, days))), soak_three(rho)),
            "cap": (*row(steps(1, p, effective_limit(1, days), capped(cap))), soak_one_window(p, cap)),
            "days": (*row(steps(1, p, effective_limit(1, days + cancelled))), soak_one_window(p, cancelled=cancelled))}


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


def check(max_l=6, max_m=30):
    """Brute-force checks of phase_peak, balanced_peak and soak_one_window; returns the number of failures."""
    fails = 0
    whole = (CURRENT[2] - CURRENT[0]) % (CURRENT[1] - CURRENT[0]) == 0         # closed form needs an integer beta
    for k in (1, 3):
        peak, design = phase_peak(k), list(rp.year_designs(k)["Summer"])
        for m, l in product(range(max_m + 1), range(max_l + 1)):              # every allocation of the windows
            if m + l <= N_PHI:
                fails += peak[m, l] != min_peak(design, m, l, n=N_PHI)[0]
        star = balanced_peak(k)
        for n_m, n_l in product(range(max_m + 1), range(max_l + 1)):          # every split into three phases
            direct = min(max(peak[a, b], peak[c, d], peak[n_m - a - c, n_l - b - d])
                         for a, c, _ in splits(n_m, 3) for b, d, _ in splits(n_l, 3))
            fails += (star[n_m, n_l] != direct) + (whole and star[n_m, n_l] != closed_form(k, n_m, n_l))
    one = soak_one_window(mix(RHO))
    fails += abs(one - soak_by_season(1)[0]) > 0.05                               # paper: 39.7%
    print(f"check: {fails} failure(s); soak of one window {one:.2f}% (paper {soak_by_season(1)[0]:.2f}%)")
    return fails


def main():
    p = mix(RHO)
    for k in (1, 3):
        for name, limit in (("cloudy day", T), (f"2025 PV, > {TOLERATED_DAYS} days", effective_limit(k))):
            over, pc, up = (v[0] for v in steps(k, p, limit))
            print(f"K={k} {name:<20} limit {limit:6.0f} A  overload {over:7.2%}  phase change {pc:7.2%}  "
                  f"upgrade {up:7.3%}")
    sys.exit(1 if check() else 0)


if __name__ == "__main__":
    main()
