"""Figures and numbers of the IEEE paper doc/paper/power_saver_alternative.tex: three free windows (the proposal)
against one (the policy).

The paper combines the proposal "Reducing the cost of midday solar-soak tariff" (doc/references/) with the
multi-interval report (doc/power_saver_intervals_report.tex); doc/paper/REVISIONS.md lists every change.

Data: 2025 VIC1 rooftop solar from AEMO's public MMSDM archive (python script/pull_rooftop_aemo.py), 5-minute
steps, AEST. Models: play/run_participation.py (seasonal windows, allocation strategies, soak),
play/run_allocation_scatter.py (strategy families) and play/run_upgrade_heatmap.py, unchanged; only the solar
loader is pointed at the AEMO file and the soak is counted as the paper defines it:
  * the load of a tariff circuit counts only while at least one of its design's free windows is open (all its
    customers, small or idle ones included); when no window is open nothing counts (rp.SOAK_HOURS = "own");
  * soak and excess are shares of the rooftop solar in 08:00-16:00, the same for both designs (rp.REFERENCE);
  * the counted load follows the state's demand: in season s it is scaled by gamma_s, the season's mean VIC1
    underlying demand in 08:00-16:00 over the year's (rp.LOAD_WEIGHTS; 1.016, 0.947, 1.083, 0.954 in summer,
    autumn, winter, spring). Underlying demand = AEMO's operational demand from Open Electricity (python
    script/pull_demand_5m.py; each value, labelled by the end of its 5 minutes, is put on the 5 minutes it covers)
    + rooftop PV (the AEMO series above, interpolated to 5 minutes).
--check --align start uses the report's own accounting and reproduces its numbers exactly.

Every figure uses one geometry, so panels compare by eye:
  * widths are IEEEtran's column (3.49 in) and text (7.14 in) widths, so text prints at 7-8 pt;
  * every hour-of-day panel has the same size (1.42 x 1.12 in) and range (06-18 h, 0-4.5 GW);
  * panels compared side by side share their axes; enlarged rows share one span, re-centred, never re-scaled;
  * one colour per design: grey one window (the policy), orange three windows (the proposal).
Writes doc/paper/figures/: fig*.pdf (vector, used by LaTeX), fig*.png (previews), fig4_upgrades.csv (the values
Fig. 4 prints), numbers.json (every number), numbers.tex (macros for the numbers the paper quotes) and tab_*.tex
(its data tables), so no result is typed by hand. The run stops if an evidence check fails. Results are cached in
play/out/paper/; --plot redraws from the cache.

Run from the repo root:  python -m play.run_paper_figures [--align start] [--plot] [--check]
  --check  recompute only the headline numbers and compare them with the published ones (the original report's
           with --align start, this paper's otherwise); exit status 1 on a mismatch.
"""
import csv
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from math import comb
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from scipy.special import gammaln, xlogy

from play import config, solar

ALIGN = sys.argv[sys.argv.index("--align") + 1] if "--align" in sys.argv else "end"
DATA = config.ROOT / "script" / "data" / f"AEMO_VIC1_rooftop_2025_5m{'_start' if ALIGN == 'start' else ''}.csv"


def use_rooftop_csv(path):
    """Serve one 5-minute rooftop CSV (interval_start, solar_rooftop_mw) whatever solar source is asked for."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    mw = np.array([float(r["solar_rooftop_mw"]) for r in rows]).reshape(-1, config.SLOTS)
    days = np.array([r["interval_start"][:10] for r in rows[:: config.SLOTS]])
    solar._profile_mw = lambda source: (mw, days)


use_rooftop_csv(DATA)                                   # before run_participation calibrates u on import
from play import run_allocation_scatter as ras          # noqa: E402
from play import run_participation as rp                # noqa: E402
from play import run_upgrade_heatmap as ruh             # noqa: E402
from play.circuit import active, clock, segments, total  # noqa: E402
from play.experiments.common import min_peak, weights   # noqa: E402
from play.soak import SLOT, in_range                    # noqa: E402

# ================================================================ INPUTS
OUT = config.ROOT / "doc" / "paper" / "figures"
CACHE = config.OUT_DIR / "paper" / f"results_{ALIGN}_v7.pkl"
DEMAND = config.ROOT / "script" / "data" / "NEM_VIC1_demand_2025_5m.csv"   # Open Electricity, VIC1 2025, 5 min
DEMAND_LAG = 1                                          # slots a demand value is labelled late (interval end)
SOAK_REFERENCE = (8, 16)                                # soak and excess: % of the rooftop solar in these hours;
                                                        # the demand weights average 1 over them
COL, PAGE = 252 / 72.27, 516 / 72.27                    # IEEEtran \columnwidth and \textwidth, inches
HOUR_PANEL = (1.42, 1.12)                               # every hour-of-day panel, inches
STUDY_PANEL = (2.00, 0.92, 0.84)                        # strategy panels: width, full height, enlarged height
HOURS, GW = (6, 18), (0, 4.5)                           # hour-of-day axes, every panel
DESIGNS = (1, 3)                                        # one window (policy) against three (proposal)
TWO = 2                                                 # two windows that do not overlap: text comparison only
UPTAKES = (0.10, 0.13, 0.20)                            # 13% = calibrated
CONCEPT_SEASON = "Autumn"                               # windows of Fig. 1 (summer and autumn share them)
HEAVY_ONLY_P_L = 0.025                                  # fig1_heavyonly: illustrative heavy share
ZOOM_X = (-1, 26)                                       # enlarged strategy row: circuits that overload, %
ZOOM_MIN_SPAN = 3.0                                     # enlarged strategy row: least soak span, points
MIX_RHO = np.unique(np.round(np.r_[np.arange(0.025, 0.5001, 0.025), 0.31], 4))   # Fig. 5 sweep, p_M:p_L = 30:1
MIX_SOAK = (25, 75)                                     # Fig. 5: soak axis, % (both curves, labels clear)
MIX_LABELS = {1: {0.10: (5, -5, "left"), 0.20: (0, -7, "center"), 0.31: (0, -8, "center"),     # rho: label offset
                  0.40: (-4, -6, "right"), 0.50: (-3, 6, "right")},                            # (points), alignment
              3: {0.10: (5, -1, "left"), 0.20: (5, -1.5, "left"), 0.31: (0, 7, "center"),
                  0.40: (0, 6, "center"), 0.50: (0, 6, "center")}}
CAPS = (1, 5)                                           # overload thresholds quoted, % of circuits
UPGRADE_N = (20, 40, 60, 80)                            # Fig. 4: customers per circuit, one column each
UPGRADE_P_M = np.round(np.arange(0, 0.5001, 0.10), 2)   # Fig. 4: moderate share, rows of each panel
UPGRADE_P_L = (0.0, 0.005, 0.01, 0.015)                 # Fig. 4: heavy share, columns of each panel
UPGRADE_BASE = (0.30, 0.01, 40)                         # Fig. 4: (p_M, p_L, N) of the baseline, outlined
BANDS = (0, 1, 5, 10, 25, 50, 75, 100)                  # Fig. 4 colour bands, per 100 circuits
MAX_HEAVY = 12                                          # heavy customers per circuit enumerated (P(more) < 1e-7)
ANALYTIC_ROWS = ((0.001, 20), (0.001, 40), (0.003, 30), (0.01, 20), (0.01, 40), (0.02, 40))   # (p, N)
ANALYTIC_EXAMPLE = (0.003, 30)
EXAMPLE = {"design": ((9.5, 12.5), (11.0, 14.0), (12.5, 15.5)), "M": (2, 6, 2), "L": (2, 6, 2),   # worked example
           "amps": (1000, 1600, 1600, 1000), "one": ((11.0, 14.0),), "one_amps": (1800,)}     # 20S 10M 10L
EXPECTED = {                                            # --check: published headline numbers
    "start": {"source": "doc/power_saver_intervals_report.tex", "x_hat_mw": 2380, "u_calibrated": 12.8,
              1: (79.6, 84.0, (74.0, 90.9, 97.3, 81.0)), 3: (4.2, 83.3, (73.1, 90.4, 97.1, 80.3)),
              "starts": {1: (("11:30",), ("11:30",), ("11:00",), ("11:00",)),
                         3: (("10:00", "11:30", "13:00"), ("10:00", "11:30", "13:00"), ("10:00", "11:00", "13:00"),
                             ("09:30", "11:00", "12:30"))},
              "strategies": {"share rules": 13.6, "random": 36.0, "lowest overload split": (23, 47, 30)}},
    "end": {"source": "doc/paper/power_saver_alternative.tex", "x_hat_mw": 2380, "u_calibrated": 12.8,
            1: (79.6, 39.7, (34.5, 43.2, 50.8, 36.4)), 3: (4.2, 69.3, (60.6, 75.3, 87.0, 64.3)),
            "starts": {1: (("11:00",), ("11:00",), ("10:30",), ("10:30",)),
                       3: (("09:30", "11:00", "12:30"), ("09:30", "11:00", "12:30"), ("09:30", "10:30", "12:30"),
                           ("09:00", "10:30", "12:00"))},
            "strategies": {"share rules": 13.6, "random": 36.0, "lowest overload split": (23, 47, 30)}},
}
# ==================================================================================

def operational_demand():
    """(days, slots) VIC1 operational demand, MW (AEMO's, through Open Electricity), each value on the 5 minutes it
    covers: Open Electricity labels a value by the end of its interval."""
    if not DEMAND.exists():
        raise SystemExit(f"{DEMAND} is missing: python script/pull_demand_5m.py (needs OPENELECTRICITY_API_KEY)")
    with open(DEMAND, newline="") as f:
        rows = list(csv.DictReader(f))
    t = [datetime.fromisoformat(r["interval_start"][:19]) for r in rows]
    if t[0] != datetime(2025, 1, 1) or len(t) != 365 * config.SLOTS or any(
            b - a != timedelta(minutes=5) for a, b in zip(t, t[1:])):
        raise SystemExit(f"{DEMAND}: expected every 5 minutes of 2025")
    v = np.array([float(r["demand_mw"]) for r in rows])
    return np.append(v[DEMAND_LAG:], np.repeat(v[-1], DEMAND_LAG)).reshape(-1, config.SLOTS)   # 23:55 31 Dec repeats


def underlying_demand():
    """(days, slots) VIC1 underlying demand, MW: operational demand plus the rooftop PV that supplies consumption
    behind the meter. The half-hourly PV is interpolated through its half-hour midpoints: added as 30-minute steps
    to a 5-minute series it would leave a sawtooth."""
    pv = solar._profile_mw(None)[0]
    per = config.SLOTS // 48                                                    # slots per half-hour
    halves = pv[:, ::per].ravel()
    mid = np.arange(len(halves)) * per + (per - 1) / 2                          # slot index of each midpoint
    return operational_demand() + np.interp(np.arange(pv.size), mid, halves).reshape(pv.shape)


def demand_weights(demand):
    """{season: (slots,) gamma_s}: one constant per season, the season's mean demand over SOAK_REFERENCE divided by
    the year's, so the weights average 1 over those hours of the year."""
    months = np.array([int(d[5:7]) for d in solar._profile_mw(None)[1]])
    ref = in_range(*SOAK_REFERENCE)
    mean = demand[:, ref].mean()
    return {s: np.full(config.SLOTS, demand[np.isin(months, ms)][:, ref].mean() / mean)
            for s, ms in rp.SEASONS.items()}


REPORT_ACCOUNTING = "--check" in sys.argv and ALIGN == "start"   # --check reproduces the report as published
if not REPORT_ACCOUNTING:
    rp.SOAK_HOURS, rp.REFERENCE = "own", SOAK_REFERENCE         # load counted while a window is open
    rp.LOAD_WEIGHTS = demand_weights(underlying_demand())        # and scaled by the season's demand weight

COLORS = rp.COLORS                                      # {1: grey, 3: orange}, as in the report
NAMES = {1: "One window (policy)", 3: "Three windows (proposal)"}
MODE_SHADES = {"S": "#d9d8d4", "M": "#f2c230", "L": "#c62f2f"}           # small or idle, moderate, heavy
INK, MUTED, GRID = "#1f1f1f", "#6b6a66", "#e6e6e3"
FRONTIER = "#9c3d12"                                    # Fig. 3 Pareto frontier (dark end of the orange ramp)
SOLAR_LINE, SOLAR_BAND = "#2b2b2b", "#dcdbd7"
UP_NORM = BoundaryNorm(BANDS, 256)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 3, "axes.linewidth": 0.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "lines.linewidth": 1.1, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
    "legend.handlelength": 1.6, "legend.columnspacing": 1.2, "legend.handletextpad": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


# ---------------------------------------------------------------- computation
def mix_job(job):
    """Customer-mix sweep at uptake u, lowest overload: (overload %, soak, excess) per rho of MIX_RHO, soak and
    excess in MWh/day."""
    k, u = job
    rp.UPTAKE = u                                       # workers are reused: set it every time
    designs = rp.year_designs(k)
    rows = []
    for rho in MIX_RHO:
        rp.NET_SOAK = False
        over, soak = rp.combine(designs, rho, "lowest overload")
        rp.NET_SOAK = True
        net = rp.combine(designs, rho, "lowest overload")[1]
        rp.NET_SOAK = False
        rows.append((over, soak, soak - net))
    return k, np.array(rows)


def allocation_problem(k, rho, uptake):
    """rp.year_allocation's problem for k windows at mix rho and uptake: soak(x) and the counted energy(x) over the year
    (MWh/day, the energy less its part that no allocation changes; x = added MW per segment), the composition weights,
    each composition's candidates (lowest peak first), how many of them keep the circuit within T, and where x starts
    (every composition at its lowest peak)."""
    rp.UPTAKE = uptake
    designs = rp.year_designs(k)
    kw, n, limit = config.load_kw(), config.N, config.T
    to_mw = rp.Q * uptake * config.VIC_CUSTOMERS / n / 1000
    days = {s: len(rp.solar_season(s)) for s in rp.SEASONS}
    share = {s: days[s] / sum(days.values()) for s in rp.SEASONS}
    segs = {s: segments(list(d)) for s, d in designs.items()}
    clip = ((lambda a, b: (max(a, rp.SOAK_WINDOW[0]), max(min(b, rp.SOAK_WINDOW[1]), max(a, rp.SOAK_WINDOW[0]))))
            if rp.SOAK_HOURS == "window" else (lambda a, b: (a, b)))
    curves = {s: [rp.soak_curve(rp.solar_season(s), *clip(a, b), rp.base_mw(s), to_mw * n * (kw["L"] - kw["S"]),
                                rp.load_weight(s, *clip(a, b))) for a, b, _ in segs[s]] for s in rp.SEASONS}
    hours = {s: [weight(s)[in_range(*clip(a, b))].sum() * config.DT for a, b, _ in segs[s]] for s in rp.SEASONS}
    w = weights(n, rp.mix(rho))
    w = {key: v / sum(w.values()) for key, v in w.items()}
    keys = sorted(w, key=w.get, reverse=True)
    full = {key: rp.candidates(designs[next(iter(rp.SEASONS))], *key) for key in keys}
    return {"soak": lambda x: sum(share[s] * sum(np.interp(x[..., g], *curves[s][g]) for g in range(len(segs[s])))
                                  for s in rp.SEASONS),
            "energy": lambda x: sum(share[s] * sum(hours[s][g] * x[..., g] for g in range(len(segs[s])))
                                    for s in rp.SEASONS),
            "w": w, "keys": keys, "full": full, "limit": limit, "to_mw": to_mw,
            "safe": {key: int((full[key][1] <= limit).sum()) or int((full[key][1] == full[key][1][0]).sum())
                     for key in keys},
            "x": sum(to_mw * w[key] * full[key][0][0] for key in keys), "pick": {key: 0 for key in keys}}


def trace_frontier(k, rho, uptake):
    """(overload %, soak MWh/day) along the greedy path from the lowest-overload allocation to the best-soak one: the
    best-soak branch of rp.year_allocation, recording every step (each step buys the most soak per unit of overload
    probability)."""
    P = allocation_problem(k, rho, uptake)
    soak, w, keys, full, limit, to_mw = P["soak"], P["w"], P["keys"], P["full"], P["limit"], P["to_mw"]
    x, pick = rp.ascend(keys, full, P["safe"], w, P["x"], P["pick"], soak, to_mw)

    def point():                                        # (overload %, soak, share of moderate + heavy per window)
        both = sum(w[key] * (full[key][2][pick[key]] + full[key][3][pick[key]]) for key in keys)
        return (100 * sum(w[key] for key in keys if full[key][1][pick[key]] > limit), soak(x), *(both / both.sum()))

    path = [point()]
    top, _ = rp.ascend(keys, full, {key: len(full[key][1]) for key in keys}, w, x, dict(pick), soak, to_mw)
    while soak(top) - soak(x) > 1e-6:
        best = None
        for key in keys:
            added, peak = full[key][:2]
            gain = soak(x + to_mw * w[key] * (added - added[pick[key]])) - soak(x)
            j = np.flatnonzero(gain >= gain.max() - 1e-9)[0]
            cost = w[key] if peak[j] > limit >= peak[pick[key]] else 0.0
            rate = np.inf if cost == 0 else gain[j] / cost
            if gain[j] > 1e-9 and (best is None or rate > best[0]):
                best = (rate, key, j)
        if best is None:
            break
        _, key, j = best
        x = x + to_mw * w[key] * (full[key][0][j] - full[key][0][pick[key]])
        pick[key] = j
        path.append(point())
    return np.array(path)


def strategy_job(u):
    """At uptake u and the baseline mix: {K: {family: rows of (overload %, soak MWh/day, share per window...)}} as in
    run_allocation_scatter (one generator seeded with ras.SEED; the report's 300 two-window random draws are made and
    discarded, so the three-window random strategies are exactly the report's), the three-window share rules' soak +
    excess (MWh/day: the counted energy, the same for every allocation while each season has one weight) and the
    Pareto path."""
    rp.UPTAKE = u
    rng = np.random.default_rng(ras.SEED)
    out = {1: ras.points(1, rp.year_designs(1), rp.TODAY, rng)}
    compositions = len(ras.Setting({}, rp.TODAY).keys)
    for _ in range(ras.N_RANDOM):
        rng.dirichlet(np.ones(2), size=compositions)
    out[3] = ras.points(3, rp.year_designs(3), rp.TODAY, rng)
    setting = ras.Setting(rp.year_designs(3), rp.TODAY)
    ones = np.ones((len(setting.keys), 1))
    rp.NET_SOAK = True
    net = np.array([setting(ones * s)[1] for s in ras.share_grid(3)])
    rp.NET_SOAK = False
    energy = 2 * out[3]["share rules"][:, 1] - net                              # soak + excess
    return u, out, energy, trace_frontier(3, rp.TODAY, u)


def upgrade_job(n):
    """Fig. 4: {K: (len(UPGRADE_P_M), len(UPGRADE_P_L)) circuits needing an upgrade per 100} for n customers per
    circuit (play/run_upgrade_heatmap.py: all-on, limit 25 A per customer, lowest-peak allocation)."""
    nm, nl = (np.array(v) for v in zip(*[(m, l) for l in range(min(n, MAX_HEAVY) + 1) for m in range(n + 1 - l)]))
    ns = n - nm - nl
    pm, pl = np.meshgrid(UPGRADE_P_M, np.array(UPGRADE_P_L), indexing="ij")
    logw = (gammaln(n + 1) - gammaln(ns + 1) - gammaln(nm + 1) - gammaln(nl + 1)
            + xlogy(nm, pm[..., None]) + xlogy(nl, pl[..., None]) + xlogy(ns, (1 - pm - pl)[..., None]))
    w = np.exp(logw)
    grids = {}
    for k, name in ((1, "One window"), (3, "Three windows")):
        over = np.array([min_peak(ruh.DESIGNS[name], int(m), int(l), n=n)[0] > ruh.AMPS_PER_CUSTOMER * n
                         for m, l in zip(nm, nl)])
        grids[k] = 100 * (w * over).sum(axis=-1) / w.sum(axis=-1)
    return n, grids


def weight(season):
    """(slots,) demand weight of the load counted for soak in a season (ones without scaling)."""
    w = rp.load_weight(season)
    return np.ones(config.SLOTS) if w is None else w


def load_of(k, season, u, w, alloc):
    """Load of the tariff circuits at the baseline mix from an allocation {(n_M, n_L): (moderate, heavy) per window}
    with composition weights w: base MW (everyone's I_S), moderate and heavy MW added in each window, the expected
    moderate and heavy customers per circuit in each window, and the season's demand weight."""
    kw = config.load_kw()
    to_mw = u * config.VIC_CUSTOMERS / config.N / 1000                         # kW per circuit -> VIC MW
    em = sum(w[key] * mm for key, (mm, _) in alloc.items())
    el = sum(w[key] * ll for key, (_, ll) in alloc.items())
    return {"design": rp.year_designs(k)[season], "season": season, "base": rp.base_mw(season), "to_mw": to_mw,
            "M": to_mw * (kw["M"] - kw["S"]) * em, "L": to_mw * (kw["L"] - kw["S"]) * el, "em": em, "el": el,
            "weight": weight(season)}


def window_load(k, season, u, strategy="lowest overload"):
    """load_of the allocation `strategy` (kept in every season)."""
    rp.UPTAKE = u
    _, _, w, alloc = rp.evaluate(rp.year_designs(k)[season], season, rp.TODAY, strategy)
    return load_of(k, season, u, w, alloc)


def least_excess(k, u):
    """{season: load_of} the allocation that leaves the least excess over the year among the splits that keep each
    circuit within T (or, if none does, its lowest-peak splits): rp.year_allocation's lowest-overload branch with
    excess in place of soak. With demand weights the counted energy depends on when the load is placed, so this can
    differ from the lowest-overload allocation; it overloads the same circuits."""
    P = allocation_problem(k, rp.TODAY, u)
    full = P["full"]
    _, pick = rp.ascend(P["keys"], full, P["safe"], P["w"], P["x"], P["pick"],
                        lambda x: P["soak"](x) - P["energy"](x), P["to_mw"])            # = -excess + a constant
    alloc = {key: (full[key][2][pick[key]], full[key][3][pick[key]]) for key in P["keys"]}
    over = 100 * sum(P["w"][key] for key in P["keys"] if full[key][1][pick[key]] > P["limit"])
    return {s: dict(load_of(k, s, u, P["w"], alloc), overload=over) for s in rp.SEASONS}


def year_soak(loads):
    """(soak, excess) MWh/day over the year of {season: load} (each season's own days, demand weights included)."""
    days = {s: len(rp.solar_season(s)) for s in rp.SEASONS}
    out = np.zeros(2)
    for s, load in loads.items():
        mask, pv = counted(load), rp.solar_season(s)
        plan = np.broadcast_to(profile(load)[mask], pv[:, mask].shape)
        soaked = np.minimum(plan, pv[:, mask]).sum(axis=1).mean() * config.DT
        out += np.array([soaked, plan.sum(axis=1).mean() * config.DT - soaked]) * days[s] / sum(days.values())
    return out


def counted(load):
    """(slots,) mask of the hours the soak counts this load: while one of its design's windows is open (or those of
    load["span"], a design whose hours it is drawn over instead)."""
    return rp.counted(load.get("span", load["design"]), load["season"])


def profile(load):
    """(slots,) MW of a window_load counted for soak: base plus window loads, times the demand weight, zero outside the
    counted hours."""
    out = np.full(config.SLOTS, load["base"])
    for (a, b), m, l in zip(load["design"], load["M"], load["L"]):
        out[in_range(a, b)] += m + l
    return np.where(counted(load), out * load["weight"], 0.0)


def mode_layers(load):
    """{mode: (slots,) MW} of a window_load by customer mode at full current, times the demand weight: small or idle
    customers x I_S, moderate customers in their window x I_M, heavy x I_L; zero outside the counted hours. They sum
    to profile()."""
    kw = config.load_kw()
    em, el = np.zeros(config.SLOTS), np.zeros(config.SLOTS)
    for (a, b), m, l in zip(load["design"], load["em"], load["el"]):
        em[in_range(a, b)] += m
        el[in_range(a, b)] += l
    mask, c = counted(load), load["to_mw"] * load["weight"]
    return {"S": np.where(mask, c * kw["S"] * (config.N - em - el), 0.0),
            "M": np.where(mask, c * kw["M"] * em, 0.0), "L": np.where(mask, c * kw["L"] * el, 0.0)}


def pmf(n, p, k):
    return comb(n, k) * p ** k * (1 - p) ** (n - k)


def tail(n, p, k):
    """P(K >= k) for K ~ Binomial(n, p)."""
    return 1 - sum(pmf(n, p, i) for i in range(k))


def by_design(k):
    """(overload %, soak %, soak MWh/day, {season: soak %}, {season: excess %}) of the lowest-overload allocation at
    the calibrated uptake and the baseline mix; seasons in % of their own rooftop solar in SOAK_REFERENCE."""
    designs = rp.year_designs(k)
    over, soak = rp.combine(designs, rp.TODAY, "lowest overload")
    seasons, excess = {}, {}
    for s in rp.SEASONS:
        soaked = rp.evaluate(designs[s], s, rp.TODAY, "lowest overload")[1]
        rp.NET_SOAK = True
        net = rp.evaluate(designs[s], s, rp.TODAY, "lowest overload")[1]
        rp.NET_SOAK = False
        seasons[s], excess[s] = rp.pct(soaked, s), rp.pct(soaked - net, s)
    return over, rp.pct(soak), soak, seasons, excess


def pareto(points):
    """Non-dominated (overload low, soak high) rows of an (n, 2) array, in order of overload."""
    pts = points[np.lexsort((-points[:, 1], points[:, 0]))]
    keep, top = [], -np.inf
    for p in pts:
        if p[1] > top + 1e-9:
            keep.append(p)
            top = p[1]
    return np.array(keep)


def compute():
    u0 = rp.UPTAKE
    year = np.vstack([rp.solar_season(s) for s in rp.SEASONS])
    mean = year.mean(axis=0)
    mid = SLOT + config.DT / 2
    r = {"align": ALIGN, "data": DATA.name, "u": u0, "u_calibrated": rp.calibrated_uptake(),
         "x_hat_mw": mean.max(), "centroid_h": (mean * mid).sum() / mean.sum(),
         "circuits_vic": config.VIC_CUSTOMERS / config.N, "circuits_on_plan": u0 * config.VIC_CUSTOMERS / config.N,
         "ideal_mwh_day": rp.ideal(), "designs": {k: rp.year_designs(k) for k in DESIGNS},
         "today": rp.TODAY, "rho": MIX_RHO, "year_solar": mean}
    r["season_solar"] = {s: {"mean": rp.solar_season(s).mean(axis=0), "p10": np.percentile(rp.solar_season(s), 10, axis=0),
                             "p90": np.percentile(rp.solar_season(s), 90, axis=0), "days": len(rp.solar_season(s))}
                         for s in rp.SEASONS}
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        upgrades = [pool.submit(upgrade_job, n) for n in UPGRADE_N]
        strategies = [pool.submit(strategy_job, u) for u in UPTAKES]
        mixes = [pool.submit(mix_job, (k, u0)) for k in DESIGNS + (TWO,)]
        rp.UPTAKE = u0                                  # main process meanwhile: calibrated uptake
        r["by_design"] = {}
        for k in DESIGNS:
            over, soak_pct, soak, seasons, excess = by_design(k)
            r["by_design"][k] = {"overload": over, "soak_pct": soak_pct, "soak_mwh": soak, "seasons": seasons,
                                 "excess_seasons": excess}
        r["loads"] = {(k, s): window_load(k, s, u0) for k in DESIGNS for s in rp.SEASONS}
        r["least_excess"] = least_excess(3, u0)                                  # Fig. 1, three windows
        r["two"] = {"designs": rp.year_designs(TWO), "by_uptake": {}}              # text: two windows
        for u in UPTAKES:
            rp.UPTAKE = u
            over, soak = rp.combine(r["two"]["designs"], rp.TODAY, "lowest overload")
            r["two"]["by_uptake"][u] = (over, rp.pct(soak))
        rp.UPTAKE = u0
        r["upgrades"] = dict(f.result() for f in upgrades)
        r["strategies"], r["energy"], r["path"] = {}, {}, {}
        for f in strategies:
            u, points, energy, path = f.result()
            r["strategies"][u], r["energy"][u], r["path"][u] = points, energy, path
        r["mix"] = dict(f.result() for f in mixes)
        r["two"]["mix"] = r["mix"].pop(TWO)
    rp.UPTAKE = u0
    days = {s: len(rp.solar_season(s)) for s in rp.SEASONS}
    r["weights"] = {s: weight(s) for s in rp.SEASONS}
    r["demand_mean"] = underlying_demand()[:, in_range(*SOAK_REFERENCE)].mean() if rp.LOAD_WEIGHTS else None
    r["year_weight"] = sum(r["weights"][s] * days[s] for s in rp.SEASONS) / sum(days.values())
    r["concept"] = {k: dict(load, weight=r["year_weight"]) for k, load in
                    ((1, r["loads"][(1, CONCEPT_SEASON)]), (3, r["least_excess"][CONCEPT_SEASON]))}
    r["year_soak"] = {"lowest overload": year_soak({s: r["loads"][(3, s)] for s in rp.SEASONS}),
                      "least excess": year_soak(r["least_excess"])}
    r["frontier"] = {u: pareto(np.vstack([r["path"][u][:, :2]] + [p[:, :2] for p in r["strategies"][u][3].values()]))
                     for u in UPTAKES}
    r["analytic"] = {(p, n): {"one": tail(n, p, 2), "three": tail(n, p, 3), "choice": 0.5 * pmf(n, p, 2) + tail(n, p, 3)}
                     for p, n in ANALYTIC_ROWS}
    return r


def closest_allocation(r, u):
    """(overload %, soak MWh/day, shares...) of the three-window allocation closest to the ideal at uptake u, over every
    plotted strategy and every allocation on the traced Pareto path."""
    rows = np.vstack([p for p in r["strategies"][u][3].values()] + [r["path"][u]])
    return rows[dist(rows).argmin()]


def dist(p):
    """Distance of strategies (rows of overload %, soak MWh/day) from the ideal: no overload, full soak."""
    return np.hypot(p[:, 0] / 100, 1 - rp.pct(p[:, 1]) / 100)


def example_amps(design, m, l):
    """Circuit current (A) in each segment of a design for one allocation (moderate, heavy customers per window)."""
    return tuple(round(total(active(cov, {"M": list(m), "L": list(l)}), config.CURRENT))
                 for _, _, cov in segments(list(design)))


def crossing(res, cap):
    """rho (%) at which the overload of a mix sweep first exceeds cap %, interpolated between grid points."""
    over, rho = res[:, 0], 100 * MIX_RHO
    above = np.flatnonzero(over > cap)
    if not len(above):
        return rho[-1]
    i = above[0]
    if i == 0:
        return rho[0]
    return rho[i - 1] + (cap - over[i - 1]) / (over[i] - over[i - 1]) * (rho[i] - rho[i - 1])


# ---------------------------------------------------------------- evidence
def two_windows(r):
    """Two windows against three (lowest overload): (overload two - three, soak three - two in points) at every uptake
    (baseline mix) and every mix (calibrated uptake)."""
    three = {u: r["strategies"][u][3]["lowest overload"][0] for u in UPTAKES}
    over = [r["two"]["by_uptake"][u][0] - three[u][0] for u in UPTAKES] + list(r["two"]["mix"][:, 0] - r["mix"][3][:, 0])
    soak = ([rp.pct(three[u][1]) - r["two"]["by_uptake"][u][1] for u in UPTAKES]
            + list(rp.pct(r["mix"][3][:, 1]) - rp.pct(r["two"]["mix"][:, 1])))
    return np.array(over), np.array(soak)


def evidence(r):
    """Check every claim the figures and text rest on; stop at the first that fails."""
    passed = []

    def claim(name, ok):
        if not ok:
            raise SystemExit(f"evidence check failed: {name}")
        passed.append(name)

    mw, days = solar._profile_mw(None)
    claim("data: 365 days x 288 slots, finite and non-negative",
          mw.shape == (365, config.SLOTS) and np.isfinite(mw).all() and (mw >= 0).all() and len(set(days)) == 365)
    claim("model: the worked example (20S 10M 10L, M = L = 2/6/2) gives 1,000 / 1,600 / 1,600 / 1,000 A, and 1,800 A "
          "with one window", example_amps(EXAMPLE["design"], EXAMPLE["M"], EXAMPLE["L"]) == EXAMPLE["amps"]
          and example_amps(EXAMPLE["one"], (10,), (10,)) == EXAMPLE["one_amps"])
    open_hours = {k: rp.counted(design, "Autumn").sum() * config.DT for k, design in
                  ((1, EXAMPLE["one"]), (3, EXAMPLE["design"]))}
    claim("model: soak counts 09:30-15:30 for the example's three windows and 11:00-14:00 for one",
          np.isclose(open_hours[3], 6) and np.isclose(open_hours[1], 3)
          and rp.counted(EXAMPLE["design"], "Autumn")[in_range(9.5, 15.5)].all())
    if rp.LOAD_WEIGHTS is not None:
        demand, ref = operational_demand(), in_range(*SOAK_REFERENCE)
        claim("demand: 365 days x 288 slots, finite and positive",
              demand.shape == mw.shape and np.isfinite(demand).all() and (demand > 0).all())
        days = {s: len(rp.solar_season(s)) for s in rp.SEASONS}
        claim("weights: one per season, averaging 1 over 08:00-16:00 of the year",
              all(np.ptp(w) == 0 for w in r["weights"].values())
              and np.isclose(sum(r["weights"][s][0] * days[s] for s in rp.SEASONS) / sum(days.values()), 1))
        claim("Fig. 1: the year's mean demand weight is 1, so the annual-mean loads are unscaled",
              np.allclose(r["year_weight"], 1))
        level = {s: w[0] for s, w in r["weights"].items()}
        claim("text: winter has the highest weight and autumn the lowest",
              max(level, key=level.get) == "Winter" and min(level, key=level.get) == "Autumn")
    for u in UPTAKES:
        e = r["energy"][u]
        claim(f"u={u:.0%}: soak + excess is the same for every three-window share rule (text: least excess = most "
              "soak)", np.allclose(e, e[0], rtol=1e-6))
    claim("Fig. 1: the least-excess allocation overloads as many circuits as the lowest-overload one and leaves no "
          "more excess over the year", np.isclose(r["least_excess"][CONCEPT_SEASON]["overload"],
                                                   r["by_design"][3]["overload"])
          and r["year_soak"]["least excess"][1] <= r["year_soak"]["lowest overload"][1] * (1 + 1e-6))
    claim("Fig. 1 caption: the least-excess allocation is here the lowest-overload one",
          all(np.allclose(r["least_excess"][s][m], r["loads"][(3, s)][m]) for s in rp.SEASONS for m in ("em", "el")))
    for u in UPTAKES:
        fams = r["strategies"][u][3]
        beaten = max(0.0, max((rp.pct(p[i, 1]) - rp.pct(r["path"][u][r["path"][u][:, 0] <= p[i, 0] + 1e-9, 1]).max()
                               for p in fams.values() for i in range(len(p))), default=0.0))
        claim(f"u={u:.0%}: no three-window strategy beats the greedy Pareto path by more than 0.05 points", beaten <= 0.05)
    if ALIGN == "end":
        claim("data: mean profile centred within 15 min of solar noon (12:20 AEST)",
              abs(r["centroid_h"] - (12 + 20 / 60)) <= 0.25)
        claim("windows: summer and autumn share their windows (Fig. 1 uses autumn's)",
              all(r["designs"][k]["Summer"] == r["designs"][k]["Autumn"] for k in DESIGNS))
        claim("windows: the summer single window is the mandated 11:00-14:00",
              r["designs"][1]["Summer"] == ((11.0, 14.0),))
        claim("windows: winter and spring share their single window (text)",
              r["designs"][1]["Winter"] == r["designs"][1]["Spring"])
        claim("Fig. 1: three windows lower the peak of the tariff load",
              profile(r["concept"][3]).max() < profile(r["concept"][1]).max())
    hours = {k: {s: rp.counted(d, s).sum() * config.DT for s, d in r["designs"][k].items()} for k in DESIGNS}
    claim("soak counts six open hours a day with three windows and three with one, in every season",
          all(np.isclose(h, 3) for h in hours[1].values()) and all(np.isclose(h, 6) for h in hours[3].values()))
    for u in UPTAKES:
        fams, c = r["strategies"][u][3], closest_allocation(r, u)
        claim(f"u={u:.0%}: lowest overload is the closest family to the ideal; the closest allocation overloads as few "
              "circuits, soaks within 0.1 point more, and is closer than one window",
              dist(fams["lowest overload"]).min() <= min(dist(p).min() for p in fams.values()) + 1e-9
              and np.isclose(c[0], fams["lowest overload"][0, 0])
              and -1e-9 <= rp.pct(c[1]) - rp.pct(fams["lowest overload"][0, 1]) <= 0.1
              and dist(c[None])[0] < dist(r["strategies"][u][1]["share rules"]).min())
    over = [r["strategies"][u][3]["lowest overload"][0, 0] for u in UPTAKES]
    claim("lowest-overload overload is the same at every uptake", np.allclose(over, over[0]))
    one, three = r["by_design"][1], r["by_design"][3]
    claim("text: three windows soak more than one in every season",
          all(three["seasons"][s] > one["seasons"][s] for s in rp.SEASONS))
    claim("text: three windows soak less per open hour than one window",
          three["soak_pct"] / hours[3]["Summer"] < one["soak_pct"] / hours[1]["Summer"])
    load = {s: profile(r["loads"][(3, s)])[counted(r["loads"][(3, s)])] for s in ("Summer", "Winter")}
    claim("text: the three-window load exceeds the mean solar in winter and falls short of it in summer, at every "
          "open hour", (load["Winter"] > r["season_solar"]["Winter"]["mean"][counted(r["loads"][(3, "Winter")])]).all()
          and (load["Summer"] < r["season_solar"]["Summer"]["mean"][counted(r["loads"][(3, "Summer")])]).all())
    rules = r["strategies"][r["u"]][3]["share rules"]
    claim("text: the best share rule empties the default window", np.isclose(rules[dist(rules).argmin()][3], 0))
    rows = [int(np.flatnonzero(np.isclose(UPGRADE_P_M, v))[0]) for v in (0.30, 0.40)]
    claim("text (Fig. 4): at p_M = 30-40 % one window upgrades more than half the circuits and three windows fewer "
          "than half, for every N and p_L", all((r["upgrades"][n][1][rows] > 50).all()
                                                 and (r["upgrades"][n][3][rows] < 50).all() for n in UPGRADE_N))
    one, three = r["mix"][1], r["mix"][3]
    claim("three windows overload no more circuits than one, at every mix", (three[:, 0] <= one[:, 0] + 1e-9).all())
    for k in DESIGNS:
        shares = rp.pct(r["mix"][k][:, 1:])
        claim(f"K={k}: soak and excess lie in 0-100 %", ((shares > -1e-9) & (shares < 100 + 1e-9)).all())
    claim("text: in every season the two windows are the three-window relief windows",
          all(r["two"]["designs"][s] == (r["designs"][3][s][0], r["designs"][3][s][2]) for s in rp.SEASONS))
    over, soak = two_windows(r)
    claim("text: two windows overload exactly as many circuits as three, at every uptake and mix",
          np.allclose(over, 0, atol=1e-9))
    claim("text: two windows soak less than three, by at most 0.5 points, at every uptake and mix",
          (soak >= -1e-9).all() and soak.max() <= 0.5)
    claim("Fig. 4: three windows never need more upgrades than one",
          all((r["upgrades"][n][3] <= r["upgrades"][n][1] + 1e-9).all() for n in UPGRADE_N))
    print(f"evidence: {len(passed)} checks passed")
    return passed


def check():
    """Recompute the headline numbers and compare them with the published ones (EXPECTED[ALIGN]); returns the
    number of mismatches."""
    exp = EXPECTED[ALIGN]
    year = np.vstack([rp.solar_season(s) for s in rp.SEASONS]).mean(axis=0)
    got = [("X_hat (MW)", round(year.max()), exp["x_hat_mw"]),
           ("calibrated uptake (%)", round(100 * rp.calibrated_uptake(), 1), exp["u_calibrated"])]
    for k in DESIGNS:
        over, soak_pct, _, seasons, _ = by_design(k)
        e_over, e_soak, e_seasons = exp[k]
        starts = tuple(tuple(clock(a) for a, _ in rp.year_designs(k)[s]) for s in rp.SEASONS)
        got += [(f"K={k} overload (%)", round(over, 1), e_over), (f"K={k} soak (%)", round(soak_pct, 1), e_soak),
                (f"K={k} soak by season (%)", tuple(round(float(v), 1) for v in seasons.values()), e_seasons),
                (f"K={k} window starts", starts, exp["starts"][k])]
    if exp["strategies"]:
        _, pts, _, _ = strategy_job(rp.UPTAKE)
        fams = pts[3]
        best = {fam: fams[fam][dist(fams[fam]).argmin()] for fam in ("share rules", "random")}
        split = tuple(int(round(v)) for v in 100 * fams["lowest overload"][0, 2:])
        got += [(f"K=3 best {fam} overload (%)", round(best[fam][0], 1), exp["strategies"][fam]) for fam in best]
        got += [("K=3 lowest-overload split (%)", split, exp["strategies"]["lowest overload split"])]
    print(f"--check: {DATA.name} ({'report' if REPORT_ACCOUNTING else 'paper'} accounting) against {exp['source']}")
    failed = 0
    for name, value, want in got:
        ok = value == want
        failed += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<30} {value}  (published {want})")
    print(f"--check: {len(got) - failed} of {len(got)} match")
    return failed


# ---------------------------------------------------------------- figure geometry and style
def layout(rows, cols, panel, width, left=0.40, right=0.05, top=0.17, bottom=0.33, wgap=0.20, hgap=0.10,
           legend=0.0, heights=None, hgaps=None, wgaps=None):
    """A figure `width` inches wide with rows x cols panels of exactly panel = (w, h) inches (heights: one per
    row; hgaps / wgaps: one per gap), centred; margins in inches; a legend band of `legend` inches at the bottom."""
    w = panel[0]
    hs = heights or [panel[1]] * rows
    vgaps = hgaps or [hgap] * (rows - 1)
    cgaps = wgaps or [wgap] * (cols - 1)
    content = left + cols * w + sum(cgaps) + right
    assert content <= width + 1e-9, f"panels need {content:.2f} in, more than {width:.2f} in"
    pad = (width - content) / 2
    height = top + sum(hs) + sum(vgaps) + bottom + legend
    fig = plt.figure(figsize=(width, height))
    axes = np.empty((rows, cols), dtype=object)
    y = height - top
    for i in range(rows):
        y -= hs[i]
        x = pad + left
        for j in range(cols):
            axes[i, j] = fig.add_axes((x / width, y / height, w / width, hs[i] / height))
            x += w + (cgaps[j] if j < cols - 1 else 0)
        if i < rows - 1:
            y -= vgaps[i]
    return fig, axes


def style(ax, grid="both"):
    ax.grid(True, axis=grid)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def hour_axes(ax, labels=True, ylabel=False):
    """Every hour-of-day panel: 06-18 h, 0-4.5 GW."""
    ax.set_xlim(*HOURS)
    ax.set_xticks(range(HOURS[0], HOURS[1] + 1, 3))
    ax.set_ylim(*GW)
    ax.set_yticks(np.arange(GW[0], GW[1] + 0.01, 1))
    if not labels:
        ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel("Power (GW)")
    else:
        ax.tick_params(labelleft=False)
    style(ax)


def steps(mask, y):
    """x, y of a slot series over `mask` (one contiguous run) for a 'post' step plot, closed at the end."""
    x = SLOT[mask]
    return np.append(x, x[-1] + config.DT), np.append(y[mask], y[mask][-1])


def legend(fig, handles, ncol, y=0.0):
    fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y), borderaxespad=0.15)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"figure: {OUT / name}.pdf", flush=True)


def window_label(design, sep="–"):
    return ", ".join(f"{clock(a)}{sep}{clock(b)}" for a, b in design)


def starts(design):
    """'09:30, 10:30 and 12:30': the start times of a design's windows, for the text."""
    times = [clock(a) for a, _ in design]
    return ", ".join(times[:-1]) + " and " + times[-1] if len(times) > 1 else times[0]


def solar_line(ax, y, **kw):
    ax.step(SLOT, y / 1000, where="post", color=SOLAR_LINE, lw=1.0, zorder=3, **kw)


def design_line(k, lw=2.0, **kw):
    return Line2D([], [], color=COLORS[k], lw=lw, label=NAMES[k], **kw)


# ---------------------------------------------------------------- figures
def heavy_only_loads(r, p_l=HEAVY_ONLY_P_L):
    """Fig. 1 loads as the proposal describes them: one window, everyone at midday; three windows, only the heavy users
    moved, half to each relief window, everyone else in the default window. Expected customers per circuit at
    p_M = TODAY's moderate share and the illustrative heavy share p_l; annual means (weight 1), calibrated uptake.
    Both panels are drawn over the three windows' hours, so the one-window panel also shows the small users' load
    outside its window."""
    kw, n, u = config.load_kw(), config.N, r["u"]
    to_mw = u * config.VIC_CUSTOMERS / n / 1000
    m, h = rp.mix(r["today"])["M"] * n, p_l * n
    span = r["designs"][3][CONCEPT_SEASON]

    def load(k, em, el):
        em, el = np.asarray(em, float), np.asarray(el, float)
        return {"design": r["designs"][k][CONCEPT_SEASON], "season": CONCEPT_SEASON, "to_mw": to_mw, "span": span,
                "base": u * config.VIC_CUSTOMERS * kw["S"] / 1000, "M": to_mw * (kw["M"] - kw["S"]) * em,
                "L": to_mw * (kw["L"] - kw["S"]) * el, "em": em, "el": el, "weight": np.ones(config.SLOTS)}

    return {1: load(1, [m], [h]), 3: load(3, [0, m, 0], [h / 2, 0, h / 2])}


def fig_concept(r, concept=None, name="fig1_concept"):
    """Fig. 1: expected load of the tariff circuits by customer mode, one window against three (the least-excess
    allocation among overload-safe ones), counted while a window is open, on the annual mean solar (annual means: the
    seasonal demand weights average 1); dotted: the three-window peak, carried across to the one-window panel."""
    fig, axes = layout(1, 2, HOUR_PANEL, COL, bottom=0.30, wgap=0.17)
    concept = concept or r["concept"]
    peak = profile(concept[3]).max() / 1000
    for ax, k in zip(axes[0], DESIGNS):
        load = concept[k]
        mask, bottom = counted(load), np.zeros(config.SLOTS)
        for mode, layer in mode_layers(load).items():                           # one outlined shape per class
            top = bottom + layer
            x, y0 = steps(mask, bottom / 1000)
            _, y1 = steps(mask, top / 1000)
            xs, ys0, ys1 = np.repeat(x, 2)[1:-1], np.repeat(y0[:-1], 2), np.repeat(y1[:-1], 2)   # step corners
            ax.add_patch(Polygon(np.c_[np.r_[xs, xs[::-1]], np.r_[ys1, ys0[::-1]]], closed=True,
                                 facecolor=MODE_SHADES[mode], edgecolor=INK, lw=0.35, zorder=2))
            bottom = top
        solar_line(ax, r["year_solar"])
        ax.axhline(peak, color=INK, lw=0.9, ls=(0, (1.5, 1.5)), zorder=4)
        ax.set_title(NAMES[k].split(" (")[0])
        hour_axes(ax, ylabel=ax is axes[0, 0])
        ax.set_xlabel("Hour (AEST)")
    inside = dict(loc="upper left", fontsize=6.5, handlelength=1.3, handletextpad=0.4, borderaxespad=0.2,
                  labelspacing=0.25, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    axes[0, 0].legend(handles=[Patch(color=MODE_SHADES["S"], label="Small users"),       # empty above
                               Patch(color=MODE_SHADES["M"], label="Moderate users"),          # 3 GW in
                               Patch(color=MODE_SHADES["L"], label="Heavy users")],
                      **inside)
    axes[0, 1].legend(handles=[Line2D([], [], color=SOLAR_LINE, lw=1.0, label="Rooftop solar, 2025 mean"),
                               Line2D([], [], color=INK, lw=0.9, ls=(0, (1.5, 1.5)), label="Peak, three windows")],
                      **inside)
    save(fig, name)


def fig_seasons(r):
    """Fig. 2: (a) mean rooftop solar per season (band: 10-90 % of days) with the chosen windows in a strip below;
    (b) the load of the tariff circuits while a window is open, scaled by the season's demand weight (in the
    title), at the calibrated uptake, one window against three."""
    fig, axes = layout(3, 4, HOUR_PANEL, PAGE, heights=[HOUR_PANEL[1], 0.26, HOUR_PANEL[1]], hgaps=[0.04, 0.22],
                       legend=0.16, bottom=0.30)
    lines = {1: (0.5, 0.5), 3: (1.45, 2.1)}                                    # three: middle window on its own line
    for j, s in enumerate(rp.SEASONS):
        ax, strip, lx = axes[:, j]
        sol = r["season_solar"][s]
        ax.fill_between(SLOT, sol["p10"] / 1000, sol["p90"] / 1000, step="post", color=SOLAR_BAND, lw=0, zorder=1)
        solar_line(ax, sol["mean"])
        ax.set_title(f"(a) {s}" if j == 0 else s)
        hour_axes(ax, labels=False, ylabel=j == 0)
        for k in DESIGNS:
            for i, (a, b) in enumerate(r["designs"][k][s]):
                y = lines[k][1] if (k == 3 and i == 1) else lines[k][0]
                strip.plot([a + 0.06, b - 0.06], [y, y], color=COLORS[k], lw=2.4, solid_capstyle="butt")  # gap between
        strip.set_xlim(*HOURS)                                                                          # touching windows
        strip.set_xticks(range(HOURS[0], HOURS[1] + 1, 3))
        strip.tick_params(labelbottom=False, axis="x", length=0)
        strip.set_ylim(2.55, 0)
        strip.set_yticks([0.5, 1.78], ["1", "3"] if j == 0 else [])
        strip.tick_params(axis="y", length=0)
        style(strip, grid="x")
        strip.spines["left"].set_visible(False)
        if j == 0:
            strip.set_ylabel("Windows", rotation=0, ha="right", va="center", labelpad=4)
        solar_line(lx, sol["mean"])
        for k in DESIGNS:
            load = r["loads"][(k, s)]
            x, y = steps(counted(load), profile(load) / 1000)
            lx.step(x, y, where="post", color=COLORS[k], lw=1.3, zorder=4)
        weight = f"$\\gamma$ = {r['weights'][s][0]:.3f}"                      # one weight per season
        lx.set_title(f"(b) {s}, {weight}" if j == 0 else f"{s}, {weight}")
        hour_axes(lx, ylabel=j == 0)
        lx.set_xlabel("Hour (AEST)")
    legend(fig, [Line2D([], [], color=SOLAR_LINE, lw=1.0, label="Rooftop solar, mean"),
                 Patch(color=SOLAR_BAND, label="10–90% of days")] + [design_line(k) for k in DESIGNS], ncol=4)
    save(fig, "fig2_seasons")


def zoom_window(centres, spreads):
    """One y span for every enlarged panel: the widest spread needed, at least ZOOM_MIN_SPAN, rounded up."""
    span = max(ZOOM_MIN_SPAN, np.ceil(max(spreads) + 0.6))
    return span, [(c - span / 2, c + span / 2) for c in centres]


def study_axes(ax, top, xlabel=True):
    style(ax)
    if top:
        ax.set_xlim(-3, 103)
        ax.set_ylim(0, 103)
        ax.set_xticks(range(0, 101, 20))
        ax.set_yticks(range(0, 101, 20))
    else:
        ax.set_xlim(*ZOOM_X)
        ax.set_xticks(range(0, ZOOM_X[1] + 1, 5))
    if xlabel:
        ax.set_xlabel("Circuits that overload (%)")


def zoom_box(ax, lo, hi):
    ax.add_patch(Rectangle((ZOOM_X[0], lo), ZOOM_X[1] - ZOOM_X[0], hi - lo, fill=False, lw=0.6, ec=MUTED, zorder=6))


SHOWN = {"share rules": dict(s=6, marker="o", lw=0, zorder=3),               # best soak is drawn by the frontier's
         "random": dict(s=5, marker="o", lw=0, alpha=0.22, zorder=2),        # end (Table IV lists it)
         "lowest overload": dict(s=26, marker="o", edgecolor=INK, lw=0.6, zorder=5)}


def fig_strategies(r):
    """Fig. 3: the one-window point, the three-window strategies at the baseline mix and their Pareto frontier for each
    uptake; bottom row enlarged with one span. The ring marks the three-window strategy closest to the ideal."""
    width, top_h, zoom_h = STUDY_PANEL
    fig, axes = layout(2, 3, (width, top_h), PAGE, heights=[top_h, zoom_h], hgap=0.36, wgap=0.32, left=0.42,
                       legend=0.30, bottom=0.31)
    pct = lambda p: rp.pct(p[:, 1])
    centres, spreads = [], []
    for u in UPTAKES:
        near = np.vstack([np.c_[p[:, 0], pct(p)] for fam, p in r["strategies"][u][3].items() if fam in SHOWN])
        near = near[near[:, 0] <= ZOOM_X[1], 1]
        centres.append((near.min() + near.max()) / 2)
        spreads.append(near.max() - near.min())
    span, windows = zoom_window(centres, spreads)
    for j, u in enumerate(UPTAKES):
        fams = r["strategies"][u][3]
        one = r["strategies"][u][1]["share rules"][0]
        closest = closest_allocation(r, u)
        front = r["frontier"][u]
        for ax in axes[:, j]:
            fx = np.r_[front[:, 0], 103]                                   # staircase, carried to the right edge
            fy = rp.pct(np.r_[front[:, 1], front[-1, 1]])
            ax.fill_between(fx, fy, -10, step="post", color=FRONTIER, alpha=0.10, lw=0, zorder=1)   # dominated
            ax.step(fx, fy, where="post", color=FRONTIER, lw=1.6, zorder=6, solid_capstyle="butt")
            ax.scatter(front[:, 0], rp.pct(front[:, 1]), s=9, color=FRONTIER, lw=0, zorder=7)
            for fam, kw in SHOWN.items():
                ax.scatter(fams[fam][:, 0], pct(fams[fam]), color=COLORS[3], **kw)
            ax.scatter(one[0], rp.pct(one[1]), s=26, marker="s", color=COLORS[1], edgecolor=INK, lw=0.6, zorder=5)
            ax.scatter(closest[0], rp.pct(closest[1]), s=120, facecolor="none", edgecolor=COLORS[3], lw=1.1, zorder=6)
            ax.scatter(0, 100, s=60, marker="*", color=INK, lw=0, zorder=7)
        study_axes(axes[0, j], top=True)
        axes[0, j].set_title(f"u = {u:.0%}")
        lo, hi = windows[j]
        zoom_box(axes[0, j], lo, hi)
        study_axes(axes[1, j], top=False)
        axes[1, j].set_ylim(lo, hi)
        axes[1, j].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5 if span <= 3 else 1))
    axes[0, 0].set_ylabel("Soak (% of rooftop solar)")
    axes[1, 0].set_ylabel("Soak, enlarged (%)")
    mk = lambda label, **kw: Line2D([], [], ls="", label=label, **kw)
    legend(fig, [mk(NAMES[1], marker="s", ms=5, color=COLORS[1], mec=INK, mew=0.6),
                 mk("Three windows, share rule", marker="o", ms=2.8, color=COLORS[3]),
                 mk("Three windows, random (free choice)", marker="o", ms=2.8, color=COLORS[3], alpha=0.35),
                 mk("Three windows, lowest overload (proposal)", marker="o", ms=5, color=COLORS[3], mec=INK, mew=0.6),
                 Line2D([], [], color=FRONTIER, lw=1.6, marker="o", ms=2.5, label="Pareto frontier"),
                 mk("Closest to the ideal", marker="o", ms=10, mfc="none", mec=COLORS[3], mew=1.1),
                 mk("Ideal: no overload, full soak", marker="*", ms=7, color=INK)], ncol=4)
    save(fig, "fig3_strategies")


def fig_mix(r):
    """Fig. 5: overload against soak at the calibrated uptake as the share rho = p_M + p_L of flexible customers grows
    to 50 % (p_M : p_L = 30 : 1), lowest-overload allocation, one window against three; circles labelled with rho, the
    baseline mix a diamond."""
    fig, axes = layout(1, 1, (2.85, 1.62), COL, left=0.46, bottom=0.34, top=0.08)
    ax = axes[0, 0]
    for k in DESIGNS:
        res = r["mix"][k]
        x, y = res[:, 0], rp.pct(res[:, 1])
        ax.plot(x, y, "-", color=COLORS[k], lw=1.3, zorder=3)
        ax.scatter(x, y, s=4, color=COLORS[k], lw=0, zorder=4)
        for v, (dx, dy, ha) in MIX_LABELS[k].items():
            i = np.flatnonzero(np.isclose(MIX_RHO, v))[0]
            base = np.isclose(v, r["today"])
            ax.scatter(x[i], y[i], s=40 if base else 20, marker="D" if base else "o", lw=0.8 if base else 1.0,
                       facecolor=COLORS[k] if base else "white", edgecolor=INK if base else COLORS[k], zorder=6 if base else 5)
            ax.annotate(f"{100 * v:.0f}%", (x[i], y[i]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        va="center", fontsize=6.5, color=INK, zorder=7)
    ax.set_xlim(-3, 103)
    ax.set_ylim(*MIX_SOAK)
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks(range(-(-MIX_SOAK[0] // 10) * 10, MIX_SOAK[1] + 1, 10))                # round tens
    ax.set_xlabel("Circuits that overload (%)")
    ax.set_ylabel("Soak (% of rooftop solar)")
    style(ax)
    ax.legend(handles=[Line2D([], [], color=COLORS[1], lw=1.3, label="One window"),
                       Line2D([], [], color=COLORS[3], lw=1.3, label="Three windows"),
                       Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=MUTED, label="Mix $\\rho$, labelled"),
                       Line2D([], [], ls="", marker="D", ms=4.2, mfc=MUTED, mec=INK,
                              label=f"Baseline, $\\rho = {100 * r['today']:.0f}\\%$")],
              loc="upper right", fontsize=6.5, handlelength=1.4, labelspacing=0.2, borderaxespad=0.2,
              frameon=False)                                                           # empty corner, right of 50 %
    save(fig, "fig5_mix")


def value_text(v):
    """Per 100 circuits: two significant figures below 10, whole numbers above; '<0.01' for a smaller non-zero value,
    '0' only for an exact zero, '>99' short of 100, '100' only for a certainty."""
    if v == 0:
        return "0"
    if v < 0.01:
        return "<0.01"
    if v >= 100 - 1e-9:
        return "100"
    if v >= 99.5:
        return ">99"
    decimals = 1 - int(np.floor(np.log10(v)))
    return f"{v:.{decimals}f}" if round(v, decimals) < 10 else f"{v:.0f}"


def pct_label(v):
    return f"{100 * v:.2f}".rstrip("0").rstrip(".") + "%"


def fig_upgrades(r):
    """Fig. 4: circuits needing an upgrade per 100, one window and three, and the upgrades three windows avoid
    (U_one - U_three), by customers per circuit (columns), moderate share (rows) and heavy share (columns of each panel)."""
    rows = ((1, "Reds"), (3, "Reds"), ("avoided", "Greens"))
    w, gap, left = 1.40, 0.20, 0.78
    fig, axes = layout(len(rows), len(UPGRADE_N), (w, 0.66), PAGE, left=left, wgap=gap, hgap=0.07, legend=0.44,
                       bottom=0.31, top=0.17)
    shown = {}
    for i, (row, cmap) in enumerate(rows):
        for j, n in enumerate(UPGRADE_N):
            ax, g = axes[i, j], r["upgrades"][n]
            z = g[1] - g[3] if row == "avoided" else g[row]
            shown[cmap] = ax.imshow(z, origin="lower", aspect="auto", cmap=cmap, norm=UP_NORM)
            for a in range(z.shape[0]):
                for b in range(z.shape[1]):
                    ax.text(b, a, value_text(z[a, b]), ha="center", va="center", fontsize=5.5,
                            color="white" if z[a, b] > 50 else INK)
            if n == UPGRADE_BASE[2]:
                bi, bj = np.flatnonzero(np.isclose(UPGRADE_P_M, UPGRADE_BASE[0]))[0], UPGRADE_P_L.index(UPGRADE_BASE[1])
                ax.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, lw=1.2, ec=INK, zorder=5))
            ax.set_xticks(range(len(UPGRADE_P_L)), [pct_label(c) for c in UPGRADE_P_L] if i == len(rows) - 1 else [])
            ax.set_yticks(range(len(UPGRADE_P_M)), [pct_label(m) for m in UPGRADE_P_M] if j == 0 else [])
            ax.tick_params(length=0)
            for side in ax.spines.values():
                side.set_visible(False)
            if i == 0:
                ax.set_title(f"N = {n} customers")
            if j == 0:
                ax.set_ylabel("$p_M$")
            if i == len(rows) - 1:
                ax.set_xlabel("Heavy customers, $p_L$")
    W, H = fig.get_size_inches()
    for ax, name in zip(axes[:, 0], ("One\nwindow", "Three\nwindows", "Upgrades\navoided")):   # two lines: fit
        box = ax.get_position()                                                                 # the panel height
        fig.text((0.20 + (PAGE - (left + 4 * w + 3 * gap + 0.05)) / 2) / W, box.y0 + box.height / 2, name,
                 rotation=90, ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK, linespacing=1.1)
    x = 0.75
    for mappable, label in ((shown["Reds"], "Circuits needing an upgrade, per 100"),
                            (shown["Greens"], "Upgrades avoided by three windows, per 100 circuits")):
        bar = fig.colorbar(mappable, cax=fig.add_axes((x / W, 0.15 / H, 1.9 / W, 0.07 / H)), orientation="horizontal",
                           ticks=BANDS)
        bar.set_label(label, labelpad=3, fontsize=7)
        bar.ax.xaxis.set_label_position("top")
        bar.ax.tick_params(labelsize=6.5, length=2, width=0.5)
        bar.outline.set_visible(False)
        x += 2.35
    fig.legend(handles=[Patch(facecolor="none", edgecolor=INK, lw=1.2, label=f"baseline mix (N = {UPGRADE_BASE[2]})")],
               loc="lower left", bbox_to_anchor=(x / W, 0.09 / H), borderaxespad=0)
    save(fig, "fig4_upgrades")
    lines = ["customers_per_circuit,moderate_pct,heavy_pct,upgrades_one_window_per_100,upgrades_three_windows_per_100,"
             "upgrades_avoided_per_100"]
    for n in UPGRADE_N:
        g = r["upgrades"][n]
        for a, p_m in enumerate(UPGRADE_P_M):
            for b, p_l in enumerate(UPGRADE_P_L):
                lines.append(f"{n},{100 * p_m:g},{100 * p_l:g},{g[1][a, b]:.3f},{g[3][a, b]:.3f},{g[1][a, b] - g[3][a, b]:.3f}")
    (OUT / "fig4_upgrades.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- numbers, macros and tables
def fmt(v, d=1):
    """A number for LaTeX: d decimals, thousands as {,} (safe in text and maths)."""
    return f"{v:,.{d}f}".replace(",", "{,}")


def sig2(v):
    """Two significant figures below 100, a whole number above (circuits per 10,000)."""
    if v >= 100:
        return fmt(v, 0)
    if v >= 10:
        return f"{v:.0f}"
    return f"{v:.{1 - int(np.floor(np.log10(v)))}f}"


def times(v):
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}             # small factors read as words


def numbers(r, passed):
    """Every number the paper quotes: numbers.json, LaTeX macros (numbers.tex) and table bodies (tab_*.tex)."""
    pct, u0 = rp.pct, r["u"]
    base = np.isclose(MIX_RHO, r["today"])
    best = {}                                                   # (K, family) -> {u: member closest to the ideal}
    for k in DESIGNS:
        for fam in r["strategies"][u0][k]:
            best[(k, fam)] = {}
            for u in UPTAKES:
                p = r["strategies"][u][k][fam]
                b = p[dist(p).argmin()]
                best[(k, fam)][u] = {"overload": b[0], "soak_pct": pct(b[1]), "shares": 100 * b[2:], "delta": dist(p).min()}
    best[(3, "closest to ideal")] = {}
    for u in UPTAKES:
        b = closest_allocation(r, u)
        best[(3, "closest to ideal")][u] = {"overload": b[0], "soak_pct": pct(b[1]), "shares": 100 * b[2:],
                                            "delta": dist(b[None])[0]}
    o1, o3 = r["by_design"][1]["overload"], r["by_design"][3]["overload"]
    s1, s3 = r["by_design"][1]["soak_pct"], r["by_design"][3]["soak_pct"]
    e1, e3 = (pct(r["mix"][k][base, 2])[0] for k in DESIGNS)
    up1, up3 = o1 / 100 * r["circuits_on_plan"], o3 / 100 * r["circuits_on_plan"]
    peak = {k: profile(r["concept"][k]).max() for k in DESIGNS}
    shares = best[(3, "lowest overload")][u0]["shares"]          # morning / default / afternoon
    gain = max(pct(r["frontier"][u][:, 1]).max() - best[(3, "lowest overload")][u]["soak_pct"] for u in UPTAKES)
    caps = {k: {c: crossing(r["mix"][k], c) for c in CAPS} for k in DESIGNS}
    top = int(np.argmax(MIX_RHO))                               # Fig. 5: rho = 50 %
    excess = {k: r["by_design"][k]["excess_seasons"] for k in DESIGNS}
    g = {n: r["upgrades"][n] for n in UPGRADE_N}
    bi, bj = int(np.flatnonzero(np.isclose(UPGRADE_P_M, UPGRADE_BASE[0]))[0]), UPGRADE_P_L.index(UPGRADE_BASE[1])
    avoided = {n: g[n][1] - g[n][3] for n in UPGRADE_N}
    mid_rows = [int(np.flatnonzero(np.isclose(UPGRADE_P_M, v))[0]) for v in (0.30, 0.40)]
    low_rows = [i for i, v in enumerate(UPGRADE_P_M) if v <= 0.10 + 1e-9]
    top_row = len(UPGRADE_P_M) - 1
    analytic = {pn: {**v, "ratio": v["one"] / v["three"]} for pn, v in r["analytic"].items()}
    low = [v["ratio"] for (p, n), v in analytic.items() if p <= 0.01]
    summer = {k: r["designs"][k]["Summer"] for k in DESIGNS}

    macros = {
        "XHat": fmt(r["x_hat_mw"], 0), "UptakeCal": fmt(100 * r["u_calibrated"]), "Uptake": fmt(100 * u0, 0),
        "CircuitsVic": fmt(r["circuits_vic"], 0), "CircuitsPlan": fmt(r["circuits_on_plan"], 0),
        "Centroid": f"{int(r['centroid_h']):02d}:{round(r['centroid_h'] % 1 * 60):02d}",
        "DemandMean": fmt(r["demand_mean"], 0),
        **{f"Weight{s}": f"{r['weights'][s][0]:.3f}" for s in rp.SEASONS},          # \WeightSummer ... \WeightSpring
        "WindowOneSummer": window_label(summer[1], "--"),
        "ReliefMorningSummer": window_label(summer[3][:1], "--"), "ReliefAfternoonSummer": window_label(summer[3][2:], "--"),
        "WindowOneWinter": window_label(r["designs"][1]["Winter"], "--"),
        "StartsWinter": starts(r["designs"][3]["Winter"]), "StartsSpring": starts(r["designs"][3]["Spring"]),
        "OverloadOne": fmt(o1), "OverloadThree": fmt(o3), "OverloadRatio": fmt(o1 / o3, 0),
        "UpgradesOne": fmt(up1, 0), "UpgradesThree": fmt(up3, 0), "UpgradesAvoided": fmt(round((up1 - up3), -2), 0),
        "SoakOne": fmt(s1), "SoakThree": fmt(s3), "SoakGainPct": fmt(100 * (s3 / s1 - 1), 0), "ExcessOne": fmt(e1), "ExcessThree": fmt(e3),
        "ExcessWinterOne": fmt(excess[1]["Winter"]), "ExcessWinterThree": fmt(excess[3]["Winter"]),
        "ExcessSummerOne": fmt(excess[1]["Summer"]), "ExcessSummerThree": fmt(excess[3]["Summer"]),
        "PeakOne": fmt(peak[1], 0), "PeakThree": fmt(peak[3], 0),
        "ShareMorning": fmt(shares[0], 0), "ShareMiddle": fmt(shares[1], 0), "ShareAfternoon": fmt(shares[2], 0),
        "ShareMoved": fmt((100 - shares[1]) * r["today"], 0),
        "ShareStay": fmt(100 - (100 - shares[1]) * r["today"], 0),
        "TwoSoak": fmt(r["two"]["by_uptake"][u0][1]),
        "TwoSoakGap": f"{np.ceil(two_windows(r)[1].max() * 10 - 1e-9) / 10:.1f}",    # rounded up: "at most"
        "ShareRuleOverload": fmt(best[(3, "share rules")][u0]["overload"]),
        "RandomBestOverload": fmt(best[(3, "random")][u0]["overload"]),
        "FrontierGain": fmt(gain), "BestSoakOverload": fmt(best[(3, "best soak")][u0]["overload"]),
        "BestSoakSoak": fmt(best[(3, "best soak")][u0]["soak_pct"]),
        "ClosestSoak": fmt(best[(3, "closest to ideal")][u0]["soak_pct"]),
        "ClosestOverload": fmt(best[(3, "closest to ideal")][u0]["overload"]),
        "CapOneOne": fmt(caps[1][1], 0), "CapOneFive": fmt(caps[1][5], 0),
        "CapThreeOne": fmt(caps[3][1], 0), "CapThreeFive": fmt(caps[3][5], 0),
        "CapFactor": WORDS.get(int(round(np.mean([caps[3][c] / caps[1][c] for c in CAPS]))), "several"),
        "MixTopOverOne": fmt(r["mix"][1][top, 0]), "MixTopOverThree": fmt(r["mix"][3][top, 0]),
        "MixTopSoakOne": fmt(pct(r["mix"][1][top, 1])), "MixTopSoakThree": fmt(pct(r["mix"][3][top, 1])),
        "SoakThreeLow": fmt(best[(3, "lowest overload")][UPTAKES[0]]["soak_pct"]),
        "SoakThreeHigh": fmt(best[(3, "lowest overload")][UPTAKES[-1]]["soak_pct"]),
        "UpgradesBaseOne": value_text(g[UPGRADE_BASE[2]][1][bi, bj]),
        "UpgradesBaseThree": value_text(g[UPGRADE_BASE[2]][3][bi, bj]),
        "AvoidedBase": value_text(avoided[UPGRADE_BASE[2]][bi, bj]),
        "AvoidedMidLow": value_text(min(avoided[n][mid_rows].min() for n in UPGRADE_N)),
        "AvoidedMidHigh": value_text(max(avoided[n][mid_rows].max() for n in UPGRADE_N)),
        "AvoidedTopLow": value_text(min(avoided[n][top_row].min() for n in UPGRADE_N)),
        "AvoidedTopHigh": value_text(max(avoided[n][top_row].max() for n in UPGRADE_N)),
        "UpgradesThreeTopLow": value_text(min(g[n][3][top_row].min() for n in UPGRADE_N)),
        "UpgradesThreeTopHigh": value_text(max(g[n][3][top_row].max() for n in UPGRADE_N)),
        "AvoidedLowMax": value_text(max(avoided[n][low_rows].max() for n in UPGRADE_N)),
        "AnalyticMin": f"{np.floor(min(low)):.0f}", "AnalyticMax": times(max(low)),
        "AnalyticExample": times(analytic[ANALYTIC_EXAMPLE]["ratio"]),
    }
    OUT.mkdir(parents=True, exist_ok=True)

    def table(name, spec, header, rows):
        body = ["% Generated by python -m play.run_paper_figures; do not edit.", f"\\begin{{tabular}}{{{spec}}}",
                "\\toprule", *header, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]
        (OUT / f"tab_{name}.tex").write_text("\n".join(body) + "\n", encoding="utf-8")

    table("analytic", "@{}rrrrrr@{}",
          ["$p$ & $N$ & One window & Free choice & Assigned & Reduction\\\\", " & & $P_1$ & $P_c$ & $P_3$ & $P_1/P_3$\\\\"],
          [f"{100 * p:g}\\% & {n} & {sig2(1e4 * v['one'])} & {sig2(1e4 * v['choice'])} & {sig2(1e4 * v['three'])} & "
           f"{times(v['ratio'])}$\\times$\\\\" for (p, n), v in analytic.items()])
    label = {"share rules": "share rule", "random": "random", "lowest overload": "lowest overload",
             "best soak": "best soak", "closest to ideal": "closest to ideal"}
    families = {k: list(r["strategies"][u0][k]) + (["closest to ideal"] if k == 3 else []) for k in DESIGNS}
    split = lambda e, u: "/".join(f"{v:.0f}" for v in e[u]["shares"])
    marked, notes = set(), []                                   # families whose split or O_viol varies with u
    for fam in families[3]:
        e, other = best[(3, fam)], []
        for u in UPTAKES:
            if np.isclose(u, u0) or (split(e, u) == split(e, u0) and f"{e[u]['overload']:.1f}" == f"{e[u0]['overload']:.1f}"):
                continue
            other.append(f"$u={100 * u:.0f}\\%$: {split(e, u)}"
                         + ("" if f"{e[u]['overload']:.1f}" == f"{e[u0]['overload']:.1f}"
                            else f", {e[u]['overload']:.1f}\\%"))
        if other:
            marked.add(fam)
            notes.append(f"{label[fam].capitalize()} at {'; '.join(other)}.")
    rows = []
    for k in DESIGNS:
        for i, fam in enumerate(families[k]):
            e = best[(k, fam)]
            rows.append(f"{k if i == 0 else ''} & {'--' if k == 1 else label[fam]} & "
                        f"{'100' if k == 1 else split(e, u0)} & {e[u0]['overload']:.1f} & "
                        + " & ".join(f"{e[u]['soak_pct']:.1f}" for u in UPTAKES) + f" & {e[u0]['delta']:.2f}\\\\")
        if k != DESIGNS[-1]:
            rows.append("\\midrule")
    table("strategies", "@{}llrrrrrr@{}",
          [" & & & & \\multicolumn{3}{c}{$O_{\\mathrm{soak}}$ (\\%), $u=$} & \\\\", "\\cmidrule(lr){5-7}",
           "$K$ & Strategy & Split (\\%) & $O_{\\mathrm{viol}}$ (\\%) & "
           + " & ".join(f"{100 * u:.0f}\\%" for u in UPTAKES) + " & $\\delta$\\\\"], rows)
    table("seasons", "@{}lrrrrr@{}", ["Design & " + " & ".join(rp.SEASONS) + " & Year\\\\"],
          [f"{NAMES[k].split(' (')[0]} & " + " & ".join(f"{r['by_design'][k]['seasons'][s]:.1f}" for s in rp.SEASONS)
           + f" & {r['by_design'][k]['soak_pct']:.1f}\\\\" for k in DESIGNS])
    macros["StrategiesNote"] = "$^{*}$" + " ".join(notes) if notes else ""
    (OUT / "numbers.tex").write_text("% Generated by python -m play.run_paper_figures from numbers.json; do not edit.\n"
                                     + "".join(f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, v in macros.items()), encoding="utf-8")

    out = {
        "align": r["align"], "data": r["data"], "x_hat_mw": r["x_hat_mw"], "u_calibrated": r["u_calibrated"], "u": u0,
        "soak_counting": "load counted while a free window is open; % of rooftop solar in "
                         f"{SOAK_REFERENCE[0]:02d}:00-{SOAK_REFERENCE[1]:02d}:00",
        "demand_weights": {"note": "gamma_s: season's mean underlying demand (operational + rooftop PV) over "
                                   "08:00-16:00 / the year's; one per season, mean 1 over the year",
                           "mean_underlying_demand_08_16_mw": r["demand_mean"],
                           **{s: float(w[0]) for s, w in r["weights"].items()}},
        "fig1_three_windows_year_soak_excess_mwh_day": r["year_soak"],
        "circuits_vic": r["circuits_vic"], "circuits_on_plan": r["circuits_on_plan"], "centroid_aest": macros["Centroid"],
        "ideal_mwh_day": r["ideal_mwh_day"], "evidence_checks_passed": passed,
        "windows": {s: {k: window_label(r["designs"][k][s]) for k in DESIGNS} for s in rp.SEASONS},
        "two_windows": {"windows": {s: window_label(d) for s, d in r["two"]["designs"].items()},
                        "by_uptake": {f"{u:.2f}": {"overload": o, "soak_pct": sk} for u, (o, sk) in
                                      r["two"]["by_uptake"].items()},
                        "mix": {"rho_pct": 100 * MIX_RHO, "overload": r["two"]["mix"][:, 0],
                                "soak_pct": pct(r["two"]["mix"][:, 1])},
                        "soak_gap_vs_three_max_points": two_windows(r)[1].max()},
        "by_design": r["by_design"], "upgrades_avoided": {"one window": up1, "three windows": up3},
        "strategies": {f"{k}|{fam}": {f"{u:.2f}": v for u, v in e.items()} for (k, fam), e in best.items()},
        "frontier": {f"{u:.2f}": {"overload": f[:, 0], "soak_pct": pct(f[:, 1])} for u, f in r["frontier"].items()},
        "mix": {str(k): {"rho_pct": 100 * MIX_RHO, "overload": res[:, 0], "soak_pct": pct(res[:, 1]),
                         "excess_pct": pct(res[:, 2]), "overload_crosses_1pct_at_rho": caps[k][1],
                         "overload_crosses_5pct_at_rho": caps[k][5]} for k, res in r["mix"].items()},
        "loads": {f"{k}|{s}": {"design": window_label(load["design"]), "base_mw": load["base"],
                               "added_mw": list(np.asarray(load["M"]) + np.asarray(load["L"])), "peak_mw": profile(load).max()}
                  for (k, s), load in r["loads"].items()},
        "upgrades": {str(n): {"one": g[n][1], "three": g[n][3], "avoided": avoided[n]} for n in UPGRADE_N},
        "analytic": {f"{p}|{n}": v for (p, n), v in analytic.items()},
        "macros": macros,
    }
    (OUT / "numbers.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)),
                                      encoding="utf-8")
    print(f"numbers: {OUT / 'numbers.json'}, numbers.tex, tab_*.tex")
    return out


def report(n):
    m = {k: v.replace("{,}", ",") for k, v in n["macros"].items()}
    print(f"\ndata {n['data']} (align {n['align']}): X_hat {m['XHat']} MW, u {m['UptakeCal']}% -> {m['Uptake']}%, "
          f"{m['CircuitsPlan']} circuits on the tariff, profile centred at {m['Centroid']} AEST; soak: {n['soak_counting']}")
    for s, ws in n["windows"].items():
        print(f"  {s:<7} " + "   ".join(ws[k] for k in DESIGNS))
    print(f"  overload {m['OverloadOne']}% -> {m['OverloadThree']}% ({m['OverloadRatio']}x; {m['UpgradesOne']} -> "
          f"{m['UpgradesThree']} circuits); soak {m['SoakOne']}% -> {m['SoakThree']}%; excess {m['ExcessOne']}% -> "
          f"{m['ExcessThree']}%; peak {m['PeakOne']} -> {m['PeakThree']} MW")
    for key, row in n["strategies"].items():
        print(f"  {key:<20} " + "  ".join(f"u={u}: {'/'.join(f'{s:.0f}' for s in v['shares'])} "
                                         f"O {v['overload']:.1f}% S {v['soak_pct']:.1f}% d {v['delta']:.3f}"
                                         for u, v in row.items()))
    for k, mx in n["mix"].items():
        print(f"  mix K={k}: overload > 1% from rho {mx['overload_crosses_1pct_at_rho']:.1f}%, > 5% from "
              f"{mx['overload_crosses_5pct_at_rho']:.1f}%")


def main():
    if "--check" in sys.argv:
        sys.exit(1 if check() else 0)
    if "--plot" in sys.argv and CACHE.exists():
        r = pickle.loads(CACHE.read_bytes())
    else:
        r = compute()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_bytes(pickle.dumps(r))
    passed = evidence(r)
    for old in OUT.glob("fig*.p*"):                                           # no figure of an older numbering
        old.unlink()
    fig_concept(r)
    fig_concept(r, heavy_only_loads(r), "fig1_heavyonly")
    fig_seasons(r)
    fig_strategies(r)
    fig_mix(r)
    fig_upgrades(r)
    report(numbers(r, passed))


if __name__ == "__main__":
    main()
