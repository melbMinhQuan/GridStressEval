"""Figures for the rare-event regime (doc/ieee/figure_book_rare.tex): heavy customers are rare, as in the original
proposal (doc/references/): a phase carries one heavy customer, not two.

The model is model/three_phase.py, unchanged; only its inputs are set below, before it is imported:
  30 customers per phase (90 per transformer); 100 A of spare capacity per phase on a cloudy midday;
  moderate customer = one 7.4 kW EV charger (+32 A); heavy customer = two chargers (+64 A);
  EV share 2% (about today) to 10%; heavy share 0.1% to 1%; baseline 2% and 0.3%.
The uptake is recalibrated with the paper's rule: the one-window tariff load peaks at the mean midday PV peak.

  fig_rare_steps        transformers needing action / an upgrade against the heavy share (EV share 2, 5, 10%)
  fig_rare_factor       how many times fewer transformers need action with three windows
  fig_rare_growth       against the EV share, with the share each design hosts at 5% risk
  fig_rare_capacity     against the spare capacity per phase
  fig_rare_sensitivity  over customers per phase and spare capacity per phase
  fig_rare_behaviour    customers using their loads on a share q of days (2025 PV)
  fig_rare_pv           with 2025 PV and without
  fig_rare_cloudy       window PV by day; action against the overload days tolerated
  fig_rare_rules        window-assignment rules (Monte Carlo and exact)
  fig_rare_soak         soak by season
  fig_rare_benefits     soak and customers keeping today's window against the EV share
  fig_rare_policies     a cap on free power, free on all but D days
  fig_rare_windows      EV share hosted with 1-4 non-overlapping windows
  numbers.json, numbers.tex

Writes doc/ieee/figures_rare/. The run stops if a check fails. Run from the repo root:  python -m figures.rare
"""
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import config

# ================================================================ REGIME (before the model is imported)
N_PHI = 30                                              # customers per phase (90 per transformer)
I_S = 20                                                # A per customer without a flexible load (only spare matters)
EV, HEAVY = 32, 64                                      # A extra: one 7.4 kW charger; two chargers (heavy customer)
SPARE = 100                                             # A of spare capacity per phase on a cloudy midday
config.N, config.T = N_PHI, N_PHI * I_S + SPARE
config.CURRENT = {"S": I_S, "M": I_S + EV, "L": I_S + HEAVY}
# ==================================================================================

import matplotlib.pyplot as plt                         # noqa: E402
import numpy as np                                      # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap   # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402
from matplotlib.ticker import FuncFormatter             # noqa: E402

from model import phase                                 # noqa: E402
from model import three_phase as tp                     # noqa: E402
from model import three_phase_sim as sim                # noqa: E402
from figures.draft import DESIGNS, INK, MUTED, NO_PV, style   # noqa: E402


# ================================================================ INPUTS
BASE_EV, BASE_HEAVY = 0.02, 0.003                       # baseline: EV share (about today), heavy share
EV_SHARES = (0.02, 0.05, 0.10)                          # curves
EV_STYLES = ("-", (0, (4, 2)), (0, (1, 1.5)))
HEAVY_LIN = np.geomspace(0.001, 0.01, 41)               # x axis: heavy share
HEAVY_MC = (0.001, 0.002, 0.003, 0.005, 0.007, 0.01)    # Monte Carlo points
EV_LIN = np.round(np.arange(0, 0.2001, 0.0025), 4)      # x axis: EV share
EV_SOAK = np.round(np.arange(0.01, 0.2001, 0.01), 2)    # soak points
EV_HOST = np.linspace(0, 0.99, 991)                     # EV shares searched for hosting
RISK = 0.05                                             # share of transformers needing action accepted (hosting)
HEADS = np.arange(0, 301, 2)                            # A of spare capacity per phase
GRID_N = (10, 20, 30, 40, 50, 60)                       # customers per phase
GRID_H = (50, 75, 100, 150, 200, 250, 300)              # A of spare capacity per phase
QS = np.round(np.arange(0.1, 1.001, 0.1), 2)            # share of days a flexible customer uses its load
RULES = (("one", "one window"), ("choice", "three windows, customers choose"),
         ("coin", "three windows, random relief window"), ("circuit", "three windows, DNSP without phase data"),
         ("phase-aware", "three windows, DNSP with phase data (proposal)"))
SAMPLES = 1_000_000                                     # Monte Carlo transformers per point (rules)
SAMPLES_Q = 400_000                                     # Monte Carlo transformers per point (behaviour)
CAP_CURVE = np.r_[np.arange(4.8, 8.01, 0.05), np.arange(8.1, 20.2, 0.1)]   # kW caps traced (20.2 kW = no cap)
DAY_CURVE = np.arange(0, 301)                           # cancelled days traced
FLOOR = 1e-7                                            # log axes
OUT = config.ROOT / "doc" / "ieee" / "figures_rare"
# ==================================================================================

ONE, THREE = DESIGNS[0][2], DESIGNS[1][2]
TWO = "#eb6834"
POLICY = "#eb6834"
RULE_COLORS = {"one": ONE, "choice": "#6fbf9b", "coin": "#3d9f75", "circuit": "#1a7d53", "phase-aware": "#0a5536"}
RULE_MARKERS = {"one": "o", "choice": "v", "coin": "D", "circuit": "s", "phase-aware": "o"}
BANDS = (0, 0.01, 0.1, 1, 5, 10, 25, 100)               # heat-map bands, % of transformers
BAND_COLORS = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")


def mix(p_m, p_l):
    """(rows, 3) mixes (p_S, p_M, p_L) for EV shares p_m and heavy shares p_l (broadcast)."""
    p_m, p_l = np.broadcast_arrays(np.atleast_1d(np.asarray(p_m, float)), np.atleast_1d(np.asarray(p_l, float)))
    return np.stack([1 - p_m - p_l, p_m, p_l], axis=1)


P0 = mix(BASE_EV, BASE_HEAVY)
SHARES = lambda p: dict(zip("SML", (float(v) for v in np.ravel(p))))         # mix row -> {S, M, L}


def calibrate_uptake():
    """The paper's rule: the one-window tariff load at the baseline mix peaks at the mean midday PV peak."""
    peak = np.vstack([phase.solar_season(s) for s in phase.SEASONS]).mean(axis=0).max()            # MW
    kw = tp.V * float(P0[0] @ np.array(tp.CURRENT)) / 1000                                    # per customer
    return round(peak * 1000 / (config.VIC_CUSTOMERS * kw), 2)


phase.UPTAKE = calibrate_uptake()


def act(k, p, limit=None, current=tp.CURRENT, n_phi=tp.N_PHI):
    """(overload = needs action, upgrade) probabilities, one per mix row."""
    over, _, up = tp.steps(k, p, tp.T if limit is None else limit, current, n_phi)
    return over, up


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {OUT / name}.pdf")


def pct_axis(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: f"{100 * v:g}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def heavy_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(HEAVY_LIN[0], HEAVY_LIN[-1])
    ax.set_xticks([0.001, 0.002, 0.003, 0.005, 0.01], ["0.1%", "0.2%", "0.3%", "0.5%", "1%"])
    ax.minorticks_off()
    ax.set_xlabel("Heavy customers (two EV chargers)")


TICKS = (1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def tick_label(v):
    return "all" if v >= 1 else f"1 in {1 / v:,.0f}"


def rare_axis(ax, axis="y", lo=1e-6, ticks=TICKS):
    """Log axis upside down: rarer is higher (or further right), labelled 1 in N transformers."""
    if axis == "y":
        ax.set_yscale("log")
        ax.set_ylim(1.2, lo)
        ax.set_yticks(ticks, [tick_label(t) for t in ticks])
    else:
        ax.set_xscale("log")
        ax.set_xlim(1.2, lo)
        ax.set_xticks(ticks, [tick_label(t) for t in ticks])
    ax.minorticks_off()


def one_in(p):
    """'1 in N' for a probability p, N to two significant figures."""
    p = float(p)
    if p < 1e-6:
        return "fewer than 1 in 1,000,000"
    n = 1 / p
    return f"1 in {round(n) if n < 100 else float(f'{n:.2g}'):,.0f}"


def design_ev_legend(fig, y=1.1, extra=()):
    handles = [Line2D([], [], color=c, lw=1.6, label=n) for _, n, c in DESIGNS]
    handles += [Line2D([], [], color=MUTED, lw=1.2, ls=s, label=f"EV share {100 * e:g}%")
                for e, s in zip(EV_SHARES, EV_STYLES)]
    fig.legend(handles=handles + list(extra), loc="upper center", ncol=5, bbox_to_anchor=(0.5, y), fontsize=6.5)


def masked(y, floor=FLOOR):
    return np.where(np.asarray(y) > floor, y, np.nan)


# ---------------------------------------------------------------- figures
def fig_steps():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    for ax, col, title in zip(axes, (0, 1), ("Transformers needing action", "Transformers needing an upgrade")):
        for k, _, color in DESIGNS:
            for ev, ls in zip(EV_SHARES, EV_STYLES):
                ax.plot(HEAVY_LIN, masked(act(k, mix(ev, HEAVY_LIN))[col]), color=color, ls=ls,
                        lw=1.6 if ev == BASE_EV else 1.1)
            ax.plot(BASE_HEAVY, act(k, P0)[col][0], "o", ms=4.5, color=color, mec="white", mew=0.8, zorder=5)
        ax.set_title(title)
        heavy_axis(ax)
        rare_axis(ax)
        style(ax)
    axes[0].set_ylabel("How often (rarer is higher)")
    design_ev_legend(fig)
    fig.subplots_adjust(wspace=0.1)
    save(fig, "fig_rare_steps")


def fig_factor():
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for ev, ls in zip(EV_SHARES, EV_STYLES):
        p = mix(ev, HEAVY_LIN)
        ax.plot(HEAVY_LIN, act(1, p)[0] / act(3, p)[0], color=INK, ls=ls, lw=1.4, label=f"EV share {100 * ev:g}%")
    ax.axhline(10, color=MUTED, lw=0.8, ls=":")
    ax.plot(BASE_HEAVY, act(1, P0)[0][0] / act(3, P0)[0][0], "o", ms=4.5, color=THREE, mec="white", zorder=5)
    heavy_axis(ax)
    ax.set_yscale("log")
    ax.set_ylim(1, 2000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.set_ylabel("Fewer transformers needing action")
    ax.set_title("One window against three: ratio of transformers needing action")
    ax.legend(loc="upper right")
    style(ax)
    save(fig, "fig_rare_factor")


def hosting(curve, grid):
    """Largest grid value with curve <= RISK (interpolated); curve increasing."""
    above = np.flatnonzero(curve > RISK)
    if not len(above):
        return grid[-1]
    i = above[0]
    if i == 0:
        return grid[0]
    return grid[i - 1] + (RISK - curve[i - 1]) / (curve[i] - curve[i - 1]) * (grid[i] - grid[i - 1])


def fig_growth():
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    host = {}
    for k, name, color in DESIGNS:
        over, up = act(k, mix(EV_LIN, BASE_HEAVY))
        ax.plot(100 * EV_LIN, masked(over), color=color, lw=1.6, label=f"{name}: action")
        ax.plot(100 * EV_LIN, masked(up), color=color, lw=1.1, ls=NO_PV, label=f"{name}: upgrade")
        host[k] = hosting(act(k, mix(EV_HOST, BASE_HEAVY))[0], EV_HOST)
    ax.axhline(RISK, color=MUTED, lw=0.8, ls=":")
    ax.annotate(f"{one_in(RISK)} transformers", (20, RISK), xytext=(-2, 3), textcoords="offset points", ha="right",
                fontsize=6.5, color=MUTED)
    ax.axvline(100 * BASE_EV, color=MUTED, lw=0.8, ls=":")
    ax.annotate("today", (100 * BASE_EV, 0.02), xycoords=("data", "axes fraction"), xytext=(2, 0),
                textcoords="offset points", fontsize=6.5, color=MUTED)
    ax.set_xlim(0, 20)
    rare_axis(ax)
    ax.set_xlabel(f"Customers with an EV charger (%; heavy {100 * BASE_HEAVY:g}%)")
    ax.set_ylabel("How often (rarer is higher)")
    ax.set_title("As EV charging grows")
    ax.legend(loc="upper right", fontsize=6.5)
    style(ax)
    save(fig, "fig_rare_growth")
    return host


def fig_capacity():
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    curves = {k: np.array([act(k, P0, tp.N_PHI * I_S + h)[0][0] for h in HEADS]) for k, _, _ in DESIGNS}
    for k, name, color in DESIGNS:
        ax.plot(HEADS, masked(curves[k]), color=color, label=name, drawstyle="steps-post")
    target = curves[3][HEADS == SPARE][0]
    match = int(HEADS[np.argmax(curves[1] <= target)])
    ax.axvline(SPARE, color=MUTED, lw=0.8, ls=":")
    ax.annotate("assumed", (SPARE, 0.03), xycoords=("data", "axes fraction"), xytext=(2, 0),
                textcoords="offset points", fontsize=6.5, color=MUTED)
    ax.plot([SPARE, match], [target, target], color=MUTED, lw=0.8, ls=NO_PV)
    ax.annotate(f"one window needs {match} A", ((SPARE + match) / 2, target), xytext=(0, 3),
                textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.set_xlim(0, HEADS[-1])
    rare_axis(ax)
    ax.set_xlabel("Spare capacity per phase (A)")
    ax.set_ylabel("Transformers needing action (rarer is higher)")
    ax.set_title("Against the spare capacity (baseline mix)")
    ax.legend(loc="upper right")
    style(ax)
    save(fig, "fig_rare_capacity")
    return match


def sensitivity():
    return {k: np.array([[act(k, P0, n * I_S + h, n_phi=n)[0][0] for h in GRID_H] for n in GRID_N])
            for k, _, _ in DESIGNS}


def cell(p):
    """N of '1 in N' for a heat-map cell: 21, 350, 1.7k, 120k, or >1M."""
    if p < 1e-6:
        return ">1M"
    n = 1 / p
    return f"{n:.0f}" if n < 1000 else f"{n / 1000:.1f}k" if n < 10_000 else f"{n / 1000:.0f}k"


def fig_sensitivity(grid):
    cmap, norm = ListedColormap(BAND_COLORS), BoundaryNorm(BANDS, len(BAND_COLORS))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    for ax, (k, name, _) in zip(axes, DESIGNS):
        v = 100 * grid[k]
        ax.imshow(v, origin="lower", aspect="auto", cmap=cmap, norm=norm)
        for i in range(len(GRID_N)):
            for j in range(len(GRID_H)):
                ax.text(j, i, cell(grid[k][i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if v[i, j] >= 5 else INK)
        i, j = GRID_N.index(N_PHI), GRID_H.index(SPARE)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2))
        ax.set_xticks(range(len(GRID_H)), GRID_H)
        ax.set_yticks(range(len(GRID_N)), GRID_N)
        ax.set_xlabel("Spare capacity per phase (A)")
        ax.set_title(f"{name.capitalize()}: 1 in N")
        ax.tick_params(length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Customers per phase")
    fig.suptitle("Transformers needing action, baseline mix (darker = more often)", fontsize=8, fontweight="bold",
                 y=1.02)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig_rare_sensitivity")


def behaviour():
    """{(k, ev): (len(QS),) P(needs action)} with 2025 PV, heavy share at the baseline."""
    return {(k, ev): np.array([sim.behaviour_steps(k, q, mix(ev, BASE_HEAVY)[0], samples=SAMPLES_Q)[0] for q in QS])
            for k, _, _ in DESIGNS for ev in EV_SHARES}


def fig_behaviour(res):
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    resolution = 20 / SAMPLES_Q                         # below 20 Monte Carlo hits: not shown
    for k, _, color in DESIGNS:
        for ev, ls in zip(EV_SHARES, EV_STYLES):
            ax.plot(QS, masked(res[(k, ev)], resolution), color=color, ls=ls, marker="o", ms=2.5,
                    lw=1.6 if ev == BASE_EV else 1.1)
    ax.axhline(resolution, color=MUTED, lw=0.6, ls=":")
    ax.annotate("Monte Carlo resolution", (0.1, resolution), xytext=(0, 2), textcoords="offset points",
                fontsize=6, color=MUTED)
    ax.axvline(1.0, color=MUTED, lw=0.8, ls=":")
    rare_axis(ax)
    ax.set_xlim(0.08, 1.02)
    ax.set_xlabel("Share of days a flexible customer uses its load, $q$")
    ax.set_ylabel("Transformers needing action (rarer is higher)")
    ax.set_title(f"Daily behaviour, 2025 PV (heavy {100 * BASE_HEAVY:g}%)")
    handles = [Line2D([], [], color=c, lw=1.6, label=n) for _, n, c in DESIGNS]
    handles += [Line2D([], [], color=MUTED, lw=1.2, ls=s, label=f"EV {100 * e:g}%") for e, s in zip(EV_SHARES, EV_STYLES)]
    ax.legend(handles=handles, loc="lower left", fontsize=6.5)
    style(ax)
    save(fig, "fig_rare_behaviour")


def fig_pv():
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    p = mix(BASE_EV, HEAVY_LIN)
    for k, name, color in DESIGNS:
        ax.plot(HEAVY_LIN, masked(act(k, p, tp.effective_limit(k))[0]), color=color, lw=2.6 if k == 3 else 1.6,
                label=f"{name}, 2025 PV")
        ax.plot(HEAVY_LIN, masked(act(k, p)[0]), color=INK if k == 3 else color, lw=0.9, ls=NO_PV,
                label=f"{name}, no PV (cloudy day)" + (": the same" if k == 3 else ""))
    heavy_axis(ax)
    rare_axis(ax)
    ax.set_ylabel("Transformers needing action (rarer is higher)")
    ax.set_title(f"With 2025 rooftop PV (EV share {100 * BASE_EV:g}%)")
    ax.legend(loc="upper right", fontsize=6.5)
    style(ax)
    save(fig, "fig_rare_pv")


def fig_cloudy():
    fig, (dur_ax, tol_ax) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for k, name, color in DESIGNS:
        dur_ax.plot(np.arange(1, 366), 100 * np.sort(tp.window_pv(k)), color=color, label=name)
    need = 100 * EV / tp.I_PV
    dur_ax.axhline(need, color=MUTED, lw=0.8, ls=NO_PV)
    dur_ax.annotate(f"one EV charger ({EV} A)", (362, need), xytext=(0, 3), textcoords="offset points", ha="right",
                    fontsize=6.5, color=MUTED)
    dur_ax.axvline(tp.TOLERATED_DAYS + 1, color=MUTED, lw=0.8, ls=":")
    dur_ax.set_xlim(1, 365)
    dur_ax.set_ylim(0, 105)
    dur_ax.set_xlabel("Days of 2025, cloudiest first")
    dur_ax.set_ylabel("Lowest PV in the peak windows (% of max)")
    dur_ax.set_title("Window PV against day (sorted)")
    dur_ax.legend(loc="upper left", bbox_to_anchor=(0.05, 0.95))
    days = np.arange(365)
    tol = {}
    for k, name, color in DESIGNS:
        tol[k] = np.array([act(k, P0, tp.effective_limit(k, d))[0][0] for d in days])
        tol_ax.plot(days, masked(tol[k], 1e-6), color=color, label=name, drawstyle="steps-post")
        tol_ax.axhline(act(k, P0)[0][0], color=color, lw=0.9, ls=NO_PV)
    tol_ax.axvline(tp.TOLERATED_DAYS, color=MUTED, lw=0.8, ls=":")
    rare_axis(tol_ax)
    tol_ax.set_xlim(0, 364)
    tol_ax.set_xlabel("Overload days tolerated per year")
    tol_ax.set_ylabel("Needing action (rarer is higher)")
    tol_ax.set_title("Against tolerated days (baseline mix)")
    handles, _ = tol_ax.get_legend_handles_labels()
    tol_ax.legend(handles=handles + [Line2D([], [], color=MUTED, lw=0.9, ls=NO_PV, label="no PV (cloudy day)")],
                  loc="upper right", fontsize=6.5)
    for ax in (dur_ax, tol_ax):
        style(ax)
    fig.subplots_adjust(wspace=0.55)
    save(fig, "fig_rare_cloudy")
    return tol


def rules():
    return {rule: np.array([sim.needs_action(rule, mix(BASE_EV, h)[0], SAMPLES) for h in HEAVY_MC]) for rule, _ in RULES}


def fig_rules(mc):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    exact = {"one": act(1, mix(BASE_EV, HEAVY_LIN))[0], "phase-aware": act(3, mix(BASE_EV, HEAVY_LIN))[0]}
    for rule, name in RULES:
        color = RULE_COLORS[rule]
        if rule in exact:
            ax.plot(HEAVY_LIN, masked(exact[rule]), color=color, lw=1.4)
        else:
            ax.plot(HEAVY_MC, masked(mc[rule]), color=color, lw=1.0)
        ax.plot(HEAVY_MC, masked(mc[rule]), RULE_MARKERS[rule], ms=4, color=color,
                mec=INK if rule != "one" else "white", mew=0.4, label=name)
    heavy_axis(ax)
    rare_axis(ax)
    ax.set_ylabel("Transformers needing action (rarer is higher)")
    ax.set_title(f"Window-assignment rules (EV share {100 * BASE_EV:g}%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6.5,
              title=f"lines: exact; markers: Monte Carlo ({SAMPLES:,})", title_fontsize=6.5)
    style(ax)
    save(fig, "fig_rare_rules")


def soak_year(k, p):
    return phase.pct(phase.combine(phase.year_designs(k), SHARES(p), "lowest overload")[1])


def soak_seasons(k, p):
    designs = phase.year_designs(k)
    return {s: phase.pct(phase.evaluate(designs[s], s, SHARES(p), "lowest overload")[1], s) for s in phase.SEASONS}


def kept_share(p):
    """Share of customers the DNSP leaves in today's window (three windows, the paper's allocation)."""
    _, w, alloc, _ = phase.year_allocation(3, tuple(sorted(SHARES(p).items())), "lowest overload", phase.UPTAKE,
                                        tp.N_PHI, tp.T)
    return 1 - float(sum(w[key] * (a[0] + a[-1] + b[0] + b[-1]) for key, (a, b) in alloc.items())) / tp.N_PHI


def fig_soak():
    groups = list(phase.SEASONS) + ["Year"]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    width, x = 0.36, np.arange(len(groups))
    out = {}
    for j, (k, name, color) in enumerate(DESIGNS):
        seasons, year = soak_seasons(k, P0), soak_year(k, P0)
        out[k] = (year, seasons)
        bars = ax.bar(x + (j - 0.5) * width, [seasons[s] for s in phase.SEASONS] + [year], width * 0.92, color=color,
                      label=name)
        ax.bar_label(bars, fmt="%.0f", fontsize=6.5, padding=2, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Soak (% of rooftop PV, 08–16)")
    ax.set_title(f"Solar soak against season (2025 rooftop PV, uptake {100 * phase.UPTAKE:.0f}%)")
    style(ax, grid="y")
    ax.legend(loc="upper left")
    save(fig, "fig_rare_soak")
    return out


def benefits():
    soak = {k: np.array([soak_year(k, mix(ev, BASE_HEAVY)[0]) for ev in EV_SOAK]) for k in (1, 2, 3)}
    kept = np.array([kept_share(mix(ev, BASE_HEAVY)[0]) for ev in EV_SOAK])
    return soak, kept


def fig_benefits(soak, kept):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for k, name, color, ls, lw in ((1, "one window", ONE, "-", 1.6), (3, "three windows", THREE, "-", 3.2),
                                   (2, "two windows", TWO, (0, (3, 2)), 1.2)):
        ax.plot(100 * EV_SOAK, soak[k], color=color, ls=ls, lw=lw, label=name)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Customers with an EV charger (%)")
    ax.set_ylabel("Soak (% of rooftop PV, 08–16)")
    ax.set_title("Solar soak")
    ax.legend(loc="lower right")
    style(ax)
    for y, name, color in ((np.ones_like(kept), "one window", ONE), (np.zeros_like(kept), "two windows", TWO),
                           (kept, "three windows", THREE)):
        bx.plot(100 * EV_SOAK, 100 * y, color=color, marker="o", ms=2.5, label=name, clip_on=False)
    bx.set_xlim(0, 20)
    bx.set_ylim(0, 102)
    bx.set_xlabel("Customers with an EV charger (%)")
    bx.set_ylabel("Customers keeping today's window (%)")
    bx.set_title("Customers whose free hours do not change")
    bx.legend(loc="center right")
    style(bx)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "fig_rare_benefits")


def policies():
    """Baseline mix, 2025 PV, act on > 10 days: points for one and three windows, and the curves of a cap on free
    power (kW) and of one window cancelled on the D cloudiest days: (setting, needs action, soak %)."""
    limit1, p = tp.effective_limit(1), P0
    points = {"one": (act(1, p, limit1)[0][0], tp.soak_one_window(p)),
              "three": (act(3, p, tp.effective_limit(3))[0][0], soak_year(3, p))}
    cap = np.array([(act(1, p, limit1, tp.capped(c * 1000 / tp.V))[0][0], tp.soak_one_window(p, c * 1000 / tp.V))
                    for c in CAP_CURVE])
    days = np.array([(act(1, p, tp.effective_limit(1, tp.TOLERATED_DAYS + d))[0][0],
                      tp.soak_one_window(p, cancelled=d)) for d in DAY_CURVE])
    return points, {"cap": (CAP_CURVE, *cap.T), "days": (DAY_CURVE, *days.T)}


def fig_policies(points, curves):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    panels = (("cap", "Cap on free power", {11.3: "", 14.0: ""}, lambda v: f"{v:g} kW"),
              ("days", "Free on all but $D$ days the DNSP chooses", {20: "", 50: "", 100: "", 200: ""},
               lambda v: f"$D$ = {v:g}"))
    for ax, (key, title, marks, text) in zip(axes, panels):
        par, need, soak = curves[key]
        ax.plot(masked(need, 1e-6), soak, color=POLICY, lw=1.4)
        for v in marks:
            i = int(np.argmin(abs(par - v)))
            if need[i] > 1e-6:
                ax.plot(need[i], soak[i], "o", ms=3.5, color=POLICY, mec="white", mew=0.8, zorder=4)
                ax.annotate(text(v), (need[i], soak[i]), xytext=(-4, -9), textcoords="offset points", ha="right",
                            fontsize=6.5, color=INK)
        for name, (k, label, color) in zip(("one", "three"), DESIGNS):
            ax.plot(points[name][0], points[name][1], "o", ms=6, color=color, mec="white", mew=1.0, zorder=5)
            ax.annotate(label, points[name], xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7,
                        color=INK)
        rare_axis(ax, "x", ticks=(1e-1, 1e-3, 1e-5))
        ax.set_title(title)
        style(ax)
    fig.supxlabel("Transformers needing action, 2025 PV (rarer to the right; best is top right)", fontsize=8,
                  y=-0.03)
    axes[0].set_ylabel("Soak (% of rooftop PV, 08–16)")
    axes[0].set_ylim(0, 80)
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=c, mec="white", label=n) for _, n, c in DESIGNS]
    handles.append(Line2D([], [], color=POLICY, lw=1.4, label="alternative policy, traced over its setting"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig_rare_policies")


def windows():
    """{bins: EV share hosted at RISK of needing action (heavy share at the baseline)}."""
    return {b: hosting(sim.steps_bins(b, mix(EV_HOST, BASE_HEAVY))[0], EV_HOST) for b in (1, 2, 3, 4)}


def fig_windows(host):
    names = {1: "1 window\n3 h (today)", 2: "2 non-overlapping\n3 h (proposal)", 3: "3 non-overlapping\n2 h 40 min",
             4: "4 non-overlapping\n2 h"}
    colors = {1: ONE, 2: THREE, 3: MUTED, 4: "#898781"}
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    x = np.arange(4)
    bars = ax.bar(x, [100 * host[b] for b in (1, 2, 3, 4)], 0.55, color=[colors[b] for b in (1, 2, 3, 4)])
    ax.bar_label(bars, fmt="%.0f%%", fontsize=7, padding=2, color=INK)
    ax.set_xticks(x, [names[b] for b in (1, 2, 3, 4)], fontsize=6.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Customers with an EV charger (%)")
    ax.set_title(f"EV share hosted with {100 * RISK:g}% of transformers needing action")
    style(ax, grid="y")
    save(fig, "fig_rare_windows")


# ---------------------------------------------------------------- numbers
def pct(v):
    v = 100 * float(v)
    return "0" if v == 0 else f"{v:.1f}" if v >= 1 else f"{v:.2g}" if v >= 1e-3 else "below 0.001"


def numbers(host, match, grid, beh, mc, soaks, soak, kept, points, curves, tol, win):
    p = P0
    one, three = act(1, p), act(3, p)
    one_pv, three_pv = act(1, p, tp.effective_limit(1)), act(3, p, tp.effective_limit(3))
    factors = np.array([act(1, mix(ev, HEAVY_LIN))[0] / act(3, mix(ev, HEAVY_LIN))[0] for ev in EV_SHARES])
    q5 = int(np.argmin(abs(QS - 0.5)))
    j = HEAVY_MC.index(BASE_HEAVY)
    reach = np.flatnonzero(tol[1] <= three_pv[0][0])                           # tolerated days: one = three
    days_one = f"{int(reach[0]) - tp.TOLERATED_DAYS}" if len(reach) else f"more than {364 - tp.TOLERATED_DAYS}"
    ten = EV_SOAK.tolist().index(0.1)
    m = {"RNPhi": N_PHI, "RNCirc": 3 * N_PHI, "RSpare": SPARE, "REV": EV, "RHeavy": HEAVY,
         "RBaseEV": f"{100 * BASE_EV:g}", "RBaseHeavy": f"{100 * BASE_HEAVY:g}", "RIPV": f"{tp.I_PV:.0f}",
         "RUptake": f"{100 * phase.UPTAKE:.0f}", "RLimit": f"{tp.T:,}",
         "RActOne": pct(one[0][0]), "RUpOne": pct(one[1][0]), "RActThree": pct(three[0][0]),
         "RUpThree": pct(three[1][0]), "RFactor": f"{one[0][0] / three[0][0]:.0f}",
         "RFactorMin": f"{factors.min():.0f}", "RFactorMax": f"{factors.max():.0f}",
         "RActOnePV": pct(one_pv[0][0]), "RActThreePV": pct(three_pv[0][0]),
         "RFactorPV": f"{one_pv[0][0] / three_pv[0][0]:.0f}",
         "RPVOne": f"{tp.effective_limit(1) - tp.T:.0f}", "RPVThree": f"{tp.effective_limit(3) - tp.T:.0f}",
         "RPhaseValue": f"{mc['circuit'][j] / three[0][0]:.0f}", "RSamplesQ": f"{SAMPLES_Q:,}",
         "RSamples": f"{SAMPLES:,}",
         "RUpOnePV": pct(one_pv[1][0]), "RUpThreePV": pct(three_pv[1][0]),
         "RLimitOne": f"{tp.effective_limit(1):.0f}", "RLimitThree": f"{tp.effective_limit(3):.0f}",
         "RHostOne": f"{100 * host[1]:.1f}", "RHostThree": f"{100 * host[3]:.1f}",
         "RHostFactor": f"{host[3] / host[1]:.1f}", "RMatch": match,
         "RActOneTen": pct(act(1, mix(0.10, BASE_HEAVY))[0][0]), "RActThreeTen": pct(act(3, mix(0.10, BASE_HEAVY))[0][0]),
         "RUpOneTen": pct(act(1, mix(0.10, BASE_HEAVY))[1][0]), "RUpThreeTen": pct(act(3, mix(0.10, BASE_HEAVY))[1][0]),
         "RQOne": pct(beh[(1, BASE_EV)][q5]), "RQThree": pct(beh[(3, BASE_EV)][q5]),
         "RQOneTen": pct(beh[(1, 0.10)][q5]), "RQThreeTen": pct(beh[(3, 0.10)][q5]),
         "RRuleOne": pct(mc["one"][j]), "RRuleChoice": pct(mc["choice"][j]), "RRuleCoin": pct(mc["coin"][j]),
         "RRuleCircuit": pct(mc["circuit"][j]), "RRulePhase": pct(mc["phase-aware"][j]),
         "RSoakOne": f"{soaks[1][0]:.1f}", "RSoakThree": f"{soaks[3][0]:.1f}",
         "RSoakTwo": f"{soak[2][EV_SOAK.tolist().index(BASE_EV)]:.1f}",
         "RKept": f"{100 * kept[EV_SOAK.tolist().index(BASE_EV)]:.1f}", "RKeptTen": f"{100 * kept[ten]:.0f}",
         "RPolOne": pct(points["one"][0]), "RPolThree": pct(points["three"][0]),
         "RPolSoakOne": f"{points['one'][1]:.1f}", "RPolSoakThree": f"{points['three'][1]:.1f}",
         "RDaysMatch": days_one,
         "RWinOne": f"{100 * win[1]:.0f}", "RWinTwo": f"{100 * win[2]:.0f}", "RWinThree": f"{100 * win[3]:.0f}",
         "RWinFour": f"{100 * win[4]:.0f}"}
    cap_par, cap_need, cap_soak = curves["cap"]
    safe = cap_par[cap_need <= points["three"][0]]                              # caps as safe as three windows
    m["RCapSafe"] = f"{safe.max():.1f}" if len(safe) else "none"
    m["RCapSoak"] = f"{cap_soak[cap_par == safe.max()][0]:.1f}" if len(safe) else "--"
    OUT.mkdir(parents=True, exist_ok=True)
    ten_ev = act(1, mix(0.10, BASE_HEAVY)), act(3, mix(0.10, BASE_HEAVY))
    m.update({"RActOneN": one_in(one[0][0]), "RActThreeN": one_in(three[0][0]), "RUpOneN": one_in(one[1][0]),
              "RUpThreeN": one_in(three[1][0]), "RActOnePVN": one_in(one_pv[0][0]),
              "RActThreePVN": one_in(three_pv[0][0]), "RActOneTenN": one_in(ten_ev[0][0][0]),
              "RActThreeTenN": one_in(ten_ev[1][0][0]), "RRuleOneN": one_in(mc["one"][j]),
              "RRuleChoiceN": one_in(mc["choice"][j]), "RRuleCoinN": one_in(mc["coin"][j]),
              "RRuleCircuitN": one_in(mc["circuit"][j]), "RRisk": one_in(RISK)})
    with open(OUT / "numbers.json", "w", encoding="utf-8") as f:
        json.dump({"macros": m, "sensitivity": {k: v.tolist() for k, v in grid.items()},
                   "rules": {k: v.tolist() for k, v in mc.items()}, "heavy_mc": list(HEAVY_MC),
                   "behaviour": {f"{k}_{ev}": v.tolist() for (k, ev), v in beh.items()}, "q": QS.tolist()},
                  f, indent=1, default=float)
    with open(OUT / "numbers.tex", "w", encoding="utf-8") as f:
        f.write("% Written by figures/rare.py; do not edit.\n")
        f.writelines(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in m.items())
    return m


def main():
    if tp.check() or sim.check():
        sys.exit("a check of the model failed")
    print(f"uptake {phase.UPTAKE:.2f}, limit {tp.T} A, spare {tp.HEAD} A, local PV {tp.I_PV:.0f} A per phase")
    fig_steps()
    fig_factor()
    host = fig_growth()
    match = fig_capacity()
    grid = sensitivity()
    fig_sensitivity(grid)
    beh = behaviour()
    fig_behaviour(beh)
    fig_pv()
    tol = fig_cloudy()
    mc = rules()
    fig_rules(mc)
    soaks = fig_soak()
    soak, kept = benefits()
    fig_benefits(soak, kept)
    points, curves = policies()
    fig_policies(points, curves)
    win = windows()
    fig_windows(win)
    for key, value in numbers(host, match, grid, beh, mc, soaks, soak, kept, points, curves, tol, win).items():
        print(f"  \\{key:<14} {value}")


if __name__ == "__main__":
    main()
