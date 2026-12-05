"""Draft figures and numbers for doc/draft/draft_paper.tex, from the three-phase model with small, moderate and large
customers (model/three_phase.py; plain description: doc/draft/implementation.pdf). Section 4 (cost and utilisation) is
not made here.

  tab_strategies.tex     Sec. 3    phase change and upgrade at the baseline: allocation x phase assignment
  fig_alloc_large        Sec. 3.1  phase change / upgrade against the large share 0.1-2% (moderate 15%), log scale
  fig_alloc_large_sizes  Sec. 3.1  phase change and upgrade size against the large share (log scale)
  fig_alloc_moderate     Sec. 3.1  phase change / upgrade against the moderate share 0-99% (large 1%)
  fig_alloc_moderate_sizes  Sec. 3.1  upgrade size against the moderate share
  fig_alloc_surface      Sec. 3.1  phase change and upgrade over the large share 0-5% and the moderate share 0-30% (3-D)
  fig_assignment         Sec. 3.2  equal customer number against equal load, against the large share (log scale)
  (each figure: one window, three windows moving large customers only, three windows optimal; fig_steps and
   fig_upgrade_size in doc/draft/figures/ are earlier figures kept for the IEEE figure book)
  fig_policies           Sec. 5  soak against transformer upgrades: a cap on free power, free on all but D days
  fig_soak               Sec. 6  soak by season, one and three windows (2025 rooftop PV)
  fig_pv_infrastructure  Sec. 6  phase change and upgrade with 2025 PV (act on any overloaded day) and without
  fig_cloudy_days        Sec. 6  window PV on each day of 2025, and upgrades against the overload days tolerated
  numbers.json, numbers.tex      every number the draft quotes (LaTeX macros), so none is typed by hand

The run stops if a brute-force check of the model fails (three_phase.check). Writes doc/draft/figures/.
Run from the repo root:  python -m figures.draft
"""
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import contourpy
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from matplotlib import patheffects
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from model import config, data, phase
from model import three_phase as tp

# ================================================================ INPUTS
RHO_LIN = np.linspace(0, 0.5, 201)                      # share of moderate + large customers (IEEE figure book axes)
P_M_LIN = np.linspace(0, 0.5, 201)                      # Sec. 6: moderate share swept, large at the baseline
P_M_ALLOC = tp.P_M_BASE                                 # Sec. 3: moderate share when the large share is swept
P_L_LINES = np.round(np.arange(0.001, 0.02001, 0.001), 3)   # Sec. 3.1 lines (log): large share 0.1-2% in 0.1% steps
P_L_BARS = (0.005, 0.01, 0.015, 0.02)                   # Sec. 3.1 bars (log): large shares
P_L_WHOLE = tp.P_L_BASE                                 # Sec. 3: large share when the moderate share is swept
P_M_WHOLE = np.round(np.arange(0, 0.99001, 0.01), 2)    # Sec. 3.1: moderate share 0-99%
P_M_WHOLE_BARS = (0.15, 0.30, 0.50, 0.70, 0.90)         # Sec. 3.1: moderate shares of the upgrade-size bars
P_L_SURF = np.round(np.arange(0, 0.05001, 0.005), 3)    # Sec. 3.1 surfaces: large share 0-5% in steps of 0.5%
P_M_3D = np.round(np.arange(0, 0.30001, 0.01), 2)       # Sec. 3.1 surfaces: moderate share 0-30%
P_L_CROSS = np.linspace(0, 0.05, 51)                    # Sec. 3.1 surfaces: large shares of the overtake line
P_M_CROSS = np.linspace(0, 0.30, 301)                   # Sec. 3.1 surfaces: moderate shares searched for it
P_L_ASSIGN = np.round(np.arange(0.001, 0.05001, 0.001), 3)  # Sec. 3.2: large share 0.1-5%
P_M_ASSIGN = (tp.P_M_BASE, 0.0)                         # Sec. 3.2 rows: moderate at the baseline, and none
FLOOR = 1e-8                                            # log scales: rarest probability drawn
SIZES = (1, 2, 3, 4)                                    # room per phase, x today's (last: or more)
CAP_KW = tp.T / tp.N_PHI * tp.V / 1000                  # Sec. 5: free-power cap, kW per customer: the largest that
                                                        # cannot overload a phase (25 A x 240 V = 6 kW)
CANCELLED = 20                                          # Sec. 5: days a year the DNSP cancels the free window
CAP_CURVE = np.r_[4.8, np.arange(5, 24.01, 0.1)]        # caps traced in fig_policies, kW (24 kW = no cap)
CAP_MARKS = {4.8: (14, 24), 6.0: (14, 30), 8.0: (14, 46), 9.6: (46, 30)}   # caps labelled, kW: label (x %, soak %)
DAY_CURVE = np.arange(0, 301)                           # cancelled days traced in fig_policies
DAY_MARKS = {20: (56, 31), 50: (24, 29), 100: (14, 26), 200: (8, 18), 300: (6, 6)}   # cancelled days: label xy
OUT = config.ROOT / "doc" / "draft" / "figures"
# ==================================================================================

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e6e3"
DESIGNS = ((1, "one window", "#2a78d6"), (3, "three windows", "#1baf7a"))   # (windows, label, colour)
PHASE, UPGRADE = "#1baf7a", "#eb6834"                   # solved by phase change; requires transformer upgrade
POLICY = "#eb6834"                                      # the alternative policy traced in fig_policies
SIZE_COLORS = {1: "#e6e6e3", 2: "#86b6ef", 3: "#2a78d6", 4: "#104281"}       # no upgrade grey, then blue ramp
LOAD_UPGRADE = "#7a2a0c"                                 # upgrade with equal-load phase assignment (dark orange)
OVERTAKE = "#d1001f"                                     # line where an upgrade overtakes a phase change
NO_PV = (0, (4, 2))                                     # dashes: no PV (cloudy day)

plt.rcdefaults()
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6, "lines.linewidth": 1.6,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "grid.color": GRID, "grid.linewidth": 0.5, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def style(ax, grid="both"):
    ax.grid(True, axis=grid)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", va="center", fontsize=7, color=INK)
    ax.plot([x], [y], "o", ms=3.5, color=color, mec="white", mew=0.8, clip_on=False)


def rho_axis(ax):
    """x axis in % of moderate + large customers, with the baseline marked."""
    ax.axvline(100 * tp.RHO, color=MUTED, lw=0.8, ls=":")
    ax.annotate("baseline", (100 * tp.RHO, 0.55), xycoords=("data", "axes fraction"), xytext=(2, 0),
                textcoords="offset points", ha="left", va="center", rotation=90, fontsize=6.5, color=MUTED)
    ax.set_xlim(0, 100 * RHO_LIN[-1])
    ax.set_xlabel("Moderate and large customers $\\rho$ (%)")


def mark_baseline(ax, x, left=False):
    """Dotted vertical line at the baseline x (axis units), labelled on its right (on its left if left)."""
    ax.axvline(x, color=MUTED, lw=0.8, ls=":")
    ax.annotate("baseline", (x, 0.55), xycoords=("data", "axes fraction"), xytext=(-2 if left else 2, 0),
                textcoords="offset points", ha="right" if left else "left", va="center", rotation=90, fontsize=6.5,
                color=MUTED)


def cat_labels(cats, baseline):
    """Category tick labels in %, the baseline one marked."""
    return [f"{100 * c:g}%" + ("\n(baseline)" if baseline is not None and np.isclose(c, baseline) else "") for c in cats]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {OUT / name}.pdf")


# ---------------------------------------------------------------- Sec. 3
ONE = (1, "optimal", "One window", "one")               # (windows, allocation rule, title, short label)
OPTIMAL = (3, "optimal", "Three windows, optimal", "opt.")
LARGE = (3, "large", "Three windows, large only", "large")
SIZE_NAMES = {1: "no upgrade", **{s: f"{s}× room" for s in SIZES[1:-1]}, SIZES[-1]: f"≥{SIZES[-1]}× room"}


ALLOCATIONS = (ONE, LARGE, OPTIMAL)


def two_mix(p_m, p_l):
    """(rows, 3) mixes for moderate shares p_m and large shares p_l (broadcast), small customers taking the rest."""
    p_m, p_l = np.broadcast_arrays(np.atleast_1d(np.asarray(p_m, float)), np.atleast_1d(np.asarray(p_l, float)))
    return np.stack([1 - p_m - p_l, p_m, p_l], axis=1)


def steps_figure(name, x, p, designs, xlabel, xticks=None, marker=None, baseline=None, log=False):
    """Phase change and transformer upgrade against x (%), one panel per design; baseline: x of the baseline mix; log:
    probability on a log scale (as 1 in X transformers, down to FLOOR)."""
    fig, axes = plt.subplots(1, len(designs), figsize=(6.4, 2.8), sharey=True)
    for ax, (k, rule, title, _) in zip(axes, designs):
        _, pc, up = tp.steps(k, p, rule=rule)
        ax.plot(x, pc, color=PHASE, marker=marker, ms=3, label="solved by phase change")
        ax.plot(x, up, color=UPGRADE, marker=marker, ms=3, label="requires transformer upgrade")
        ax.set_title(title)
        ax.set_xlim(x[0], x[-1])
        if xticks is not None:
            ax.set_xticks(xticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        if log:
            ax.set_yscale("log")
            ax.set_ylim(FLOOR, 2)
            ax.set_yticks([10.0 ** e for e in range(int(round(np.log10(FLOOR))), 1)])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(one_in))
        else:
            ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlabel)
        if baseline is not None:
            mark_baseline(ax, baseline, left=np.isclose(baseline, x[-1]))
        style(ax)
    axes[0].set_ylabel("Probability (transformers)" if log else "Probability (one transformer)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.15)
    save(fig, name)


def sizes_log_figure(name, cats, p, designs, xlabel, baseline=None, phase_change=False, pv=False):
    """Probability of each upgrade size (log scale, as 1 in X transformers) for each category, one group of bars per
    design, with the probability of a phase change first if phase_change. Bars of 1% or more carry their value; values
    rarer than FLOOR are not drawn."""
    values = {d: tp.upgrade_size(d[0], p, SIZES, rule=d[1], limit=pv_limit(d[0], pv)) for d in designs}
    if phase_change:
        for d in designs:
            values[d]["pc"] = tp.steps(d[0], p, pv_limit(d[0], pv), rule=d[1])[1]
    series = ([("pc", "phase change", PHASE)] if phase_change else []) + [
        (s, SIZE_NAMES[s], SIZE_COLORS[s]) for s in SIZES[1:] if any(values[d][s].max() > FLOOR for d in designs)]
    crowded = len(cats) * len(designs) * len(series) > 30          # many thin bars: vertical values
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    group, x = min(0.45 if crowded else 0.40, 0.9 / len(designs) - 0.03), np.arange(len(cats))
    width = group / len(series)
    for j, d in enumerate(designs):
        centre = x + (j - (len(designs) - 1) / 2) * (group + 0.03)
        for i, (key, label, color) in enumerate(series):
            xs, v = centre + (i - (len(series) - 1) / 2) * width, values[d][key]
            ax.bar(xs, np.maximum(v - FLOOR, 0), width * 0.9, bottom=FLOOR, color=color, label=label if j == 0 else None)
            for xi, vi in zip(xs, v):
                if vi >= 0.01:
                    ax.text(xi, vi * 1.15, f"{100 * vi:.0f}%", ha="center", va="bottom", color=INK,
                            fontsize=5.5 if crowded else 6.5, rotation=90 if crowded else 0)
        for xi in centre:
            ax.text(xi, -0.04, d[3], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5,
                    color=MUTED)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR, 30 if crowded else 4)            # room above 1 for the values
    ax.set_yticks([10.0 ** e for e in range(int(round(np.log10(FLOOR))), 1)])   # decades up to 1
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(one_in))
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels(cats, baseline))
    ax.tick_params(axis="x", length=0, pad=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Probability (transformers)")
    ax.set_title("Phase change and upgrade size" if phase_change else "Upgrade size")
    style(ax, grid="y")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, name)


def sizes_stacked_figure(name, cats, p, designs, xlabel, baseline=None):
    """Share of transformers needing each upgrade size (stacked, no upgrade included) for each category, one bar per
    design."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    width, x = 0.26, np.arange(len(cats))
    for j, d in enumerate(designs):
        shares = tp.upgrade_size(d[0], p, SIZES, rule=d[1])
        xs, bottom = x + (j - (len(designs) - 1) / 2) * (width + 0.03), np.zeros(len(cats))
        for s in SIZES:
            ax.bar(xs, shares[s], width, bottom=bottom, color=SIZE_COLORS[s], edgecolor="white", linewidth=1.0,
                   label=SIZE_NAMES[s] if j == 0 else None)
            bottom += shares[s]
        for xi in xs:
            ax.text(xi, -0.04, d[3], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5,
                    color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels(cats, baseline))
    ax.tick_params(axis="x", length=0, pad=14)
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability (one transformer)")
    ax.set_title("Upgrade size")
    style(ax, grid="y")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, name)


def overtake_lines(k, rule, limit=tp.T):
    """[(n, 3) large share, moderate share, probability]: the lines where P(upgrade) = P(phase change) over
    P_L_CROSS x P_M_CROSS with phase limit `limit`, leaving out where both are below 1%."""
    pc, up = (np.array(v) for v in zip(*[tp.steps(k, two_mix(P_M_CROSS, p_l), limit, rule=rule)[1:]
                                         for p_l in P_L_CROSS]))
    diff = np.ma.masked_where(np.maximum(pc, up) < 0.01, up - pc)          # (len(P_L_CROSS), len(P_M_CROSS))
    lines = contourpy.contour_generator(P_M_CROSS, P_L_CROSS, diff).lines(0.0)
    level = RegularGridInterpolator((P_L_CROSS, P_M_CROSS), up)
    return [np.column_stack([xy[:, 1], xy[:, 0], level(xy[:, ::-1])]) for xy in lines if len(xy) > 1]


def overtake_points(line, step=0.01):
    """[(large, moderate, probability)] points of an overtake line to label: where the large share is a multiple of
    `step`, and the ends of the line."""
    picks = []
    for target in np.arange(0, line[:, 0].max() + step / 2, step):
        i = int(np.argmin(abs(line[:, 0] - target)))
        if abs(line[i, 0] - target) < 0.0015:
            picks.append(i)
    for i in (0, len(line) - 1):                        # ends, unless next to a point already picked
        if all(abs(line[i, 0] - line[j, 0]) > 0.004 for j in picks):
            picks.append(i)
    return [tuple(line[i]) for i in sorted(set(picks))]


def surface_figure(name, designs, baseline_p_m, pv=False):
    """Phase change (top) and upgrade (bottom) over the large share (P_L_SURF) and the moderate share (P_M_3D), one
    column per design. Black: the baseline, moderate baseline_p_m; red: where an upgrade overtakes a phase change, with
    points labelled (moderate %, large %)."""
    big_l, big_m = np.meshgrid(P_L_SURF, P_M_3D)
    p = two_mix(big_m.ravel(), big_l.ravel())
    row = int(np.argmin(abs(P_M_3D - baseline_p_m)))
    outline = [patheffects.Stroke(linewidth=3.4, foreground="white"), patheffects.Normal()]
    cols = len(designs)
    fig = plt.figure(figsize=(3.3 * cols, 5.9))
    for col, (k, rule, title, _) in enumerate(designs):
        _, pc, up = tp.steps(k, p, pv_limit(k, pv), rule=rule)
        cross = overtake_lines(k, rule, pv_limit(k, pv))
        for i, (z, outcome, color) in enumerate(((pc, "phase change", PHASE), (up, "upgrade", UPGRADE))):
            ax = fig.add_subplot(2, cols, cols * i + col + 1, projection="3d", computed_zorder=False)
            z = z.reshape(big_m.shape)
            ax.plot_surface(100 * big_l, 100 * big_m, z, color=color, alpha=0.85, edgecolor="white", linewidth=0.3,
                            zorder=1)
            ax.plot(100 * P_L_SURF, np.full(len(P_L_SURF), 100 * P_M_3D[row]), z[row], color=INK, lw=1.6,
                    marker="o", ms=2.5, zorder=5, path_effects=outline)      # drawn over the surface
            for line in cross:
                ax.plot(100 * line[:, 0], 100 * line[:, 1], line[:, 2], color=OVERTAKE, lw=2.0, zorder=6,
                        path_effects=outline)
                if outcome == "upgrade":                        # points on the line, as (moderate %, large %)
                    for p_l, p_m, z_point in overtake_points(line):
                        ax.plot([100 * p_l], [100 * p_m], [z_point], "o", ms=3.2, color=OVERTAKE, mec="white",
                                mew=0.6, zorder=7)
                        ax.text(100 * p_l, 100 * p_m, z_point + 0.07, f"({100 * p_m:.0f}, {100 * p_l:.2g})",
                                fontsize=5.5, color=INK, ha="center", zorder=8)
            ax.set_title(f"{title}\nP({outcome})", fontsize=8)
            ax.set_xlabel("Large $p_L$ (%)", fontsize=7, labelpad=-2)
            ax.set_ylabel("Moderate $p_M$ (%)", fontsize=7, labelpad=-2)
            ax.set_xticks(100 * P_L_SURF[::2])
            ax.set_yticks((0, 10, 20, 30))
            ax.set_zlim(0, 1)
            ax.tick_params(labelsize=6, pad=-2)
            ax.view_init(elev=24, azim=-135)
    handles = [Line2D([], [], color=INK, lw=1.6, marker="o", ms=2.5, label=f"baseline: moderate {100 * baseline_p_m:.0f}%"),
               Line2D([], [], color=OVERTAKE, lw=2.0, marker="o", ms=3.2,
                      label="upgrade overtakes phase change (moderate %, large %)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.03, top=0.90, wspace=0.10, hspace=0.18)
    save(fig, name)


def assignment_figure(name, pv=False):
    """Phase change (equal customer number) and upgrade with equal customer number (solid) and equal load (dashed)
    against the large share, one column per allocation, one row per moderate share of P_M_ASSIGN; log scale. Equal load
    has no phase change."""
    fig, axes = plt.subplots(len(P_M_ASSIGN), len(ALLOCATIONS), figsize=(6.4, 4.8), sharex=True, sharey=True)
    x = 100 * P_L_ASSIGN
    for r, p_m in enumerate(P_M_ASSIGN):
        p = two_mix(p_m, P_L_ASSIGN)
        for c, (k, rule, title, _) in enumerate(ALLOCATIONS):
            ax = axes[r, c]
            _, pc, up = tp.steps(k, p, pv_limit(k, pv), rule=rule, assignment="number")
            up_load = tp.steps(k, p, pv_limit(k, pv), rule=rule, assignment="load")[2]
            ax.plot(x, pc, color=PHASE, label="phase change, equal customer number")
            ax.plot(x, up, color=UPGRADE, label="upgrade, equal customer number")
            ax.plot(x, up_load, color=LOAD_UPGRADE, ls=(0, (3, 2)), lw=1.1, zorder=3,
                    label="upgrade, equal load")             # dark and on top: visible where it equals the solid line
            ax.set_yscale("log")
            ax.set_ylim(FLOOR, 2)
            ax.set_yticks([10.0 ** e for e in range(int(round(np.log10(FLOOR))), 1, 2)])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(one_in))
            ax.set_xlim(x[0], x[-1])
            if np.isclose(p_m, tp.P_M_BASE):
                mark_baseline(ax, 100 * tp.P_L_BASE)
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(f"Moderate {100 * p_m:.0f}%")
            if r == len(P_M_ASSIGN) - 1:
                ax.set_xlabel("Large customers $p_L$ (%)")
            style(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), fontsize=6.5)
    fig.subplots_adjust(wspace=0.12, hspace=0.18)
    save(fig, name)


def prob_text(v):
    """A probability for a table: 0, a percentage from 0.1%, else 1 in X."""
    if v == 0:
        return "0"
    if v >= 0.1:                                       # 3 figures: 95.4%, 99.7%
        return f"{100 * v:.3g}\\%"
    return f"{100 * v:.2g}\\%" if v >= 1e-3 else f"1 in {float(f'{1 / v:.2g}'):,.0f}"


TABLE_P_M = (tp.P_M_BASE, 0.30, 0.35)                   # Table 1: moderate shares (large at the baseline)


def strategy_table():
    """tab_strategies.tex: phase change and upgrade on a cloudy day for each allocation and phase assignment (rows) and
    each moderate share of TABLE_P_M with large at the baseline (columns)."""
    names = {"number": "Equal number", "load": "Equal load"}
    rows = []
    for k, rule, title, _ in ALLOCATIONS:
        for j, assignment in enumerate(tp.ASSIGNMENTS):
            cells = []
            for p_m in TABLE_P_M:
                _, pc, up = (v[0] for v in tp.steps(k, two_mix(p_m, tp.P_L_BASE), rule=rule, assignment=assignment))
                cells += [prob_text(pc), prob_text(up)]
            rows.append(f"{title if j == 0 else ''} & {names[assignment]} & " + " & ".join(cells) + r"\\")
    heads = " & ".join(f"\\multicolumn{{2}}{{c}}{{Moderate {100 * p_m:.0f}\\%}}" for p_m in TABLE_P_M)
    rules = "".join(f"\\cmidrule(l{{2pt}}r{{2pt}}){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(TABLE_P_M)))
    lines = [r"\begin{tabular}{@{}ll" + "cc" * len(TABLE_P_M) + "@{}}", r"\toprule", " & & " + heads + r"\\", rules,
             "Allocation & Phase assignment" + " & Phase change & Upgrade" * len(TABLE_P_M) + r"\\", r"\midrule", *rows,
             r"\bottomrule", r"\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_strategies.tex").write_text("% Written by figures/draft.py; do not edit.\n" + "\n".join(lines) + "\n")
    print(f"table: {OUT / 'tab_strategies.tex'}")


CAPS = np.round(np.arange(0, 1.0001, 0.01), 2)            # Sec. 3: caps on allocation and phase assignment
CAP_SAMPLES = 2_000_000                                 # Sec. 3.2: transformers simulated for the phase-assignment cap


def cap_axis(ax, floor=FLOOR):
    """Cap axis 0-100% and a log probability axis down to `floor`."""
    ax.set_xlim(0, 100)
    ax.set_xticks((0, 25, 50, 75, 100))
    ax.set_yscale("log")
    ax.set_ylim(floor, 2)
    ax.set_yticks([10.0 ** e for e in range(int(round(np.log10(floor))), 1)])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(one_in))
    style(ax)


def fig_alloc_cap():
    """Phase change and upgrade (equal customer number, three windows) against the allocation cap: at most x% of each
    phase's moderate and large customers leave the main window (0: one window; 100%: optimal), one panel per moderate
    share of TABLE_P_M, large at the baseline; log scale."""
    fig, axes = plt.subplots(1, len(TABLE_P_M), figsize=(6.4, 2.8), sharey=True)
    for ax, p_m in zip(axes, TABLE_P_M):
        p = two_mix(p_m, tp.P_L_BASE)
        res = np.array([[v[0] for v in tp.steps(3, p, rule=float(c))[1:]] for c in CAPS])
        ax.plot(100 * CAPS, res[:, 0], color=PHASE, label="solved by phase change")
        ax.plot(100 * CAPS, res[:, 1], color=UPGRADE, label="requires transformer upgrade")
        ax.set_title(f"Moderate {100 * p_m:.0f}%")
        cap_axis(ax)
    axes[0].set_ylabel("Probability (transformers)")
    fig.supxlabel("Moderate and large customers allowed out of the main window, per phase (%)", fontsize=8, y=-0.04)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.15)
    save(fig, "fig_alloc_cap")


def fig_assignment_cap(seed=5):
    """Phase change and upgrade against the phase-assignment cap: customers are connected at random, N_PHI per phase,
    and a phase change closes at most x% of the gap between the fullest phase as connected and the fullest phase after
    the best rebalancing (0: no phase change; 100%: equal customer number). Monte Carlo over CAP_SAMPLES transformers
    at the baseline, one panel per allocation; log scale."""
    rng = np.random.default_rng(seed)
    comp = rng.multinomial(tp.N_PHI, tp.BASE_MIX[0], size=(CAP_SAMPLES, 3))
    n_m, n_l = comp[..., 1].sum(axis=1), comp[..., 2].sum(axis=1)
    fig, axes = plt.subplots(1, len(ALLOCATIONS), figsize=(6.4, 2.8), sharey=True)
    for ax, (k, rule, title, _) in zip(axes, ALLOCATIONS):
        connected = tp.phase_peak(k, rule=rule)[comp[..., 1], comp[..., 2]].max(axis=1)
        balanced = tp.balanced_peak(k, rule=rule)[n_m, n_l]
        over = connected > tp.T
        o_exact, _, up_exact = (v[0] for v in tp.steps(k, tp.BASE_MIX, rule=rule))
        up = np.array([(over & (connected - c * (connected - balanced) > tp.T)).mean() for c in CAPS])
        up[0], up[-1] = o_exact, up_exact                   # the ends exactly: no phase change; full rebalancing
        pc = np.r_[0.0, over.mean() - up[1:-1], o_exact - up_exact]
        show = lambda v: np.where(v > 0, v, np.nan)          # zero: off the log axis
        ax.plot(100 * CAPS, show(pc), color=PHASE, label="solved by phase change")
        ax.plot(100 * CAPS, show(up), color=UPGRADE, label="requires transformer upgrade")
        ax.set_title(title)
        cap_axis(ax, floor=1e-7)
    axes[0].set_ylabel("Probability (transformers)")
    fig.supxlabel("Share of the phase imbalance a phase change may remove (%)", fontsize=8, y=-0.04)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.15)
    save(fig, "fig_assignment_cap")


def section3():
    """Sec. 3: the strategy table at the baseline. Sec. 3.1, allocation (equal customer number): phase change and upgrade
    against the large share (moderate at the baseline) and against the moderate share (large at the baseline), upgrade
    sizes, and surfaces over both shares. Sec. 3.2, phase assignment: equal customer number against equal load."""
    strategy_table()
    lines = two_mix(P_M_ALLOC, P_L_LINES)
    steps_figure("fig_alloc_large", 100 * P_L_LINES, lines, ALLOCATIONS, "Large customers $p_L$ (%)",
                 xticks=(0.5, 1, 1.5, 2), baseline=100 * tp.P_L_BASE, log=True)
    sizes_log_figure("fig_alloc_large_sizes", P_L_BARS, two_mix(P_M_ALLOC, P_L_BARS), ALLOCATIONS,
                     "Large customers $p_L$", baseline=tp.P_L_BASE, phase_change=True)
    steps_figure("fig_alloc_moderate", 100 * P_M_WHOLE, two_mix(P_M_WHOLE, P_L_WHOLE), ALLOCATIONS,
                 "Moderate customers $p_M$ (%)", baseline=100 * tp.P_M_BASE)
    sizes_stacked_figure("fig_alloc_moderate_sizes", P_M_WHOLE_BARS, two_mix(P_M_WHOLE_BARS, P_L_WHOLE), ALLOCATIONS,
                         "Moderate customers $p_M$", baseline=tp.P_M_BASE)
    surface_figure("fig_alloc_surface", ALLOCATIONS, tp.P_M_BASE)
    fig_alloc_cap()
    assignment_figure("fig_assignment")
    fig_assignment_cap()


# ---------------------------------------------------------------- Sec. 4: rooftop PV
WORST_DAYS = 10                                         # Sec. 4.3: days marked and tabulated
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def pv_limit(k, pv):
    """Phase limit with k windows: T on a cloudy day; with 2025 PV, T plus the local PV, averaged over every 5-minute
    step of the windows in 2025 (tp.pv_limit)."""
    return tp.pv_limit(k) if pv else tp.T


def prob_axis(ax, log):
    """Probability axis: log scale as 1 in X down to FLOOR, or linear 0-1."""
    if log:
        ax.set_yscale("log")
        ax.set_ylim(FLOOR, 2)
        ax.set_yticks([10.0 ** e for e in range(int(round(np.log10(FLOOR))), 1)])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(one_in))
    else:
        ax.set_ylim(0, 1.02)


def pv_steps_figure(name, x, p, xlabel, xticks=None, baseline=None, log=False):
    """Phase change and upgrade with 2025 PV (solid) and on a cloudy day (dashed), one panel per allocation."""
    fig, axes = plt.subplots(1, len(ALLOCATIONS), figsize=(6.4, 2.8), sharey=True)
    for ax, (k, rule, title, _) in zip(axes, ALLOCATIONS):
        for pv, ls, lw in ((True, "-", 1.6), (False, (0, (3, 2)), 1.0)):
            _, pc, up = tp.steps(k, p, pv_limit(k, pv), rule=rule)
            ax.plot(x, pc, color=PHASE, ls=ls, lw=lw)
            ax.plot(x, up, color=UPGRADE, ls=ls, lw=lw)
        ax.set_title(title)
        ax.set_xlim(x[0], x[-1])
        if xticks is not None:
            ax.set_xticks(xticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        prob_axis(ax, log)
        ax.set_xlabel(xlabel)
        if baseline is not None:
            mark_baseline(ax, baseline, left=np.isclose(baseline, x[-1]))
        style(ax)
    axes[0].set_ylabel("Probability (transformers)" if log else "Probability (one transformer)")
    handles = [Line2D([], [], color=PHASE, lw=1.6, label="phase change"),
               Line2D([], [], color=UPGRADE, lw=1.6, label="upgrade"),
               Line2D([], [], color=MUTED, lw=1.6, label="2025 PV"),
               Line2D([], [], color=MUTED, lw=1.0, ls=(0, (3, 2)), label="cloudy day")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.15)
    save(fig, name)


def violation_days():
    """Dates of 2025, {allocation title: (days,) probability that a baseline transformer, as connected (equal customer
    number), is over its limit with its 2025 PV, averaged over the 5-minute steps of the windows in use that day} and
    {allocation title: (days,) the lowest PV of those steps as a share of the year's maximum}."""
    prob, pv = {}, {}
    for k, rule, title, _ in ALLOCATIONS:
        f = tp.window_pv_steps(k)
        limits = np.arange(tp.T, np.ceil(tp.T + tp.I_PV) + 1)
        over = 1 - (1 - tp.exceed(tp.pmf(tp.N_PHI, tp.BASE_MIX), tp.phase_peak(k, rule=rule), limits)[0]) ** 3
        at = over[np.nan_to_num(np.floor(tp.T + tp.I_PV * f) - tp.T, nan=0).astype(int)]
        prob[title] = np.nanmean(np.where(np.isnan(f), np.nan, at), axis=1)
        pv[title] = tp.window_pv(k)
    return data.pv()[1], prob, pv


def worst(p, pv, n):
    """Indices of the n days with the highest probability p, ties to the day with the least PV."""
    return np.lexsort((pv, -p))[:n]


def fig_solar_days(dates, prob, pv):
    """Calendar of 2025: probability a baseline transformer is over its limit on each day, one panel per allocation;
    dots: the WORST_DAYS worst days."""
    levels = 10.0 ** np.arange(-6, 1)
    cmap = matplotlib.colormaps["YlOrRd"].resampled(len(levels) - 1)
    norm = BoundaryNorm(levels, cmap.N, clip=True)
    months = np.array([int(d[5:7]) for d in dates])
    dom = np.array([int(d[8:10]) for d in dates])
    fig, axes = plt.subplots(len(prob), 1, figsize=(6.4, 6.6), sharex=True)
    for ax, (title, p) in zip(axes, prob.items()):
        grid = np.full((12, 31), np.nan)
        grid[months - 1, dom - 1] = np.maximum(p, levels[0])
        mesh = ax.pcolormesh(np.arange(32) + 0.5, np.arange(13) + 0.5, grid, cmap=cmap, norm=norm, edgecolors="white",
                             linewidth=0.4)
        top = worst(p, pv[title], WORST_DAYS)
        ax.plot(dom[top], months[top], "o", ms=3.0, mfc="white", mec=INK, mew=0.7)   # visible on dark cells too
        ax.set_yticks(range(1, 13))
        ax.set_yticklabels(MONTHS, fontsize=6.5)
        ax.set_ylim(12.5, 0.5)
        ax.set_xlim(0.5, 31.5)
        ax.set_xticks((1, 5, 10, 15, 20, 25, 31))
        ax.set_title(title)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("Day of the month")
    bar = fig.colorbar(mesh, ax=axes, ticks=levels, fraction=0.03, pad=0.02)
    bar.ax.set_yticklabels([one_in(v) for v in levels])
    bar.set_label("Probability a transformer is over its limit")
    save(fig, "fig_solar_days")


def worst_days_table(dates, prob, pv, n=WORST_DAYS):
    """tab_worst_days.tex: the n days of 2025 with the highest one-window probability, with the PV at the weakest moment
    of the window and of the relief windows, and each allocation's probability."""
    order = worst(prob[ONE[2]], pv[ONE[2]], n)
    pv1, pv3 = tp.window_pv(1), tp.window_pv(3)
    rows = [f"{int(dates[i][8:10])} {MONTHS[int(dates[i][5:7]) - 1]} & {100 * pv1[i]:.0f}\\% & {100 * pv3[i]:.0f}\\% & "
            + " & ".join(prob_text(prob[d[2]][i]) for d in ALLOCATIONS) + r"\\" for i in order]
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Lowest PV (\% of max)} & \multicolumn{3}{c}{Transformer over its limit}\\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
             r"Day & Window & Relief windows & One window & Large only & Optimal\\", r"\midrule", *rows,
             r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_worst_days.tex").write_text("% Written by figures/draft.py; do not edit.\n" + "\n".join(lines) + "\n")
    print(f"table: {OUT / 'tab_worst_days.tex'}")


def solar_table():
    """tab_solar.tex: phase change and upgrade at the baseline on a cloudy day and with 2025 PV, for each allocation and
    phase assignment."""
    names = {"number": "Equal customer number", "load": "Equal load"}
    rows = []
    for k, rule, title, _ in ALLOCATIONS:
        for j, assignment in enumerate(tp.ASSIGNMENTS):
            cloudy, pv = (tp.steps(k, tp.BASE_MIX, pv_limit(k, flag), rule=rule, assignment=assignment)
                          for flag in (False, True))
            cells = [prob_text(cloudy[1][0]), prob_text(pv[1][0]), prob_text(cloudy[2][0]), prob_text(pv[2][0])]
            rows.append(f"{title if j == 0 else ''} & {names[assignment]} & " + " & ".join(cells) + r"\\")
    lines = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Phase change} & \multicolumn{2}{c}{Upgrade}\\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Allocation & Phase assignment & Cloudy day & 2025 PV & Cloudy day & 2025 PV\\", r"\midrule", *rows,
             r"\bottomrule", r"\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_solar.tex").write_text("% Written by figures/draft.py; do not edit.\n" + "\n".join(lines) + "\n")
    print(f"table: {OUT / 'tab_solar.tex'}")


def section4():
    """Sec. 4, as Sec. 3 with 2025 rooftop PV: the table (cloudy day and 2025 PV), allocation against the large and the
    moderate share, upgrade sizes, surfaces, phase assignment, and the days of 2025 with the most violations."""
    solar_table()
    pv_steps_figure("fig_solar_large", 100 * P_L_LINES, two_mix(P_M_ALLOC, P_L_LINES), "Large customers $p_L$ (%)",
                    xticks=(0.5, 1, 1.5, 2), baseline=100 * tp.P_L_BASE, log=True)
    sizes_log_figure("fig_solar_large_sizes", P_L_BARS, two_mix(P_M_ALLOC, P_L_BARS), ALLOCATIONS,
                     "Large customers $p_L$", baseline=tp.P_L_BASE, phase_change=True, pv=True)
    pv_steps_figure("fig_solar_moderate", 100 * P_M_WHOLE, two_mix(P_M_WHOLE, P_L_WHOLE), "Moderate customers $p_M$ (%)",
                    baseline=100 * tp.P_M_BASE)
    surface_figure("fig_solar_surface", ALLOCATIONS, tp.P_M_BASE, pv=True)
    assignment_figure("fig_solar_assignment", pv=True)
    dates, prob, pv = violation_days()
    fig_solar_days(dates, prob, pv)
    worst_days_table(dates, prob, pv)


def one_in(v, _=None):
    """Tick label of a probability as 1 in X."""
    return "1" if v >= 1 else f"1 in {1 / v:,.0f}" if v >= 1e-3 else f"1 in $10^{{{-np.log10(v):.0f}}}$"


# ---------------------------------------------------------------- Sec. 5
def policy_curves():
    """{"cap": (kW, upgrade, soak %), "days": (days, upgrade, soak %)} at the baseline mix, 2025 PV, acting on more than
    tp.TOLERATED_DAYS days: one window with free power capped, and one window cancelled on the cloudiest days."""
    p, limit = tp.BASE_MIX, tp.pv_limit(1)
    amps = CAP_CURVE * 1000 / tp.V
    cap = np.array([(tp.steps(1, p, limit, tp.capped(a))[2][0], tp.soak_one_window(p, a)) for a in amps])
    days = np.array([(tp.steps(1, p, tp.pv_limit(1, d))[2][0],
                      tp.soak_one_window(p, cancelled=d)) for d in DAY_CURVE])
    return {"cap": (CAP_CURVE, *cap.T), "days": (DAY_CURVE, *days.T)}


def fig_policies(pol, curves):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    panels = (("cap", "Cap on free power", CAP_MARKS, lambda v: f"{v:g} kW"),
              ("days", "Free on all but $D$ days the DNSP chooses", DAY_MARKS, lambda v: f"$D$ = {v:g}"))
    for ax, (key, title, marks, text) in zip(axes, panels):
        par, up, soak = curves[key]
        ax.plot(100 * up, soak, color=POLICY, lw=1.4)
        for v, xy in marks.items():
            i = np.argmin(abs(par - v))
            ax.plot(100 * up[i], soak[i], "o", ms=3.5, color=POLICY, mec="white", mew=0.8, zorder=4)
            ax.annotate(text(v), (100 * up[i], soak[i]), xytext=xy, textcoords="data", fontsize=6.5, color=INK,
                        va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=2))
        for name, (k, label, color) in zip(("one", "three"), DESIGNS):
            ax.plot(100 * pol[name][1], pol[name][2], "o", ms=6, color=color, mec="white", mew=1.0, zorder=5)
            ax.annotate(label, (100 * pol[name][1], pol[name][2]), xytext=(0, 7), textcoords="offset points",
                        ha="right" if k == 1 else "left", fontsize=7, color=INK)
        ax.set_title(title)
        ax.set_xlabel("Transformers needing an upgrade (%)")
        ax.set_xlim(-2, 82)
        style(ax)
    axes[0].set_ylabel("Soak (% of rooftop PV, 08–16)")
    axes[0].set_ylim(0, 80)
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=c, mec="white", label=n) for _, n, c in DESIGNS]
    handles.append(Line2D([], [], color=POLICY, lw=1.4, label="alternative policy, traced over its setting"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig_policies")


# ---------------------------------------------------------------- Sec. 6
def fig_soak():
    groups = list(phase.SEASONS) + ["Year"]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    width, x = 0.36, np.arange(len(groups))
    for j, (k, name, color) in enumerate(DESIGNS):
        year, seasons = tp.soak_by_season(k)
        bars = ax.bar(x + (j - 0.5) * width, [seasons[s] for s in phase.SEASONS] + [year], width * 0.92, color=color,
                      label=name)
        ax.bar_label(bars, fmt="%.0f", fontsize=6.5, padding=2, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Soak (% of rooftop PV, 08–16)")
    ax.set_title("Solar soak against season (2025 rooftop PV)")
    style(ax, grid="y")
    ax.legend(loc="upper left")
    save(fig, "fig_soak")


def fig_pv_infrastructure():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    p = two_mix(P_M_LIN, tp.P_L_BASE)
    for ax, (k, title, _) in zip(axes, DESIGNS):
        for limit, ls, lw, label in ((tp.effective_limit(k), "-", 1.6, "with 2025 PV"),
                                     (tp.T, NO_PV, 1.1, "no PV (cloudy day)")):
            _, pc, up = tp.steps(k, p, limit)
            ax.plot(100 * P_M_LIN, pc, color=PHASE, ls=ls, lw=lw, label=f"phase change, {label}")
            ax.plot(100 * P_M_LIN, up, color=UPGRADE, ls=ls, lw=lw, label=f"upgrade, {label}")
        ax.set_title(title.capitalize())
        ax.set_xlim(0, 100 * P_M_LIN[-1])
        ax.set_xlabel(f"Moderate customers $p_M$ (%, large {100 * tp.P_L_BASE:g}%)")
        mark_baseline(ax, 100 * tp.P_M_BASE)
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel("Probability (one transformer)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
    fig.subplots_adjust(wspace=0.15)
    save(fig, "fig_pv_infrastructure")


def tolerance_curves():
    """{k: (days,) upgrade probability at the baseline mix when the DNSP tolerates d overload days, d = 0..364}."""
    p = tp.BASE_MIX
    days = np.arange(365)
    return days, {k: np.array([tp.steps(k, p, tp.effective_limit(k, d))[2][0] for d in days]) for k, _, _ in DESIGNS}


def fig_cloudy_days(tolerance):
    fig, (dur_ax, tol_ax) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    rank = np.arange(1, 366)
    for k, name, color in DESIGNS:
        dur_ax.plot(rank, 100 * np.sort(tp.window_pv(k)), color=color, label=name)
    need = 100 * (tp.CURRENT[2] - tp.CURRENT[0]) / tp.I_PV                      # PV carrying one large customer
    dur_ax.axhline(need, color=MUTED, lw=0.8, ls=NO_PV)
    dur_ax.annotate(f"one large customer ({tp.CURRENT[2] - tp.CURRENT[0]} A)", (362, need), xytext=(0, 3),
                    textcoords="offset points", ha="right", fontsize=6.5, color=MUTED)
    dur_ax.axvline(tp.TOLERATED_DAYS + 1, color=MUTED, lw=0.8, ls=":")
    dur_ax.annotate(f"day {tp.TOLERATED_DAYS + 1}", (tp.TOLERATED_DAYS + 1, 0.9), xycoords=("data", "axes fraction"),
                    xytext=(3, 0), textcoords="offset points", fontsize=6.5, color=MUTED)
    dur_ax.set_xlim(1, 365)
    dur_ax.set_ylim(0, 105)
    dur_ax.set_xlabel("Days of 2025, cloudiest first")
    dur_ax.set_ylabel("Lowest PV in the peak windows (% of max)")
    dur_ax.set_title("Window PV against day (sorted)")
    dur_ax.legend(loc="upper left", bbox_to_anchor=(0.05, 0.86))
    days, up = tolerance
    floor = 1e-5
    for k, name, color in DESIGNS:
        y = np.where(up[k] > floor, up[k], np.nan)                              # log axis: zero drops off the bottom
        tol_ax.plot(days, y, color=color, label=name, drawstyle="steps-post")
        tol_ax.axhline(tp.steps(k, tp.BASE_MIX)[2][0], color=color, lw=0.9, ls=NO_PV)
    tol_ax.axvline(tp.TOLERATED_DAYS, color=MUTED, lw=0.8, ls=":")
    tol_ax.set_yscale("log")
    tol_ax.set_ylim(floor, 1.5)
    tol_ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    tol_ax.set_xlim(0, 364)
    tol_ax.set_xlabel("Overload days tolerated per year")
    tol_ax.set_ylabel("Upgrade probability (baseline mix)")
    tol_ax.set_title("Upgrade probability against tolerated days")
    handles, _ = tol_ax.get_legend_handles_labels()
    tol_ax.legend(handles=handles + [Line2D([], [], color=MUTED, lw=0.9, ls=NO_PV, label="no PV (cloudy day)")],
                  loc="lower left", bbox_to_anchor=(0.22, 0.0))
    for ax in (dur_ax, tol_ax):
        style(ax)
    fig.subplots_adjust(wspace=0.4)
    save(fig, "fig_cloudy_days")


# ---------------------------------------------------------------- numbers
def pct(v):
    """A probability as a percentage for the text: one decimal from 1%, two significant digits below."""
    v = 100 * float(v)
    if 0 < v < 1e-3:                                   # tiny: a power of ten, in math mode
        e = int(np.floor(np.log10(v)))
        return f"${v / 10 ** e:.1g}\\times10^{{{e}}}$"
    return "0" if v == 0 else f"{v:.1f}" if v >= 1 else f"{v:.2g}"


def numbers(pol, curves, tolerance):
    """Every number the draft quotes: numbers.json (full precision) and numbers.tex (macros)."""
    p = tp.BASE_MIX
    cloudy = {k: [v[0] for v in tp.steps(k, p)] for k, _, _ in DESIGNS}
    pv = {k: [v[0] for v in tp.steps(k, p, tp.pv_limit(k))] for k, _, _ in DESIGNS}
    sizes = {k: {s: v[0] for s, v in tp.upgrade_size(k, p, SIZES).items()} for k, _, _ in DESIGNS}
    half = {k: {s: v[0] for s, v in tp.upgrade_size(k, two_mix(0.5 - tp.P_L_BASE, tp.P_L_BASE), SIZES).items()} for k, _, _ in DESIGNS}
    soak = {k: tp.soak_by_season(k) for k, _, _ in DESIGNS}
    days, up = tolerance
    cancel = np.array([tp.steps(1, p, tp.pv_limit(1, d))[2][0] for d in days])
    match = int(days[np.argmax(cancel <= pv[3][2])])                            # cancelled days: one window = three
    one_pct = int(days[np.argmax(up[1] < 0.01)])                                # tolerated days: one window < 1%
    window_pv = {k: float(np.sort(tp.window_pv(k))[tp.TOLERATED_DAYS]) for k, _, _ in DESIGNS}
    out = {"inputs": {"N_phi": tp.N_PHI, "N": tp.N, "T_A": tp.T, "head_A": tp.HEAD, "current_A": tp.CURRENT,
                      "mix": p[0].tolist(), "pv_share": tp.PV_SHARE, "pv_kw": tp.PV_KW,
                      "I_pv_A": tp.I_PV, "tolerated_days": tp.TOLERATED_DAYS, "cap_kw": CAP_KW,
                      "cancelled_days": CANCELLED},
           "cloudy_day": {k: dict(zip(("overload", "phase_change", "upgrade"), v)) for k, v in cloudy.items()},
           "pv_2025": {k: dict(zip(("overload", "phase_change", "upgrade"), v), limit_A=tp.effective_limit(k),
                               window_pv=window_pv[k]) for k, v in pv.items()},
           "upgrade_size": {"baseline": sizes, "rho_50": half},
           "soak": {k: {"year": v[0], **v[1]} for k, v in soak.items()},
           "policies": {name: dict(zip(("phase_change", "upgrade", "soak_pct"), v)) for name, v in pol.items()},
           "days_to_match_three_windows": match, "tolerated_days_one_window_below_1pct": one_pct}
    with open(OUT / "numbers.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    m = {"NPhi": tp.N_PHI, "NCirc": tp.N, "TLimit": f"{tp.T:,}", "Head": f"{tp.HEAD:.0f}",
         "RatingKVA": f"{3 * tp.V * tp.T / 1000:.0f}", "IS": tp.CURRENT[0], "IM": tp.CURRENT[1], "IL": tp.CURRENT[2],
         "PS": f"{100 * p[0, 0]:.0f}", "PM": f"{100 * p[0, 1]:.0f}", "PL": f"{100 * p[0, 2]:.0f}",
         "RhoBase": f"{100 * (tp.P_M_BASE + tp.P_L_BASE):.0f}", "PVShare": f"{100 * tp.PV_SHARE:.0f}", "PVkW": f"{tp.PV_KW:g}",
         "IPV": f"{tp.I_PV:.0f}", "Tolerated": tp.TOLERATED_DAYS, "Uptake": f"{100 * phase.UPTAKE:.0f}",
         "OverOne": pct(cloudy[1][0]), "PCOne": pct(cloudy[1][1]), "UpOne": pct(cloudy[1][2]),
         "OverThree": pct(cloudy[3][0]), "PCThree": pct(cloudy[3][1]), "UpThree": pct(cloudy[3][2]),
         "UpRatio": f"{float(f'{cloudy[1][2] / cloudy[3][2]:.2g}'):,.0f}",
         "PCShareThree": f"{100 * cloudy[3][1] / cloudy[3][0]:.0f}",
         "SizeTwoOne": pct(sizes[1][2]), "SizeMoreOne": pct(sizes[1][3] + sizes[1][4]),
         "NoUpThree": pct(sizes[3][1]), "NoUpThreeHalf": pct(half[3][1]),
         "CapKW": f"{CAP_KW:g}", "CapAmps": f"{CAP_KW * 1000 / tp.V:.0f}", "Cancelled": CANCELLED,
         "DaysMatch": match, "DaysOnePct": one_pct, "SoakOne": f"{soak[1][0]:.1f}", "SoakThree": f"{soak[3][0]:.1f}",
         "SoakGain": f"{soak[3][0] - soak[1][0]:.1f}",
         "LimitPVOne": f"{tp.effective_limit(1):,.0f}", "LimitPVThree": f"{tp.effective_limit(3):,.0f}",
         "PVDayOne": f"{100 * window_pv[1]:.1f}", "PVDayThree": f"{100 * window_pv[3]:.1f}",
         "OverOnePV": pct(pv[1][0]), "PCOnePV": pct(pv[1][1]), "UpOnePV": pct(pv[1][2]),
         "OverThreePV": pct(pv[3][0]), "PCThreePV": pct(pv[3][1]), "UpThreePV": pct(pv[3][2])}
    for name, key in (("one", "One"), ("three", "Three"), ("cap", "Cap"), ("days", "Days")):
        pc, upg, s = pol[name]
        m.update({f"PolPC{key}": pct(pc), f"PolUp{key}": pct(upg), f"PolSoak{key}": f"{s:.1f}"})
    with open(OUT / "numbers.tex", "w", encoding="utf-8") as f:
        f.write("% Written by figures/draft.py; do not edit.\n")
        f.writelines(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in m.items())
    print(f"numbers: {OUT / 'numbers.tex'}")
    return m


def main():
    if tp.check():
        sys.exit("a brute-force check of model/three_phase.py failed")
    pol = tp.policies(CAP_KW, CANCELLED)
    curves, tolerance = policy_curves(), tolerance_curves()
    section3()
    section4()
    fig_policies(pol, curves)                        # fig_soak, fig_pv_infrastructure, fig_cloudy_days: no longer in the
                                                     # draft; their files stay for the IEEE figure book
    for key, value in numbers(pol, curves, tolerance).items():
        print(f"  \\{key:<14} {value}")


if __name__ == "__main__":
    main()
