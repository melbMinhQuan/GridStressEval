"""New figures and numbers for the IEEE figure book doc/ieee/figure_book.tex: one window against three, from the
three-phase model (play/three_phase.py) and its extensions (play/three_phase_sim.py). The book also shows the draft
figures of play/run_draft_figures.py (run it first).

  fig_capacity     three windows against one window with twice the spare capacity
  fig_hosting      flexible customers a transformer can host at 1% upgrade risk, against spare capacity per customer
  fig_sensitivity  upgrade probability over customers per phase and spare capacity per customer
  fig_load_ratio   upgrade probability for large loads 2, 4 and 6 times the moderate extra load
  fig_behaviour    phase change and upgrade when each flexible customer uses its load on a share q of days (2025 PV)
  fig_rules        transformers needing action under practical window-assignment rules (Monte Carlo + exact)
  fig_benefits     soak, and customers keeping today's window, for one, two and three windows
  fig_windows      upgrade probability for 1-4 non-overlapping windows inside 08:00-16:00
  numbers.json, numbers.tex   every number the book quotes

Writes doc/ieee/figures/. The run stops if a check fails. Run from the repo root:  python -m play.run_ieee_figures
"""
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from play import config
from play import three_phase as tp
from play import three_phase_sim as sim
from play.run_draft_figures import DESIGNS, INK, MUTED, NO_PV, PHASE, UPGRADE, label_end, rho_axis, style

# ================================================================ INPUTS
RHO_LIN = np.linspace(0, 0.5, 101)                      # share of moderate + large customers, line figures
RHO_MC = np.unique(np.r_[np.round(np.arange(0.05, 0.501, 0.05), 2), 0.31])   # Monte Carlo points (+ baseline)
RHO_HOST = np.linspace(0, 1, 1001)                      # grid searched for hosting capacity
HEADS = np.arange(0, 601, 2)                            # A of spare capacity per phase, fig_capacity
SPARE = np.arange(1, 12.01, 0.5)                        # A of spare capacity per customer, fig_hosting
RISKS = (0.01, 0.05)                                    # upgrade risk accepted for hosting capacity
GRID_N = (10, 20, 30, 40, 50, 60)                       # customers per phase, fig_sensitivity
GRID_S = (2, 3, 4, 5, 6, 8, 10)                         # A of spare capacity per customer, fig_sensitivity
BETAS = (2, 4, 6)                                       # large extra current / moderate extra current
QS = np.round(np.arange(0.1, 1.001, 0.05), 2)           # share of days a flexible customer uses its load
Q_TEXT = 0.5                                            # q quoted in the text
RULES = (("one", "one window"), ("choice", "three windows, customers choose"),
         ("coin", "three windows, random relief window"), ("circuit", "three windows, DNSP without phase data"),
         ("phase-aware", "three windows, DNSP with phase data (proposal)"))
SAMPLES = 200_000                                       # Monte Carlo transformers per point
OUT = config.ROOT / "doc" / "ieee" / "figures"
# ==================================================================================

ONE, THREE = DESIGNS[0][2], DESIGNS[1][2]
TWO = "#eb6834"                                         # two windows (fig_benefits)
RULE_COLORS = {"one": ONE, "choice": "#6fbf9b", "coin": "#3d9f75", "circuit": "#1a7d53", "phase-aware": "#0a5536"}
RULE_MARKERS = {"one": "o", "choice": "v", "coin": "D", "circuit": "s", "phase-aware": "o"}
BANDS = (0, 1, 5, 10, 25, 50, 75, 100)                  # heat-map bands, per 100 transformers
BAND_COLORS = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
P0 = tp.mix(tp.RHO)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {OUT / name}.pdf")


def pct_axis(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: f"{100 * v:g}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def upgrade(k, p, head, current=tp.CURRENT, n_phi=tp.N_PHI):
    """Upgrade probability with `head` A of spare capacity per phase."""
    return tp.steps(k, p, n_phi * current[0] + head, current, n_phi)[2]


# ---------------------------------------------------------------- figures
def fig_capacity():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    curves = {k: np.array([upgrade(k, P0, h)[0] for h in HEADS]) for k, _, _ in DESIGNS}
    for k, name, color in DESIGNS:
        ax.plot(HEADS, np.where(curves[k] > 1e-7, curves[k], np.nan), color=color, label=name, drawstyle="steps-post")
    target = curves[3][HEADS == tp.HEAD][0]
    match = int(HEADS[np.argmax(curves[1] <= target)])
    ax.axvline(tp.HEAD, color=MUTED, lw=0.8, ls=":")
    ax.annotate("today", (tp.HEAD, 0.3), xycoords=("data", "axes fraction"), xytext=(2, 0),
                textcoords="offset points", fontsize=6.5, color=MUTED)
    ax.plot([tp.HEAD, match], [target, target], color=MUTED, lw=0.8, ls=NO_PV)
    ax.annotate(f"one window needs {match} A", ((tp.HEAD + match) / 2, target), xytext=(0, 3),
                textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1.5)
    pct_axis(ax)
    ax.set_xlim(0, HEADS[-1])
    ax.set_xlabel("Spare capacity per phase (A)")
    ax.set_ylabel(f"Upgrade probability ($\\rho$ = {100 * tp.RHO:.0f}%)")
    ax.set_title("Upgrades against spare capacity")
    ax.legend(loc="lower left")
    style(ax)
    for k, head, ls, lw, name, color in ((1, tp.HEAD, "-", 1.6, f"one window, {tp.HEAD:.0f} A", ONE),
                                         (3, tp.HEAD, "-", 3.2, f"three windows, {tp.HEAD:.0f} A", THREE),
                                         (1, 2 * tp.HEAD, (0, (3, 2)), 1.2,
                                          f"one window, {2 * tp.HEAD:.0f} A (doubled)", ONE)):
        bx.plot(100 * RHO_LIN, upgrade(k, tp.mix(RHO_LIN), head), color=color, ls=ls, lw=lw, label=name)
    rho_axis(bx)
    bx.set_ylim(0, 1.02)
    bx.set_ylabel("Upgrade probability")
    bx.set_title("Three windows = doubled spare capacity")
    bx.legend(loc="upper left", fontsize=6.5)
    style(bx)
    fig.subplots_adjust(wspace=0.38)
    save(fig, "fig_capacity")
    return match


def hosting():
    """{(k, risk): (len(SPARE),) flexible customers per transformer hosted at that upgrade risk}."""
    w = tp.pmf(tp.N, tp.mix(RHO_HOST))
    out = {}
    for k, _, _ in DESIGNS:
        star = tp.balanced_peak(k)
        for risk in RISKS:
            host = []
            for s in SPARE:
                up = (w * (star > tp.N_PHI * (tp.CURRENT[0] + s))).sum(axis=(1, 2))
                if not (up > risk).any():                                      # even everyone flexible is safe
                    host.append(float(tp.N))
                    continue
                i = int(np.argmax(up > risk))                                  # first grid point above the risk
                rho = RHO_HOST[i - 1] + (risk - up[i - 1]) / (up[i] - up[i - 1]) * (RHO_HOST[i] - RHO_HOST[i - 1])
                host.append(tp.N * rho)
            out[(k, risk)] = np.array(host)
    return out


def fig_hosting(host):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for k, name, color in DESIGNS:
        for risk, ls, lw in zip(RISKS, ("-", NO_PV), (1.6, 1.1)):
            ax.plot(SPARE, host[(k, risk)], color=color, ls=ls, lw=lw, label=f"{name}, {100 * risk:g}% risk")
    base = np.argmin(abs(SPARE - tp.HEAD / tp.N_PHI))
    ax.axvline(SPARE[base], color=MUTED, lw=0.8, ls=":")
    ax.annotate("today", (SPARE[base], 0.02), xycoords=("data", "axes fraction"), xytext=(2, 0),
                textcoords="offset points", fontsize=6.5, color=MUTED)
    ax.set_xlim(SPARE[0], SPARE[-1])
    ax.set_ylim(0, tp.N)
    ax.set_xlabel("Spare capacity per customer (A)")
    ax.set_ylabel(f"Flexible customers hosted (of {tp.N})")
    ax.set_title("Hosting capacity of one transformer")
    ax.legend(loc="upper left")
    style(ax)
    save(fig, "fig_hosting")


def sensitivity():
    """{k: (len(GRID_N), len(GRID_S)) upgrade probability} at the baseline mix."""
    return {k: np.array([[upgrade(k, P0, n * s, n_phi=n)[0] for s in GRID_S] for n in GRID_N]) for k, _, _ in DESIGNS}


def fig_sensitivity(grid):
    cmap, norm = ListedColormap(BAND_COLORS), BoundaryNorm(BANDS, len(BAND_COLORS))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    for ax, (k, name, _) in zip(axes, DESIGNS):
        v = 100 * grid[k]
        ax.imshow(v, origin="lower", aspect="auto", cmap=cmap, norm=norm)
        for i in range(len(GRID_N)):
            for j in range(len(GRID_S)):
                text = "0" if v[i, j] < 0.05 else f"{v[i, j]:.1f}" if v[i, j] < 10 else f"{v[i, j]:.0f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=6.5,
                        color="white" if v[i, j] >= 25 else INK)
        i, j = GRID_N.index(tp.N_PHI), GRID_S.index(tp.HEAD // tp.N_PHI)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2))
        ax.set_xticks(range(len(GRID_S)), GRID_S)
        ax.set_yticks(range(len(GRID_N)), GRID_N)
        ax.set_xlabel("Spare capacity per customer (A)")
        ax.set_title(f"{name.capitalize()}: transformers upgraded (%)")
        ax.tick_params(length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Customers per phase")
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig_sensitivity")


def fig_load_ratio():
    fig, axes = plt.subplots(1, len(BETAS), figsize=(6.4, 2.5), sharey=True)
    for ax, beta in zip(axes, BETAS):
        current = (tp.CURRENT[0], tp.CURRENT[1], tp.CURRENT[0] + beta * sim.D_M)
        for k, name, color in DESIGNS:
            ax.plot(100 * RHO_LIN, upgrade(k, tp.mix(RHO_LIN), tp.HEAD, current), color=color, label=name)
        ax.set_title(f"large: +{beta * sim.D_M} A ({beta}×)")
        rho_axis(ax)
        ax.set_xlabel("")
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel("Upgrade probability")
    fig.supxlabel("Moderate and large customers $\\rho$ (%)", fontsize=8, y=-0.04)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1))
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig_load_ratio")


def behaviour():
    """{k: (len(QS), 3) (overload, phase change, upgrade)} at the baseline mix, 2025 PV, act on > 10 expected days."""
    return {k: np.array([sim.behaviour_steps(k, q, tp.RHO) for q in QS]) for k, _, _ in DESIGNS}


def fig_behaviour(res):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    floor = 1e-5
    for ax, (k, title, _) in zip(axes, DESIGNS):
        for col, name, color in ((1, "solved by phase change", PHASE), (2, "requires transformer upgrade", UPGRADE)):
            y = res[k][:, col]
            ax.plot(QS, np.where(y > floor, y, np.nan), color=color, marker="o", ms=3, label=name)
        ax.axvline(1.0, color=MUTED, lw=0.8, ls=":")
        ax.set_title(title.capitalize())
        ax.set_yscale("log")
        ax.set_ylim(floor, 1.5)
        pct_axis(ax)
        ax.set_xlim(0.08, 1.02)
        style(ax)
    axes[0].annotate("all-on\n(q = 1)", (1.0, 0.03), xycoords=("data", "axes fraction"), xytext=(-3, 0),
                     textcoords="offset points", ha="right", fontsize=6.5, color=MUTED)
    axes[0].set_ylabel(f"Probability ($\\rho$ = {100 * tp.RHO:.0f}%, 2025 PV)")
    fig.supxlabel("Share of days a flexible customer uses its load, $q$", fontsize=8, y=-0.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig_behaviour")


def rules():
    """{rule: (len(RHO_MC),) P(transformer needs action), Monte Carlo}."""
    return {rule: np.array([sim.needs_action(rule, rho, SAMPLES) for rho in RHO_MC]) for rule, _ in RULES}


def fig_rules(mc):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    exact = {"one": tp.steps(1, tp.mix(RHO_LIN))[0], "phase-aware": tp.steps(3, tp.mix(RHO_LIN))[0]}
    for rule, name in RULES:
        color = RULE_COLORS[rule]
        if rule in exact:
            ax.plot(100 * RHO_LIN, exact[rule], color=color, lw=1.4)
        else:
            ax.plot(100 * RHO_MC, mc[rule], color=color, lw=1.0)
        ax.plot(100 * RHO_MC, mc[rule], RULE_MARKERS[rule], ms=4, color=color, mec=INK if rule != "one" else "white",
                mew=0.4, label=name)
    rho_axis(ax)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Transformers needing action")
    pct_axis(ax)
    ax.set_title("Window-assignment rules")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6.5,
              title="lines: exact; markers: Monte Carlo", title_fontsize=6.5)
    style(ax)
    save(fig, "fig_rules")


def benefits():
    """{k: (len(RHO_MC),) year soak %} and (len(RHO_MC),) share of customers keeping today's window (three windows)."""
    rp = tp.rp
    soak = {k: np.array([rp.pct(rp.combine(rp.year_designs(k), float(r), "lowest overload")[1]) for r in RHO_MC])
            for k in (1, 2, 3)}
    kept = []
    for r in RHO_MC:
        _, w, alloc, _ = rp.year_allocation(3, float(r), "lowest overload", rp.UPTAKE, tp.N_PHI, tp.T)
        moved = sum(w[key] * (a[0] + a[-1] + b[0] + b[-1]) for key, (a, b) in alloc.items()) / tp.N_PHI
        kept.append(1 - float(moved))
    return soak, np.array(kept)


def fig_benefits(soak, kept):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for k, name, color, ls, lw in ((1, "one window", ONE, "-", 1.6), (3, "three windows", THREE, "-", 3.2),
                                   (2, "two windows", TWO, (0, (3, 2)), 1.2)):
        ax.plot(100 * RHO_MC, soak[k], color=color, ls=ls, lw=lw, label=name)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Moderate and large customers $\\rho$ (%)")
    ax.set_ylabel("Soak (% of rooftop PV, 08–16)")
    ax.set_title("Solar soak")
    ax.legend(loc="lower right")
    style(ax)
    for y, name, color in ((np.ones_like(kept), "one window", ONE), (np.zeros_like(kept), "two windows", TWO),
                           (kept, "three windows", THREE)):
        bx.plot(100 * RHO_MC, 100 * y, color=color, marker="o", ms=3, label=name, clip_on=False)
    bx.set_xlim(0, 50)
    bx.set_ylim(0, 102)
    bx.set_xlabel("Moderate and large customers $\\rho$ (%)")
    bx.set_ylabel("Customers keeping today's window (%)")
    bx.set_title("Customers whose free hours do not change")
    bx.legend(loc="center left")
    style(bx)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "fig_benefits")


WINDOW_SETS = ((1, "1 window, 3 h (today)", ONE, "-"), (2, "2 non-overlapping, 3 h (proposal's relief windows)",
                                                     THREE, "-"),
               (3, "3 non-overlapping, 2 h 40 min", MUTED, (0, (4, 2))), (4, "4 non-overlapping, 2 h", "#898781",
                                                                          (0, (1, 1.5))))


def window_count():
    """{bins: (len(RHO_LIN),) upgrade probability} and {bins: flexible customers hosted at 1% risk} for 1-4
    non-overlapping windows inside 08:00-16:00 (cloudy day)."""
    curves = {b: sim.steps_bins(b, tp.mix(RHO_LIN))[2] for b, _, _, _ in WINDOW_SETS}
    host = {}
    for b, _, _, _ in WINDOW_SETS:
        up = sim.steps_bins(b, tp.mix(RHO_HOST))[2]
        i = int(np.argmax(up > RISKS[0]))
        host[b] = tp.N * (RHO_HOST[i - 1] + (RISKS[0] - up[i - 1]) / (up[i] - up[i - 1]) * (RHO_HOST[i] - RHO_HOST[i - 1]))
    return curves, host


def fig_windows(host):
    names = {1: "1 window\n3 h (today)", 2: "2 non-overlapping\n3 h (proposal)", 3: "3 non-overlapping\n2 h 40 min",
             4: "4 non-overlapping\n2 h"}
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    x = np.arange(len(WINDOW_SETS))
    bars = ax.bar(x, [host[b] for b, _, _, _ in WINDOW_SETS], 0.55, color=[c for _, _, c, _ in WINDOW_SETS])
    ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=2, color=INK)
    ax.set_xticks(x, [names[b] for b, _, _, _ in WINDOW_SETS], fontsize=6.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, tp.N)
    ax.set_ylabel(f"Flexible customers hosted (of {tp.N})")
    ax.set_title(f"Hosting capacity at {100 * RISKS[0]:g}% upgrade risk, windows inside 08:00–16:00")
    style(ax, grid="y")
    save(fig, "fig_windows")


# ---------------------------------------------------------------- numbers
def numbers(match, host, grid, beh, mc, soak, kept, win_host):
    i = int(np.argmin(abs(SPARE - tp.HEAD / tp.N_PHI)))
    qi = int(np.argmin(abs(QS - Q_TEXT)))
    ri = j = int(np.argmin(abs(RHO_MC - tp.RHO)))                              # the baseline point
    pct = lambda v: ("0" if v == 0 else f"{100 * v:.1f}" if v >= 0.01 else f"{100 * v:.2g}" if v >= 1e-5
                     else "below 0.001")
    usable = (SPARE >= 2) & (host[(3, 0.01)] < tp.N - 1)                       # away from both ends
    factor = host[(3, 0.01)][usable] / host[(1, 0.01)][usable]
    pairs = [(n_i, s_i) for n_i, n in enumerate(GRID_N) if n >= 20
             for s_i, s_ in enumerate(GRID_S) if 2 * s_ in GRID_S]                # three windows at s, one at 2s
    gap = max(abs(grid[1][n_i, GRID_S.index(2 * GRID_S[s_i])] - grid[3][n_i, s_i]) for n_i, s_i in pairs)
    kva = lambda amps: 3 * tp.V * amps / 1000                                    # per transformer
    m = {"MatchHead": match, "MatchFactor": f"{match / tp.HEAD:.1f}", "SpareKVA": f"{kva(tp.HEAD):.0f}",
         "EquivKVA": f"{kva(tp.T + match - tp.HEAD):.0f}",
         "HostOne": f"{host[(1, 0.01)][i]:.0f}", "HostThree": f"{host[(3, 0.01)][i]:.0f}",
         "HostFactor": f"{host[(3, 0.01)][i] / host[(1, 0.01)][i]:.1f}",
         "HostFactorMin": f"{factor.min():.1f}", "HostFactorMax": f"{factor.max():.1f}",
         "SensGap": f"{100 * gap:.0f}",
         "QText": f"{Q_TEXT:g}", "QOverOne": pct(beh[1][qi, 0]), "QUpOne": pct(beh[1][qi, 2]),
         "QOverThree": pct(beh[3][qi, 0]), "QUpThree": pct(beh[3][qi, 2]),
         "RuleOne": pct(mc["one"][j]), "RuleChoice": pct(mc["choice"][j]), "RuleCoin": pct(mc["coin"][j]),
         "RuleCircuit": pct(mc["circuit"][j]), "RulePhase": pct(mc["phase-aware"][j]),
         "RuleRho": f"{100 * RHO_MC[j]:.0f}", "Samples": f"{SAMPLES:,}",
         "SoakTwo": f"{soak[2][ri]:.1f}", "SoakThreeB": f"{soak[3][ri]:.1f}", "SoakOneB": f"{soak[1][ri]:.1f}",
         "KeptThree": f"{100 * kept[ri]:.0f}", "KeptThreeHalf": f"{100 * kept[-1]:.0f}",
         "HostBinOne": f"{win_host[1]:.0f}", "HostBinTwo": f"{win_host[2]:.0f}",
         "HostBinThree": f"{win_host[3]:.0f}", "HostBinFour": f"{win_host[4]:.0f}"}
    data = {"match_head_A": match, "hosting": {f"{k}_{r}": v.tolist() for (k, r), v in host.items()},
            "spare_A_per_customer": SPARE.tolist(), "sensitivity": {k: v.tolist() for k, v in grid.items()},
            "behaviour_q": QS.tolist(), "behaviour": {k: v.tolist() for k, v in beh.items()},
            "rules_rho": RHO_MC.tolist(), "rules": {k: v.tolist() for k, v in mc.items()},
            "soak": {k: v.tolist() for k, v in soak.items()}, "kept_three": kept.tolist(), "macros": m}
    with open(OUT / "numbers.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, default=float)
    with open(OUT / "numbers.tex", "w", encoding="utf-8") as f:
        f.write("% Written by play/run_ieee_figures.py; do not edit.\n")
        f.writelines(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in m.items())
    return m


def main():
    if tp.check() or sim.check():
        sys.exit("a check of the model failed")
    match = fig_capacity()
    host = hosting()
    fig_hosting(host)
    grid = sensitivity()
    fig_sensitivity(grid)
    fig_load_ratio()
    beh = behaviour()
    fig_behaviour(beh)
    mc = rules()
    fig_rules(mc)
    soak, kept = benefits()
    fig_benefits(soak, kept)
    _, win_host = window_count()
    fig_windows(win_host)
    for key, value in numbers(match, host, grid, beh, mc, soak, kept, win_host).items():
        print(f"  \\{key:<14} {value}")


if __name__ == "__main__":
    main()
