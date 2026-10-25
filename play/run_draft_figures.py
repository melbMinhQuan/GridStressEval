"""Draft figures and numbers for doc/draft/draft_paper.tex, from the three-phase model with small, moderate and large
customers (play/three_phase.py; plain description: doc/draft/implementation.pdf). Section 4 (cost and utilisation) is
not made here.

  fig_steps              Sec. 3  solved by phase change / requires transformer upgrade against the share of moderate
                                 and large customers rho (p_M : p_L = 30 : 1), cloudy day (no PV)
  fig_upgrade_size       Sec. 3  room for extra current per phase that the transformer needs, cloudy day
  fig_policies           Sec. 5  soak against transformer upgrades: a cap on free power, free on all but D days
  fig_soak               Sec. 6  soak by season, one and three windows (2025 rooftop PV)
  fig_pv_infrastructure  Sec. 6  phase change and upgrade with 2025 PV (act on more than 10 days) and without
  fig_cloudy_days        Sec. 6  window PV on each day of 2025, and upgrades against the overload days tolerated
  numbers.json, numbers.tex      every number the draft quotes (LaTeX macros), so none is typed by hand

The run stops if a brute-force check of the model fails (three_phase.check). Writes doc/draft/figures/.
Run from the repo root:  python -m play.run_draft_figures
"""
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from play import config
from play import three_phase as tp

# ================================================================ INPUTS
RHO_LIN = np.linspace(0, 0.5, 201)                      # share of moderate + large customers on the x axes
RHO_BARS = (0.10, 0.20, 0.31, 0.40, 0.50)               # shares of the upgrade-size bars (0.31 = baseline)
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
NO_PV = (0, (4, 2))                                     # dashes: no PV (cloudy day)

plt.rcdefaults()                                        # three_phase imports the paper script, which sets its own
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


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {OUT / name}.pdf")


# ---------------------------------------------------------------- Sec. 3
def fig_steps():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    p = tp.mix(RHO_LIN)
    for ax, (k, title, _) in zip(axes, DESIGNS):
        _, pc, up = tp.steps(k, p)
        for y, name, short, color in ((pc, "solved by phase change", "phase change", PHASE),
                                      (up, "requires transformer upgrade", "upgrade", UPGRADE)):
            ax.plot(100 * RHO_LIN, y, color=color, label=name)
            label_end(ax, 100 * RHO_LIN[-1], y[-1], short, color, dy=4 if y[-1] > 0.5 and k == 3 else 0)
        ax.set_title(title.capitalize())
        rho_axis(ax)
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel("Probability (one transformer)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.subplots_adjust(wspace=0.45)
    save(fig, "fig_steps")


def fig_upgrade_size():
    names = {1: "no upgrade (1×)", **{s: f"{s}× room" for s in SIZES[1:-1]}, SIZES[-1]: f"≥{SIZES[-1]}× room"}
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    width, x = 0.36, np.arange(len(RHO_BARS))
    for j, (k, _, _) in enumerate(DESIGNS):
        shares = tp.upgrade_size(k, tp.mix(RHO_BARS), SIZES)
        bottom = np.zeros(len(RHO_BARS))
        for s in SIZES:
            ax.bar(x + (j - 0.5) * width, shares[s], width * 0.92, bottom=bottom, color=SIZE_COLORS[s],
                   edgecolor="white", linewidth=1.0, label=names[s] if j == 0 else None)
            bottom += shares[s]
        for xi in x:
            ax.text(xi + (j - 0.5) * width, -0.04, "one" if k == 1 else "three", ha="center", va="top", fontsize=6.5,
                    color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{100 * r:.0f}%" + (" (baseline)" if r == tp.RHO else "") for r in RHO_BARS])
    ax.set_xlabel("Moderate and large customers $\\rho$")
    ax.tick_params(axis="x", length=0, pad=14)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability (one transformer)")
    ax.set_title(f"Room for extra current per phase the transformer needs (today {tp.HEAD:.0f} A)")
    style(ax, grid="y")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "fig_upgrade_size")


# ---------------------------------------------------------------- Sec. 5
def policy_curves():
    """{"cap": (kW, upgrade, soak %), "days": (days, upgrade, soak %)} at the baseline mix, 2025 PV, acting on more than
    tp.TOLERATED_DAYS days: one window with free power capped, and one window cancelled on the cloudiest days."""
    p, limit = tp.mix(tp.RHO), tp.effective_limit(1)
    amps = CAP_CURVE * 1000 / tp.V
    cap = np.array([(tp.steps(1, p, limit, tp.capped(a))[2][0], tp.soak_one_window(p, a)) for a in amps])
    days = np.array([(tp.steps(1, p, tp.effective_limit(1, tp.TOLERATED_DAYS + d))[2][0],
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
    groups = list(tp.rp.SEASONS) + ["Year"]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    width, x = 0.36, np.arange(len(groups))
    for j, (k, name, color) in enumerate(DESIGNS):
        year, seasons = tp.soak_by_season(k)
        bars = ax.bar(x + (j - 0.5) * width, [seasons[s] for s in tp.rp.SEASONS] + [year], width * 0.92, color=color,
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
    p = tp.mix(RHO_LIN)
    for ax, (k, title, _) in zip(axes, DESIGNS):
        for limit, ls, lw, label in ((tp.effective_limit(k), "-", 1.6, "with 2025 PV"),
                                     (tp.T, NO_PV, 1.1, "no PV (cloudy day)")):
            _, pc, up = tp.steps(k, p, limit)
            ax.plot(100 * RHO_LIN, pc, color=PHASE, ls=ls, lw=lw, label=f"phase change, {label}")
            ax.plot(100 * RHO_LIN, up, color=UPGRADE, ls=ls, lw=lw, label=f"upgrade, {label}")
        ax.set_title(title.capitalize())
        rho_axis(ax)
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel("Probability (one transformer)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
    fig.subplots_adjust(wspace=0.15)
    save(fig, "fig_pv_infrastructure")


def tolerance_curves():
    """{k: (days,) upgrade probability at the baseline mix when the DNSP tolerates d overload days, d = 0..364}."""
    p = tp.mix(tp.RHO)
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
        tol_ax.axhline(tp.steps(k, tp.mix(tp.RHO))[2][0], color=color, lw=0.9, ls=NO_PV)
    tol_ax.axvline(tp.TOLERATED_DAYS, color=MUTED, lw=0.8, ls=":")
    tol_ax.set_yscale("log")
    tol_ax.set_ylim(floor, 1.5)
    tol_ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    tol_ax.set_xlim(0, 364)
    tol_ax.set_xlabel("Overload days tolerated per year")
    tol_ax.set_ylabel(f"Upgrade probability ($\\rho$ = {100 * tp.RHO:.0f}%)")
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
    return "0" if v == 0 else f"{v:.1f}" if v >= 1 else f"{v:.2g}"


def numbers(pol, curves, tolerance):
    """Every number the draft quotes: numbers.json (full precision) and numbers.tex (macros)."""
    p = tp.mix(tp.RHO)
    cloudy = {k: [v[0] for v in tp.steps(k, p)] for k, _, _ in DESIGNS}
    pv = {k: [v[0] for v in tp.steps(k, p, tp.effective_limit(k))] for k, _, _ in DESIGNS}
    sizes = {k: {s: v[0] for s, v in tp.upgrade_size(k, p, SIZES).items()} for k, _, _ in DESIGNS}
    half = {k: {s: v[0] for s, v in tp.upgrade_size(k, tp.mix(0.5), SIZES).items()} for k, _, _ in DESIGNS}
    soak = {k: tp.soak_by_season(k) for k, _, _ in DESIGNS}
    days, up = tolerance
    match = int(days[np.argmax(up[1] <= pv[3][2])]) - tp.TOLERATED_DAYS       # cancelled days: one window = three
    one_pct = int(days[np.argmax(up[1] < 0.01)])                                # tolerated days: one window < 1%
    window_pv = {k: float(np.sort(tp.window_pv(k))[tp.TOLERATED_DAYS]) for k, _, _ in DESIGNS}
    out = {"inputs": {"N_phi": tp.N_PHI, "N": tp.N, "T_A": tp.T, "head_A": tp.HEAD, "current_A": tp.CURRENT,
                      "rho": tp.RHO, "mix": p[0].tolist(), "pv_share": tp.PV_SHARE, "pv_kw": tp.PV_KW,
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
         "RhoBase": f"{100 * tp.RHO:.0f}", "PVShare": f"{100 * tp.PV_SHARE:.0f}", "PVkW": f"{tp.PV_KW:g}",
         "IPV": f"{tp.I_PV:.0f}", "Tolerated": tp.TOLERATED_DAYS, "Uptake": f"{100 * tp.rp.UPTAKE:.0f}",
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
        f.write("% Written by play/run_draft_figures.py; do not edit.\n")
        f.writelines(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in m.items())
    print(f"numbers: {OUT / 'numbers.tex'}")
    return m


def main():
    if tp.check():
        sys.exit("a brute-force check of play/three_phase.py failed")
    pol = tp.policies(CAP_KW, CANCELLED)
    curves, tolerance = policy_curves(), tolerance_curves()
    fig_steps()
    fig_upgrade_size()
    fig_policies(pol, curves)
    fig_soak()
    fig_pv_infrastructure()
    fig_cloudy_days(tolerance)
    for key, value in numbers(pol, curves, tolerance).items():
        print(f"  \\{key:<14} {value}")


if __name__ == "__main__":
    main()
