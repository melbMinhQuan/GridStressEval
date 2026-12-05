"""Load CDFs for doc/model/customer_mix.tex: one per appliance, each customer's total by convolution (base I_S in every
home), and one phase of N_PHI customers. All-on: every appliance a home has draws its full current.

Run from the repo root:  python -m figures.customer_mix   (writes doc/model/figures/fig_mix_*.pdf/png and tab_mix.tex)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import config

OUT = config.ROOT / "doc" / "model" / "figures"
N_PHI, LIMIT, I_S = config.N, config.T, config.CURRENT["S"]                 # 40 customers, 1000 A per phase, 20 A
I_M, I_L = config.THRESHOLD_M, config.THRESHOLD_L                           # 60 A, 100 A
c = config

# ---------- EVs and chargers (customer_mix.tex, Sections 4.1-4.2) ----------
P_L1 = c.P_EV * c.P_HOME                                                    # P(L1)
P_L2 = c.P_HOME * (c.P_N1 * c.P_L2_ONE_EV + (c.P_EV - c.P_N1))              # P(L2)
# one EV charges on one charger: 1 EV, L1 only; 1 EV, L1 + L2; >=2 EVs: L1 + L2, or two L2
EV = {0: 1 - c.P_EV * c.P_HOME, c.I_L1: c.P_N1 * c.P_HOME * (1 - c.P_L2_ONE_EV),
      c.I_L2: c.P_N1 * c.P_HOME * c.P_L2_ONE_EV, c.I_L1 + c.I_L2: (c.P_EV - c.P_N1) * c.P_HOME - c.P_TWO_L2,
      2 * c.I_L2: c.P_TWO_L2}

# ---------- Victorian households (Section 4.3) ----------
S_OWN, S_RENT = c.OWN / (c.OWN + c.RENT), c.RENT / (c.OWN + c.RENT)         # P(own), P(rent)


def households(year):
    """Victorian households, constant growth between the ABS 2021 and 2046 (Series II) values."""
    return c.H21 * (c.H46 / c.H21) ** ((year - 2021) / 25)


# ---------- reverse-cycle AC as the main system (Section 4.4) ----------
RC_OWN = c.RC_MAIN_OWN                                                      # P(RC | own)
RC_RENT = RC_OWN * c.RC_UNITS_RENT / c.RC_UNITS_OWN                         # P(RC | rent), Assumption 5
P_RC = S_OWN * RC_OWN + S_RENT * RC_RENT
AC = {0: 1 - P_RC, c.I_RC: P_RC}

# ---------- hot water (Section 4.6): one system per home ----------
P_ELEMENT = S_OWN * c.ELEMENT_OWN + S_RENT * c.ELEMENT_RENT
P_HEAT_PUMP = S_OWN * c.HEAT_PUMP_OWN + S_RENT * c.HEAT_PUMP_RENT
HOT_WATER = {0: 1 - P_ELEMENT - P_HEAT_PUMP, c.I_ELEMENT: P_ELEMENT, c.I_HEAT_PUMP: P_HEAT_PUMP}

# ---------- heater and pool (Sections 4.5, 4.7): (name, group, share of homes, current A) ----------
ITEMS = [
    ("Electric heater, portable or fixed", "Heater", c.HEATER, c.I_HEATER),
    ("Pool or spa", "Pool", c.POOLS_2022 / households(2022), c.I_POOL),
]


def pmf(values):
    """{current A: probability} -> array indexed by current."""
    x = np.zeros(max(values) + 1)
    for amps, p in values.items():
        x[amps] += p
    return x


def conv(*xs):
    out = np.array([1.0])
    for x in xs:
        out = np.convolve(out, x)
    return out


def conv_n(x, n):
    out = np.array([1.0])
    for _ in range(n):
        out = np.convolve(out, x)
    return out


def items(group=None):
    return [pmf({0: 1 - p, a: p}) for _, g, p, a in ITEMS if group is None or g == group]


def extra():
    """One customer's appliance current (index = A), without the base."""
    return conv(pmf(EV), pmf(AC), pmf(HOT_WATER), *items())


def customer():
    """One customer's total current (index = A): base I_S plus the appliances."""
    return np.r_[np.zeros(I_S), extra()]


# ---------- figures ----------
INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e6e6e3", "#2a78d6"
plt.rcdefaults()
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6, "lines.linewidth": 1.6,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "grid.color": GRID, "grid.linewidth": 0.5, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def style(ax):
    ax.grid(True)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def step_cdf(ax, x, color, label=None, start=0, end=None):
    amps = start + np.arange(len(x))
    end = amps[-1] + 5 if end is None else end
    ax.step(np.r_[amps, end], np.r_[np.cumsum(x), 1], where="post", color=color, label=label)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {OUT / name}.pdf")


def fig_appliances():
    groups = [("EV", pmf(EV), "#2a78d6"), ("AC", pmf(AC), "#eb6834"),
              ("Electric heater", conv(*items("Heater")), "#eda100"), ("Hot water", pmf(HOT_WATER), "#1baf7a"),
              ("Pool", conv(*items("Pool")), "#e87ba4")]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for label, x, color in groups:
        step_cdf(ax, x, color, label, end=50)
    ax.set(xlim=(0, 50), ylim=(0, 1.02), xlabel="Current (A)", ylabel="P(current ≤ x)")
    style(ax)
    ax.legend(loc="lower right")
    save(fig, "fig_mix_appliances")


def fig_total():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    step_cdf(axes[0], customer(), BLUE, end=120)
    step_cdf(axes[1], conv_n(extra(), N_PHI), BLUE, start=N_PHI * I_S)
    axes[0].set(xlim=(0, 120), ylim=(0, 1.02), xlabel="Current (A)", ylabel="P(current ≤ x)", title="Customer")
    axes[1].axvline(LIMIT, color=MUTED, lw=0.8, ls="--")
    axes[1].set(xlim=(N_PHI * I_S - 20, 1500), ylim=(0, 1.02), xlabel="Current (A)", title="Phase")
    for ax in axes:
        style(ax)
    save(fig, "fig_mix_total")


def pct(p):
    """Probability as a LaTeX percentage: 0, below 0.01%, above 99.9%, or rounded."""
    if p <= 0:
        return "0"
    if p < 1e-4:
        return "$<0.01$\\%"
    if p > .999:
        return "$>99.9$\\%"
    return f"{100 * p:.2f}\\%" if p < .01 else f"{100 * p:.1f}\\%"


def table():
    c = customer()
    cdf = np.r_[np.cumsum(c), np.ones(I_L)]                                 # F(x) = 1 beyond the largest current
    room = LIMIT - N_PHI * I_S
    p_phase = conv_n(extra(), N_PHI)[room + 1:].sum()
    r = dict(mean=np.arange(len(c)) @ c, p_s=cdf[I_M - 1], p_m=cdf[I_L - 1] - cdf[I_M - 1], p_l=1 - cdf[I_L - 1],
             phase=p_phase, some=1 - (1 - p_phase) ** 3, up=conv_n(extra(), 3 * N_PHI)[3 * room + 1:].sum())
    lines = ["\\begin{tabular}{@{}ccccc@{}}", "\\toprule",
             "Mean current (A) & $P_S$ & $P_M$ & $P_L$ & Some phase over 1000 A\\\\", "\\midrule",
             f"{r['mean']:.1f} & {pct(r['p_s'])} & {pct(r['p_m'])} & {pct(r['p_l'])} & {pct(r['some'])} \\\\",
             "\\bottomrule", "\\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_mix.tex").write_text("% Written by figures/customer_mix.py; do not edit.\n" + "\n".join(lines) + "\n")
    print(f"table: {OUT / 'tab_mix.tex'}")
    return r


if __name__ == "__main__":
    fig_appliances()
    fig_total()
    r = table()
    print(f"mean {r['mean']:.1f} A | P_S {r['p_s']:.4f} P_M {r['p_m']:.4f} P_L {r['p_l']:.5f} | "
          f"P(phase > {LIMIT} A) {r['phase']:.4g}  some phase over {r['some']:.4g}  upgrade (lower bound) {r['up']:.4g}")
