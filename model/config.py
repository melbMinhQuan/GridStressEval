"""Model inputs and data paths."""
from pathlib import Path

N = 40                                            # customers per phase
T = 1000                                          # phase current limit, A
CURRENT = {"S": 20, "M": 40, "L": 100}            # A per customer inside its free window
V = 240                                           # V; load P_j = V * I_j
VIC_CUSTOMERS = 2_900_000                         # approx. VIC electricity customers

# ---------- customer mix: doc/model/customer_mix.tex (all-on; Victoria, EVs Australia) ----------
THRESHOLD_M, THRESHOLD_L = 60, 100                # A: moderate and large customers in the mix (base CURRENT["S"])
P_EV, P_N1 = 0.01934, 0.01554                     # P(e=1), P(N=1) (Section 4.1)
P_HOME = 0.93                                     # P(home | N>=1): EV owners who can charge at home (EVC 2025 p.11)
P_L2_ONE_EV = 0.50                                # P(L2 | N=1, home) (EVC 2024 p.9, 2025 p.11)
P_TWO_L2 = 0.0                                    # input: P(L2 = 2), homes with two L2 chargers
OWN, RENT = 768_730 + 862_658, 681_419            # Census 2021, Victoria: owned (outright, mortgage), rented
H21, H46 = 2_540_500, 3_772_200                   # ABS projected households, Victoria, 2021 and 2046 (Series II)
RC_MAIN_OWN = 0.62 * 1275 / 1500                  # JWS 2021 Q15 p.40: reverse-cycle is the main cooling system
RC_UNITS_OWN, RC_UNITS_RENT = 0.52, 0.43          # JWS 2021 Q13 p.39, I10 p.87: reverse-cycle room units
HEATER = 0.11 + 0.03                              # JWS 2021 Q13 p.39: portable + fixed electric heater
ELEMENT_OWN, ELEMENT_RENT = 0.14, 0.20            # JWS 2021 Q24 p.67, I12 p.89: electric storage hot water
HEAT_PUMP_OWN, HEAT_PUMP_RENT = 0.04, 0.07        # JWS 2021 Q24 p.67, I12 p.89: heat pump hot water
POOLS_2022 = 200_783                              # VAGO 2023 p.13: private pools and spas, September 2022
I_L1, I_L2 = 10, 32                               # A: Level 1 (10 A outlet), Level 2 (32 A Type 2)
I_RC = 8                                          # A: Energy Rating median, reverse-cycle 1,893-1,920 W at 230 V
I_HEATER, I_ELEMENT, I_HEAT_PUMP, I_POOL = 10, 15, 5, 5   # A: 10 A outlet; the others approximate

ROOT = Path(__file__).resolve().parents[1]
ROOFTOP_CSV = ROOT / "script" / "data" / "AEMO_VIC1_rooftop_2025_5m.csv"   # python script/pull_rooftop_aemo.py
DEMAND_CSV = ROOT / "script" / "data" / "NEM_VIC1_demand_2025_5m.csv"      # python script/pull_demand_5m.py
BASE_LOAD_FILE = ROOT / "script" / "data" / "base_load_2013.npz"        # python script/base_load.py
BASE_CONDITION = "window_cold"                    # measured base histogram used: {window, evening}_{cold, mild, hot}
SLOTS = 288                                       # 5-minute slots per day
DT = 24 / SLOTS                                   # hours per slot


def load_kw():
    """P_j = V * I_j in kW per customer."""
    return {j: V * amps / 1000 for j, amps in CURRENT.items()}
