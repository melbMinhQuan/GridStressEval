# Revisions: from the two source documents to the IEEE paper

`power_saver_alternative.tex` / `.pdf` merges two documents into one IEEE conference paper (IEEEtran,
two-column, US letter, 7 pages) written to persuade distribution network service providers (DNSPs):

- **Source A**, the proposal *Reducing the cost of midday solar-soak tariff* (Andrew, Nguyen, Razzaghi,
  Sept 2026): `doc/references/Grid_Stress_under_Power_Saver_Plan (1).pdf`.
- **Source B**, the *Multi-Interval Report* (Nguyen, Oct 2026): `doc/power_saver_intervals_report.tex`.

The paper compares **three free windows (the proposal) with one window (the policy)** only. This file records
every change from the sources and the reason for it. Sections 1–7 describe the first draft. Section 8 covers
the second round (13 Oct 2026), which changed how soak is counted. Section 9 covers the third round (13 Oct
2026), which scales the counted load by Victoria's demand.

## 1. Where each part came from

| Paper section | Source | Change |
| --- | --- | --- |
| Abstract, I Introduction | A abstract, §1 | Policy facts verified and cited; literature added |
| II Proposed scheme | A §1, §5, §6 | Three windows defined; DNSP assignment versus free choice argued |
| III Analytical insight | A §2 "Trivial case" | Corrected (see §3 below); free-choice case added |
| IV Circuit model | B §1–2, §3.2.1 | Restricted to K = 1 and K = 3; soak counted while a window is open (§8) |
| V Case study | B §3.1 | Data rebuilt from AEMO with corrected timing (§4) |
| VI Results | B §3.2 and heat map | Two-window results removed; every figure redrawn (§5, §8) |
| VII Discussion | A §4, §7, plus new | Value to DNSPs, implementation path, alternatives, limitations |
| VIII Collaboration | A §8 and its question lists | Kept nearly verbatim |

Not carried over: A §3 ("More realistic case", a voltage-drop Monte Carlo that was planned but has no
results). It now appears only as the limitation that voltage is not modelled.

## 2. Scope: three windows against one

- The two-window design is removed from every figure, table and sentence. Under the all-on assumption it
  overloads exactly as many circuits as three windows; the paper explains why: a customer in the default
  window overlaps both relief windows, so the gain comes from the relief windows.
- In Fig. 3, *best soak* has no marker of its own: it is the end of the Pareto frontier (§8). It remains in
  Table III.

## 3. Corrections to Source A

| Item | Source A | Paper |
| --- | --- | --- |
| Ratio formula | p₂/p₃ = 3(1−p)/((N−3)p) | 3(1−p)/((N−2)p), since C(N,2)/C(N,3) = 3/(N−2) |
| Upgrade probability | P(K = 2), P(K = 3) ("probability of three") | Tails P(K ≥ 2), P(K ≥ 3) ("at least three") |
| p = 0.1%, N = 33 | 5e-4 / 5e-6, ratio 100 | 5.2e-4 / 5.3e-6, ratio 97 |
| p = 0.1%, N = 20 | 1.9e-4 / 1.1e-6, ratio 166 | 1.9e-4 / 1.1e-6, ratio 167 |
| p = 1%, N = 33 | 0.05 / 0.005, ratio 10 | 0.043 / 0.0044, ratio 9.9 |
| p = 1%, N = 20 | 0.018 / 0.0011, ratio 16.5 | 0.017 / 0.0010, ratio 16.8 |

- **Free choice is quantified.** A §5 says that total customer choice loses most of the benefit. The paper
  gives P_c = ½P(K = 2) + P(K ≥ 3) ≈ P₁/2: choice halves upgrades, while DNSP assignment cuts them 8- to
  167-fold (Table I).
- **Figure 1 restored.** A's Figure 1 is blank in the PDF (the image was missing at compile time). It is
  redrawn from the paper's model and replaces the old `doc/vis/fig1_proposal.png`.
- **Drafting notes removed.** These were the first-person notes ("I could do the arithmetic in my head",
  "I'll have to talk to someone"), the broken reference "Section ??", the stray `sec:solar` label, and
  typos ("for :", "discuses", "ike", "retails").
- **Policy facts.** A's "the federal government has recently mandated…" is replaced by verified facts:
  - The federal Solar Sharer Offer has applied in NSW, South-East Queensland and SA since 1 July 2026, with
    free periods of 11:00–14:00 and 12:00–15:00 and a reasonable-usage charge above 24 kWh (AER fact sheet,
    May 2026).
  - Victoria's own **Midday Power Saver** has offered 11:00–14:00 free since 1 Oct 2026, to 2.6 million
    eligible households (Premier's release, 28 May 2026).

  The case study is Victorian, so the paper names both offers. The AER fact sheet also states that retailers
  have no discretion over the free periods, so the proposal needs a rule change; the paper says so.

## 4. Data rebuilt from AEMO, with a 30-minute timing correction

- **Why rebuild.** Source B used Open Electricity CSVs (`script/data/`), which are gitignored, and no API key
  was available. The new `script/pull_rooftop_aemo.py` pulls the same quantity from AEMO's public MMSDM
  archive (table ROOFTOP_PV_ACTUAL, MEASUREMENT type, VIC1, 2025). It needs no key.
- **The pipeline reproduces Source B exactly.** `python -m play.run_paper_figures --align start --check`
  passes 13 of 13 checks: X̂ = 2,380 MW, u = 12.8%, both overloads, both soaks, every season, every window,
  and the strategy table. So Open Electricity's 5-minute series equals AEMO's values with each
  interval-**end** label used as the interval **start**. (`--check --align start` keeps Source B's soak
  accounting, so it still reproduces the report after the change of §8.)
- **That labelling is 30 minutes late.** AEMO's INTERVAL_DATETIME is time-ending: each monthly file runs from
  00:30 to 00:00 of the next month.
  - Correct placement: the mean 2025 profile is centred at **12:20 AEST**, which is the mean solar noon at
    145°E.
  - Open Electricity's placement: centred at **12:50**.

  The paper uses the correct placement.

Impact of the correction (Source B → first draft). The soak values here use Source B's accounting (10:00–15:00
for both designs); §8 replaces it.

| Quantity | Source B | First draft |
| --- | --- | --- |
| One window, summer / autumn | 11:30–14:30 | 11:00–14:00 (the mandated window) |
| One window, winter / spring | 11:00–14:00 | 10:30–13:30 |
| Three windows, summer / autumn | 10:00–13:00, 11:30–14:30, 13:00–16:00 | 09:30–12:30, 11:00–14:00, 12:30–15:30 |
| Three windows, winter | 10:00–13:00, 11:00–14:00, 13:00–16:00 | 09:30–12:30, 10:30–13:30, 12:30–15:30 |
| Three windows, spring | 09:30–12:30, 11:00–14:00, 12:30–15:30 | 09:00–12:00, 10:30–13:30, 12:00–15:00 |
| Soak, one window (u = 10 / 13 / 20%) | 70.2 / 84.0 / 98.5 | 70.0 / 83.8 / 98.5 |
| Soak, three windows, lowest overload | 69.3 / 83.3 / 98.8 | 69.2 / 83.2 / 98.9 |
| Soak by season, one window | 74.0 / 90.9 / 97.3 / 81.0 | 73.4 / 90.6 / 97.2 / 81.3 |
| Soak by season, three windows | 73.1 / 90.4 / 97.1 / 80.3 | 72.5 / 90.2 / 97.1 / 80.6 |
| Overload, one / three windows | 79.6% / 4.2% | 79.6% / 4.2% (no solar input) |
| Best soak, three windows (u = 13%) | 6/94/0 | 0/100/0 (both 79.6% overload) |

The corrected windows match A's suggestions: 9:30–12:30 and 12:30–15:30, or 9–12 and 12–3 in spring.

## 5. Figures: one geometry, comparable scales

Source B's panels were scaled independently, so panels placed side by side could not be compared by eye.
Examples:

- The power axes ran −0.5–3, 0–3, 0–3.5 and 0–4.5 GW in different figures.
- In the strategy figure, the uptake panels spanned 70–100, 80–100 and 97–102%, and the enlarged panels
  spanned 1.6, 1.6 and 0.8 points.
- In the trade-off figure, the panels spanned 0–80, 10–90 and 30–100%, and the enlarged panels spanned 6, 6
  and 5 points.

Rules now enforced in code (`play/run_paper_figures.py`):

- **Widths.** Figures are exactly IEEEtran's column (3.49 in) or text (7.14 in) width, so the Times text
  prints at 7–8 pt, matching the body.
- **Hour-of-day panels.** Every one is 1.42 × 1.12 in with axes 06–18 h and 0–4.5 GW, in Figs. 1 and 2
  alike.
- **Panels side by side** share their axes. Full rows span 0–100% on both axes. Enlarged rows share one span
  and are re-centred, never re-scaled.
- **Colour.** Grey is one window and orange is three windows, in every figure. Customer classes use a
  separate violet ordinal ramp. The palette was validated for colour-vision deficiency (blue and orange
  pass); grey is the neutral baseline by design and gets secondary encoding (marker shape, labels).
- **Output.** Vector PDF is used in LaTeX; PNG previews sit beside each file.

| Paper figure | Replaces | What it shows now |
| --- | --- | --- |
| Fig. 1 concept | A Fig. 1 (blank) | The model's load by customer class while a window is open (annual means); dotted line at the three-window peak across both panels (§8, §9) |
| Fig. 2 seasons | B Figs 1, 2, 5 (`fig1_solar`, `fig1b_load`, `Evidence_for_seasonal_weights`) | (a) PV + band + window strip (windows no longer drawn at negative power); (b) loads while a window is open, scaled by each season's demand weight (in the title), one vs three (§9) |
| Fig. 3 strategies | B Fig. 4 (`fig2_allocation_scatter`) | Shared axes; enlarged row with one span; Pareto frontier of the three-window allocations (§8) |
| Fig. 4 customer mix | B Figs 3, 6 (`fig2b_load_scale`, `fig2_tradeoff_scale`) | Overload against soak as ρ grows to 50%, mixes labelled (§8) |
| Fig. 5 upgrades | B Fig. 7 (`fig3_upgrade_heatmap`) | Upgrades per 100 circuits, one and three windows, and upgrades avoided, by p_M, p_L and N (§8) |

## 6. Reporting and reliability

- **Generated numbers.** Every number in the text and every data table is generated:
  `figures/numbers.tex` (macros such as `\OverloadOne`) and `figures/tab_*.tex`. Nothing is typed by hand.
  The upgrades figure's values are also written to `figures/fig4_upgrades.csv`.
- **Evidence checks.** The run stops unless 35 checks pass, covering:
  - the data: 365 × 288 values of rooftop PV and of demand, the centroid at solar noon, and the windows;
  - the demand weights: one per season, averaging 1 over the year, winter highest and autumn lowest;
  - the model: the worked example of §8 (currents and counted hours);
  - the invariants:
    - overload is the same at every uptake;
    - three windows never overload more circuits at any mix, or need more upgrades in Fig. 5;
    - soak + excess is the same for every allocation of a design;
    - no plotted strategy beats the Pareto frontier;
    - the ringed strategy is the one closest to the ideal;
    - Fig. 1's least-excess allocation is the lowest-overload one;
  - every qualitative sentence in the results.
- **Free choice** (random allocation) stays reported as the best of 300 draws, as in Source B (the authors'
  choice). The paper words it as "even the best of 300". For context:
  - the best draw is seed-sensitive, 32.8–37.5% across seeds 7–11;
  - the median of the cloud is stable, 58.4–60.0%, pooled 59.0% (5–95%: 44.5–70.1%);
  - Fig. 3 shows all 300 draws.
- **Random draws.** The script replays Source B's random stream: it draws the two-window strategies and
  discards them. So the three-window draws, and the 36.0%, are exactly the report's.

## 7. For the authors to confirm before sending

- **Affiliations.**
  - Andrew and Nguyen are listed at the University of Melbourne: Nguyen from the repository's email domain,
    Andrew from his unimelb profile.
  - Razzaghi is listed at Monash University, Dept. of Electrical and Computer Systems Engineering, from his
    Monash profile.
  - Add e-mail addresses if wanted.
- **Policy pages.** These were accessed on 12 Oct 2026. energy.vic.gov.au refused automated access, so its
  details were corroborated from the Premier's release and secondary sources. The 24 kWh cap is cited for
  the SSO only.
- **Parameters.** The circuit parameters (N, T, currents, mix) are Source B's illustrative values, and the
  paper says so.
- **Time zone.** Windows are evaluated in AEST; the offers specify local time.
- **Length.** The paper is 7 pages. Venues with a 6-page limit (e.g. AUPEC) would need trimming.

## 8. Second round (13 Oct 2026): soak counted while a window is open

### The rule (authors' decision)

While **at least one** of a design's windows is open, the whole circuit counts: small customers, and moderate
and heavy customers whose own window is closed (they draw I_S). When no window is open, nothing counts. Soak
and excess are shares of the rooftop PV in **08:00–16:00**, the span that contains every window, the same for
both designs. Source B instead counted every design's load over 10:00–15:00, open window or not.

Worked example, checked in code: 20 small, 10 moderate and 10 heavy customers; windows 09:30–12:30,
11:00–14:00 and 12:30–15:30; moderate and heavy customers both split 2/6/2.

| Time | Customers drawing their own current | Circuit current | Counted |
| --- | --- | --- | --- |
| 09:00–09:30 | 40 small | 800 A | no (no window open) |
| 09:30–11:00 | 36 small, 2 moderate, 2 heavy | 1,000 A | yes |
| 11:00–12:30 | 24 small, 8 moderate, 8 heavy | 1,600 A | yes |
| 12:30–14:00 | 24 small, 8 moderate, 8 heavy | 1,600 A | yes |
| 14:00–15:30 | 36 small, 2 moderate, 2 heavy | 1,000 A | yes |
| 15:30–16:00 | 40 small | 800 A | no |

With one window (11:00–14:00) the same circuit draws 1,800 A (20 small, 10 moderate, 10 heavy) and counts only
then. Three windows are therefore counted for six hours a day and one window for three, in every season.

Consequences:

- Counted hours are fixed by the windows, so the counted energy (soak + excess) is the same for every
  allocation of a design. For a given design, **least excess = most soak**. The lowest-overload allocation
  maximises soak among the splits that keep circuits within their limit, so it also has the least excess
  among them.
- The overload results do not change (the all-on stress test has no solar input): 79.6% → 4.2%.
- Soak and excess change a lot, and the paper's wording changes with them:

| At u = 13%, baseline mix | First draft (10:00–15:00) | Now (open windows, % of 08:00–16:00) |
| --- | --- | --- |
| Soak, one / three windows | 83.8 / 83.2 | 40.0 / 69.9 |
| Excess, one / three windows | 15.6 / 14.6 | 8.0 / 13.9 |
| Soak by season, one window | 73.4 / 90.6 / 97.2 / 81.3 | 34.0 / 44.3 / 50.3 / 37.5 |
| Soak by season, three windows | 72.5 / 90.2 / 97.1 / 80.6 | 59.8 / 77.5 / 86.0 / 66.5 |
| Excess by season, three windows | (not reported) | 3.3 / 15.8 / 43.1 / 7.7 |
| Peak of the tariff load, one / three | 615 / 444 MW added | 2,425 / 2,254 MW in total |

  The first draft said three windows cost "only 0.6 points" of soak. Now three windows soak more, because
  they are counted for twice as long, though less per open hour than one window at peak solar. They also
  leave more excess, mostly in winter. The paper states this in Sections IV-C, VI-A and the limitations, and
  the abstract no longer claims a small soak loss.

### Figures and tables

- **Fig. 1** is redrawn from the model's actual load, by customer class at full current:
  - small and idle customers × I_S;
  - moderate customers in an open window × I_M;
  - heavy customers in an open window × I_L.

  It is drawn only while a window is open. The white seam lines between windows are gone. The dotted line at
  the three-window peak runs across both panels. The three-window allocation is the lowest-overload one, the
  least excess among overload-safe allocations. The legends sit inside the panels.
- **Fig. 2(b)** draws the loads only while a window is open.
- **Fig. 3** adds the **Pareto frontier** of the three-window allocations at each uptake. It is traced from the
  lowest-overload allocation, the way the best-soak strategy is built:
  - at each step, one composition moves to the split that buys the most soak per unit of added overload
    (moves that add none come first);
  - the trace stops when soak can rise no further, at the best-soak allocation.

  The frontier is the non-dominated set of that path and the plotted strategies. An evidence check confirms
  that no strategy beats the path by more than 0.05 points. The frontier is nearly flat: beyond the
  lowest-overload allocation, soak rises by at most 0.1 point at any uptake. At u = 13%, even that needs 26.4%
  of circuits to overload.
- **Fig. 4** is now overload (x) against soak (y), one curve per design.
  - ρ = p_M + p_L runs from 2.5% to 50% in steps of 2.5%, with p_M : p_L = 30 : 1, stated in the plot.
  - Circles are labelled at 10, 20, 40 and 50%, and a diamond marks the baseline 31%. A circle at 30% would sit
    on the diamond, so there is none.
  - The soak axis spans 30–80% so the clustered three-window points separate (25–75% after §9's scaling).
    Overload spans 0–100%, as in Fig. 3.
  - It is a column figure; the uptake sensitivity stays in the strategy table.
- **Fig. 5** is the "v11" matrix chosen by the authors, replacing the ratio heat map:
  - it shows upgrades per 100 circuits with one window and with three, and the **upgrades avoided per 100
    circuits** (U_one − U_three);
  - it covers p_M = 0–50% (rows), p_L = 0–1.5% (columns) and N = 20–80 (panels), with every value printed to
    two significant figures below 10.

  An absolute difference stays between 0 and 100, whereas the old ratio exploded (1,000+) wherever U_three
  was tiny. The paper script now draws it, so `play/run_upgrade_variants.py` and its `variants/` folder were
  removed after confirming the values are identical (96 rows).
- **Table IV** (allocation strategies) now sits directly after Fig. 3. It shares one page-wide float with
  Table V, so the two tables appear side by side right below Fig. 3. A footnote gives the split and overload
  at the other uptakes where they differ.
- **Table V** gives soak and excess by season.
- After §9 removed the window table, these two are Tables III and IV.

### Text and length

- **Rewritten.** The abstract, Section IV-C (counting rule and equations), IV-D (Pareto frontier), VI-A/B/C, the
  limitations and the conclusion.
- **Removed.** These macros were dropped with their claims: `SoakLoss`, `SoakLossMWh`, `AddedPeak*`,
  `SeasonGapMax`, `MixSoakGap`, `MixExcessCut`, `Heat*` and `BestSoakNote`.
- **Kept to 7 pages** by tightening, not by dropping results:
  - the contributions list is inline;
  - "Convenience" and "Upstream effects" are merged;
  - captions are shorter;
  - Fig. 5 is more compact (panels 0.80 in tall);
  - the Fig. 1 and Fig. 4 legends are inside the plots.
- **`--check`.** The paper's published values in `--check` (`EXPECTED["end"]`) are set from this verified run.
  `--align start --check` (Source B's accounting) still passes 13 of 13.

## 9. Third round (13–14 Oct 2026): the counted load follows Victoria's demand

### Decision (authors)

The load counted for soak is scaled by **one weight per season, γ_s, from Victoria's underlying demand**:

| Summer | Autumn | Winter | Spring |
| --- | --- | --- | --- |
| 1.016 | 0.947 | 1.083 | 0.954 |

Each weight is the season's mean underlying demand over 08:00–16:00 divided by the year's mean over the same
hours (6,215 MW), so the weights average 1 over the year and the calibrated uptake stands. The whole tariff load
is scaled while a window is open: everyone's base load and the window loads alike. The overload test is not
scaled; it stays the all-on stress case. The paper writes the weight γ_s; the authors called it s(t), but s is the
season index in the paper.

How the decision was reached, all on 13–14 Oct:

1. **Four options shown, with underlying demand:** none, a seasonal constant, a seasonal 5-minute profile and a
   daily 5-minute profile.
2. **Operational demand chosen first.** The authors first chose operational demand ("pure" demand, with no
   rooftop PV added back), as a seasonal 5-minute profile. It was built into the paper. That profile dips at
   midday, down to 0.78, and turns up at the end of the afternoon, because operational demand is net of the
   rooftop PV that supplies homes behind the meter. It also put winter 27% above the mean and summer 12%
   below.
3. **Underlying demand adopted.** Underlying demand (operational + rooftop PV) counts that hidden consumption,
   so the authors switched to it. Its seasons sit within ±8% of each other, and its 5-minute profile is nearly
   flat over the windows.
4. **Four constants chosen** over the 5-minute profile.

The options script (`play/run_scaling_options.py`) was removed once the paper pipeline took over the scaling.

### Data

- **Operational demand.** `script/pull_demand_5m.py` pulls VIC1 `demand` (and `demand_gross`, unused) for 2025
  from Open Electricity's v4 API: 13 requests, 105,120 rows, `script/data/NEM_VIC1_demand_2025_5m.csv`. The API
  key is read from `OPENELECTRICITY_API_KEY` only and is not stored anywhere in the repository.
- **Timing.** `demand` equals AEMO's TOTALDEMAND at the same label in 100% of intervals (checked against AEMO
  PRICE_AND_DEMAND, January and July 2025). AEMO labels by interval end, so each value is moved 5 minutes
  earlier, to the interval it describes. This is the same kind of lag as Open Electricity's rooftop series
  (§4).
- **Underlying demand** = operational demand + AEMO rooftop PV (the paper's series, correctly placed).
  - The half-hourly PV is interpolated through its half-hour midpoints before it is added. As 30-minute steps
    on a 5-minute series it would leave a sawtooth.
  - Without the interpolation, two weights change in the third decimal (1.082, 0.955). The authors chose the
    interpolated values.
- **Why `demand_gross` is unused.** It is not operational demand plus correctly placed rooftop PV:
  - at night it exceeds `demand` by 200–300 MW with no PV;
  - at 18:00 in January the gap is 1,024 MW against 478 MW of PV.

### Implementation

- **Model.** `play/run_participation.py` has a new option, `LOAD_WEIGHTS` ({season: weight per slot}, default
  None). When set:
  - `net()` scales the counted load by it;
  - `soak_curve()` scales `base + X` slot by slot, so the optimiser maximises the same soak.

  With the default the model is unchanged: `--align start --check` still reproduces Source B, 13 of 13.
- **Paper pipeline.** `play/run_paper_figures.py` builds the underlying demand and the four weights, and sets
  them before any computation. Every strategy, sweep, frontier and figure then uses them.
- **Soak + excess.** With one weight per season, soak + excess (the counted energy) is again the same for every
  allocation of a design. "Least excess = most soak" holds exactly, and its evidence check and its sentence in
  Section IV-C are back. They had been removed while the 5-minute profile was in use.
- **Fig. 1.** It draws annual means. The weights average 1 over the year, so its loads are unscaled; an evidence
  check confirms it. Its three-window allocation is computed as the least-excess one among overload-safe
  allocations and equals the lowest-overload one; an evidence check confirms that too.
- **Evidence checks** now number 35, including:
  - the weights: one per season, averaging 1;
  - winter has the highest weight and autumn the lowest (Table II quotes the range autumn–winter).

### Effect (u = 13%, baseline mix, lowest overload)

| Quantity | No scaling (second round) | Four weights (final) |
| --- | --- | --- |
| Overload, one / three windows | 79.6% / 4.2% | 79.6% / 4.2% (not scaled) |
| Soak, one / three windows | 40.0 / 69.9 | 39.7 / 69.3 |
| Excess, one / three windows | 8.0 / 13.9 | 8.3 / 14.6 |
| Soak by season, one window | 34.0 / 44.3 / 50.3 / 37.5 | 34.5 / 43.2 / 50.8 / 36.4 |
| Soak by season, three windows | 59.8 / 77.5 / 86.0 / 66.5 | 60.6 / 75.3 / 87.0 / 64.3 |
| Excess by season, three windows | 3.3 / 15.8 / 43.1 / 7.7 | 3.4 / 13.1 / 52.8 / 6.5 |
| Peak of the tariff load (Fig. 1), one / three | 2,425 / 2,254 MW | 2,425 / 2,254 MW (annual means) |
| Soak, three windows, u = 10 / 20% | 58.5 / 82.7 | 57.9 / 82.6 |
| Best soak (u = 13%): split, overload | 13/71/16, 26.4% | 13/74/13, 30.9% |
| Soak gain beyond lowest overload (frontier) | ≤ 0.1 point | ≤ 0.1 point |
| Fig. 4 at ρ = 50%, three / one window | 61.6%, 73.1% soak / 99.9%, 42.9% | 61.6%, 72.5% / 99.9%, 42.6% |

The annual results barely move. Winter, weighted 1.083, gains excess: 52.8% of winter's PV with three windows.
Every qualitative sentence of the second round still holds, and each is re-checked by the evidence checks.

### Paper changes

- **Section IV-C.** γ enters the soak and excess equations, and the "soak + excess is fixed by the windows"
  sentence is back.
- **Section V-A**, now "Rooftop PV and Demand Data", describes the operational demand, its timing, the
  underlying demand and the four weights (macros `\WeightSummer` … `\WeightSpring`, `\DemandMean`).
- **Table II** gains D_d(t) and γ_s. References gain the Open Electricity API (added 13 Oct 2026, from the API
  used for the pull).
- **Abstract and introduction** say the model uses AEMO's rooftop-PV *and demand* data.
- **Fig. 2** keeps two rows: (a) PV and windows, (b) loads scaled by γ, with each season's γ in its panel title.
  The weight row used for the 5-minute profile was dropped, since a constant per season is a flat line.
- **Fig. 1's caption** notes annual means.
- **Limitations** now say the weights scale each season by the state's underlying demand (with commercial
  load), not by measured household load, and do not vary within the day.
- **Old Table III** (window start times) stays removed. Fig. 2(a)'s strip shows the windows, and the winter and
  spring start times are in the text (macros `\WindowOneWinter`, `\StartsWinter`, `\StartsSpring`; an evidence
  check confirms that winter and spring share the single window). The strategy and season tables are therefore
  Tables III and IV.
- **Layout, kept to 7 pages with no overfull or underfull pages:**
  - Fig. 3, the table pair and Fig. 4 are defined just before the Results heading, so Fig. 4 no longer holds
    Fig. 5 back.
  - Fig. 4 is 0.23 in shorter, with a two-line caption, so the Results heading fits beneath it.
  - Fig. 5 is more compact, with two-line row labels.
  - A few sentences were tightened.
- **`--check`.** The published values for `--check` (`EXPECTED["end"]`) are updated. Both `--check` runs pass
  13 of 13.

## 10. Fourth round (14 Oct 2026): restructured after a reference paper

The authors asked for the structure of Liu et al., *Using OPF-Based Operating Envelopes to Facilitate
Residential DER Services* (`OPF-BasedOperatingEnvelopes-FinalWatermark.pdf`). The paper is now 6 pages:

| Section | Content |
| --- | --- |
| Abstract | No closed-form claim, no excess, no data request (those sections are gone) |
| Index Terms | Left empty for now |
| I Introduction | Unchanged, except a numbered contributions list (i–iii) as in the reference |
| II Proposed Scheme | Unchanged; free-choice paragraph no longer points to the analytic section |
| III Problem Formulation | A. Circuit Model (customers, windows, current, state load); B. Objectives (overload, soak, distance to the ideal, strategies, Pareto frontier, closest to the ideal) |
| IV Case Study | Parameters (Table I), data, windows, uptake; then D. Allocation Strategies (Fig. 3, Table II, analysis), E. Customer Mix and Uptake (Fig. 4), F. Upgrades by Circuit Size and Mix (Fig. 5) |

Removed for now:
- the old Section III, the analytical insight on heavy users only, with its table;
- the old subsection V-B, Parameters (its text; Table I is kept and cited from the case study's opening);
- the old Section VI, Results (its content is now IV-D to IV-F);
- the old Sections VII, VIII and IX: Discussion, Collaboration and Conclusion.

The removed text is in git history and in earlier sections of this file.

Changes to the content:
- **Excess removed everywhere.** The equation for E, the soak + excess identity, the excess numbers in the text
  and the excess rows of the season table are gone. Fig. 1's caption names the lowest-overload allocation (the
  least-excess one coincides with it).
- **Closest to the ideal added to Table II**:
  - It is the allocation with the least δ over every allocation evaluated: all strategies plus every step of the
    Pareto path, which now records each step's window split.
  - At u = 13% it overloads as few circuits as the lowest-overload (safest) allocation (4.2%) and soaks within a
    tenth of a point of it. It differs only in where it places the customers of circuits that overload anyway.
  - The ring in Fig. 3 marks it.
  - An evidence check covers these claims.
- **Split defined in the table note.** It is the share of moderate and large customers, counted together, in
  each window, averaged over circuits.
- **Evidence checks** now number 34. The check behind the removed winter-excess sentence is gone.

- **Figure order and table layout (same day).** The page-wide upgrades figure is now Fig. 4
  (`fig4_upgrades.pdf`, values in `fig4_upgrades.csv`) and the column-width customer-mix figure is Fig. 5
  (`fig5_mix.pdf`). The subsections swapped to match: IV-E Upgrades by Circuit Size and Mix, IV-F Customer Mix
  and Uptake.
  - Why: LaTeX keeps figures in number order. The page-wide upgrades figure, then numbered 5, waited for the
    column-width Fig. 4 and was pushed below the start of the references.
  - Tables II (strategies) and III (soak by season) are now separate column-width tables, not a pair whose
    captions and heights did not line up.
- Later edits the same day:
  - The window rule and the seasonal demand weights moved from the case study into Problem Formulation
    (III-B). The Objectives section now has run-in parts: 1) Overload, 2) Soak.
  - The case study from IV-A on was rewritten in the reference paper's style. Table II is a column table placed
    at its text position.
  - "We" was replaced by "this paper" or "this work", and "mandate" by "allow" or "facilitate".
  - Captions are at most six words.
- New Section V, Discussion:
  - A. Value to DNSPs;
  - B. Implementation and Customer Convenience (absorbs the former II-C);
  - C. Alternatives;
  - D. Limitations.
  - The case study's closing "Overall, it can be concluded…" sentence moved to the start of V-A, so nothing is
    said twice.
- Table III (soak by season) was removed. The strategies table, still Table II, now sits where Table III was:
  after the paragraph that discusses it. The text now says only that three windows soak more in each of the
  four seasons. The script still writes `tab_seasons.tex`, but the paper no longer uses it.
- The paper was renamed `power_saver_alternative.tex`.
- Section V (Discussion) was then removed. This was a straight deletion: the former II-C and the "Overall…"
  sentence were not put back. The paper now ends with the case study (IV-B-3). Four references were cited only
  in the Discussion and have dropped out of the list (petrou2021, uk2021smartcharge, kersting2017,
  faruqui2010); they remain in `references.bib`.
- The UK trial clause in the introduction (My Electric Avenue: 32% of LV circuits) was removed, and
  eatech2015mea with it. The entry remains in `references.bib`.
- Two windows added as a comparison, in II-A (one sentence) and at the end of IV-B-2 (one paragraph).
  - In every season, the best non-overlapping pair is exactly the relief windows.
  - Two windows overload the same 4.2% of circuits as three, and soak 69.0% against 69.3%.
  - At every uptake (10, 13 and 20%) and every mix (ρ 2.5–50%), soak is at most 0.4 points lower.
  - Why three windows are still proposed: the default window keeps the existing offer for the 84% of
    customers the DNSP does not move.
  - The script computes the two-window case (`TWO`, `r["two"]`, `two_windows()`) and adds the macros
    `\TwoSoak`, `\TwoSoakGap` (rounded up) and `\ShareStay`, plus three evidence checks (now 37). The cache is
    now `results_*_v7.pkl`.

## Rebuild

```sh
python script/pull_rooftop_aemo.py                    # AEMO rooftop PV (add --align start for Source B's placement)
python script/pull_demand_5m.py                       # AEMO operational demand via Open Electricity (OPENELECTRICITY_API_KEY)
python -m play.run_paper_figures --check              # headline numbers vs the paper (13 checks)
python -m play.run_paper_figures                      # figures, numbers.tex, tab_*.tex (34 evidence checks)
cd doc/paper && pdflatex power_saver_alternative && bibtex power_saver_alternative && pdflatex power_saver_alternative && pdflatex power_saver_alternative
```
