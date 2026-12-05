# GridStressEval

Three-phase model: one distribution transformer feeds one circuit of N = 3 N_PHI customers, N_PHI (40) on each
phase. Each customer is small, moderate or large; each phase is checked against the transformer's phase limit, and
the DNSP answers an overload with a phase change, then a transformer upgrade. Math: `doc/model/model.pdf`;
implementation: `doc/draft/implementation.pdf`. Earlier models, reports and viewers are archived in `old/`.

## Layout

```text
model/
  config.py            inputs (customers per phase, phase limit, currents, voltage, customer mix) and data paths
  data.py              2025 VIC1 rooftop PV and operational demand
  phase.py             one phase (the paper's circuit): window choice, allocation, solar soak, uptake
  three_phase.py       the model: overload, phase change, upgrade; rooftop PV; policies; brute-force checks
  three_phase_sim.py   extensions: window-assignment rules (Monte Carlo) and daily behaviour
figures/
  draft.py             doc/draft/draft_paper.tex          -> doc/draft/figures/
  customer_mix.py      doc/model/customer_mix.tex         -> doc/model/figures/
  ieee.py              doc/ieee/figure_book.tex           -> doc/ieee/figures/
  rare.py              doc/ieee/figure_book_rare.tex      -> doc/ieee/figures_rare/
script/                data pulls (outputs in script/data/, gitignored)
doc/model/             the model's math
doc/draft/             draft paper and implementation note
doc/ieee/              figure books
doc/references/        reference papers
old/                   archive
```

## Run

From the repository root:

```sh
python3 -m pip install -r requirements.txt
python script/pull_rooftop_aemo.py       # VIC1 2025 rooftop PV, no API key
python script/pull_demand_5m.py          # VIC1 2025 operational demand, needs OPENELECTRICITY_API_KEY
python -m model.three_phase              # baseline and checks
python -m figures.draft
python -m figures.ieee                   # uses figures/draft.py's style; run draft first for the book
python -m figures.rare
python -m figures.customer_mix           # customer mix CDFs and results table
```

Each figure script stops if a brute-force check of the model fails. Build the documents from their folders:
`tectonic draft_paper.tex` in `doc/draft`, `tectonic figure_book.tex` in `doc/ieee`.
