# AGENTS.md

Guide for coding agents and contributors working in this repository.

## What this implements

A replication of two experiments from "Cleaning correlation matrices with
external information: a review and the Maximum Variance estimator":

- `exp_1`: Monte Carlo comparison of Frobenius distances to a reference
  correlation matrix (empirical vs. RIE vs. MaxVar), paper Table 1.
- `exp_2`: out-of-sample Sharpe ratio of a risk-parity portfolio on futures,
  built with each of the three correlation estimators, paper Table 3.

See `README.md` for a description and `results/RESULTS.md` for the numbers
and every deviation from the paper.

## Layout

```
src/        flat library modules (no subdirectories):
            config.py        all paper-derived parameters (module-level
                              UPPER_CASE variables, no classes/dicts)
            maxvar.py         Maximum Variance estimator (Section 3)
            rie.py            Rotationally Invariant Estimator (custom
                              nonlinear-shrinkage implementation)
            correlation.py    EMA volatility/correlation pipeline (Eq. 12-13)
            portfolio.py      risk-parity portfolio construction (Eq. 14)
            metrics.py        Frobenius distance and Sharpe ratio
            pipeline.py       shared data-to-returns pipeline used by both
                              experiments
exp/        exp1_monte_carlo.py, exp2_risk_parity.py — call only the
            functions and signatures defined in src/, never a private
            data loader or performance shortcut
data/       data_loader.py — QuantX Dataloader REST client for the futures
            universe (no synthetic-data generator: both experiments need
            real market data)
tests/      pytest tests for every src/ module and the data loader
results/    RESULTS.md plus the JSON outputs of the last run of each
            experiment (aggregate metrics only, no time series)
```

## Commands

Setup:

```bash
python -m pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

Tests:

```bash
python -m pytest -m "not market_data"   # no credentials required
python -m pytest                        # also runs market_data tests
```

Experiments (paper's full 47-instrument universe and 1993-2018 statistics
period are not achievable with the available data sources; see
`results/RESULTS.md` for the retained universe and period):

```bash
python -m exp.exp1_monte_carlo
python -m exp.exp2_risk_parity
```

`reproduce.sh` runs the tests (excluding market-data tests) and both
experiments in sequence.

## Conventions

- All experiment parameters live in `src/config.py` as commented,
  module-level UPPER_CASE variables; no parameters are hardcoded elsewhere.
- Market data is loaded only through `data/data_loader.py`, which calls the
  QuantX Dataloader REST API; `src/` and `exp/` never call a data API
  directly.
- API keys (`DATALOADER_API_KEY`, `MASSIVE_API_KEY`) are read from the
  environment via `.env` (see `.env.example`); they must never appear in
  code, logs, or results.
- Tests on real market data are marked `@pytest.mark.market_data` and are
  skipped automatically when `DATALOADER_API_KEY` is absent; they use a
  small, cached slice of the universe (a few instruments, a short window),
  never the full download.
- `results/` holds only aggregate metrics (JSON) and static plots
  (`.png`/`.pdf`); it never holds raw or time-indexed market data.
- Running the experiment commands again overwrites the JSON files in
  `results/`. The numbers and verdicts written in `results/RESULTS.md` are
  not regenerated automatically: after a rerun, check the new JSON files and
  update `results/RESULTS.md` by hand.
