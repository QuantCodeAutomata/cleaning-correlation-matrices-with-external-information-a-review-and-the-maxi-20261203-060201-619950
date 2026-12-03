# Cleaning correlation matrices with external information: a review and the Maximum Variance estimator

Replication of two experiments from "Cleaning correlation matrices with
external information: a review and the Maximum Variance estimator" (Benzaquen,
Bouchaud, Potters et al.):

- **exp_1**: Monte Carlo comparison of the Frobenius distance to a reference
  correlation matrix C0 for the raw empirical correlation matrix, the
  Rotationally Invariant Estimator (RIE), and the Maximum Variance (MaxVar)
  estimator (paper Section 3, Table 1).
- **exp_2**: out-of-sample Sharpe ratio of a risk-parity portfolio on 47
  futures contracts built from the empirical, RIE-cleaned, and MaxVar-cleaned
  correlation matrices, for two correlation-estimation window lengths (paper
  Section 4, Table 3).

## Layout

```
src/        MaxVar and RIE estimators, EMA volatility/correlation pipeline,
            risk-parity portfolio construction, Frobenius/Sharpe metrics,
            config.py (all paper-derived parameters)
exp/        exp1_monte_carlo.py, exp2_risk_parity.py
data/       data_loader.py (QuantX Dataloader REST client for the futures
            universe)
tests/      unit tests for every src/ module
results/    RESULTS.md, exp1_monte_carlo_results.json, exp2_risk_parity_results.json
```

## Setup

```bash
python -m pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

## Tests

```bash
python -m pytest -m "not market_data"
```

Tests that load live market data (`@pytest.mark.market_data`) are skipped
automatically when `DATALOADER_API_KEY` is not set:

```bash
python -m pytest   # includes market_data tests when credentials are present
```

## Experiments

```bash
python -m exp.exp1_monte_carlo
python -m exp.exp2_risk_parity
```

Each script downloads the futures universe through `data/data_loader.py`,
builds the correlation estimates described in `src/config.py`, and writes its
results to `results/exp1_monte_carlo_results.json` and
`results/exp2_risk_parity_results.json`.

## reproduce.sh

```bash
./reproduce.sh
```

runs the unit tests (excluding market-data tests) and both experiments in
sequence.

## Data

Daily futures bars are loaded through the QuantX Dataloader REST API
(`https://quantx-api.limex.pro/apis/dataloader`, `POST /fetch-ohlcvs`). The
paper's 47-instrument universe (Table 2) is not fully available through this
service and its Yahoo Finance backstop over a common window: 15 instruments
(mostly European/Asian government bond futures and several equity indices
with no continuous-futures history reaching back far enough) are excluded.
The retained universe has 32 instruments; see `src/config.py` and
`results/RESULTS.md` ("Deviations from the paper") for the exact list and
reasons.

## Results

See `results/RESULTS.md` for the full comparison against the paper's Table 1
and Table 3, including every deviation and item not reproduced.
