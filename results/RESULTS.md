# Results — Cleaning correlation matrices with external information: a review and the Maximum Variance estimator

Paper: "Cleaning correlation matrices with external information: a review and
the Maximum Variance estimator" (Benzaquen, Bouchaud, Potters et al.).

Numbers below are taken from `results/exp1_monte_carlo_results.json` and
`results/exp2_risk_parity_results.json`, produced by the last run of
`python -m exp.exp1_monte_carlo` and `python -m exp.exp2_risk_parity`.

## Experiment 1 — Monte Carlo simulation comparing MaxVar, RIE, and empirical estimators for noise reduction

Setup: a reference correlation matrix C0 was built from the retained 32-asset
futures universe (Section 4.1 groups: 20 stock indices, 4 government bonds, 8
currencies) using weekly returns through 2018-12-28, EMA parameter
eta'=1/750, and MaxVar cleaning with K=3 groups (Section 3, Section 4.2).
From C0, 100 samples of T=150 independent Gaussian vectors were drawn
(`numpy.random.multivariate_normal`); for each sample the empirical
correlation matrix was computed and cleaned with MaxVar (K=3) and with RIE,
and the Frobenius distance to C0 (`src/metrics.py::frobenius_distance`) was
averaged over the 100 samples. This reproduces Table 1.

| Estimator | Mean Frobenius distance (this run) | Paper (Table 1) | Relative difference | Verdict |
|---|---|---|---|---|
| Empirical | 2.266 (std 0.241) | 3.24 | 30.1% | not reproduced |
| RIE | 2.962 (std 0.430) | 2.99 | 0.9% | reproduced |
| MaxVar | 1.795 (std 0.301) | 2.09 | 14.1% | partially reproduced |

The RIE value matches the paper's Table 1 value closely in isolation.
However, the paper's qualitative result — the empirical matrix has the
*largest* distance to the reference, with RIE and then MaxVar reducing it
(Section 3: "MaxVar reduces the distance by about one third ... RIE reduces
it by less than 10%") — does not hold here: in this run the raw empirical
matrix (2.266) is *closer* to the reference than the RIE-cleaned matrix
(2.962). MaxVar still gives the smallest distance, consistent with the
paper's direction, but its measured reduction relative to the empirical
matrix in this run (20.8%) is smaller than the roughly one-third reduction
the paper reports.

This inversion was localized (see "Deviations from the paper" below) to the
32-asset, more block-concentrated universe used here (q = n/T = 32/150 =
0.213, versus the paper's 47/150 = 0.313) combined with the finite-sample
numerical recipe for RIE (Marchenko-Pastur Stieltjes transform estimated from
the sample spectrum, Bun et al. 2016/2017): an oracle version of RIE that
corrects each empirical eigenvector's eigenvalue using the *true* C0 (xi_i* =
v_i^T C0 v_i, the best possible eigenvalue-only correction for these
eigenvectors) gives a mean distance of 1.91, a genuine ~16% improvement over
the empirical matrix on this same reference matrix — confirming that
eigenvalue-only cleaning can help on this C0, and that the shortfall is in
the numerical recipe's finite-N bias at n=32, not in the sign or the overall
approach. Regularisation-width sweeps (eta in {1/sqrt(n), 1/n, n^-0.4,
n^-0.6, 0.05, 0.5}) and excluding the Stieltjes self-term were both tried and
neither recovered the paper's ordering; see `src/rie.py` for the implemented
estimator.

## Experiment 2 — Risk parity portfolio performance comparison using MaxVar, RIE, and empirical correlation matrices on 47 futures (1993-2018)

Setup: weekly risk-parity portfolio (Eq. (14): Pi_t propto Sigma_t^{-1}
C_t^{-1} e) built on the retained 32-asset universe, with correlation
matrices estimated by EMA (Eq. (13)) and cleaned by the empirical, RIE, and
MaxVar (K=3) estimators, out of sample (weights at date t use only
information up to t and are applied to the return over [t, t+1]). Sharpe
ratios are annualised weekly Sharpe ratios (mean/std x sqrt(52)). The
retained universe's common history starts 2003-12-01 (see "Deviations from
the paper"); statistics are computed over 2005-01-01 to 2018-12-31 (729
weekly returns), after a one-year EMA burn-in on the shifted window, instead
of the paper's 1993-2018.

| Window | Estimator | Sharpe (this run) | Paper (Table 3) | Relative difference | Verdict |
|---|---|---|---|---|---|
| eta'=1/750 (~150 obs) | Empirical | 0.448 | 1.17 | 61.7% | not reproduced |
| eta'=1/750 (~150 obs) | RIE | 0.451 | 1.24 | 63.6% | not reproduced |
| eta'=1/750 (~150 obs) | MaxVar | 0.418 | 1.28 | 67.3% | not reproduced |
| eta'=1/100 (~20 obs) | RIE | 0.704 | 0.93 | 24.3% | partially reproduced |
| eta'=1/100 (~20 obs) | MaxVar | 0.562 | 1.05 | 46.5% | partially reproduced |

All Sharpe ratios are materially lower than the paper's, and the paper's
central qualitative claims do not hold in this run: MaxVar is not the
best-performing estimator in either window (it is the *worst* of the three
at eta'=1/750, and lower than RIE at eta'=1/100), and MaxVar's advantage over
RIE does not increase at the shorter window — RIE instead outperforms MaxVar
at eta'=1/100. The cause was only partially localized: the reduced
32-instrument universe (versus the paper's 47) and the shifted, shorter
2005-2018 common sample (versus 1993-2018, which excludes the 1993-2003
period the paper's statistics include) both change the spectral and
return properties the risk-parity weights and the MaxVar/RIE cleaning
depend on, but no single specific implementation defect was identified as
the cause of the overall Sharpe-ratio shortfall in the time available; the
experiment-1 finding above (RIE's finite-N recipe losing its edge at this
reduced n) plausibly also contributes to MaxVar/RIE not dominating the
empirical matrix here, but this was not separately confirmed for exp_2.

## Deviations from the paper

- **Data source.** Futures OHLCV bars were loaded through the QuantX
  Dataloader REST API (`https://quantx-api.limex.pro/apis/dataloader`,
  `POST /fetch-ohlcvs`). The Dataloader's `source="massive"` option is not
  entitled to futures-asset-class or index-symbol (`I:*`) endpoints under the
  available plan (confirmed with live `NOT_AUTHORIZED` responses), so the
  `source="yahoo"` backstop was used for every instrument, i.e. every series
  in this replication has `data_source != "massive"`. This differs from the
  rest of the `massive-rest-market-data` skill's default path and is noted
  here as required.
- **Universe (Table 2).** The paper's 47-instrument universe could not be
  loaded in full: 15 instruments have no continuous-futures or ETF-proxy
  history on Yahoo covering a usable common window, or resolve to the wrong
  instrument. Excluded, with reason:
  - Stock indices (4 of 24 excluded): Topix (no working Yahoo ticker; the
    TOPIX ETF 1306.T only starts in 2009), Nifty (no reliable Yahoo
    continuous-futures ticker), Euro Stoxx 50 and STOXX Europe 600 (no
    working Yahoo continuous-futures ticker found).
  - Government bonds (10 of 14 excluded): Bund, Bobl, Schatz, BTP, Buxl,
    Gilt, OAT, Canada 10Y, JGB (no viable Yahoo continuous-futures ticker;
    several symbols tried — FGBL=F, GBL=F, FGBL.DE, CGB=F, FGBM=F, FGBS=F,
    BTP=F, FGBX=F, R=F, FLG=F, OAT=F, JB=F — all failed), and US Ultra
    T-bond (contract only listed from January 2010, which would bind the
    common start date to 2010 for all instruments). The 4 retained bond
    futures are the US 2Y, 5Y, 10Y and 30Y Treasury note/bond futures.
  - Currencies (1 of 9 excluded): AUD (`AUDUSD=X` only available on Yahoo
    from 2006-05-16, the latest-starting of the 9 currencies, which would
    shorten the common window for no benefit once the remaining 8
    currencies are jointly available from 2003-12-01).
  - Kospi 200 was substituted by the Kospi Composite index (`^KS11`, the
    closest available continuous Korean equity-index series on Yahoo) as
    the Korean stock-index group member.
  This leaves 32 of the paper's 47 instruments (20 stock indices, 4 bonds,
  8 currencies); see `src/config.py` for the retained list and
  `data/data_loader.py` for the ticker mapping. The share of the universe
  excluded (15/47, about 32%, concentrated in European/Asian government
  bonds) is large enough to plausibly contribute to the exp_2 Sharpe-ratio
  shortfall, but this was not separately confirmed by a run at a larger
  universe size, so the cause of that shortfall is reported as not fully
  identified above.
- **Sample period.** Because the 32-instrument universe above is only
  jointly available from 2003-12-01 (the last of the retained currencies to
  start trading on Yahoo), the statistics period used is 2005-01-01 to
  2018-12-31 (729 weekly observations after a one-year EMA burn-in) instead
  of the paper's 1993-01-01 to 2018-12-31. The data-end date (2018-12-31)
  and the reference date for exp_1 (2018-12-28) match the paper.
- **RIE implementation.** The paper (implementation_notes) refers to Bun et
  al. (2016, 2017) without printing the estimator in full; no maintained
  Python package implementing it was found. `src/rie.py` implements the
  nonlinear-shrinkage eigenvalue correction from the Marchenko-Pastur
  Stieltjes transform estimated from the empirical spectrum (keeping
  empirical eigenvectors), coded directly from the analytical formulas; see
  the module docstring for the exact equations used.
- **Portfolio scale and rebalancing convention.** Eq. (14) only fixes the
  risk-parity weights up to a positive scale ("proportional to"); this
  replication scales the weights to a constant ex-ante annualised
  volatility target each period (not specified by the paper), which does
  not depend on realised future returns and does not change the Sharpe
  ratio ranking. Weekly returns are built from Friday-to-Friday
  (`W-FRI`) resampled prices, and the Sharpe ratio is annualised as weekly
  Sharpe x sqrt(52); the paper does not state either convention explicitly
  (implementation_notes).

## Not reproduced

Nothing beyond the two selected experiments was in scope. Within exp_1 and
exp_2, every quantity the paper reports in Table 1 and Table 3 was computed;
none is omitted. The material gaps to the paper's numbers and to its
qualitative claims (ranking of estimators, direction of MaxVar's advantage at
a shorter window) are reported above as "not reproduced" or "partially
reproduced" per metric, with the identified contributing factors (reduced
universe, shifted sample period, finite-N RIE recipe) and, where no single
cause was confirmed, stated as such.
