"""Experiment parameters for the MaxVar correlation-cleaning replication.

All numeric parameters come from "Cleaning correlation matrices with external
information: a review and the Maximum Variance estimator". Each variable
states the paper section/equation it comes from, or "not specified in the
paper" when the value had to be chosen.
"""

# ---------------------------------------------------------------------------
# Universe (Table 2): 47 futures on stock indices, government bonds and
# currencies, grouped and ordered exactly as in Table 2 / Fig. 1.
#
# The Dataloader "massive" source is not entitled to futures-asset-class
# endpoints or index symbols (I:*; confirmed with live NOT_AUTHORIZED
# responses), and front/continuous-futures history on "yahoo" for non-US
# contracts, and most FX crosses, does not reach back to the paper's 1985
# data start or 1993 statistics start. 15 of the paper's 47 instruments are
# therefore not loadable over a usable common history and are excluded; see
# results/RESULTS.md "Deviations from the paper" for the per-instrument
# reason and the earliest date each excluded series is actually available.
# ---------------------------------------------------------------------------

# Stock index futures retained (20 of 24 in Table 2); excluded: Topix,
# Nifty, Euro Stoxx 50, STOXX Europe 600 (see data/data_loader.py mapping
# and results/RESULTS.md for the earliest available date of each).
STOCK_INDEX_FUTURES = [
    "AEX", "S&P Midcap 400", "Russell 2000", "CAC 40", "DAX", "FTSE 100",
    "Hang Seng", "FTSE MIB", "Nikkei 225", "Kospi Composite", "MSCI EAFE",
    "IBEX 35", "MSCI Emerging Markets", "Nasdaq 100", "MSCI Singapore",
    "S&P 500", "MSCI Taiwan", "S&P/TSX Composite", "SPI 200", "Dow Jones",
]

# Government bond futures retained (4 of 14 in Table 2); excluded: Bund,
# Bobl, Schatz, BTP, Buxl, Gilt, OAT, JGB, Canada 10Y (no usable
# Massive/Yahoo continuous-futures history), US Ultra T-bond (contract only
# launched in January 2010, which would bind the common start to 2010).
BOND_FUTURES = [
    "US T-note 5Y", "US T-note 10Y", "US T-note 2Y", "US T-bond 30Y",
]

# Currency futures retained (8 of 9 in Table 2), quoted against the US
# dollar; excluded: AUD (AUDUSD=X only available on Yahoo from 2006-05-16,
# the latest-starting currency, which would needlessly shorten the common
# window once the other 8 start in 2003).
CURRENCY_FUTURES = [
    "GBP", "CAD", "EUR", "US dollar index", "JPY", "MXN", "NZD", "CHF",
]

ASSET_NAMES = STOCK_INDEX_FUTURES + BOND_FUTURES + CURRENCY_FUTURES
N_ASSETS = len(ASSET_NAMES)  # n = 32 (reduced from the paper's 47; see above)
assert N_ASSETS == 32

# Index ranges (0-based, Python slices) of the three groups used by MaxVar
# with K=3 (Section 4.1: "the three asset classes as groups").
GROUP_SLICES = {
    "stock_indices": slice(0, 20),
    "bonds": slice(20, 24),
    "currencies": slice(24, 32),
}
N_GROUPS = 3  # K = 3 (Section 3, Section 4.1)

# ---------------------------------------------------------------------------
# Sample period (Section 4.1)
#
# The paper uses data from 8 May 1985 to 31 December 2018 and computes
# statistics over 1 January 1993 to 31 December 2018. The retained 32-asset
# universe above is only jointly available, across both the Dataloader's
# "massive" and "yahoo" sources, from 1 December 2003 (the last of EEM,
# GBP, EUR, MXN, NZD, CAD, CHF to start trading on Yahoo); see
# results/RESULTS.md for the realized per-instrument start dates. The data
# and statistics windows below are therefore shifted to the latest feasible
# common period, keeping the paper's method, EMA parameters and window
# lengths unchanged.
# ---------------------------------------------------------------------------
DATA_START_DATE_PAPER = "1985-05-08"  # paper's data start (Section 4.1)
DATA_START_DATE = "2003-12-01"        # realized common start across the retained universe
DATA_END_DATE_PAPER = "2018-12-31"    # data end (Section 4.1), unchanged
STATS_START_DATE_PAPER = "1993-01-01"  # paper's start of the statistics period (Section 4.1)
STATS_START_DATE = "2005-01-01"       # realized start, leaving a one-year EMA burn-in on the shifted window
STATS_END_DATE = "2018-12-31"         # end of the period over which statistics are computed (Section 4.1)
REFERENCE_DATE = "2018-12-28"    # reference date used to build C0 for exp_1 and Fig. 1 (Section 3, Section 4.2)

# ---------------------------------------------------------------------------
# Volatility and correlation estimation (Eq. (12)-(13), Section 4.1)
# ---------------------------------------------------------------------------
ETA_VOL = 1.0 / 100          # EMA parameter for the daily volatility estimator, Eq. (12)
ETA_CORR_BASELINE = 1.0 / 750  # EMA parameter eta' for the correlation estimator, Eq. (13); ~150 weekly obs
ETA_CORR_SHORT = 1.0 / 100     # shorter window variant, Section 4.3: ~20 weekly obs

# ---------------------------------------------------------------------------
# Monte Carlo simulation (exp_1, Section 3)
# ---------------------------------------------------------------------------
MC_N_SAMPLES = 100  # number of Monte Carlo samples (Section 3: "100 samples")
MC_T_OBS = 150      # observations per sample, T=150 weekly returns (Section 3)

# Expected outcomes reported in Table 1 (Section 3), used only for comparison
# in results/RESULTS.md, never as inputs to the computation.
EXPECTED_FROBENIUS_MAXVAR = 2.09
EXPECTED_FROBENIUS_RIE = 2.99
EXPECTED_FROBENIUS_EMPIRICAL = 3.24

# ---------------------------------------------------------------------------
# Risk parity portfolio (exp_2, Eq. (14), Section 4.1)
# ---------------------------------------------------------------------------
# e_i = 1 for stock indices and bonds, 0 for currencies (Eq. (14)).
RISK_PARITY_EXPOSURE_STOCK_BOND = 1.0
RISK_PARITY_EXPOSURE_CURRENCY = 0.0

# Portfolio volatility targeting convention: not specified in the paper
# beyond "proportional to" (Eq. (14)); a constant ex-ante annualised
# volatility target is used so that the Sharpe ratio is not an artefact of a
# time-varying scale factor. The Sharpe ratio itself does not depend on the
# chosen target level.
PORTFOLIO_TARGET_VOL_ANNUAL = 0.10  # not specified in the paper; arbitrary positive constant

# Weekly returns are built from the return between consecutive week-ending
# (Friday, or the last trading day of the week) observations; not specified
# in the paper beyond "weekly returns ... to offset the different trading
# hours of the markets" (Section 4.1).
WEEKLY_RESAMPLE_RULE = "W-FRI"

# Sharpe-ratio annualisation: the paper computes weekly returns but does not
# state the annualisation factor explicitly (implementation_notes); weekly
# Sharpe ratio x sqrt(52) is used, the standard convention for weekly data.
WEEKS_PER_YEAR = 52

# Expected outcomes reported in Table 3 (Section 4.3), used only for
# comparison in results/RESULTS.md.
EXPECTED_SHARPE_750 = {"empirical": 1.17, "rie": 1.24, "maxvar": 1.28}
EXPECTED_SHARPE_100 = {"rie": 0.93, "maxvar": 1.05}  # empirical not reported for this window (Table 3)

# ---------------------------------------------------------------------------
# Universe-size bookkeeping. This reduction is a data-availability
# limitation (15 of 47 instruments have no usable Massive/Yahoo history over
# a common window; see the header comment above), not a download-time
# reduction: the full 47-instrument download itself takes a few minutes.
# ---------------------------------------------------------------------------
UNIVERSE_SIZE_PAPER = 47  # Table 2
UNIVERSE_SIZE_RUN = 32    # retained after dropping instruments without usable history
