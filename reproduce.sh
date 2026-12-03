#!/usr/bin/env bash
# Runs the unit tests and both experiments in sequence.
set -e

python -m pytest -m "not market_data"
python -m exp.exp1_monte_carlo
python -m exp.exp2_risk_parity
