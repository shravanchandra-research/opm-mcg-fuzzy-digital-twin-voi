# Time-Constrained Fuzzy Digital Twin for Selective OPM-MCG Invocation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Reference implementations, reproducible Monte Carlo benchmark scripts, experimental results, and publication figures for:

> **Time-Constrained Fuzzy Digital Twin for Selective OPM-MCG Invocation in Resource-Constrained Cardiac Care: A Falsifiable Decision Framework**

## Repository Structure

- `opm_mcg_voi_benchmark.py`: Core 7-module benchmark library (state-space cohort simulator, exact 4x4 Bayes filter, 10-rule Takagi-Sugeno fuzzy digital twin, backward-induction VOI optimal stopping, Lagrangian bisection, and queueing)
- `run_stage3_full.py`: Full 30-replicate parallel benchmark runner across all 7 modules
- `run_reproducible_benchmark.py`: Memory-safe CLI runner (`--reps`, `--workers`, `--resume-ckpt`, `--output`)
- `results/`: Aggregated Monte Carlo JSON results (`stage3_q1_results.json`) and publication figures (`Fig1.png`–`Fig5.png`)

## Reproduction

```bash
python -m venv .venv
source .venv/bin/activate  # Windows cmd: call .venv\Scripts\activate.bat
pip install -r requirements.txt
python run_reproducible_benchmark.py --reps 30 --workers 2 --output results/stage3_q1_results.json
```
