# Time-Constrained Fuzzy Digital Twin for Selective OPM-MCG Invocation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Reference implementations, reproducible Monte Carlo benchmark scripts, experimental results, and 300-DPI publication figures for:

> **Time-Constrained Fuzzy Digital Twin for Selective OPM-MCG Invocation in Resource-Constrained Cardiac Care: A Falsifiable Decision Framework**

## Repository Structure

- `opm_mcg_voi_benchmark.py`: Core 8-module benchmark library (state-space cohort simulator, exact 4x4 Bayes filter, 10-rule Takagi-Sugeno fuzzy digital twin, backward-induction VOI optimal stopping, Lagrangian budget bisection, utility-derived cost sweeps, and single-scanner priority queueing)
- `run_reproducible_benchmark.py`: Memory-safe CLI runner (`--reps`, `--workers`, `--resume-ckpt`, `--output`) with full hyperparameter manifest export (`results/config.json`)
- `run_stage3_full.py`: Full 30-replicate parallel benchmark runner across all 8 validation modules
- `scripts/`: Automated manuscript table generator (`generate_manuscript_tables.py`), 300-DPI figure generator (`generate_q1_figures.py`), and DOCX assembly script (`build_v4_manuscript.py`)
- `tests/`: Unit and mathematical invariance tests (`pytest`)
- `results/`: Aggregated 30-replicate Monte Carlo results (`stage3_q1_results.json`), configuration manifest (`config.json`), Markdown tables (`manuscript_tables.md`), and publication figures (`Fig1.png`–`Fig6.png`)

## Reproduction

```bash
python -m venv .venv
source .venv/bin/activate  # Windows cmd: call .venv\\Scripts\\activate.bat
pip install -r requirements.txt
pytest
python run_reproducible_benchmark.py --reps 30 --workers 2 --output results/stage3_q1_results.json
python scripts/generate_manuscript_tables.py
python scripts/generate_q1_figures.py
```
