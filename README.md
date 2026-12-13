# Time-Constrained Fuzzy Digital-Twin-Inspired Decision Framework for Selective OPM-MCG Invocation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Reference implementations, reproducible Monte Carlo benchmark scripts, experimental results, and 300-DPI publication figures for:

> **Time-Constrained Fuzzy Digital-Twin-Inspired Decision Framework for Selective OPM-MCG Invocation in Resource-Constrained Cardiac Care**

## Revision Status

> **Journal revision branch status (13 December 2026):** This branch is under methodological revision. The primary allocation policy now respects DP-derived eligibility and uses a maximum scanner budget; it does not force scans to fill unused capacity. Exact-quota matching is retained as a separately labelled retrospective benchmark. Scanned and unscanned patients are evaluated at a common final wearable-observation horizon. Empty DP belief bins use a documented nearest-occupied-bin fallback, and paired inference reports confidence intervals plus Holm adjustments for both paired tests. The `Oracle Bayes + VOI` comparator uses the exact generative reference posterior as its probability input; because the finite-horizon DP is discretized, it is not guaranteed to be a global upper bound. The `Clairvoyant Oracle` is the true-outcome upper-bound comparator. The queueing experiment now includes non-preemptive single-scanner operation over 12-, 16- and 24-hour daily windows; hospital arrivals are distinguished from the subset entering the scanner queue. The existing result files are historical baseline outputs and have **not** yet been regenerated under the corrected evaluation protocol. Do not cite them as revised results. The legacy `scripts/build_v5_manuscript.py` still references a v4 source DOCX and pre-revision results; it is not the revision manuscript builder and must not be used for final submission.

## Repository Structure

- `opm_mcg_voi_benchmark.py`: Core benchmark library (state-space cohort simulator, exact 4x4 Bayes filter, 10-rule Takagi-Sugeno fuzzy model, backward-induction VOI optimal stopping, Lagrangian budget bisection, maximum-budget allocation, and single-scanner priority queueing)
- `run_reproducible_benchmark.py`: Memory-safe CLI runner (`--reps`, `--workers`, `--resume-ckpt`, `--output`) with full hyperparameter manifest export (`results/config.json`)
- `run_stage3_full.py`: Full 30-replicate parallel benchmark runner across all 8 validation modules
- `manuscript/REVISION_METHODS_AND_RESULTS.md`: corrected allocation/evaluation protocol, benchmark summary, and limitations for the journal revision
- `scripts/`: Automated manuscript table generator (`generate_manuscript_tables.py`), 300-DPI figure generator (`generate_q1_figures.py`), and legacy DOCX assembly script (`build_v4_manuscript.py`; verify source/results before using)
- `tests/`: Unit and mathematical invariance tests (`python -m unittest discover -s tests -v`)
- `results/`: Aggregated 30-replicate Monte Carlo results (`stage3_q1_results.json`), configuration manifest (`config.json`), Markdown tables (`manuscript_tables.md`), and publication figures (`Fig1.png`–`Fig6.png`)

## Reproduction

```bash
python -m venv .venv
source .venv/bin/activate  # Windows cmd: call .venv\\Scripts\\activate.bat
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_reproducible_benchmark.py --reps 30 --workers 2 --output results/stage3_q1_results.json
python scripts/generate_manuscript_tables.py
python scripts/generate_q1_figures.py
```

## Code Availability & GitHub Repository

- **GitHub Repository:** [https://github.com/shravanchandra-research/opm-mcg-fuzzy-digital-twin-voi](https://github.com/shravanchandra-research/opm-mcg-fuzzy-digital-twin-voi) (branch `main`)
- **License:** MIT (`LICENSE`)
- **Reproducible Artifacts:**
  - `results/config.json`: Complete hyperparameter and solver tolerance manifest
  - `results/stage3_q1_results.json`: Aggregated $N = 30$ Monte Carlo benchmark results across all 8 modules
  - `results/manuscript_tables.md`: Publication-ready Markdown tables synchronized with the manuscript
  - `results/figures/Fig1.png`–`Fig6.png`: 300-DPI publication figures
  - `tests/test_benchmark_integrity.py`: Mathematical invariance and allocation/evaluation unit tests (`python -m unittest discover -s tests -v`)

## Public Reference Datasets for External Calibration

While the current baseline configuration evaluates a controlled synthetic generative cohort (30 Monte Carlo replicates; 20,000 development patients and 10,000 test patients per replicate), each sensing modality is mapped to open-access clinical and physiological repositories proposed for future external calibration. These datasets were not used as direct patient-level validation of the reported synthetic results:

| Simulated Data Stream | Candidate External Dataset / Resource | Repository | Potential Future Use (Not Used for Current Patient-Level Validation) |
| :--- | :--- | :--- | :--- |
| **12-Lead ECG ($y_t^{\text{ECG}}$)** | [PTB-XL](https://physionet.org/content/ptb-xl/) / [PTB Diagnostic ECG](https://physionet.org/content/ptbdb/) | PhysioNet | ECG morphology and diagnostic-label context; not OPM-MCG validation |
| **Serial Troponin & Triage ($y_t^{\text{trop}}$)** | [MIMIC-IV](https://physionet.org/content/mimiciv/) / [MIMIC-IV-ED](https://physionet.org/content/mimic-iv-ed/) | PhysioNet | Candidate clinical endpoint and biomarker context; not used to estimate current synthetic parameters |
| **Wearable Physiology ($y_t^{\text{wear}}$)** | [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) / [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia) | UCI / PhysioNet | Candidate signal-quality and motion-artifact context; cohorts are not CVD validation cohorts |
| **Biomagnetic Sensor ($y_t^{\text{MCG}}$)** | Candidate MCG/OPM cardiac archives | PhysioNet / Zenodo | Future forward-model and sensor-noise validation; archive suitability and provenance must be verified |
