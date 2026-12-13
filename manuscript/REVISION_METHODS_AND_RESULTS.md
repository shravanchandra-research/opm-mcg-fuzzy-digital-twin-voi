# Journal revision v1: corrected protocol and benchmark record

This document records the analysis protocol implemented on `journal-revision-v1`. It is not a substitute for the full manuscript or the complete JSON benchmark artifact.

## Primary allocation policy

The primary policy is **DP-eligible maximum-budget allocation**.

- Capacity: `K_max = floor(B * N_test)`.
- Eligibility: a patient is eligible only when the finite-horizon DP returns a stopping epoch in `0..T-1`.
- If eligible patients are fewer than capacity, retain all eligible patients and leave capacity unused.
- If eligible patients exceed capacity, rank only eligible patients by discounted patient-level Lagrangian surplus at their DP-derived stopping epoch.
- Preserve the DP stopping epoch; never add an ineligible patient to the primary allocation.

The exact-quota method is retained as a separate secondary benchmark. It may fill unused quota with patients outside the DP stopping set and must not be described as the DP policy.

## Common-horizon evaluation

All patients are classified at the final wearable-observation epoch. For scanned patients, the MCG likelihood is applied once to the final wearable posterior; unscanned patients retain the final wearable posterior. This relies on conditional independence of the MCG result and wearable observations given the latent outcome in the simulator. The common-horizon endpoint does not estimate treatment benefit, infarct size, myocardial salvage, or survival.

## DP formulation

Development probabilities define common pooled quantile bins and empirical adjacent-epoch transition matrices. For each state bin and epoch, the DP uses mean incremental VOI. With discount (d_t=\exp(-(t+1)\Delta t/\tau_c)), test penalty (c_{test}), and shadow price \(\lambda\):

\[
g_t(b;\lambda)=d_t\,\overline{VOI}_t(b)-c_{test}-\lambda
\]

\[
V_T(b)=\max(0,g_T(b)),\qquad
V_t(b)=\max\left(0,g_t(b),\sum_{b'}P_t(b'\mid b)V_{t+1}(b')\right).
\]

Stopping is permitted only when immediate net value is positive and no smaller than continuation value. Forty bisection iterations select the shadow price so development eligibility does not exceed the scanner budget. Empty transition rows and empty bin/time means use a documented nearest-occupied-bin fallback, with diagnostics reported.

## Corrected 30-replicate benchmark

The full corrected benchmark workflow completed successfully on 13 December 2026 (GitHub Actions run [49078092047](https://github.com/shravanchandra-research/opm-mcg-fuzzy-digital-twin-voi/actions/runs/49078092047)). It used 30 paired replicates, (N_{dev}=20{,}000), (N_{test}=10{,}000), 12 epochs of 10 minutes, prevalence 0.15, budget 0.15, and illustrative threshold 0.12.

| Primary policy | Cost-adjusted Net Benefit / 1,000 (mean ± SD) | Missed high-risk (%) | Scan rate (%) | Median time to invocation (min) |
|---|---:|---:|---:|---:|
| Oracle Bayes + VOI | 92.22 ± 3.70 | 16.90 | 13.80 | 10.0 |
| Logistic + VOI | 91.84 ± 3.38 | 17.25 | 14.01 | 11.5 |
| Fuzzy + VOI (Isotonic) | 91.17 ± 3.62 | 17.35 | 13.23 | 10.0 |
| Fuzzy + VOI (Platt) | 91.36 ± 3.72 | 17.28 | 14.37 | 10.0 |
| Random | 91.21 ± 3.56 | 17.38 | 15.00 | 10.0 |
| No MCG | 88.23 ± 3.57 | 18.35 | 0.00 | — |

Fuzzy + VOI (Isotonic) minus No MCG cost-adjusted Net Benefit difference: 2.93 per 1,000 (paired 95% CI 2.66 to 3.21; Holm-adjusted paired t-test p=3.41e-18; Holm-adjusted Wilcoxon p=3.73e-8). Its difference versus Random was -0.04 per 1,000 (95% CI -0.38 to 0.29; no statistically clear difference).

The rule-in-only safeguard reduced the missed high-risk proportion for Fuzzy + VOI (Isotonic) from 17.35% to 16.42%, while cost-adjusted Net Benefit decreased from 91.17 to 89.40 per 1,000. It is therefore a safety–utility trade-off, not a Net-Benefit-maximizing result.

## Important model assumptions and scope limits

- The MCG operating point Se=0.83 and Sp=0.77 is an illustrative proxy from a conventional MCG meta-analysis, not an OPM-MCG clinical validation estimate.
- The ISF-troponin stream is simulated. The weight (w_{ISF}) is analyst-defined, not a measured sensor reliability or animal-validation parameter.
- The cohort, wearable data, MCG outcomes, and scanner arrivals are synthetic.
- The clinical action threshold and test penalty are illustrative; the penalty is a normalized utility term, not a monetary cost.
- The queue is single-server and non-preemptive. VOI priority only changes selection among patients waiting when the scanner becomes available.
- The existing legacy result files on `main` are historical baseline results and must not be substituted for the corrected benchmark output.

## Reproducibility

- Core implementation: `opm_mcg_voi_benchmark.py`
- Full experiment runner: `run_reproducible_benchmark.py`
- Derived modules: `run_stage3_full.py`
- Integrity tests: `tests/test_benchmark_integrity.py`
- Negative-MCG diagnostic runner: `run_deescalation_diagnostics.py`

The revision branch's latest unit-test workflow completed successfully (run [49078594849](https://github.com/shravanchandra-research/opm-mcg-fuzzy-digital-twin-voi/actions/runs/49078594849)). The full corrected 30-replicate benchmark output and generated tables are preserved as the workflow artifact from run [49078092047](https://github.com/shravanchandra-research/opm-mcg-fuzzy-digital-twin-voi/actions/runs/49078092047).
