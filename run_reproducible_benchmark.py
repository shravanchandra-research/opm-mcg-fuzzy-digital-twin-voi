"""
Memory-Safe Reproducible In-Silico Benchmark CLI Runner
=============================================
Supports sequential (--workers 1) or bounded-parallel execution, automatic garbage collection,
and checkpoint resumption across all 7 experimental modules.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import opm_mcg_voi_benchmark as bm
import run_stage3_full as r3


def run_tasks(fn, tasks, workers=1, label=""):
    t0 = time.time()
    out = []
    if workers <= 1:
        for idx, task in enumerate(tasks, 1):
            out.append(fn(task))
            gc.collect()
            if idx % 10 == 0 or idx == len(tasks):
                print(f"  [{label}] {idx}/{len(tasks)} completed ({time.time() - t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, res in enumerate(ex.map(fn, tasks), 1):
                out.append(res)
                if idx % 10 == 0 or idx == len(tasks):
                    print(f"  [{label}] {idx}/{len(tasks)} completed ({time.time() - t0:.1f}s)", flush=True)
    return out


def _worker_cost_sweep(seed):
    s = dict(bm.BASE)
    _, _, artifacts = bm.run_replicate(seed, s, want_nn=False, want_platt=False)
    dev, test, lr_d, lr_t, fz_iso_d, fz_iso_t, _ = artifacts
    cost_grid = [0.0005, 0.001, 0.002, 0.005, 0.010, 0.020, 0.050]
    res = {}
    for c_val in cost_grid:
        ck = f"{c_val:.4f}"
        sc = dict(s, c_test=c_val)
        sc_nat = dict(s, c_test=c_val, budget=1.0)
        res[ck] = {}
        for pname, pd_, pt_ in [("Oracle Bayes + VOI", dev["p_exact"], test["p_exact"]), ("Logistic + VOI", lr_d, lr_t), ("Fuzzy + VOI (Isotonic)", fz_iso_d, fz_iso_t)]:
            inv_b_raw, lam_b = bm.dp_voi_policy(pd_, pt_, sc, rule_in_only=False)
            pri_b = bm.dp_patient_priority(pt_, sc, lam_b, rule_in_only=False)
            inv_b = bm.enforce_max_budget(inv_b_raw, pri_b, sc["budget"])
            ev_b = bm.evaluate_policy(test, inv_b, sc, rule_in_only=False, raw_rate=float((inv_b_raw >= 0).mean()))
            ev_b["lambda"] = lam_b
            res[ck][f"{pname} [B=15%]"] = ev_b
            inv_n, _ = bm.dp_voi_policy(pd_, pt_, sc_nat, rule_in_only=False)
            ev_n = bm.evaluate_policy(test, inv_n, sc_nat, rule_in_only=False, raw_rate=float((inv_n >= 0).mean()))
            res[ck][f"{pname} [Unconstrained]"] = ev_n
        res[ck]["No MCG"] = bm.evaluate_policy(test, np.full(s["n_test"], -1, dtype=int), sc)
        res[ck]["MCG for all"] = bm.evaluate_policy(test, np.zeros(s["n_test"], dtype=int), sc)
    return seed, res

def main():
    parser = argparse.ArgumentParser(description="Run reproducible OPM-MCG Digital-Twin-inspired VOI benchmark.")
    parser.add_argument("--reps", type=int, default=30, help="Number of Monte Carlo replicates (default: 30, seeds 1000..1029)")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes (default: 1 for low memory)")
    parser.add_argument("--resume-ckpt", type=str, default=None, help="Optional JSON checkpoint containing precomputed primary replicate tuples")
    parser.add_argument("--output", type=str, default="results/stage3_q1_results.json", help="Output JSON path")
    args = parser.parse_args()

    t_start = time.time()
    seeds = [1000 + i for i in range(args.reps)]
    cached = {}
    if args.resume_ckpt and os.path.exists(args.resume_ckpt):
        with open(args.resume_ckpt, "r") as f:
            part1 = json.load(f)
        for item in part1:
            cached[int(item[0])] = item
        print(f"Loaded {len(cached)} cached replicates from {args.resume_ckpt}", flush=True)

    missing_seeds = [s for s in seeds if s not in cached]
    if missing_seeds:
        print(f"[1/3] Running {len(missing_seeds)} primary/derived replicates (workers={args.workers})...", flush=True)
        new_runs = run_tasks(r3._worker_main_and_derived, missing_seeds, workers=args.workers, label="Main+Derived")
        for item in new_runs:
            cached[int(item[0])] = item

    main_out = [cached[s] for s in seeds]
    del cached
    gc.collect()

    allocation_protocol = {
        "primary": "DP-eligible maximum-budget allocation",
        "capacity_rule": "floor(budget * n_test)",
        "eligibility": "Only patients with a DP-derived stopping epoch are eligible for the primary VOI policy",
        "selection_when_over_capacity": "Rank eligible patients by discounted patient-level VOI minus test cost and Lagrangian shadow price at their DP stopping epoch",
        "forced_scans_in_primary_policy": False,
        "secondary": "Retrospective exact-quota benchmark; may add patients outside the DP stopping set",
        "secondary_result_suffix": "[Exact-quota benchmark]",
    }
    evaluation_protocol = {
        "common_horizon": "Final wearable observation epoch for scanned and unscanned patients",
        "reference_probability": "Generative exact Bayesian posterior p_exact unless an ablation explicitly supplies an alternative belief trajectory",
        "mcg_update": "Apply the MCG likelihood once to the final wearable posterior for scanned patients only",
        "conditional_independence_assumption": "The simulator generates MCG results independently of wearable observations conditional on the latent outcome y",
        "allocation_vs_evaluation": "Policy-specific calibrated probabilities govern allocation; common reference posterior governs primary outcome classification",
        "oracle_bayes_interpretation": "Oracle Bayes + VOI uses the exact generative reference posterior as its probability input; the discretized finite-horizon policy is not guaranteed to be a global upper bound. The Clairvoyant Oracle is the true-outcome upper-bound comparator",
    }
    queueing_protocol = {
        "server": "single-server, non-preemptive",
        "exam_duration": "20 minutes fixed or Gamma-distributed with mean 20 and standard deviation 6 minutes",
        "hospital_arrivals_per_day": [96, 400],
        "scanner_operating_hours_per_day": [12, 16, 24],
        "daily_open_windows": {"12": "08:00-20:00", "16": "06:00-22:00", "24": "continuous"},
        "queue_arrivals": "Only patients selected for MCG enter the scanner queue; hospital arrival load is not scanner arrival load",
        "theoretical_capacity": "operating_hours * 60 / 20 examinations per day, before downtime and staffing constraints",
        "closing_rule": "An examination started before closing may finish after closing; the next examination waits until the next opening",
        "queue_policies": ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)"],
    }
    final = {"config": bm.BASE, "n_reps": args.reps, "allocation_protocol": allocation_protocol, "evaluation_protocol": evaluation_protocol, "queueing_protocol": queueing_protocol}
    contrasts = [
        ("Clairvoyant Oracle", "Oracle Bayes + VOI"),
        ("Oracle Bayes + VOI", "Fuzzy + VOI (Isotonic)"),
        ("Oracle Bayes + VOI", "Logistic + VOI"),
        ("Oracle Bayes + VOI", "Random"),
        ("Logistic + VOI", "Fuzzy + VOI (Isotonic)"),
        ("Logistic + VOI", "Logistic regression"),
        ("Logistic + VOI", "Crisp rules"),
        ("Logistic + VOI", "Random"),
        ("Fuzzy + VOI (Isotonic)", "Crisp rules"),
        ("Fuzzy + VOI (Isotonic)", "Fuzzy rules"),
        ("Fuzzy + VOI (Isotonic)", "Random"),
        ("Fuzzy + VOI (Isotonic)", "No MCG"),
        ("Fuzzy + VOI (Isotonic)", "Fuzzy + VOI (Platt)"),
        ("Fuzzy rules", "Crisp rules"),
        ("Oracle Bayes + VOI", "Oracle Bayes + VOI [Exact-quota benchmark]"),
        ("Logistic + VOI", "Logistic + VOI [Exact-quota benchmark]"),
        ("Fuzzy + VOI (Isotonic)", "Fuzzy + VOI (Isotonic) [Exact-quota benchmark]"),
        ("Logistic regression", "Logistic regression [Exact-quota benchmark]"),
        ("Fuzzy rules", "Fuzzy rules [Exact-quota benchmark]"),
        ("Crisp rules", "Crisp rules [Exact-quota benchmark]"),
    ]

    final["module1_main"] = {}
    for mode in ["standard", "rule_in_only"]:
        runs_m = [x[1][mode] for x in main_out]
        pol_names = [k for k in runs_m[0].keys() if not k.startswith("_")]
        pol_summary = {p: r3.agg_dict_runs([r[p] for r in runs_m]) for p in pol_names}
        pooled_fz = np.concatenate([r["_meta"]["pooled_tti_fuzzy_voi"] for r in runs_m])
        pooled_lr = np.concatenate([r["_meta"]["pooled_tti_lr_voi"] for r in runs_m])
        pooled_ob = np.concatenate([r["_meta"]["pooled_tti_oracle_voi"] for r in runs_m])
        pol_summary["_meta"] = dict(
            trace_fuzzy_voi=bm.summarise_list([r["_meta"]["trace_fuzzy_voi"] for r in runs_m]),
            lambdas={p: bm.summarise_list([r["_meta"]["lambdas"][p] for r in runs_m])
                     for p in runs_m[0]["_meta"]["lambdas"]},
            dp_dev_eligible_rate={
                p: bm.summarise_list([
                    r["_meta"]["dp_transition_diagnostics"][p]["dev_eligible_rate"]
                    for r in runs_m
                ]) for p in runs_m[0]["_meta"]["dp_transition_diagnostics"]
            },
            dp_test_eligible_rate={
                p: bm.summarise_list([
                    r["_meta"]["dp_transition_diagnostics"][p]["test_eligible_rate"]
                    for r in runs_m
                ]) for p in runs_m[0]["_meta"]["dp_transition_diagnostics"]
            },
            dp_development_budget_slack={
                p: bm.summarise_list([
                    r["_meta"]["dp_transition_diagnostics"][p]["development_budget_slack"]
                    for r in runs_m
                ]) for p in runs_m[0]["_meta"]["dp_transition_diagnostics"]
            },
            dp_transition_fallback_fraction={
                p: bm.summarise_list([
                    r["_meta"]["dp_transition_diagnostics"][p]["transition_fallback_fraction"]
                    for r in runs_m
                ]) for p in runs_m[0]["_meta"]["dp_transition_diagnostics"]
            },
            dp_transition_fallback_rows={
                p: bm.summarise_list([
                    r["_meta"]["dp_transition_diagnostics"][p]["transition_fallback_rows"]
                    for r in runs_m
                ]) for p in runs_m[0]["_meta"]["dp_transition_diagnostics"]
            },
            dp_mean_fallback_fraction={
                p: bm.summarise_list([
                    r["_meta"]["dp_transition_diagnostics"][p]["mean_fallback_fraction"]
                    for r in runs_m
                ]) for p in runs_m[0]["_meta"]["dp_transition_diagnostics"]
            },
            dp_mean_fallback_bins={
                p: bm.summarise_list([
                    r["_meta"]["dp_transition_diagnostics"][p]["mean_fallback_bins"]
                    for r in runs_m
                ]) for p in runs_m[0]["_meta"]["dp_transition_diagnostics"]
            },
            pooled_tti_fuzzy_voi=[float(np.median(pooled_fz)), float(np.quantile(pooled_fz, 0.25)), float(np.quantile(pooled_fz, 0.75)), float(np.mean(pooled_fz))],
            pooled_tti_lr_voi=[float(np.median(pooled_lr)), float(np.quantile(pooled_lr, 0.25)), float(np.quantile(pooled_lr, 0.75)), float(np.mean(pooled_lr))],
            pooled_tti_oracle_voi=[float(np.median(pooled_ob)), float(np.quantile(pooled_ob, 0.25)), float(np.quantile(pooled_ob, 0.75)), float(np.mean(pooled_ob))],
        )
        final["module1_main"][mode] = dict(
            policies=pol_summary,
            paired_tests=bm.paired_tests(runs_m, contrasts),
        )

    cal_models = list(main_out[0][2].keys())
    final["module1_calibration"] = {}
    for m in cal_models:
        curves = np.array([x[2][m]["curve"] for x in main_out], dtype=float)
        final["module1_calibration"][m] = dict(
            brier=bm.summarise_list([x[2][m]["brier"] for x in main_out]),
            ece=bm.summarise_list([x[2][m]["ece"] for x in main_out]),
            mean_curve=np.nanmean(curves, axis=0).tolist(),
        )

    final["module2_dp_convergence"] = {
        pol: {K: r3.agg_dict_runs([x[3][pol][K] for x in main_out]) for K in ["10", "20", "40", "80"]}
        for pol in ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)"]
    }

    final["module3_ablations"] = {
        pol: {lbl: r3.agg_dict_runs([x[4][pol][lbl] for x in main_out]) for lbl in main_out[0][4][pol].keys()}
        for pol in ["Oracle Bayes + VOI", "Fuzzy + VOI (Isotonic)"]
    }

    final["module4_se_sp_grid"] = {}
    for gk in main_out[0][5].keys():
        g0 = main_out[0][5][gk]
        final["module4_se_sp_grid"][gk] = dict(
            se=g0["se"], sp=g0["sp"], lr_pos=g0["lr_pos"], lr_neg=g0["lr_neg"],
            policies={p: r3.agg_dict_runs([x[5][gk][p] for x in main_out])
                      for p in ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)", "Random", "No MCG"]}
        )

    final["module6_budget_sweep"] = {
        bk: {p: r3.agg_dict_runs([x[6][bk][p] for x in main_out]) for p in main_out[0][6][bk].keys()}
        for bk in ["0.05", "0.15", "0.30"]
    }

    final["module7_queue"] = {
        pol_label: {
            load: {
                hours: {
                    emode: {
                        qmode: r3.agg_dict_runs([
                            x[7][pol_label][load][hours][emode][qmode] for x in main_out
                        ])
                        for qmode in ["FIFO", "VOI-Priority"]
                    }
                    for emode in ["fixed", "stochastic"]
                }
                for hours in ["12", "16", "24"]
            }
            for load in ["96", "400"]
        }
        for pol_label in ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)"]
    }

    del main_out
    gc.collect()

    print(f"[2/3] Running prevalence sweeps (workers={args.workers})...", flush=True)
    prev_tasks = [(seed, pv) for pv in [0.05, 0.30] for seed in seeds]
    prev_out = run_tasks(r3._worker_prevalence, prev_tasks, workers=args.workers, label="Prevalence")
    final["module6_prevalence_sweep"] = {"0.15": final["module6_budget_sweep"]["0.15"]}
    for pv in [0.05, 0.30]:
        sub = [x[2] for x in prev_out if abs(x[0] - pv) < 1e-9]
        final["module6_prevalence_sweep"][f"{pv:.2f}"] = {
            p: r3.agg_dict_runs([r[p] for r in sub]) for p in sub[0].keys()
        }
    del prev_out
    gc.collect()

    print(f"[3/3] Running ISF-troponin reliability grid (workers={args.workers})...", flush=True)
    isf_tasks = [(seed, dt_v) for dt_v in [0.0, 0.4, 0.8, 1.2, 1.6] for seed in seeds]
    isf_out = run_tasks(r3._worker_isf_grid, isf_tasks, workers=args.workers, label="ISF-Grid")
    final["module5_isf_grid"] = {}
    for dt_v in [0.0, 0.4, 0.8, 1.2, 1.6]:
        sub = [x[2] for x in isf_out if abs(x[0] - dt_v) < 1e-9]
        final["module5_isf_grid"][f"{dt_v:.1f}"] = {
            wk: r3.agg_dict_runs([r[wk] for r in sub]) for wk in sub[0].keys()
        }
    del isf_out
    gc.collect()

    print(f"[4/4] Running utility-derived test-cost sweep (workers={args.workers})...", flush=True)
    cost_out = run_tasks(_worker_cost_sweep, seeds, workers=args.workers, label="Cost-Sweep")
    final["module8_cost_sweep"] = {}
    for ck in ["0.0005", "0.0010", "0.0020", "0.0050", "0.0100", "0.0200", "0.0500"]:
        pols_c = list(cost_out[0][1][ck].keys())
        final["module8_cost_sweep"][ck] = {p: r3.agg_dict_runs([x[1][ck][p] for x in cost_out]) for p in pols_c}
    del cost_out
    gc.collect()
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    import platform, scipy, sklearn
    cfg_meta = {"benchmark_version": "2.1.0-revision", "n_reps": args.reps, "seeds": seeds, "base_config": bm.BASE, "allocation_protocol": allocation_protocol, "evaluation_protocol": evaluation_protocol, "queueing_protocol": queueing_protocol, "cost_sweep_grid": [0.0005, 0.001, 0.002, 0.005, 0.010, 0.020, 0.050], "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}}
    with open(os.path.join(out_dir if out_dir else ".", "config.json"), "w") as fc:
        json.dump(cfg_meta, fc, indent=2)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(final, f, indent=2)

    print(f"Done! Saved all experimental modules to {args.output} in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()