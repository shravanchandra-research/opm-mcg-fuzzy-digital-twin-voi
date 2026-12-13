import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import opm_mcg_voi_benchmark as bm

METRICS = [
    "scanned_above_threshold_rate",
    "negative_mcg_rate",
    "above_threshold_negative_mcg_count",
    "raw_negative_deescalation_count",
    "raw_negative_deescalation_rate_among_above_negative",
    "effective_negative_deescalation_count",
    "true_high_risk_scanned_count",
    "true_high_risk_deescalation_count",
    "true_high_risk_deescalation_rate_among_scanned",
    "future_wearable_recovery_count",
    "future_wearable_recovery_rate_among_raw_deescalations",
    "true_high_risk_recovery_count",
    "missed",
    "netben",
    "netben_cost",
    "inv_rate",
    "eligible_rate",
    "unused_capacity_rate",
    "forced_scan_rate",
]


def worker(seed):
    out_modes, _, _ = bm.run_replicate(seed, bm.BASE, want_nn=True, want_platt=True)
    return seed, out_modes


def main():
    parser = argparse.ArgumentParser(
        description="Recompute paired Monte Carlo de-escalation diagnostics on the primary seeds."
    )
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", default="results/deescalation_diagnostics.json")
    args = parser.parse_args()

    seeds = [1000 + i for i in range(args.reps)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(worker, seeds))

    summary = {"n_reps": args.reps, "seeds": seeds, "config": bm.BASE, "modes": {}}
    for mode in ["standard", "rule_in_only"]:
        policies = list(runs[0][1][mode].keys())
        policies = [p for p in policies if not p.startswith("_")]
        mode_out = {}
        for policy in policies:
            mode_out[policy] = {}
            for metric in METRICS:
                values = [run[1][mode][policy][metric] for run in runs]
                mode_out[policy][metric] = bm.summarise_list(values)
        summary["modes"][mode] = mode_out

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=True)
    print(f"Saved {args.reps}-replicate diagnostics to {args.output}", flush=True)


if __name__ == "__main__":
    main()
