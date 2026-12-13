"""
Parallel Stage 3 Q1 Benchmark Execution Script (30 Monte Carlo Replicates across all 7 Modules).
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import opm_mcg_voi_benchmark as bm


def _worker_main_and_derived(seed):
    """Runs Module 1 (Main + Rule-in-only + Calibration), Module 2 (DP bins), Module 3 (Ablations),
    Module 4 (2D Se/Sp LR grid), Module 6a (Budget sweep), and Module 7 (Queueing) on identical cohorts."""
    s = dict(bm.BASE)
    out_modes, cal, artifacts = bm.run_replicate(seed, s, want_nn=True, want_platt=True)
    dev, test, lr_d, lr_t, fz_iso_d, fz_iso_t, saved_invs = artifacts
    rng = np.random.default_rng(seed + 50000)

    # --- Module 2: DP Markov Discretization Convergence (K = 10, 20, 40, 80) ---
    dp_conv = {}
    for pol_name, pd_, pt_ in [
        ("Oracle Bayes + VOI", dev["p_exact"], test["p_exact"]),
        ("Logistic + VOI", lr_d, lr_t),
        ("Fuzzy + VOI (Isotonic)", fz_iso_d, fz_iso_t),
    ]:
        dp_conv[pol_name] = {}
        ref_inv = saved_invs["standard"][pol_name]
        for K in [10, 20, 40, 80]:
            if K == 40:
                inv = ref_inv
                lam = out_modes["standard"]["_meta"]["lambdas"][pol_name]
                raw_r = out_modes["standard"][pol_name]["raw_rate"]
                dp_diag = out_modes["standard"]["_meta"]["dp_transition_diagnostics"][pol_name]
            else:
                inv_raw, lam, dp_diag = bm.dp_voi_policy(
                    pd_, pt_, s, rule_in_only=False, n_bins=K, return_diagnostics=True
                )
                raw_r = float((inv_raw >= 0).mean())
                pri = bm.dp_patient_priority(pt_, s, lam, rule_in_only=False)
                inv = bm.enforce_max_budget(inv_raw, pri, s["budget"], rng)
            ev = bm.evaluate_policy(test, inv, s, rule_in_only=False, raw_rate=raw_r)
            ev["dev_eligible_rate"] = dp_diag["dev_eligible_rate"]
            ev["test_eligible_rate"] = dp_diag["test_eligible_rate"]
            ev["development_budget_slack"] = dp_diag["development_budget_slack"]
            ev["transition_fallback_fraction"] = dp_diag["transition_fallback_fraction"]
            ev["mean_fallback_fraction"] = dp_diag["mean_fallback_fraction"]
            agree = float(((inv >= 0) == (ref_inv >= 0)).mean())
            both = (inv >= 0) & (ref_inv >= 0)
            epoch_diff = float(np.mean(np.abs(inv[both] - ref_inv[both])) * s["dt"]) if both.any() else 0.0
            ev["agree_vs_40"] = agree
            ev["epoch_diff_min_vs_40"] = epoch_diff
            ev["lambda"] = lam
            dp_conv[pol_name][str(K)] = ev

    # --- Module 3: Physiological Channel Ablations ---
    abl_specs = [
        ("Full multimodal", (0, 1, 2, 3), True),
        ("- ECG-PPG discordance", (1, 2, 3), True),
        ("- SpO2 trajectory", (0, 2, 3), True),
        ("- Blood pressure", (0, 1, 3), True),
        ("- ISF-troponin", (0, 1, 2), True),
        ("- Pretest clinical risk (z0)", (0, 1, 2, 3), False),
    ]
    ablations = {"Oracle Bayes + VOI": {}, "Fuzzy + VOI (Isotonic)": {}}
    for label, chs, use_z0 in abl_specs:
        if label == "Full multimodal":
            ablations["Oracle Bayes + VOI"][label] = out_modes["standard"]["Oracle Bayes + VOI"]
            ablations["Fuzzy + VOI (Isotonic)"][label] = out_modes["standard"]["Fuzzy + VOI (Isotonic)"]
            continue
        ob_d = bm.compute_exact_bayes(dev, s, active_channels=chs, use_pretest=use_z0)
        ob_t = bm.compute_exact_bayes(test, s, active_channels=chs, use_pretest=use_z0)
        inv_raw, lam_ob = bm.dp_voi_policy(ob_d, ob_t, s, rule_in_only=False)
        pri = bm.dp_patient_priority(ob_t, s, lam_ob, rule_in_only=False)
        inv_ob = bm.enforce_max_budget(inv_raw, pri, s["budget"], rng)
        ablations["Oracle Bayes + VOI"][label] = bm.evaluate_policy(test, inv_ob, s, raw_rate=float((inv_raw >= 0).mean()), beliefs=ob_t)

        fd_a, _ = bm.fuzzy_trajectory(dev, s["w_isf"], crisp=False, use_pretest=use_z0, active_channels=chs)
        ft_a, _ = bm.fuzzy_trajectory(test, s["w_isf"], crisp=False, use_pretest=use_z0, active_channels=chs)
        iso_d, iso_t = bm.calibrate_scores(fd_a, dev["y"], ft_a, method="isotonic")
        inv_raw_f, lam_f = bm.dp_voi_policy(iso_d, iso_t, s, rule_in_only=False)
        pri_f = bm.dp_patient_priority(iso_t, s, lam_f, rule_in_only=False)
        inv_fz = bm.enforce_max_budget(inv_raw_f, pri_f, s["budget"], rng)
        ablations["Fuzzy + VOI (Isotonic)"][label] = bm.evaluate_policy(test, inv_fz, s, raw_rate=float((inv_raw_f >= 0).mean()), beliefs=ob_t)

    # --- Module 4: 2D OPM-MCG Diagnostic Performance & Likelihood-Ratio Grid ---
    se_sp_grid = {}
    op_points = [
        (0.70, 0.70), (0.75, 0.75), (0.83, 0.77), (0.85, 0.85),
        (0.90, 0.85), (0.90, 0.90), (0.95, 0.90), (0.95, 0.95)
    ]
    u_mcg = rng.random(s["n_test"])
    for se, sp in op_points:
        s_op = dict(s, mcg_se=se, mcg_sp=sp)
        test_op = dict(test)
        test_op["mcg"] = np.where(test["y"] == 1, u_mcg < se, u_mcg > sp).astype(int)
        key = f"{se:.2f}_{sp:.2f}"
        se_sp_grid[key] = dict(
            se=se, sp=sp,
            lr_pos=round(se / (1.0 - sp), 3),
            lr_neg=round((1.0 - se) / sp, 3),
        )
        for pname, pd_, pt_ in [
            ("Oracle Bayes + VOI", dev["p_exact"], test["p_exact"]),
            ("Logistic + VOI", lr_d, lr_t),
            ("Fuzzy + VOI (Isotonic)", fz_iso_d, fz_iso_t),
        ]:
            inv_raw, lam = bm.dp_voi_policy(pd_, pt_, s_op, rule_in_only=False)
            pri = bm.dp_patient_priority(pt_, s_op, lam, rule_in_only=False)
            inv = bm.enforce_max_budget(inv_raw, pri, s_op["budget"], rng)
            se_sp_grid[key][pname] = bm.evaluate_policy(test_op, inv, s_op, raw_rate=float((inv_raw >= 0).mean()))

        rand_inv = np.full(s["n_test"], -1, dtype=int)
        rand_inv[rng.choice(s["n_test"], int(np.floor(float(s["budget"]) * s["n_test"] + 1e-12)), replace=False)] = 0
        se_sp_grid[key]["Random"] = bm.evaluate_policy(test_op, rand_inv, s_op)
        se_sp_grid[key]["No MCG"] = bm.evaluate_policy(test_op, np.full(s["n_test"], -1, dtype=int), s_op)

    # --- Module 6a: Budget Sensitivity Sweep (5%, 15%, 30%) ---
    budget_sweep = {}
    for b_val in [0.05, 0.15, 0.30]:
        if b_val == 0.15:
            budget_sweep["0.15"] = {
                k: out_modes["standard"][k] for k in [
                    "Clairvoyant Oracle", "Oracle Bayes + VOI", "Logistic + VOI",
                    "Fuzzy + VOI (Isotonic)", "Crisp rules", "Fuzzy rules", "Random", "No MCG"
                ]
            }
            continue
        sb = dict(s, budget=b_val)
        bres = {}
        for pname, pd_, pt_ in [
            ("Oracle Bayes + VOI", dev["p_exact"], test["p_exact"]),
            ("Logistic + VOI", lr_d, lr_t),
            ("Fuzzy + VOI (Isotonic)", fz_iso_d, fz_iso_t),
        ]:
            inv_raw, lam = bm.dp_voi_policy(pd_, pt_, sb, rule_in_only=False)
            pri = bm.dp_patient_priority(pt_, sb, lam, rule_in_only=False)
            inv = bm.enforce_max_budget(inv_raw, pri, b_val, rng)
            bres[pname] = bm.evaluate_policy(test, inv, sb, raw_rate=float((inv_raw >= 0).mean()))
        for pname, (sd, st) in [
            ("Fuzzy rules", (bm.fuzzy_trajectory(dev, s["w_isf"], crisp=False)[0] + 1e-6 * dev["z0"][:, None],
                             bm.fuzzy_trajectory(test, s["w_isf"], crisp=False)[0] + 1e-6 * test["z0"][:, None])),
            ("Crisp rules", (bm.fuzzy_trajectory(dev, s["w_isf"], crisp=True)[0] + 1e-6 * dev["z0"][:, None],
                             bm.fuzzy_trajectory(test, s["w_isf"], crisp=True)[0] + 1e-6 * test["z0"][:, None])),
        ]:
            inv_raw = bm.sequential_threshold_policy(sd, st, b_val)
            inv = bm.enforce_max_budget(inv_raw, st, b_val, rng)
            bres[pname] = bm.evaluate_policy(test, inv, sb, raw_rate=float((inv_raw >= 0).mean()))
        rand_inv = np.full(s["n_test"], -1, dtype=int)
        rand_inv[rng.choice(s["n_test"], int(np.floor(float(b_val) * s["n_test"] + 1e-12)), replace=False)] = 0
        bres["Random"] = bm.evaluate_policy(test, rand_inv, sb)
        bres["No MCG"] = bm.evaluate_policy(test, np.full(s["n_test"], -1, dtype=int), sb)
        bres["Clairvoyant Oracle"] = bm.evaluate_policy(test, bm.clairvoyant_oracle_inv(test, sb, False), sb)
        budget_sweep[f"{b_val:.2f}"] = bres

    # --- Module 7: Single-Scanner Queueing on Actual VOI Stopping Policies ---
    queue_res = {}
    for pol_label, inv_pol, bel_pol in [
        ("Oracle Bayes + VOI", saved_invs["standard"]["Oracle Bayes + VOI"], test["p_exact"]),
        ("Logistic + VOI", saved_invs["standard"]["Logistic + VOI"], lr_t),
        ("Fuzzy + VOI (Isotonic)", saved_invs["standard"]["Fuzzy + VOI (Isotonic)"], fz_iso_t),
    ]:
        queue_res[pol_label] = {}
        for load in [96, 400]:
            queue_res[pol_label][str(load)] = {}
            for hours in [12, 16, 24]:
                queue_res[pol_label][str(load)][str(hours)] = {}
                for emode in ["fixed", "stochastic"]:
                    qrng = np.random.default_rng(
                        seed + 90000 + load + hours * 100 + (0 if emode == "fixed" else 7)
                    )
                    queue_res[pol_label][str(load)][str(hours)][emode] = bm.simulate_queue(
                        inv_pol, bel_pol, test["y"], s, qrng,
                        load_per_day=load, exam_mode=emode, operating_hours=hours
                    )

    return seed, out_modes, cal, dp_conv, ablations, se_sp_grid, budget_sweep, queue_res


def _worker_prevalence(args):
    """Module 6b: Prevalence Sensitivity Sweep (5% and 30%; 15% taken from main)."""
    seed, prev_val = args
    s = dict(bm.BASE, prev=prev_val)
    rng = np.random.default_rng(seed + int(prev_val * 100000))
    dev = bm.simulate_cohort(s["n_dev"], s, rng, compute_bayes=True)
    test = bm.simulate_cohort(s["n_test"], s, rng, compute_bayes=True)
    T = s["T"]
    Xd = np.stack([bm.extract_features(dev, k) for k in range(T)], 1)
    Xt = np.stack([bm.extract_features(test, k) for k in range(T)], 1)
    yy = np.repeat(dev["y"], T)
    sc = bm.StandardScaler().fit(Xd.reshape(-1, Xd.shape[2]))
    lr = bm.LogisticRegression(max_iter=2000).fit(sc.transform(Xd.reshape(-1, Xd.shape[2])), yy)
    lr_d = lr.predict_proba(sc.transform(Xd.reshape(-1, Xd.shape[2])))[:, 1].reshape(s["n_dev"], T)
    lr_t = lr.predict_proba(sc.transform(Xt.reshape(-1, Xd.shape[2])))[:, 1].reshape(s["n_test"], T)
    fz_d, _ = bm.fuzzy_trajectory(dev, s["w_isf"], crisp=False)
    fz_t, _ = bm.fuzzy_trajectory(test, s["w_isf"], crisp=False)
    cr_d, _ = bm.fuzzy_trajectory(dev, s["w_isf"], crisp=True)
    cr_t, _ = bm.fuzzy_trajectory(test, s["w_isf"], crisp=True)
    iso_d, iso_t = bm.calibrate_scores(fz_d, dev["y"], fz_t, method="isotonic")

    b = s["budget"]
    out = {}
    for pname, pd_, pt_ in [
        ("Oracle Bayes + VOI", dev["p_exact"], test["p_exact"]),
        ("Logistic + VOI", lr_d, lr_t),
        ("Fuzzy + VOI (Isotonic)", iso_d, iso_t),
    ]:
        inv_raw, lam = bm.dp_voi_policy(pd_, pt_, s, rule_in_only=False)
        pri = bm.dp_patient_priority(pt_, s, lam, rule_in_only=False)
        inv = bm.enforce_max_budget(inv_raw, pri, b, rng)
        out[pname] = bm.evaluate_policy(test, inv, s, raw_rate=float((inv_raw >= 0).mean()))
    for pname, sd, st in [
        ("Fuzzy rules", fz_d + 1e-6 * dev["z0"][:, None], fz_t + 1e-6 * test["z0"][:, None]),
        ("Crisp rules", cr_d + 1e-6 * dev["z0"][:, None], cr_t + 1e-6 * test["z0"][:, None]),
    ]:
        inv_raw = bm.sequential_threshold_policy(sd, st, b)
        inv = bm.enforce_max_budget(inv_raw, st, b, rng)
        out[pname] = bm.evaluate_policy(test, inv, s, raw_rate=float((inv_raw >= 0).mean()))
    rand_inv = np.full(s["n_test"], -1, dtype=int)
    rand_inv[rng.choice(s["n_test"], int(round(b * s["n_test"])), replace=False)] = 0
    out["Random"] = bm.evaluate_policy(test, rand_inv, s)
    out["No MCG"] = bm.evaluate_policy(test, np.full(s["n_test"], -1, dtype=int), s)
    out["Clairvoyant Oracle"] = bm.evaluate_policy(test, bm.clairvoyant_oracle_inv(test, s, False), s)
    return prev_val, seed, out


def _worker_isf_grid(args):
    """Module 5: ISF-Troponin Reliability Weight Grid & Empirical DEV Calibration."""
    seed, d_trop_val = args
    d_vec = [0.50, 0.30, 0.30, d_trop_val]
    s = dict(bm.BASE, d_vec=d_vec)
    rng = np.random.default_rng(seed + int(d_trop_val * 10000) + 77000)
    dev = bm.simulate_cohort(s["n_dev"], s, rng, compute_bayes=True)
    test = bm.simulate_cohort(s["n_test"], s, rng, compute_bayes=True)

    inv_ob_raw, lam_ob = bm.dp_voi_policy(dev["p_exact"], test["p_exact"], s, rule_in_only=False)
    pri_ob = bm.dp_patient_priority(test["p_exact"], s, lam_ob, rule_in_only=False)
    inv_ob = bm.enforce_max_budget(inv_ob_raw, pri_ob, s["budget"], rng)
    res_ob = bm.evaluate_policy(test, inv_ob, s, raw_rate=float((inv_ob_raw >= 0).mean()))

    w_grid = [0.0, 0.2, 0.5, 0.8, 1.0]
    w_res = {}
    dev_nb = {}
    inv_w0 = None
    for w_val in w_grid:
        fd, _ = bm.fuzzy_trajectory(dev, w_val, crisp=False)
        ft, _ = bm.fuzzy_trajectory(test, w_val, crisp=False)
        iso_d, iso_t = bm.calibrate_scores(fd, dev["y"], ft, method="isotonic")
        inv_raw, lam = bm.dp_voi_policy(iso_d, iso_t, s, rule_in_only=False)
        pri = bm.dp_patient_priority(iso_t, s, lam, rule_in_only=False)
        inv = bm.enforce_max_budget(inv_raw, pri, s["budget"], rng)
        ev = bm.evaluate_policy(test, inv, s, raw_rate=float((inv_raw >= 0).mean()))
        if w_val == 0.0:
            inv_w0 = inv >= 0
            ev["trop_dep"] = 0.0
        else:
            got = inv >= 0
            ev["trop_dep"] = float(1.0 - (inv_w0 & got).sum() / max(got.sum(), 1))
        w_res[f"{w_val:.1f}"] = ev

        inv_dev_raw, lam_dev = bm.dp_voi_policy(iso_d, iso_d, s, rule_in_only=False)
        pri_d = bm.dp_patient_priority(iso_d, s, lam_dev, rule_in_only=False)
        inv_dev = bm.enforce_max_budget(inv_dev_raw, pri_d, s["budget"], rng)
        dev_nb[w_val] = bm.evaluate_policy(dev, inv_dev, s)["netben"]

    best_w = max(w_grid, key=lambda wv: dev_nb[wv])
    calibrated_ev = dict(w_res[f"{best_w:.1f}"])
    calibrated_ev["chosen_w"] = float(best_w)
    w_res["DEV-calibrated"] = calibrated_ev
    w_res["Oracle Bayes + VOI"] = res_ob
    return d_trop_val, seed, w_res


def agg_dict_runs(run_list):
    """Aggregates a list of dicts of {metric: scalar} into {metric: [mean, sd, q025, q975]}."""
    keys = [k for k in run_list[0].keys() if not k.startswith("_")]
    return {k: bm.summarise_list([r[k] for r in run_list]) for k in keys}


def main():
    t_start = time.time()
    N_REPS = 30
    seeds = [1000 + i for i in range(N_REPS)]

    with ProcessPoolExecutor(max_workers=8) as ex:
        main_out = list(ex.map(_worker_main_and_derived, seeds))
    t_m1 = time.time()
    print(f"[1/3] Main + DP + Ablations + Se/Sp + Budget + Queue (30 reps) finished in {t_m1 - t_start:.1f}s", flush=True)

    prev_tasks = [(seed, pv) for pv in [0.05, 0.30] for seed in seeds]
    with ProcessPoolExecutor(max_workers=8) as ex:
        prev_out = list(ex.map(_worker_prevalence, prev_tasks))
    t_m2 = time.time()
    print(f"[2/3] Prevalence sweeps (30 reps x 2) finished in {t_m2 - t_m1:.1f}s", flush=True)

    isf_tasks = [(seed, dt_v) for dt_v in [0.0, 0.4, 0.8, 1.2, 1.6] for seed in seeds]
    with ProcessPoolExecutor(max_workers=8) as ex:
        isf_out = list(ex.map(_worker_isf_grid, isf_tasks))
    t_m3 = time.time()
    print(f"[3/3] ISF reliability weight grid (30 reps x 5) finished in {t_m3 - t_m2:.1f}s", flush=True)

    final = {"config": bm.BASE, "n_reps": N_REPS}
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
    ]
    final["module1_main"] = {}
    for mode in ["standard", "rule_in_only"]:
        runs_m = [x[1][mode] for x in main_out]
        pol_names = [k for k in runs_m[0].keys() if not k.startswith("_")]
        pol_summary = {p: agg_dict_runs([r[p] for r in runs_m]) for p in pol_names}
        pooled_fz = np.concatenate([r["_meta"]["pooled_tti_fuzzy_voi"] for r in runs_m])
        pooled_lr = np.concatenate([r["_meta"]["pooled_tti_lr_voi"] for r in runs_m])
        pooled_ob = np.concatenate([r["_meta"]["pooled_tti_oracle_voi"] for r in runs_m])
        pol_summary["_meta"] = dict(
            trace_fuzzy_voi=bm.summarise_list([r["_meta"]["trace_fuzzy_voi"] for r in runs_m]),
            lambdas={p: bm.summarise_list([r["_meta"]["lambdas"][p] for r in runs_m])
                     for p in runs_m[0]["_meta"]["lambdas"]},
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
        curves = np.array([x[2][m]["curve"] for x in main_out])
        final["module1_calibration"][m] = dict(
            brier=bm.summarise_list([x[2][m]["brier"] for x in main_out]),
            ece=bm.summarise_list([x[2][m]["ece"] for x in main_out]),
            mean_curve=np.nanmean(curves, axis=0).tolist(),
        )

    final["module2_dp_convergence"] = {}
    for pol in ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)"]:
        final["module2_dp_convergence"][pol] = {
            K: agg_dict_runs([x[3][pol][K] for x in main_out]) for K in ["10", "20", "40", "80"]
        }

    final["module3_ablations"] = {}
    for pol in ["Oracle Bayes + VOI", "Fuzzy + VOI (Isotonic)"]:
        labels = list(main_out[0][4][pol].keys())
        final["module3_ablations"][pol] = {
            lbl: agg_dict_runs([x[4][pol][lbl] for x in main_out]) for lbl in labels
        }

    grid_keys = list(main_out[0][5].keys())
    final["module4_se_sp_grid"] = {}
    for gk in grid_keys:
        g0 = main_out[0][5][gk]
        final["module4_se_sp_grid"][gk] = dict(
            se=g0["se"], sp=g0["sp"], lr_pos=g0["lr_pos"], lr_neg=g0["lr_neg"],
            policies={p: agg_dict_runs([x[5][gk][p] for x in main_out])
                      for p in ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)", "Random", "No MCG"]}
        )

    final["module5_isf_grid"] = {}
    for dt_v in [0.0, 0.4, 0.8, 1.2, 1.6]:
        sub = [x[2] for x in isf_out if abs(x[0] - dt_v) < 1e-9]
        w_keys = list(sub[0].keys())
        final["module5_isf_grid"][f"{dt_v:.1f}"] = {
            wk: agg_dict_runs([r[wk] for r in sub]) for wk in w_keys
        }

    final["module6_budget_sweep"] = {}
    for bk in ["0.05", "0.15", "0.30"]:
        pols = list(main_out[0][6][bk].keys())
        final["module6_budget_sweep"][bk] = {
            p: agg_dict_runs([x[6][bk][p] for x in main_out]) for p in pols
        }

    final["module6_prevalence_sweep"] = {"0.15": final["module6_budget_sweep"]["0.15"]}
    for pv in [0.05, 0.30]:
        sub = [x[2] for x in prev_out if abs(x[0] - pv) < 1e-9]
        pols = list(sub[0].keys())
        final["module6_prevalence_sweep"][f"{pv:.2f}"] = {
            p: agg_dict_runs([r[p] for r in sub]) for p in pols
        }

    final["module7_queue"] = {}
    for pol_label in ["Fuzzy + VOI (Isotonic)", "Logistic + VOI", "Fuzzy rules"]:
        final["module7_queue"][pol_label] = {}
        for load in ["96", "400"]:
            final["module7_queue"][pol_label][load] = {}
            for emode in ["fixed", "stochastic"]:
                final["module7_queue"][pol_label][load][emode] = {
                    qmode: agg_dict_runs([x[7][pol_label][load][emode][qmode] for x in main_out])
                    for qmode in ["FIFO", "VOI-Priority"]
                }

    with open("stage3_q1_results.json", "w") as f:
        json.dump(final, f, indent=2)
    print(f"ALL 7 MODULES SAVED to stage3_q1_results.json in {time.time() - t_start:.1f}s total.")


if __name__ == "__main__":
    main()