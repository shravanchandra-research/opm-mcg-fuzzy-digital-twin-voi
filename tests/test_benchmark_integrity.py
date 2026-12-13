import os, sys, copy, unittest, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import opm_mcg_voi_benchmark as m
class TestBenchmarkIntegrity(unittest.TestCase):
    def test_common_horizon_uses_final_wearable_evidence(self):
        s = dict(m.BASE)
        beliefs = np.array([[0.10, 0.15, 0.20, 0.60]], dtype=float)
        mcg = np.array([0], dtype=int)
        inv = np.array([2], dtype=int)
        p = m.final_evaluation_posterior(beliefs, mcg, inv, s, rule_in_only=False)
        expected = m.bayes_mcg_update(np.array([0.60]), mcg, s)
        np.testing.assert_allclose(p, expected, rtol=0.0, atol=1e-12)

        # The scan-time belief does not replace the final common-horizon belief.
        beliefs_changed_at_scan = beliefs.copy()
        beliefs_changed_at_scan[0, 2] = 0.95
        p_same = m.final_evaluation_posterior(
            beliefs_changed_at_scan, mcg, inv, s, rule_in_only=False
        )
        np.testing.assert_allclose(p_same, p, rtol=0.0, atol=1e-12)

        # An unscanned patient is evaluated using the final wearable posterior.
        no_scan = m.final_evaluation_posterior(
            beliefs, mcg, np.array([-1]), s, rule_in_only=False
        )
        np.testing.assert_allclose(no_scan, np.array([0.60]), rtol=0.0, atol=1e-12)

    def test_rule_in_only_safeguard_never_deescalates(self):
        s = dict(m.BASE)
        beliefs = np.array([[0.10, 0.20, 0.30, 0.60]], dtype=float)
        negative_mcg = np.array([0], dtype=int)
        scanned = m.final_evaluation_posterior(
            beliefs, negative_mcg, np.array([1]), s, rule_in_only=True
        )
        np.testing.assert_allclose(scanned, np.array([0.60]), rtol=0.0, atol=1e-12)

    def test_primary_max_budget_never_forces_ineligible_scans(self):
        n, T, budget = 100, m.BASE["T"], 0.15
        pri = np.tile(np.linspace(0.01, 0.50, T), (n, 1))
        under = np.full(n, -1, dtype=int)
        under[:5] = 1
        out_under = m.enforce_max_budget(under, pri, budget)
        self.assertEqual(int((out_under >= 0).sum()), 5)
        np.testing.assert_array_equal(out_under >= 0, under >= 0)

        over = np.full(n, -1, dtype=int)
        over[:25] = np.arange(25) % T
        out_over_1 = m.enforce_max_budget(over, pri, budget)
        out_over_2 = m.enforce_max_budget(over, pri, budget)
        self.assertEqual(int((out_over_1 >= 0).sum()), 15)
        np.testing.assert_array_equal(out_over_1, out_over_2)
        self.assertTrue(np.all((out_over_1 >= 0) <= (over >= 0)))

    def test_exact_quota_is_secondary_and_may_fill_capacity(self):
        n, T, budget = 100, m.BASE["T"], 0.15
        pri = np.tile(np.linspace(0.01, 0.50, T), (n, 1))
        under = np.full(n, -1, dtype=int)
        under[:5] = 1
        out = m.enforce_exact_quota_benchmark(under, pri, budget)
        self.assertEqual(int((out >= 0).sum()), 15)
        self.assertGreater(int(((out >= 0) & (under < 0)).sum()), 0)

    def test_dp_transition_rows_are_stochastic_with_empty_bin_fallback(self):
        # State 1 is unobserved as a source at epoch 0; it must not yield a zero row.
        bins = np.array([
            [0, 0, 0],
            [0, 1, 1],
            [2, 2, 1],
            [2, 1, 0],
        ], dtype=int)
        P, fallback_rows = m.estimate_markov_transitions(bins, n_bins=3)
        self.assertGreater(fallback_rows, 0)
        np.testing.assert_allclose(P.sum(axis=2), np.ones((2, 3)), rtol=0.0, atol=1e-12)
        self.assertTrue(np.all(P >= 0.0))
        # Empty source bin 1 at epoch 0 copies the nearest occupied source row (bin 0).
        np.testing.assert_allclose(P[0, 1], P[0, 0], rtol=0.0, atol=1e-12)

    def test_dp_bin_means_use_nearest_occupied_bin_fallback(self):
        bins = np.array([
            [0, 0, 0],
            [0, 1, 1],
            [2, 2, 1],
            [2, 1, 0],
        ], dtype=int)
        values = np.array([
            [0.2, 0.3, 0.4],
            [0.4, 0.5, 0.6],
            [0.6, 0.7, 0.8],
            [0.8, 0.9, 1.0],
        ], dtype=float)
        means, fallback_bins = m.estimate_bin_means(bins, values, n_bins=3)
        self.assertGreater(fallback_bins, 0)
        self.assertAlmostEqual(means[0, 1], means[0, 0])
        self.assertTrue(np.all(np.isfinite(means)))

    def test_dp_policy_respects_capacity_and_cache(self):
        s = dict(m.BASE, dp_bins=5, budget=0.20)
        rng = np.random.default_rng(2026)
        p_dev = rng.uniform(0.01, 0.99, size=(60, s["T"]))
        p_test = rng.uniform(0.01, 0.99, size=(40, s["T"]))
        inv_raw, lam, diag = m.dp_voi_policy(
            p_dev, p_test, s, return_diagnostics=True
        )
        self.assertEqual(inv_raw.shape, (40,))
        self.assertTrue(np.all((inv_raw >= -1) & (inv_raw < s["T"])))
        self.assertTrue(np.isfinite(lam))
        self.assertEqual(diag["transition_rows_total"], (s["T"] - 1) * diag["dp_bins"])
        self.assertGreaterEqual(diag["transition_fallback_fraction"], 0.0)
        self.assertGreaterEqual(diag["dev_eligible_rate"], 0.0)
        self.assertGreaterEqual(diag["test_eligible_rate"], 0.0)
        self.assertGreaterEqual(diag["development_budget_slack"], 0.0)

        # A repeated call with the same arrays should hit a valid weak-reference cache entry.
        inv_cached, lam_cached = m.dp_voi_policy(p_dev, p_test, s)
        np.testing.assert_array_equal(inv_cached, inv_raw)
        self.assertAlmostEqual(lam_cached, lam, places=12)

        priority = m.dp_patient_priority(p_test, s, lam)
        selected = m.enforce_max_budget(inv_raw, priority, s["budget"])
        self.assertLessEqual(int((selected >= 0).sum()), int(np.floor(s["budget"] * 40)))
        self.assertTrue(np.all((selected >= 0) <= (inv_raw >= 0)))

    def test_r7_soft_discordance_operator(self):
        a = np.array([0.0, 1.0, 0.0, 1.0, 0.5])
        b = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
        expected = np.array([0.0, 1.0, 1.0, 0.0, 0.375])
        np.testing.assert_allclose(m.soft_discordance(a, b), expected, rtol=0.0, atol=1e-12)

    def test_holm_adjustment_and_paired_confidence_intervals(self):
        adjusted = m.holm_adjust([0.01, 0.04, 0.03])
        np.testing.assert_allclose(adjusted, np.array([0.03, 0.06, 0.06]), atol=1e-12)

        runs = []
        for delta in [0.8, 1.0, 1.2, 0.9, 1.1]:
            runs.append({
                "VOI": {"netben": 10.0 + delta},
                "Risk": {"netben": 10.0},
                "Random": {"netben": 9.0},
            })
        contrasts = [("VOI", "Risk"), ("VOI", "Random")]
        paired = m.paired_tests(runs, contrasts, metrics=("netben",))
        self.assertIn("netben", paired)
        self.assertIn("VOI minus Risk", paired["netben"])
        item = paired["netben"]["VOI minus Risk"]
        self.assertIn("n_pairs", item, msg=repr(item))
        self.assertEqual(item["n_pairs"], 5)
        self.assertLess(item["ci95_low"], item["mean"])
        self.assertGreater(item["ci95_high"], item["mean"])
        self.assertIn("p_holm_ttest", item)
        self.assertIn("p_holm_wilcoxon", item)
        self.assertAlmostEqual(item["p_holm"], item["p_holm_ttest"])

    def test_scanner_operating_window(self):
        self.assertEqual(m._next_scanner_open_time(0.0, 12), 480.0)
        self.assertEqual(m._next_scanner_open_time(1300.0, 12), 1920.0)
        self.assertEqual(m._next_scanner_open_time(100.0, 16), 360.0)
        self.assertEqual(m._next_scanner_open_time(100.0, 24), 100.0)
        self.assertEqual(m._next_scanner_open_time(1320.0, 16), 1800.0)

    def test_negative_mcg_deescalation_and_future_recovery_metrics(self):
        s = dict(m.BASE, budget=0.67)
        D = {
            "y": np.array([1, 1, 0], dtype=int),
            "mcg": np.array([0, 1, 0], dtype=int),
            "p_exact": np.array([
                [0.10, 0.20, 0.90],
                [0.20, 0.80, 0.90],
                [0.05, 0.05, 0.05],
            ], dtype=float),
        }
        inv = np.array([1, 1, -1], dtype=int)
        standard = m.evaluate_policy(D, inv, s, rule_in_only=False)
        self.assertEqual(standard["raw_negative_deescalation_count"], 1)
        self.assertEqual(standard["true_high_risk_deescalation_count"], 1)
        self.assertEqual(standard["future_wearable_recovery_count"], 1)
        guarded = m.evaluate_policy(D, inv, s, rule_in_only=True)
        self.assertEqual(guarded["raw_negative_deescalation_count"], 1)
        self.assertEqual(guarded["effective_negative_deescalation_count"], 0)

    def test_markov_burst_and_ar1_dynamics(self):
        s=dict(m.BASE); rng=np.random.default_rng(7)
        D=m.simulate_cohort(2000,s,rng,compute_bayes=True)
        art=D["art"]; corr=np.corrcoef(art[:,:-1].ravel(),art[:,1:].ravel())[0,1]
        self.assertGreater(corr,0.25)
        self.assertTrue(np.all((D["p_exact"]>=0.0)&(D["p_exact"]<=1.0)))

    def test_exact_bayes_matches_scipy_kalman(self):
        from scipy import linalg
        s=dict(m.BASE); rng=np.random.default_rng(123); D=m.simulate_cohort(24,s,rng,compute_bayes=False)
        [D["M"].__setitem__((bits,0),[(bits>>c)&1==1 for c in range(4)]) for bits in range(16)]
        covs=m._build_covs(s); Su,Ce=covs[0],covs[1]; d=np.asarray(s["d_vec"],float); tg=(np.arange(s["T"])+1)*s["dt"]; rt=1.0-np.exp(-tg/s["tau_trop"]); ri=1.0-np.exp(-tg/s["tau_isch"]); rho=float(s["rho_ar"]); Q=(1.0-rho**2)*Su
        for chs,uz in [((0,1,2,3),True),((0,1,2),True),((1,2,3),False)]:
            pf=m.compute_exact_bayes(D,s,active_channels=chs,use_pretest=uz); pr=np.zeros_like(pf)
            for i in range(24):
                lo=np.log(s["prev"]/(1.0-s["prev"]))+(s["mu_z"]/(s["sigma_z"]**2)*(D["z0"][i]-0.5*s["mu_z"]) if uz else 0.0); u0=np.zeros(4); u1=np.zeros(4); P=Su.copy()
                for k in range(s["T"]):
                    qk=D["q_t"][i,k]; att=0.4+0.6*qk; sdw=s["sigma_eps"]*(1.5-0.5*qk)*(1.0+0.75*D["art"][i,k]); sc=np.array([sdw,sdw,sdw,s["sigma_eps"]]); Rk=Ce*np.outer(sc,sc); mu1=np.array([att*d[0]*ri[k],att*d[1]*ri[k],att*d[2]*ri[k],d[3]*rt[k]]); obs=[c for c in chs if D["M"][i,k,c]]
                    if obs:
                        Soo=P[np.ix_(obs,obs)]+Rk[np.ix_(obs,obs)]; e0=D["X"][i,k,obs]-u0[obs]; e1=D["X"][i,k,obs]-mu1[obs]-u1[obs]; lo+=-0.5*(float(e1@linalg.solve(Soo,e1,assume_a="pos"))-float(e0@linalg.solve(Soo,e0,assume_a="pos"))); K=P[:,obs]@linalg.inv(Soo); u0=rho*(u0+K@e0); u1=rho*(u1+K@e1); P=(rho**2)*(P-K@P[obs,:])+Q
                    else:
                        u0,u1=rho*u0,rho*u1; P=(rho**2)*P+Q
                    pr[i,k]=1.0/(1.0+np.exp(-lo))
            np.testing.assert_allclose(pf,pr,rtol=0.0,atol=1e-12)
    def test_base_and_ablation_beliefs(self):
        self.assertEqual(m.BASE["rho_ar"],0.88); self.assertEqual(m.BASE["art_persist"],0.75); self.assertEqual(m.BASE["tau_isch"],15.0)
        s=dict(m.BASE,n_dev=100,n_test=100); rng=np.random.default_rng(99); D=m.simulate_cohort(40,s,rng,compute_bayes=True); ob=m.compute_exact_bayes(D,s,active_channels=(0,1,2),use_pretest=True); inv=np.full(40,-1,dtype=int)
        self.assertNotAlmostEqual(m.evaluate_policy(D,inv,s)["netben"],m.evaluate_policy(D,inv,s,beliefs=ob)["netben"],places=4)
if __name__=="__main__": unittest.main(verbosity=2)