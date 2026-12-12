import os, sys, copy, unittest, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import opm_mcg_voi_benchmark as m
class TestBenchmarkIntegrity(unittest.TestCase):
    def test_zero_future_information_leakage(self):
        s=dict(m.BASE, n_dev=100, n_test=100); rng=np.random.default_rng(42)
        D=m.simulate_cohort(20,s,rng,compute_bayes=True)
        D_sub={k:(v[:1].copy() if isinstance(v,np.ndarray) else v) for k,v in D.items()}
        D_sub["p_exact"][0,2]=0.10; D_sub["p_exact"][0,-1]=0.01; D_sub["mcg"][0]=1
        inv=np.array([2],dtype=int)
        res_orig=m.evaluate_policy(D_sub,inv,s,rule_in_only=False)
        D_mut=copy.deepcopy(D_sub); D_mut["p_exact"][0,3:]=0.99; D_mut["X"][0,3:,:]=5.0; D_mut["E"][0,3:,:]=5.0
        res_mut=m.evaluate_policy(D_mut,inv,s,rule_in_only=False)
        self.assertAlmostEqual(res_orig["netben"],res_mut["netben"],places=10)
        self.assertAlmostEqual(res_orig["missed"],res_mut["missed"],places=10)
    def test_deterministic_budget_conservation(self):
        s=dict(m.BASE); n=100; budget=0.15; k=int(round(budget*n))
        inv_over=np.full(n,-1,dtype=int); inv_over[:25]=np.arange(25)%s["T"]
        pri=np.linspace(0.01,0.50,n)[:,None]*np.ones((1,s["T"]))
        out1=m.enforce_exact_budget(inv_over,pri,budget,np.random.default_rng(1))
        out2=m.enforce_exact_budget(inv_over,pri,budget,np.random.default_rng(999))
        self.assertEqual(int((out1>=0).sum()),k)
        np.testing.assert_array_equal(out1,out2)
        inv_under=np.full(n,-1,dtype=int); inv_under[:5]=1
        out_u=m.enforce_exact_budget(inv_under,pri,budget,np.random.default_rng(1))
        self.assertEqual(int((out_u>=0).sum()),k)
    def test_markov_burst_and_ar1_dynamics(self):
        s=dict(m.BASE); rng=np.random.default_rng(7)
        D=m.simulate_cohort(2000,s,rng,compute_bayes=True)
        art=D["art"]; corr=np.corrcoef(art[:,:-1].ravel(),art[:,1:].ravel())[0,1]
        self.assertGreater(corr,0.25)
        self.assertTrue(np.all((D["p_exact"]>=0.0)&(D["p_exact"]<=1.0)))
if __name__=="__main__": unittest.main(verbosity=2)