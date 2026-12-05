import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models.metagamebo_remake.task_weighting import (WeightingConfig, ESSKLDROTasks, KLDROTasks,
    kl_dro_weights, effective_sample_size, ess_constrained_weights, ablation_config)
from models.metagamebo_remake.kdpp import DiagonalKDPP, _log_esp_prefix
from models.malibo.training import MetaTrainConfig, meta_train
from models.malibo.runtime import TrainingInterrupted, fingerprint
from models.metrics import empirical_cvar


torch.set_num_threads(1)


class TestWeighting(unittest.TestCase):
    def evaluate(self, losses, cfg=None, baseline=None):
        ts = ESSKLDROTasks(cfg)
        x = torch.as_tensor(losses, dtype=torch.float64)
        ts.local_losses = torch.zeros_like(x) if baseline is None else torch.as_tensor(baseline, dtype=x.dtype)
        p = ts.weights(x, 100, 100)
        self.assertFalse(p.requires_grad)
        self.assertTrue(torch.isfinite(p).all())
        self.assertAlmostEqual(float(p.sum()), 1.)
        self.assertTrue(bool((p >= ts.cfg.uniform_mix / len(p) - 1e-12).all()))
        if ts.cfg.adaptive_ess:
            self.assertGreaterEqual(effective_sample_size(p) + ts.cfg.ess_tolerance, ts.diagnostics["ess_target"])
        return ts, p

    def test_sizes(self):
        for m in (1, 2, 3, 200):
            with self.subTest(m=m):
                self.evaluate(np.r_[np.zeros(m-1), 100.])

    def test_equal(self):
        for m in (1,2,3,200):
            ts, p = self.evaluate([3.] * m)
            torch.testing.assert_close(p, torch.full_like(p, 1/m))
            self.assertEqual(ts.diagnostics["search_iterations"], 0)

    def test_small_differences(self):
        _, p = self.evaluate([1., 1.+1e-10])
        torch.testing.assert_close(p, torch.full_like(p, 0.5))

    def test_large_and_negative(self):
        self.evaluate([-1e100, 0, 1e100])
        self.evaluate([0.1,0.2,0.3], baseline=[2.,3.,4.])

    def test_nonfinite(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                self.evaluate([0.,bad])
            with self.assertRaises(ValueError):
                self.evaluate([0.,1.], baseline=[0.,bad])

    def test_search_minimal_feasible(self):
        c = WeightingConfig(uniform_mix=0., ess_ratio=0.9, small_task_ess_ratio=0.9)
        scores = torch.tensor([-3.,0.,3.], dtype=torch.float64)
        p, d = ess_constrained_weights(scores, 0.25, c)
        self.assertGreater(d["effective_temperature"], 0.25)
        self.assertGreaterEqual(effective_sample_size(p)+c.ess_tolerance, 2.7)
        lower = torch.softmax(scores/(d["effective_temperature"]-1e-4),0)
        self.assertLess(effective_sample_size(lower), 2.7)

    def test_infeasible_uniform_fallback(self):
        c = WeightingConfig(t_start=0.1,t_end=0.1,temperature_max=0.1,uniform_mix=0.,ess_ratio=1.)
        p, d = ess_constrained_weights(torch.tensor([-3.,3.]), 0.1, c)
        self.assertEqual(d["fallback"], "temperature_max_infeasible_uniform")
        torch.testing.assert_close(p, torch.tensor([0.5,0.5]))

    def test_monotonic_ess(self):
        scores = torch.tensor([-3.,-0.1,0.,2.,5.],dtype=torch.float64)
        for mix in (0.,0.2,1.):
            values = [effective_sample_size((1-mix)*torch.softmax(scores/t,0)+mix/5) for t in (0.1,0.5,1.,2.,10.)]
            self.assertTrue(np.all(np.diff(values) >= -1e-12))

    def test_noise_and_gradient(self):
        theta = torch.tensor([1.,2.,3.],dtype=torch.float64,requires_grad=True)
        ts,p = self.evaluate(theta.detach().square().tolist(),baseline=[0.1,0.2,0.3])
        p1=ts.weights(theta.square(),0,10)
        ts.local_losses += torch.tensor([10.,20.,30.])
        p2=ts.weights(theta.square()+torch.tensor([10.,20.,30.]),0,10)
        torch.testing.assert_close(p1,p2)
        (p1*theta.square()).sum().backward()
        torch.testing.assert_close(theta.grad,2*theta.detach()*p1)

    def test_v1_recovery(self):
        ts = KLDROTasks(); ts.local_losses = torch.tensor([0.2,0.3])
        x = torch.tensor([0.5,1.])
        torch.testing.assert_close(ts.weights(x,9,10), kl_dro_weights(x,ts.local_losses,9,10))
        c=WeightingConfig(scale_floor=0,z_clip=None,uniform_mix=0,adaptive_ess=False,t_end=0.25)
        v2=ESSKLDROTasks(c)
        for values in ([0.5,1.], [1.,1.+1e-10], np.linspace(-1,2,200)):
            x=torch.as_tensor(values,dtype=torch.float64)
            v2.local_losses=torch.zeros_like(x)
            torch.testing.assert_close(v2.weights(x,9,10),kl_dro_weights(x,v2.local_losses,9,10),rtol=1e-13,atol=1e-15)
        for v in "ABCDEFGHI":
            ablation_config(v).__post_init__()

    def test_fractional_cvar(self):
        self.assertAlmostEqual(empirical_cvar([1,2,3],0.5), (3+0.5*2)/1.5)
        self.assertAlmostEqual(empirical_cvar([1,2],0.8),2.)

    def test_configuration_validation(self):
        for kw in (dict(uniform_mix=2),dict(ess_ratio=-1),dict(t_end=0),dict(scale_floor=-1)):
            with self.assertRaises(ValueError):
                WeightingConfig(**kw)


class TestTraining(unittest.TestCase):
    def setUp(self):
        x = np.linspace(0,1,8).reshape(-1,1)
        self.tasks = [SimpleNamespace(X=x,y=(x[:,0]-s)**2) for s in (0.2,0.8,0.5)]

    def cfg(self, **kw):
        return MetaTrainConfig(iters=4, protocol="controlled",device="cpu",grad_clip=1.,local_max_iters=2,
                               local_patience=1,net=dict(hidden=4,num_layers=2,num_features=2),**kw)

    def selector(self):
        return ESSKLDROTasks(WeightingConfig(score_mode="raw_loss"))

    def test_reproducibility(self):
        a,la=meta_train(self.tasks,self.cfg(),self.selector())
        b,lb=meta_train(self.tasks,self.cfg(),self.selector())
        for pa,pb in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(pa,pb,rtol=0,atol=0)

    def test_checkpoint_resume(self):
        from models.metagamebo_remake.game import KDPPSamples
        with tempfile.TemporaryDirectory() as folder:
            path=str(Path(folder)/"train.pt")
            full,lf=meta_train(self.tasks,self.cfg(),self.selector(),KDPPSamples(),log_every=1)
            counter=[0]
            def stop():
                counter[0]+=1
                return counter[0]>=2
            with self.assertRaises(TrainingInterrupted):
                meta_train(self.tasks,self.cfg(checkpoint_path=path,checkpoint_seconds=0,stop_requested=stop),self.selector(),KDPPSamples(),log_every=1)
            resumed,lr=meta_train(self.tasks,self.cfg(checkpoint_path=path,checkpoint_seconds=0),self.selector(),KDPPSamples(),log_every=1)
            for pa,pb in zip(full.parameters(),resumed.parameters()):
                torch.testing.assert_close(pa,pb,rtol=0,atol=0)
            self.assertEqual(lf.avg_task_loss,lr.avg_task_loss)

    def test_local_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg=self.cfg(baseline_cache_dir=folder)
            a,la=meta_train(self.tasks,cfg,ESSKLDROTasks())
            files=list(Path(folder).glob("*.pt")); self.assertEqual(len(files),3)
            times=[p.stat().st_mtime_ns for p in files]
            b,lb=meta_train(self.tasks,cfg,ESSKLDROTasks())
            self.assertEqual(times,[p.stat().st_mtime_ns for p in files])
            for pa,pb in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(pa,pb,rtol=0,atol=0)

    def test_failure_context(self):
        self.tasks[1].y[0]=float("nan")
        with self.assertRaisesRegex(FloatingPointError,"seed=0.*task=1.*source_observations_y"):
            meta_train(self.tasks,self.cfg(),self.selector())

    def test_controlled_same_initial_validation_losses(self):
        from models.metagamebo_remake.game import CVaRTasks
        selectors=[CVaRTasks(),KLDROTasks(),ESSKLDROTasks()]
        with tempfile.TemporaryDirectory() as folder:
            losses=[]
            for selector in selectors:
                _,log=meta_train(self.tasks,self.cfg(baseline_cache_dir=folder),selector)
                losses.append(log.diagnostics[0]["raw_losses"])
            np.testing.assert_array_equal(losses[0],losses[1])
            np.testing.assert_array_equal(losses[0],losses[2])

    def test_configured_cache_matching(self):
        from experiments.forrester_robust import successful, write_json
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"seed.json"
            write_json(path,dict(status="success",config={"iters":2},seed=0,average_loss=0.5,**{"cvar_0.8":0.8},runtime_seconds=1.))
            self.assertTrue(successful(path,{"iters":2},0))
            self.assertFalse(successful(path,{"iters":3},0))
            self.assertFalse(successful(path,{"iters":2},1))
            write_json(path,dict(status="failed",config={"iters":2},seed=0))
            self.assertFalse(successful(path,{"iters":2},0))


class TestKDPP(unittest.TestCase):
    def test_underflow_regression(self):
        w=np.r_[np.full(10,1000.),np.full(502,.001)]
        d=DiagonalKDPP(w,204)
        q=d.marginals()
        self.assertIsNotNone(d._logE)
        self.assertTrue(np.isfinite(q).all()); self.assertAlmostEqual(q.sum(),204,places=7)
        sample=d.sample(np.random.default_rng(0))
        self.assertEqual(len(sample),204); self.assertEqual(len(np.unique(sample)),204)

    def test_log_matches_ordinary(self):
        d=DiagonalKDPP(np.array([1.,2.,3.,4.]),2)
        q=d.marginals()
        d._log_lams=np.log(d.lams); d._logE=_log_esp_prefix(d._log_lams,2)
        np.testing.assert_allclose(q,d.marginals(),rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
