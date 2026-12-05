import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from benchmarks.forrester import make_meta_tasks
from experiments.forrester_suite_config import configuration,train_config,episode_metadata,policy,game_config
from experiments.forrester_suite_report import report,validate_record,result_path,add_history
from experiments.forrester_robust import write_json
from models.malibo.training import prepare_episode_data,prepare_meta_data,meta_train
from models.metagamebo_remake.model import MetaGameBORemake
from benchmarks.forrester import BOUNDS

torch.set_num_threads(1)


class SuiteTests(unittest.TestCase):
    def record(self,variant="A",protocol="controlled",seed=0):
        c=configuration(variant,protocol,True);cfg=train_config(c,seed,device="cpu")
        tasks=make_meta_tasks(c["n_tasks"],c["n_per_task"],seed)
        opt=MetaGameBORemake(BOUNDS,seed=seed,cfg=cfg,game=game_config(c))
        _,log=meta_train(tasks,cfg,*opt._selectors(),log_every=c["log_every"])
        from dataclasses import asdict
        return add_history(dict(status="success",variant=variant,seed=seed,config=c,completed_iterations=c["iters"],
            episode=episode_metadata(tasks,c,seed),training=asdict(log),runtime_seconds=.5))

    def test_fixed_presets(self):
        self.assertEqual((policy("I20").t_end,policy("I20").uniform_mix),(.75,.2))
        self.assertEqual((policy("I21").t_end,policy("I21").uniform_mix),(.25,.05))
        for v in ("E","I20","I21"):
            c=configuration(v,"controlled");self.assertEqual(c["iters"],2000)
            self.assertEqual(c["net"]["hidden"],64);self.assertEqual(c["net"]["num_features"],50)

    def test_historical_row_split_all_variants(self):
        tasks=make_meta_tasks(3,32,0)
        expected=prepare_meta_data(tasks,seed=0).is_val
        for variant in ("A","E","I20","I21","C","D"):
            c=configuration(variant,"historical",True)
            md=prepare_episode_data(tasks,train_config(c,0),variant!="A")
            np.testing.assert_array_equal(md.is_val,expected)

    def test_controlled_split_and_initialization_shared(self):
        tasks=make_meta_tasks(3,32,0);episodes=[]
        for v in ("A","E","I20","I21"):
            c=configuration(v,"controlled",True)
            e=episode_metadata(tasks,c,0);episodes.append(e)
            self.assertEqual(e["overlapping_observation_ids"],0)
        self.assertTrue(all(e==episodes[0] for e in episodes))

    def test_seed7_historical_validation_absence_is_exposed(self):
        tasks=make_meta_tasks(200,32,7)
        historical=episode_metadata(tasks,configuration("A","historical"),7)
        controlled=episode_metadata(tasks,configuration("A","controlled"),7)
        self.assertEqual(historical["missing_validation_tasks"],[173])
        self.assertEqual(controlled["missing_validation_tasks"],[])

    def test_full_metadata_required_for_skip(self):
        r=self.record();c=r["config"]
        self.assertTrue(validate_record(r,c,0))
        for field in ("episode","completed_iterations"):
            invalid=copy.deepcopy(r);invalid.pop(field)
            self.assertFalse(validate_record(invalid,c,0))
        invalid=copy.deepcopy(r);invalid["training"]["iteration"][-1]=1
        self.assertFalse(validate_record(invalid,c,0))
        invalid=copy.deepcopy(r);invalid["config"]["protocol"]="historical"
        self.assertFalse(validate_record(invalid,c,0))
        invalid=copy.deepcopy(r);invalid["episode"]["split_sha256"]="wrong split"
        self.assertFalse(validate_record(invalid,c,0))

    def test_final_history_is_post_update_evaluation(self):
        r=self.record()
        self.assertEqual(r["history"][-1]["iteration"],3)
        self.assertEqual(r["history"][-1]["held_out_avg"],r["training"]["final"]["val_avg"])
        self.assertEqual(r["history"][-1]["weight_iteration"],2)

    def test_historical_training_pipeline(self):
        for v in ("A","E","I20","I21"):
            r=self.record(v,"historical")
            self.assertTrue(validate_record(r,r["config"],0))

    def test_missing_historical_task_serializes_as_absence(self):
        from dataclasses import asdict
        c=configuration("A","historical",True);c["n_tasks"]=200
        tasks=make_meta_tasks(200,32,7);cfg=train_config(c,7,device="cpu")
        opt=MetaGameBORemake(BOUNDS,seed=7,cfg=cfg,game=game_config(c))
        _,log=meta_train(tasks,cfg,*opt._selectors(),log_every=c["log_every"])
        r=add_history(dict(status="success",variant="A",seed=7,config=c,completed_iterations=c["iters"],
                          episode=episode_metadata(tasks,c,7),training=asdict(log),runtime_seconds=.5))
        self.assertIsNone(r["training"]["final"]["val_task_losses"][173])
        self.assertTrue(validate_record(r,c,7))
        json.dumps(r,allow_nan=False)

    def test_report_counts_and_paired_seed_statistics(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);a=self.record();e=self.record("E")
            for r in (a,e):
                p=result_path(root,r["variant"],0);p.parent.mkdir(parents=True,exist_ok=True);write_json(p,r)
            configs={"A":a["config"],"E":e["config"]}
            statuses=report(root,configs,[0,1],figures=False)
            self.assertEqual(statuses["A"]["successful"],[0]);self.assertEqual(statuses["A"]["incomplete"],[1])
            p=json.loads((root/"summary/experiment_config.json").read_text())["paired"][0]
            self.assertEqual(p["paired_n"],1);self.assertIsNone(p["ci95_low"])
            self.assertEqual(p["wins"]+p["losses"]+p["ties"],1)


if __name__=="__main__":unittest.main()
