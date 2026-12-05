import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.upload_results_wandb import normalize,inventory


def fixture():
    return dict(variant="I",seed=0,status="success",runtime_seconds=2.,
        config=dict(variant="I",source_digest="source-a",protocol="controlled",pilot=False,iters=2,
                    policy=dict(t_end=.25,uniform_mix=.05)),
        training=dict(iteration=[0,1],avg_task_loss=[.8,.7],cvar_task_loss=[1.,.9],
                      val_avg_task_loss=[.9,.8],val_cvar_task_loss=[1.1,1.],diagnostics=[],
                      final=dict(train_avg=.65,train_cvar=.85,val_avg=.75,val_cvar=.95)))


class ImportTests(unittest.TestCase):
    def test_metric_fidelity_and_final_point(self):
        r=normalize(fixture())
        self.assertEqual(r['variant'],'I21')
        self.assertEqual(r['points'][0]['val/avg_task_loss'],.9)
        self.assertEqual(r['points'][-1]['iteration'],2)
        self.assertEqual(r['points'][-1]['val/avg_task_loss'],.75)

    def test_duplicate_archive_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'results.zip'
            with zipfile.ZipFile(p,'w') as z:
                for name in ('a/seed0.json','b/seed0.json'):z.writestr(name,json.dumps(fixture()))
            runs,_=inventory([p]);self.assertEqual(len(runs),1);self.assertEqual(len(runs[0]['sources']),2)

    def test_directory_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'seed0.json').write_text(json.dumps(fixture()))
            self.assertEqual(len(inventory([p])[0]),1)

    def test_protocols_and_sources_are_not_merged(self):
        a=normalize(fixture());r=fixture();r['config']['source_digest']='source-b';b=normalize(r)
        self.assertNotEqual(a['scientific_id'],b['scientific_id'])
        r=fixture();r['config']['protocol']='historical'
        self.assertNotEqual(a['scientific_id'],normalize(r)['scientific_id'])

    def test_incomplete_success_rejected(self):
        r=fixture();r['training']['iteration']=[0]
        with self.assertRaises(ValueError):normalize(r)

    def test_conflicting_metrics_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'results.zip';a=fixture();b=copy.deepcopy(a);b['training']['final']['val_avg']=.1
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('a/seed0.json',json.dumps(a));z.writestr('b/seed0.json',json.dumps(b))
            with self.assertRaisesRegex(ValueError,'Conflicting metrics'):inventory([p])

    def test_pilot_excluded_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);r=fixture();r['config']['pilot']=True;(p/'seed0.json').write_text(json.dumps(r))
            self.assertEqual(len(inventory([p])[0]),0)
            self.assertEqual(len(inventory([p],include_pilot=True)[0]),1)


if __name__=='__main__':unittest.main()
