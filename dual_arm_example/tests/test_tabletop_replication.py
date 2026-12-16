import json
from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from replicate_tabletop_geometry import summarize,validate


class ReplicationTests(unittest.TestCase):
    def test_refuses_output_reuse_before_reading_source(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(FileExistsError):validate(Path(t)/'absent',Path(t)/'head',Path(t))

    def test_refuses_heldout_protocol_before_reading_labels(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'run_config.json').write_text(json.dumps(dict(seeds=[4001],scenes=[])))
            with self.assertRaisesRegex(ValueError,'development'):validate(root,root/'head',root/'new')
            self.assertFalse((root/'new').exists())

    def test_fixed_budget_and_soft_ranking_keep_rejected_success(self):
        data=pd.DataFrame([dict(scene='a',candidate_id=0,probability=.1,success=0,support_accept=True,pair_accept=True),
                           dict(scene='a',candidate_id=1,probability=.9,success=1,support_accept=False,pair_accept=True)])
        report,per,selection=summarize(data,['a'])
        rows={r['policy']:r for r in report['summary'] if r['k']==5}
        self.assertEqual(rows['geometry_lr']['success'],1)
        self.assertEqual(rows['geometry_lr']['fixed_slots'],5)
        self.assertEqual(rows['support']['success'],0)
        self.assertEqual(next(r['candidate_id'] for r in selection if r['policy']=='geometry_lr' and r['k']==5 and r['rank']==1),1)
        self.assertEqual(per[(per.policy=='geometry_lr')&(per.k==5)].available.item(),2)


if __name__=='__main__':unittest.main()
