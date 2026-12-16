"""Safety/isolation and deterministic pre-execution ranking tests, no pytest dependency."""
from pathlib import Path
import sys
import tempfile
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from bimanual_grasp.perception.pair_feasibility import PairFeasibilityPreview, ranking_key, priority_ranking_key
from bimanual_grasp.runner import paired_noise_rng
from run_pair_feasibility import fresh_scene, CONFIG, run
from bimanual_grasp.config import load_config
from analyze_pair_feasibility import cluster_ci, topk, exact_mcnemar
from validate_pair_priority import object_values
from summarize_priority_partial import analyze as analyze_partial


class PairFeasibilityTests(unittest.TestCase):
    def test_preview_is_read_only_and_order_independent(self):
        cfg=load_config(CONFIG)
        ctx,obj,cands,aabb=fresh_scene('scene_gso_box',cfg,2)
        ctx.apply_qpos_noise(.005,paired_noise_rng(3,'scene_gso_box',0))
        state=ctx.save_state().copy()
        configuration=ctx.configuration.q.copy()
        preview=PairFeasibilityPreview(ctx,obj,aabb)
        with patch('mujoco.mj_step',side_effect=AssertionError('No dynamics allowed during preview')):
            first=preview.check(cands[0])
            preview.check(cands[1])
            again=preview.check(cands[0])
        np.testing.assert_array_equal(ctx.save_state(),state)
        np.testing.assert_array_equal(ctx.configuration.q,configuration)
        self.assertEqual(first['preview_error'],'')
        self.assertGreater(first['preview_steps'],0)
        for key in first:
            if key!='preview_wall_s':
                self.assertEqual(first[key],again[key],key)

    def test_ranking_cannot_read_outcomes_or_object_names(self):
        row=dict(candidate_id=7,pad_accept=True,reach_accept=True,path_clear=True,reach_normalized=.2)
        contaminated=dict(row,success=0,fail_reason='collision',object='secret')
        for policy in ('original','pads','reach','combined'):
            self.assertEqual(ranking_key(row,policy),ranking_key(contaminated,policy))
        bad=dict(row,candidate_id=0,path_clear=False,reach_normalized=.001)
        self.assertLess(ranking_key(row,'combined'),ranking_key(bad,'combined'))

    def test_nonfinite_residual_is_not_ranked_first(self):
        good=dict(candidate_id=9,pad_accept=False,reach_accept=False,path_clear=False,reach_normalized=1.)
        bad=dict(good,candidate_id=0,reach_normalized=float('nan'))
        self.assertLess(ranking_key(good,'reach'),ranking_key(bad,'reach'))
        with self.assertRaises(ValueError): ranking_key(good,'outcome_oracle')

    def test_output_directory_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as p:
            marker=Path(p)/'existing.txt';marker.write_text('keep')
            with self.assertRaises(FileExistsError):run(p)
            self.assertEqual(marker.read_text(),'keep')

    def test_topk_preserves_identity_without_replenishment(self):
        a=dict(candidate_id=0,pad_accept=False,reach_accept=True,path_clear=True,reach_normalized=.1)
        b=dict(a,candidate_id=1,pad_accept=True)
        self.assertEqual([r['candidate_id'] for r in topk([a,b],'pads',5)],[1,0])
        self.assertEqual(topk([],'original',5),[])
        self.assertEqual([r['candidate_id'] for r in topk([b,a],'original',1)],[0])

    def test_object_cluster_difference_and_paired_statistics(self):
        draws=np.array([[0,0],[0,1],[1,0],[1,1]])
        self.assertEqual(cluster_ci([.2,.2],draws),[.2,.2])
        lo,hi=cluster_ci([0.,.2],draws)
        self.assertLess(lo,.1);self.assertGreater(hi,.1)
        self.assertEqual(exact_mcnemar([1,1],[1,1])['p'],1.)
        self.assertAlmostEqual(exact_mcnemar([1]*5,[0]*5)['p'],.0625)

    def test_v2_keeps_upstream_order_and_v1_behavior(self):
        a=dict(candidate_id=0,pad_accept=True,reach_accept=True,path_clear=True,reach_normalized=.8)
        b=dict(a,candidate_id=1,reach_normalized=.01)
        self.assertLess(ranking_key(b,'combined'),ranking_key(a,'combined'))
        self.assertLess(priority_ranking_key(a,'combined_gate'),priority_ranking_key(b,'combined_gate'))
        rejected=dict(a,candidate_id=-1,path_clear=False)
        self.assertLess(priority_ranking_key(a,'combined_gate'),priority_ranking_key(rejected,'combined_gate'))
        self.assertEqual(priority_ranking_key(a,'combined_gate'),priority_ranking_key(dict(a,success=0),'combined_gate'))

    def test_replication_averages_seeds_within_object(self):
        rows=[dict(scene=s,seed=seed,policy='combined_gate',k=5,fixed_precision=v)
              for seed in (1,2) for s,v in [('a',.2),('b',.8)]]
        per=pd.DataFrame(rows)
        values=object_values(per,['a','b'],'combined_gate',5)
        np.testing.assert_array_equal(values,[.2,.8])
        duplicated=pd.concat([per,per],ignore_index=True)
        np.testing.assert_array_equal(object_values(duplicated,['a','b'],'combined_gate',5),values)
        self.assertEqual(len(values),2)  # Never count two seeds as four objects.

    def test_replication_refuses_heldout_seed_before_creating_output(self):
        with tempfile.TemporaryDirectory() as p:
            out=Path(p)/'should_not_exist'
            with self.assertRaises(ValueError):run(out,seed=4001,priority=True)
            self.assertFalse(out.exists())

    def test_partial_report_refuses_output_reuse(self):
        with tempfile.TemporaryDirectory() as p:
            marker=Path(p)/'keep.txt';marker.write_text('untouched')
            with self.assertRaises(FileExistsError):analyze_partial('missing_input',p,1)
            self.assertEqual(marker.read_text(),'untouched')

    def test_partial_report_cannot_drop_completed_other_seed(self):
        with tempfile.TemporaryDirectory() as p:
            root=Path(p)/'root';root.mkdir()
            (root/'run_config.json').write_text(json.dumps({'seeds':[1,2]}))
            other=root/'seed2';other.mkdir();(other/'integrity.json').write_text('{}')
            with self.assertRaises(ValueError):analyze_partial(root,Path(p)/'out',1)
            self.assertFalse((Path(p)/'out').exists())


if __name__=='__main__':unittest.main()
