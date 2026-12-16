from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bimanual_grasp.candidates import GraspCandidate
from bimanual_grasp.perception.hybrid import fuse
from bimanual_grasp.runner import paired_noise_rng


def candidate(i):
    return GraspCandidate.from_world(np.array([i*.01,0,.2]),np.eye(3),np.array([i*.01,.2,.2]),np.eye(3),
                                    np.zeros(3),np.zeros(3),np.eye(3))


def test_source_quota_and_dedup_and_fallback():
    rule=[candidate(i) for i in range(40)]
    network=[candidate(i+100) for i in range(40)]+[candidate(0)]
    rows=fuse(rule,network)
    assert len(rows)==80 and len(rows[0]['origins'])==2
    assert sum(r['source']=='rule' for r in rows[:40])==30
    assert sum(r['source']=='network' for r in rows[:40])==10
    assert len(fuse(rule,[]))==40 and fuse([],[])==[]


def test_soft_risk_preserves_all_candidates():
    rule=[candidate(i) for i in range(6)]
    def risk(c):
        return dict(accepted=c.left_pos_w[0]>.02,stage='closing_grid')
    rows=fuse(rule,[],risk=risk)
    assert len(rows)==6 and rows[0]['original_index']==3
    assert sum(r['tier']>0 for r in rows)==3
    assert sorted(r['original_index'] for r in rows)==list(range(6))


def test_paired_noise_independent_of_order():
    a=paired_noise_rng(1,'scene_gso_mug',0).normal(size=12)
    paired_noise_rng(2,'other_scene',0).normal(size=50)
    b=paired_noise_rng(1,'scene_gso_mug',0).normal(size=12)
    assert np.array_equal(a,b)
    assert not np.array_equal(a,paired_noise_rng(2,'scene_gso_mug',0).normal(size=12))


if __name__=='__main__':
    for name,fn in list(globals().items()):
        if name.startswith('test_'):
            fn();print('PASS',name)
