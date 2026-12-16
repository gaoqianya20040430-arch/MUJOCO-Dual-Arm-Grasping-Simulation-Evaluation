"""Diagnostics expose the first failing geometric check without changing outputs."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bimanual_grasp.perception.grasp_sampler import evaluate_grasp,GripperGeometry,SamplerParams


def test_sparse_cloud_reason():
    points=np.zeros((2,3));stats={}
    assert evaluate_grasp(points,points,cKDTree(points),np.zeros(3),np.eye(3),GripperGeometry(),SamplerParams(),stats) is None
    assert stats=={'too_few_nearby_points':1}


def test_ground_reason_and_unchanged_valid_result():
    x,y=np.meshgrid(np.linspace(-.004,.004,3),np.linspace(-.01,.01,8))
    offsets=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,.01)])
    normals=np.tile([0.,1.,0.],(len(offsets),1));r=np.diag([1.,-1.,-1.])
    for height in (.001,.03):
        p=np.array([0.,0.,height]);points=offsets+p;tree=cKDTree(points);stats={}
        original=evaluate_grasp(points,normals,tree,p.copy(),r,GripperGeometry(),SamplerParams())
        diagnosed=evaluate_grasp(points,normals,tree,p.copy(),r,GripperGeometry(),SamplerParams(),stats)
        if height<.002:
            assert original is None and diagnosed is None and stats=={'ground_clearance':1}
        else:
            assert stats=={} and np.array_equal(original[0],diagnosed[0])
            assert original[1:]==diagnosed[1:]


if __name__=='__main__':
    for name,fn in list(globals().items()):
        if name.startswith('test_'):fn();print('PASS',name)
