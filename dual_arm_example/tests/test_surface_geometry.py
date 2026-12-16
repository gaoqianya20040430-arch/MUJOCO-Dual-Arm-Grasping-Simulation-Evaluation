"""Geometric invariance and flat/linear surface discrimination."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bimanual_grasp.perception.surface_geometry import multiscale_geometry


def test_rigid_transform_invariance():
    rng=np.random.default_rng(12)
    points=rng.normal(size=(200,3))*.05
    normals=points/np.linalg.norm(points,axis=1,keepdims=True)
    R=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    f,names=multiscale_geometry(points,normals)
    transformed,_=multiscale_geometry(points@R.T+[.7,.3,.1],normals@R.T)
    assert f.shape==(200,18) and len(names)==18
    assert np.allclose(f,transformed,atol=2e-6)


def test_flat_and_linear_clouds():
    x,y=np.meshgrid(np.linspace(-.1,.1,15),np.linspace(-.1,.1,15))
    points=np.column_stack([x.ravel(),y.ravel(),np.zeros(x.size)])
    f,_=multiscale_geometry(points,np.tile([0,0,1.],(len(points),1)))
    assert f[:,3].max()<1e-10
    assert np.median(f[:,1])>.4
    line=np.column_stack([np.linspace(-1,1,100),np.zeros(100),np.zeros(100)])
    f,_=multiscale_geometry(line,np.tile([0,0,1.],(100,1)))
    assert np.allclose(f[:,0],1.)


if __name__=='__main__':
    test_rigid_transform_invariance();print('PASS rigid transform invariance')
    test_flat_and_linear_clouds();print('PASS flat/linear geometry')
