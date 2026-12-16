import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from learn_pretrained_tabletop_head import fit_fold

class LeakageTests(unittest.TestCase):
    def test_heldout_geometry_embedding_and_labels_cannot_change_fitted_state(self):
        rng=np.random.default_rng(2);objects=('a','b','c','d')
        x={s:rng.normal(size=(8,4)) for s in objects};e={s:rng.normal(size=(1,6)) for s in objects};y={s:np.arange(8)%2 for s in objects}
        _,a=fit_fold(x,e,y,'a')
        x['a']*=100;e['a']+=1000;y['a']=1-y['a']
        _,b=fit_fold(x,e,y,'a')
        self.assertEqual(a['training_objects'],['b','c','d'])
        for key in ('pca_mean','pca_components','scaler_mean','scaler_scale','coefficients','intercepts'):
            if key in ('coefficients','intercepts'):
                for u,v in zip(a[key],b[key]):np.testing.assert_allclose(u,v,atol=1e-12)
            else:np.testing.assert_allclose(a[key],b[key],atol=1e-12)

    def test_single_class_fallback_uses_other_objects_only(self):
        x={s:np.ones((3,2))*i for i,s in enumerate(('a','b','c'))};e={s:np.array([[i,i*i,i+1.]]) for i,s in enumerate(x)};y={s:np.zeros(3,int) for s in x};y['a'][:]=1
        p,state=fit_fold(x,e,y,'a');np.testing.assert_array_equal(p,0);self.assertEqual(state['constant_probability'],0.)

if __name__=='__main__':unittest.main()
