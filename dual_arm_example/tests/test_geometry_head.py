import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from learn_tabletop_geometry import features,fit_fold,run


class GeometryHeadTests(unittest.TestCase):
    def test_features_ignore_labels_force_and_identity_columns(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);scene='toy_dev';n=2;rng=np.random.default_rng(7)
            np.savez(p/f'candidates_{scene}.npz',left_pos_obj=np.array([[-.03,0,.3],[-.04,0,.35]]),right_pos_obj=np.array([[.03,0,.3],[.04,0,.35]]),
                left_rot_obj=np.tile(np.eye(3),(n,1,1)),right_rot_obj=np.tile(np.eye(3),(n,1,1)),width_l=[.04,.05],width_r=[.04,.05],score_l=[.8,.7],score_r=[.8,.7],
                meta=np.array(json.dumps(dict(obj_pos=[0,0,0],obj_rot=np.eye(3).tolist(),support_normal=[0,0,1],support_d=-.2))))
            np.savez(p/f'cloud_{scene}.npz',points=rng.normal(size=(50,3))*.05+[0,0,.3],geometry_features=rng.random((50,18)),geometry_feature_names=np.array([f'descriptor{i}' for i in range(18)]))
            f=pd.DataFrame(dict(scene=[scene]*2,candidate_id=[0,1],support_accept=[True,False],pair_accept=[True,True]))
            file=p/f'features_{scene}.csv';f.to_csv(file,index=False);a,names=features(p,scene)
            f['success']=[1,0];f['contact_force_n_mean']=[999,888];f['fail_reason']=['secret','secret'];f.to_csv(file,index=False)
            b,names2=features(p,scene);np.testing.assert_array_equal(a,b);self.assertEqual(names,names2);self.assertEqual(a.shape,(2,58))
            self.assertNotIn('success',names);self.assertNotIn('scene',names)

    def test_leftout_object_does_not_affect_scaler_or_coefficients(self):
        x=np.array([[0.,0.],[1.,1.],[1000.,1000.],[1001.,1001.]])
        groups=np.array(['train','train','left','left']);y=np.array([0,1,0,1])
        _,audit=fit_fold(x,y,groups,'left');_,changed=fit_fold(x,[0,1,1,0],groups,'left')
        np.testing.assert_allclose(audit['scaler_mean'],[.5,.5]);self.assertEqual(audit['training_objects'],['train'])
        self.assertEqual(audit['coefficient'],changed['coefficient']);self.assertEqual(audit['n_train'],2)

    def test_single_class_fallback_uses_training_only(self):
        model,audit=fit_fold(np.array([[0.],[1.],[999.]]),np.array([0,0,1]),np.array(['a','a','left']),'left')
        self.assertIsNone(model);self.assertEqual(audit['constant_probability'],0.)

    def test_output_reuse_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileExistsError):run('missing',td)


if __name__=='__main__':unittest.main()
