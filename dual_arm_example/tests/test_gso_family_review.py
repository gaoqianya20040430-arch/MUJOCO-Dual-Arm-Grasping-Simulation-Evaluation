from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from review_gso_families import describe,chamfer,proper_axes,metadata_family

class ReviewTests(unittest.TestCase):
    def test_descriptor_invariant_to_rigid_pose_and_uniform_scale(self):
        rng=np.random.default_rng(1);points=rng.normal(size=(100,3))*[1,2,3];rotation=np.linalg.qr(rng.normal(size=(3,3)))[0]
        if np.linalg.det(rotation)<0:rotation[:,0]*=-1
        a,da,_=describe(points);b,db,_=describe(2.3*(points@rotation.T)+[10,-2,3])
        np.testing.assert_allclose(da,db,atol=1e-12);self.assertLess(chamfer(a,b),1e-12)

    def test_proper_axis_rotations_and_distinct_geometry(self):
        matrices=proper_axes();self.assertEqual(len(matrices),24)
        for r in matrices:self.assertAlmostEqual(np.linalg.det(r),1);np.testing.assert_allclose(r@r.T,np.eye(3))
        rng=np.random.default_rng(2);a=rng.normal(size=(50,3));self.assertLess(chamfer(a,a@matrices[3].T),1e-12);self.assertGreater(chamfer(a,a+[2,0,0]),.1)

    def test_conservative_metadata_families_not_category_merging(self):
        self.assertEqual(metadata_family('Razer_Abyssus_Gaming_Mouse'),metadata_family('Razer_Taipan_Black_Gaming_Mouse'))
        self.assertIsNone(metadata_family('ACE_Coffee_Mug'));self.assertIsNone(metadata_family('Threshold_Porcelain_Mug'))

if __name__=='__main__':unittest.main()
