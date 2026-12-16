import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_tabletop_pretrained import network_poses
from bimanual_grasp.perception.graspgenx_bridge import tcp_poses

class FrameTests(unittest.TestCase):
    def test_rotation_translation_offset_and_scene_center_roundtrip(self):
        calibration=np.eye(4);calibration[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];calibration[:3,3]=[.02,-.01,.15]
        tcp=np.tile(np.eye(4),(2,1,1));tcp[0,:3,3]=[.1,.6,.3];tcp[1,:3,:3]=np.diag([-1,-1,1]);tcp[1,:3,3]=[-.1,.65,.4]
        original=tcp.copy();center=np.array([0,.6,.28]);p=network_poses(tcp,calibration,center)
        restored=tcp_poses(p,calibration);restored[:,:3,3]+=center
        np.testing.assert_allclose(restored,tcp,atol=1e-12);np.testing.assert_array_equal(original,tcp)

    def test_refuses_invalid_grasp_rotation(self):
        p=np.eye(4)[None];p[0,0,0]=2
        with self.assertRaises(ValueError):network_poses(p,np.eye(4),np.zeros(3))

if __name__=='__main__':unittest.main()
