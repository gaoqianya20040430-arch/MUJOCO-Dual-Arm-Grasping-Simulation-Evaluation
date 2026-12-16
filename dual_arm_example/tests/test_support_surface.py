import sys
from pathlib import Path
import unittest
import numpy as np
import mujoco

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from bimanual_grasp.perception.support_surface import support_box,SupportSurfaceScreen
from bimanual_grasp.perception.grasp_sampler import SingleGrasp
from analyze_tabletop_sensing import selected_records


def grasp(z=.5):return SingleGrasp(np.array([0.,.65,z]),np.eye(3),.04,.8,3,3,.8,0,0)


class SupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/dual_arm_and_single_arm/scenes/scene_gso_box.xml'))

    def test_plane_box_top_is_on_measured_plane(self):
        n=np.array([.01,.02,1.]);d=-.2
        c,r,h=support_box(n,d,[0,.65],[.8,.7])
        np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12)
        self.assertAlmostEqual(float(n@(c+r[:,2]*h[2])+d),0,places=12)
        with self.assertRaises(ValueError):support_box([1,0,0],0,[0,0],[.8,.7])

    def test_clear_and_intersecting_and_swept_approach(self):
        g=grasp(.5)
        clear=SupportSurfaceScreen(self.model,[support_box([0,0,1],-.2,[0,.65],[.8,.7])])
        self.assertTrue(clear.check(g,g)['accepted'])
        states=clear.pads._world(g,'left');center_z=states[0][0][0][2]
        obstacle=(np.array([0,.65,center_z-.05]),np.eye(3),np.array([1.,1.,.002]))
        screen=SupportSurfaceScreen(self.model,[obstacle])
        result=screen.check(g,g)
        self.assertFalse(result['accepted']);self.assertEqual(result['stage'],'support_open_approach')
        before=self.model.qpos0.copy();screen.check(g,g);np.testing.assert_array_equal(before,self.model.qpos0)

    def test_common_rigid_transform(self):
        g=grasp(.5);box=support_box([0,0,1],-.2,[0,.65],[.8,.7])
        theta=.7;r=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
        t=np.array([.2,-.3,.15]);moved=SingleGrasp(r@g.pos+t,r@g.rot,g.width,g.score,3,3,.8,0,0)
        b=(r@box[0]+t,r@box[1],box[2])
        self.assertEqual(SupportSurfaceScreen(self.model,[box]).check(g,g)['accepted'],SupportSurfaceScreen(self.model,[b]).check(moved,moved)['accepted'])

    def test_selection_does_not_replenish_rejects_or_use_outcomes(self):
        rows=[dict(candidate_id=0,support_accept=False,pair_accept=True,success=1),dict(candidate_id=1,support_accept=True,pair_accept=True,success=0)]
        self.assertEqual(len(selected_records(rows,'raw',40)),2)
        chosen=selected_records(rows,'support',40);self.assertEqual([r['candidate_id'] for r in chosen],[1])
        self.assertEqual(selected_records([],'support',40),[])
        with self.assertRaises(ValueError):selected_records(rows,'oracle',40)


if __name__=='__main__':unittest.main()
