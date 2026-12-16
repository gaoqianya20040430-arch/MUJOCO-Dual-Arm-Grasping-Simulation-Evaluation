"""Physical support, collision detection, source isolation and output guards."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from make_tabletop_scenes import build,robot_table_clearance,TABLE_HEIGHT
from bimanual_grasp.config import SCENE_DIR,load_config
from bimanual_grasp.sim import SimContext
from bimanual_grasp.scene import discover_freejoint_object
from run_pair_feasibility import CONFIG,digest
from run_tabletop_baseline import run as run_baseline
from analyze_tabletop_baseline import ratio_cluster_ci,analyze as analyze_baseline


class TabletopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.out=Path(cls.temp.name)/'new'
        with contextlib.redirect_stdout(io.StringIO()):cls.manifest=build(cls.out,('scene_gso_box',))
        cls.scene=Path(cls.manifest['scenes'][0]['scene_path'])

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_support_and_qualification_are_real_and_json_serializable(self):
        saved=json.loads((self.out/'manifest.json').read_text())
        self.assertTrue(saved['all_qualified'])
        q=saved['scenes'][0]['qualification']
        self.assertGreater(q['support_contact_count'],0)
        self.assertLess(abs(q['collision_bbox_min'][2]-TABLE_HEIGHT),.003)
        self.assertGreater(q['initial_clearance_m'],.002)
        self.assertGreater(q['settled_clearance_m'],.002)

    def test_sources_and_object_dynamics_preserved(self):
        for path,h in self.manifest['protocol']['inputs_sha256'].items():self.assertEqual(digest(path),h)
        base=mujoco.MjModel.from_xml_path(str(SCENE_DIR/'scene_gso_box.xml'))
        m=mujoco.MjModel.from_xml_path(str(self.scene));b=base.body('gso_box').id;bb=m.body('gso_box').id
        np.testing.assert_allclose(m.body_pos[bb]-base.body_pos[b],[0,0,TABLE_HEIGHT],atol=1e-12)
        for field in ('body_mass','body_inertia','body_ipos','body_iquat'):
            np.testing.assert_array_equal(getattr(m,field)[bb],getattr(base,field)[b])
        self.assertEqual(m.nv,base.nv)
        for g in range(base.ngeom):
            name=mujoco.mj_id2name(base,mujoco.mjtObj.mjOBJ_GEOM,g)
            if name is None:continue
            gg=m.geom(name).id
            for attr in ('geom_pos','geom_quat','geom_friction','geom_contype','geom_conaffinity'):
                np.testing.assert_array_equal(getattr(m,attr)[gg],getattr(base,attr)[g])

    def test_obstructing_table_is_detected(self):
        ctx=SimContext(self.scene,load_config(CONFIG));obj=discover_freejoint_object(ctx.model)
        g=ctx.model.geom('work_table_top').id
        scratch=mujoco.MjData(ctx.model);mujoco.mj_forward(ctx.model,scratch)
        # Place the slab through an actual fingertip, not in a gap between links.
        ctx.model.geom_pos[g,2]=scratch.geom_xpos[ctx.left.fingertip_ids[0],2]
        mujoco.mj_forward(ctx.model,scratch)
        self.assertLess(robot_table_clearance(ctx,obj,scratch,[g]),.002)

    def test_old_outputs_and_unknown_objects_are_refused(self):
        before=(self.out/'manifest.json').read_bytes()
        with self.assertRaises(FileExistsError):build(self.out)
        self.assertEqual((self.out/'manifest.json').read_bytes(),before)
        with self.assertRaises(ValueError):build(Path(self.temp.name)/'forbidden',('unseen_test_object',))
        self.assertFalse((Path(self.temp.name)/'forbidden').exists())

    def test_baseline_rejects_test_seeds_and_existing_outputs(self):
        fresh=Path(self.temp.name)/'test_seed_forbidden'
        with self.assertRaises(ValueError):run_baseline('unused',fresh,seed=4001)
        self.assertFalse(fresh.exists())
        with self.assertRaises(FileExistsError):run_baseline('unused',self.out,seed=1)

    def test_physical_success_ratio_handles_unequal_and_empty_pools(self):
        ci=ratio_cluster_ci([20,0,0],[40,0,8],np.array([[0,1,2],[0,1,2]]))
        np.testing.assert_allclose(ci,[20/48,20/48])

    def test_analysis_never_overwrites_existing_results(self):
        before=(self.out/'manifest.json').read_bytes()
        with self.assertRaises(FileExistsError):analyze_baseline('unused',self.out)
        self.assertEqual((self.out/'manifest.json').read_bytes(),before)


if __name__=='__main__':unittest.main()
