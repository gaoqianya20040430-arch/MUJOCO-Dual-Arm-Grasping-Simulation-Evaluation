import copy
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from plan_gso_assets_v2 import category
from materialize_gso_assets import git_sha,child
from qualify_new_gso_assets import adapt_object,qualify
from run_pair_feasibility import CONFIG,digest
from bimanual_grasp.config import load_config
from bimanual_grasp.scene import discover_freejoint_object

class EligibilityTests(unittest.TestCase):
    def test_name_false_matches_and_flexible_assets(self):
        for name in ('PureFlow_2_Color_RylPurHibiscusBlkSlvrWht_Size_50','Mens_Gold_Cup_ASV_Capetown_Penny_Loafer_in_Black','Razer_Gaming_Mouse_Mat','Ubisoft_Real_Tone_Cable'):
            self.assertIsNone(category(name),name)
        self.assertEqual(category('Kingston_USB_64GB'),'electronics')
        self.assertEqual(category('Circo_Fish_Toothbrush_Holder_14995988'),'containers')
        self.assertNotEqual(category('Little_Debbie_Chocolate_Cupcakes_8_ct'),'containers')

    def test_git_blob_framing_and_path_escape(self):
        self.assertEqual(git_sha(b'hello\n'),'ce013625030ba8dba906f756967f9e9ca394464a')
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):child(Path(t),'../outside')

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.folder=ROOT/'assets/dual_arm_and_single_arm/objects/scanned/gso_box'
        self.before={str(p):digest(p) for p in self.folder.iterdir() if p.is_file()};self.obj=self.root/'object.xml'
        self.geometry=adapt_object(self.folder,'gso_m2_099',self.obj)
        tree=ET.parse(ROOT/'results/tabletop_geometry_v2/scene_gso_box.xml');tree.getroot().findall('include')[1].set('file',str(self.obj));self.scene=self.root/'scene.xml';tree.write(self.scene)

    def tearDown(self):self.temp.cleanup()

    def test_originals_preserved_mass_and_table_support_real(self):
        q=qualify(self.scene,load_config(CONFIG));self.assertTrue(q['passed'],q)
        self.assertAlmostEqual(q['mass_kg'],.2,places=10);self.assertEqual(self.geometry['original_collision_geoms'],32);self.assertGreater(q['support_contact_count'],0)
        for p,h in self.before.items():self.assertEqual(digest(p),h)
        model=mujoco.MjModel.from_xml_path(str(self.scene));info=discover_freejoint_object(model);self.assertEqual(info.body_name,'gso_m2_099')

    def test_initial_object_robot_overlap_rejected(self):
        model=mujoco.MjModel.from_xml_path(str(self.scene));data=mujoco.MjData(model);mujoco.mj_forward(model,data);obj=discover_freejoint_object(model)
        fingertip=model.geom('left_fingertip_visual_ur5left').id;delta=data.geom_xpos[fingertip]-data.geom_xpos[obj.collision_geom_ids[0]]
        tree=ET.parse(self.obj);body=tree.getroot().find('worldbody/body');pos=np.fromstring(body.get('pos'),sep=' ')+delta;body.set('pos',' '.join(map(str,pos)));tree.write(self.obj)
        q=qualify(self.scene,load_config(CONFIG));self.assertFalse(q['checks']['initial_robot_object_clearance'])

if __name__=='__main__':unittest.main()
