"""Physical intervention invariants and experiment isolation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from make_com_variants import build_variants, SOURCE_SCENE, SOURCE_OBJECT, sha256
from run_hinge_controlled import run, ForceRecorder
from analyze_hinge_controlled import wilson, mcnemar


def test_variants_preserve_contacts_and_mass_and_achieve_com(tmp_path):
    hashes = [sha256(SOURCE_SCENE), sha256(SOURCE_OBJECT)]
    base = mujoco.MjModel.from_xml_path(str(SOURCE_SCENE))
    b = base.body('gso_box').id
    manifest = build_variants(tmp_path/'variants')
    assert len(manifest['variants']) == 6
    for v in manifest['variants']:
        m = mujoco.MjModel.from_xml_path(v['scene_path'])
        bb = m.body('gso_box').id
        np.testing.assert_allclose(m.body_mass[bb], .2)
        np.testing.assert_allclose(m.body_ipos[bb]-base.body_ipos[b], [0, -v['offset_mm']/1000, 0], atol=1e-10)
        ballast = m.geom('m1_internal_ballast').id
        assert m.geom_contype[ballast] == m.geom_conaffinity[ballast] == 0
        assert v['ballast_hull_margin_m'] > 0
        assert (m.body_inertia[bb] > 0).all()
        for g in np.flatnonzero(base.geom_bodyid == b):
            name = mujoco.mj_id2name(base, mujoco.mjtObj.mjOBJ_GEOM, int(g))
            gg = m.geom(name).id
            for attr in ('geom_pos','geom_quat','geom_friction','geom_contype','geom_conaffinity','geom_dataid'):
                np.testing.assert_allclose(getattr(m,attr)[gg], getattr(base,attr)[g])
    assert hashes == [sha256(SOURCE_SCENE), sha256(SOURCE_OBJECT)]
    with unittest.TestCase().assertRaises(FileExistsError):
        build_variants(tmp_path/'variants')


def test_runner_refuses_existing_directory_without_touching_it(tmp_path):
    sentinel = tmp_path/'keep.json'
    sentinel.write_text('{"immutable":true}')
    with unittest.TestCase().assertRaises(FileExistsError):
        run(tmp_path, smoke=3)
    assert json.loads(sentinel.read_text()) == {'immutable': True}


def test_force_recorder_does_not_label_skipped_close_as_lift():
    # Earlier-stage failure must not become a successful S3 diagnostic snapshot.
    class Ctx:
        data = None
    class Obj:
        body_id = 0
    rec = ForceRecorder(None, {}, Ctx(), Obj())
    rec.record(3, 'Stage3_close', False, 'skipped_due_to_failure(Stage1_pregrasp:x)')
    assert rec.diagnostics == {'entered_lift': 0}


class ComVariantTests(unittest.TestCase):
    def test_physics(self):
        with tempfile.TemporaryDirectory() as path:
            test_variants_preserve_contacts_and_mass_and_achieve_com(Path(path))

    def test_output_guard(self):
        with tempfile.TemporaryDirectory() as path:
            test_runner_refuses_existing_directory_without_touching_it(Path(path))

    def test_early_failure(self):
        test_force_recorder_does_not_label_skipped_close_as_lift()

    def test_paired_statistics_and_empty_denominators(self):
        self.assertEqual(wilson(0, 0), [None, None])
        self.assertAlmostEqual(wilson(40, 40)[0], .9123783988)
        self.assertEqual(mcnemar([], [])['p'], None)
        self.assertEqual(mcnemar([1, 1], [1, 1])['p'], 1.)
        self.assertAlmostEqual(mcnemar([0]*5, [1]*5, 'greater')['p'], .03125)
        self.assertAlmostEqual(mcnemar([1]*5, [0]*5)['p'], .0625)


if __name__ == '__main__':
    unittest.main()
