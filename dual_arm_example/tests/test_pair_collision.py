"""OBB narrow-phase parity and continuous approach collision regressions."""
from pathlib import Path
import sys
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bimanual_grasp.perception.pair_collision import swept_boxes, PadPairScreen
from bimanual_grasp.perception.grasp_sampler import SingleGrasp
from bimanual_grasp.perception.pairing import pair_grasps, PairParams


def test_swept_collision_between_clear_endpoints():
    a = (np.array([-1., 0, 0]), np.eye(3), np.full(3, .1))
    b = (np.zeros(3), np.eye(3), np.full(3, .1))
    assert not swept_boxes(a, b)
    assert not swept_boxes((np.array([1., 0, 0]), a[1], a[2]), b)
    assert swept_boxes(a, b, va=np.array([2., 0, 0]))
    assert not swept_boxes(a, b, va=np.array([0., 2., 0]))


def test_rotated_boxes_match_mujoco_narrow_phase():
    xml = '''<mujoco><worldbody><body mocap="true"><geom type="box" size=".03 .02 .05"/></body>
      <body mocap="true"><geom type="box" size=".04 .025 .03"/></body></worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    rng = np.random.default_rng(9)
    for _ in range(80):
        ca, cb = rng.uniform(-.06, .06, (2,3))
        ra, rb = Rotation.random(2, random_state=rng).as_matrix()
        d.mocap_pos[:] = [ca, cb]
        for i, r in enumerate((ra, rb)):
            mujoco.mju_mat2Quat(d.mocap_quat[i], r.ravel())
        mujoco.mj_forward(m, d)
        distance = mujoco.mj_geomDistance(m, d, 0, 1, 1., None)
        assert swept_boxes((ca, ra, m.geom_size[0]), (cb, rb, m.geom_size[1])) == (distance <= 0)


def test_margin_and_rigid_transform_invariance():
    a = (np.zeros(3), np.eye(3), np.full(3, .01))
    b = (np.array([.0205, 0, 0]), np.eye(3), np.full(3, .01))
    assert not swept_boxes(a, b)
    assert swept_boxes(a, b, margin=.001)
    r = Rotation.from_euler('xyz', [.3, -.5, .8]).as_matrix(); p = np.array([1., 2., 3.])
    transform = lambda x: (r@x[0]+p, r@x[1], x[2])
    assert swept_boxes(transform(a), transform(b), margin=.001)


def test_real_pad_templates_clear_and_coincident():
    m = mujoco.MjModel.from_xml_path(str(ROOT/'assets/dual_arm_and_single_arm/scenes/scene_gso_mug.xml'))
    screen = PadPairScreen(m)
    def grasp(p):
        return SingleGrasp(np.array(p), np.eye(3), .04, .8, 4, 4, 1., -1, -1)
    a, b, c = grasp([0., 0., .3]), grasp([.4, 0., .3]), grasp([0., 0., .3])
    assert screen.check(a, b)['accepted']
    assert not screen.check(a, c)['accepted']
    # FK qpos changes never touch live simulation; both hand templates agree.
    assert np.allclose(screen.templates['left'][0][0][0], screen.templates['right'][0][0][0])
    bounded = PadPairScreen(m, closing_policy='estimated_width')
    states = bounded._world(a, 'left')
    assert 1 < len(states) < len(screen.angles)
    # Include exactly the first state at/past sensed physical contact, not full closure.
    cutoff = max(.004, a.width-.006)
    assert bounded.gaps['left'][len(states)-1] <= cutoff
    assert bounded.gaps['left'][len(states)-2] > cutoff


def test_optional_pair_filter_preserves_default_and_handles_empty_pool():
    grasps = [SingleGrasp(np.array([x, .6, .2]), np.diag([-1., 1., -1.]), .04, .8, 3, 3, 1., -1, -1)
              for x in (-.03, 0., .03)]
    pp = PairParams(d_min=0., d_max=2., max_approach_dot=1., min_palm_separation=0.,
                    diversity_dist=0., reach_radius=5., n_pairs=10)
    args = (grasps, np.array([0, .6, .2]), np.array([.1, .1, .1]),
            np.array([-.5, .6, .2]), np.array([.5, .6, .2]), pp)
    default, _ = pair_grasps(*args)
    passthrough, _ = pair_grasps(*args, pair_filter=lambda l, r: True)
    assert [(p.left_i, p.right_i) for p in default] == [(p.left_i, p.right_i) for p in passthrough]
    empty, stats = pair_grasps(*args, pair_filter=lambda l, r: False)
    assert len(default) == 3 and empty == [] and stats['pair_screen_rejected'] == 3


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)
