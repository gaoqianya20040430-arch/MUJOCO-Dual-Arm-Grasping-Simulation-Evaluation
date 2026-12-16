"""SE(3) conversion and real MuJoCo gripper calibration regressions."""
from pathlib import Path
import sys
import numpy as np
from unittest import TestCase
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bimanual_grasp.perception.graspgenx_bridge import calibrate_gripper, tcp_poses, validate_poses, convert_grasps, LocalGraspGenX


def test_rotated_base_translates_tcp_along_world_approach():
    pose = np.eye(4)
    pose[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    pose[:3, 3] = [1, 2, 3]
    t = np.eye(4)
    t[:3, 3] = [0, 0, .13]
    tcp = tcp_poses(pose[None], t)[0]
    assert np.allclose(tcp[:3, 3], [1.13, 2, 3])
    assert np.allclose(tcp @ np.linalg.inv(t), pose)


def test_reject_reflection_and_nonfinite():
    p = np.eye(4)[None]
    p[0, 0, 0] = -1
    with TestCase().assertRaises(ValueError):
        validate_poses(p)
    p[0, 0, 0] = np.nan
    with TestCase().assertRaises(ValueError):
        validate_poses(p)
    assert validate_poses(np.empty((0, 4, 4))).shape == (0, 4, 4)


def test_actual_gripper_geometry_and_jaw_axis():
    model = mujoco.MjModel.from_xml_path(str(ROOT/'assets/dual_arm_and_single_arm/scenes/scene_gso_box.xml'))
    c = calibrate_gripper(model)
    right = calibrate_gripper(model, 'right')
    t = np.array(c['T_network_tcp'])
    assert np.allclose(t, right['T_network_tcp'], atol=1e-9)
    assert np.allclose(t[:3, 3], [0, 0, .13], atol=1e-8)
    assert np.allclose(t[:3, 1], [1, 0, 0], atol=1e-8)  # TCP +Y is network +X
    assert .075 < c['open_gap_m'] < .09
    assert np.isclose(c['mid_gap_m'], c['open_gap_m']/2, atol=1e-10)
    for state in ('open', 'mid'):
        assert np.all(np.array(c['sweep_volume_params']['extents_'+state]) > 0)


def test_empty_predictions_do_not_sample_fallback():
    points = np.array([[0., 0., .1], [.02, 0, .1]])
    singles, stats = convert_grasps(np.empty((0, 4, 4)), [], {'T_network_tcp': np.eye(4)}, points, points)
    assert singles == [] and stats['model_predictions'] == 0


def test_local_inference_requires_existing_paths_before_model_import():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        with TestCase().assertRaises(ValueError):
            LocalGraspGenX(Path(d)/'missing', d)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('PASS', name)
