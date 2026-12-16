"""Paired trials must restore MuJoCo solver history, not only qpos/qvel."""
from pathlib import Path
import sys
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bimanual_grasp.sim import SimContext
from bimanual_grasp.config import load_config


def test_complete_solver_restore():
    cfg = load_config(ROOT/'config/collision_aware.yaml')
    cfg.run.restore_integration_state = True
    ctx = SimContext(ROOT/'assets/dual_arm_and_single_arm/scenes/scene_gso_mug.xml', cfg)
    ctx.settle(1000)
    ctx.data.qacc_warmstart[:] = np.arange(ctx.model.nv)*.01
    snapshot = ctx.save_state()
    warm = ctx.data.qacc_warmstart.copy()
    ctx.data.qacc_warmstart[:] = 123.
    ctx.load_state(snapshot)
    assert np.array_equal(ctx.data.qacc_warmstart, warm)
    # Restoring after unrelated dynamics gives an identical next physics step.
    mujoco.mj_step(ctx.model, ctx.data)
    expected_qpos, expected_qvel = ctx.data.qpos.copy(), ctx.data.qvel.copy()
    for _ in range(30):
        mujoco.mj_step(ctx.model, ctx.data)
    ctx.load_state(snapshot)
    mujoco.mj_step(ctx.model, ctx.data)
    assert np.array_equal(ctx.data.qpos, expected_qpos)
    assert np.array_equal(ctx.data.qvel, expected_qvel)
    print('PASS complete solver warm-start and next-step restoration')


if __name__ == '__main__':
    test_complete_solver_restore()
