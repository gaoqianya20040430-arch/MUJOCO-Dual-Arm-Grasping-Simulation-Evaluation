"""Replay a successful visual candidate and save before/after simulation renders."""
from pathlib import Path
import argparse
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bimanual_grasp.config import load_config, SCENE_DIR
from bimanual_grasp.sim import SimContext
from bimanual_grasp.scene import discover_freejoint_object, object_aabb_world, object_pose
from bimanual_grasp.candidates import load_candidates
from bimanual_grasp.evaluator import CandidateEvaluator
from bimanual_grasp.results import StageRecorder
from bimanual_grasp.runner import paired_noise_rng


def render(ctx, lookat, azimuth=90, distance=1.6, elevation=-22):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = lookat
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    with mujoco.Renderer(ctx.model, 600, 900) as r:
        r.update_scene(ctx.data, camera=camera)
        return r.render().copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    base = ROOT/'results/scanned_objects'
    ap.add_argument('--run', type=Path, default=base/'visual')
    ap.add_argument('--candidates', type=Path, default=base/'perception')
    ap.add_argument('--out', type=Path, default=base)
    ap.add_argument('--scenes', nargs='+', default=['gso_mug', 'gso_bowl'])
    ap.add_argument('--azimuth', type=float, default=90)
    ap.add_argument('--distance', type=float, default=1.6)
    ap.add_argument('--elevation', type=float, default=-22)
    ap.add_argument('--lookat', nargs=3, type=float, default=[0,.4,.25])
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((a.run/'run_config.json').read_text())
    config.pop('mujoco_version', None)
    config.pop('scenes_resolved', None)
    cfg = load_config(overrides=config)
    fig, axes = plt.subplots(len(a.scenes),2,figsize=(12,4*len(a.scenes)), squeeze=False)
    metrics = {}
    for i, name in enumerate(a.scenes):
        scene = 'scene_'+name
        top = json.loads((a.run/f'top5_{scene}.json').read_text())
        chosen = next(row for row in top if row['success'])
        ctx = SimContext(SCENE_DIR/f'{scene}.xml', cfg)
        ctx.settle(cfg.stage.settle_steps)
        initial = ctx.save_state()
        obj = discover_freejoint_object(ctx.model)
        lo, hi, center, _ = object_aabb_world(ctx.model, ctx.data, obj.collision_geom_ids)
        pos, rot = object_pose(ctx.data, obj.body_id)
        cands, _ = load_candidates(a.candidates/f'candidates_{scene}.npz', pos, rot, center)
        evaluator = CandidateEvaluator(ctx, obj, cfg, (lo,hi))
        ctx.load_state(initial)
        if cfg.sampling.qpos_noise_std:
            if cfg.sampling.noise_mode != 'scene_repeat':
                raise ValueError('Noisy replay requires a saved shared scene_repeat perturbation')
            ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std,
                paired_noise_rng(cfg.run.seed, scene, int(chosen.get('repeat_id', 0))))
        before = render(ctx, a.lookat, a.azimuth, a.distance, a.elevation)
        m = evaluator.evaluate(cands[chosen['candidate_id']],
                                                            StageRecorder(None, {}, ctx.data, obj.body_id))
        assert m['success'], (name,m)
        metrics[name] = dict(candidate_id=chosen['candidate_id'], **m)
        after = render(ctx, a.lookat, a.azimuth, a.distance, a.elevation)
        axes[i,0].imshow(before)
        axes[i,1].imshow(after)
        axes[i,0].set_title(f'{name}: settled, before grasp')
        axes[i,1].set_title(f'Success: lift {m["lift_height"]:.3f} m, hold {m["hold_duration"]:.2f} s')
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out/'successful_grasps.png', dpi=150)
    (out/'replay_metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))


if __name__ == '__main__':
    main()
