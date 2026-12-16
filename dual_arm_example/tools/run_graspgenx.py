"""Prepare inputs, query a real GraspGen-X server, and export bimanual candidates.

Run from dual_arm_example. prepare never claims inference; infer requires a
running server and records metadata. import requires saved, hash-bound responses.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bimanual_grasp.config import SCENE_DIR, load_config
from bimanual_grasp.candidates import GraspCandidate, save_candidates
from bimanual_grasp.perception.graspgenx_bridge import calibrate_gripper, convert_grasps, request_inference, LocalGraspGenX
from bimanual_grasp.perception.pairing import PairParams, pair_grasps
from bimanual_grasp.perception.pair_collision import PadPairScreen


def cloud_hash(points):
    return hashlib.sha256(np.ascontiguousarray(points, dtype=np.float32).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['prepare', 'infer', 'import'], default='prepare')
    ap.add_argument('--perception', type=Path, default=ROOT/'results/scanned_objects/expanded/perception')
    ap.add_argument('--out', type=Path, default=ROOT/'results/scanned_objects/graspgenx')
    ap.add_argument('--endpoint', default='tcp://127.0.0.1:5556')
    ap.add_argument('--backend', choices=['server', 'local'], default='server')
    ap.add_argument('--planner', choices=['diffusion', 'graspmoe'], default='diffusion')
    ap.add_argument('--checkpoint-root', type=Path, default=ROOT.parent/'.graspgenx-runtime/checkpoints/release')
    ap.add_argument('--assets-dir', type=Path, default=ROOT.parent/'.graspgenx-runtime/custom_gripper_assets')
    ap.add_argument('--seed', type=int, default=0, help='per-scene model seed for local backend')
    ap.add_argument('--responses', type=Path, help='saved response directory (import mode)')
    ap.add_argument('--scenes', nargs='*')
    ap.add_argument('--num-grasps', type=int, default=300)
    ap.add_argument('--num-pairs', type=int, default=40)
    ap.add_argument('--threshold', type=float, default=.35)
    ap.add_argument('--pair-screen', action='store_true', help='screen real fingertip pad geometry before pair ranking/NMS')
    ap.add_argument('--pair-margin', type=float, default=.001)
    ap.add_argument('--closing-policy', choices=['full', 'estimated_width'], default='estimated_width')
    ap.add_argument('--timeout-ms', type=int, default=120000)
    a = ap.parse_args()
    if a.mode == 'import' and a.responses is None:
        ap.error('--responses is required for import')
    if a.num_grasps < 1 or a.num_pairs < 1 or not 0 <= a.threshold <= 1 or a.timeout_ms < 1:
        ap.error('counts and timeout must be positive; threshold must be in [0,1]')
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob('candidates_*.npz')):
        ap.error('Output already contains evaluated/imported candidates; choose a fresh --out directory')
    cfg = load_config(ROOT/'config/collision_aware.yaml')
    files = sorted(a.perception.glob('cloud_scene_gso_*.npz'))
    if a.scenes:
        files = [f for f in files if f.stem.removeprefix('cloud_') in a.scenes]
    if not files:
        ap.error('No matching cloud files')
    records = []
    local = None
    for f in files:
        scene = f.stem.removeprefix('cloud_')
        t0 = time.perf_counter()
        with np.load(f, allow_pickle=False) as z:
            points, normals = z['points'].copy(), z['normals'].copy()
        model = mujoco.MjModel.from_xml_path(str(SCENE_DIR/f'{scene}.xml'))
        calibration = calibrate_gripper(model)
        right = calibrate_gripper(model, 'right')
        if not np.allclose(calibration['T_network_tcp'], right['T_network_tcp'], atol=1e-8):
            raise ValueError('Left/right TCP calibrations differ')
        for key in ('extents_open', 'offset_open', 'extents_mid', 'offset_mid'):
            if not np.allclose(calibration['sweep_volume_params'][key], right['sweep_volume_params'][key], atol=1e-8):
                raise ValueError('Left/right sweep annotations differ')
        # Separate data preserves original perception artifacts and default sampler.
        digest = cloud_hash(points)
        request_file = out/f'input_{scene}.npz'
        np.savez_compressed(request_file, point_cloud=points.astype(np.float32),
                            point_cloud_sha256=np.array(digest), scene=np.array(scene),
                            frame=np.array('mujoco_world_z_up'), units=np.array('metres'))
        record = dict(scene=scene, points=len(points), point_cloud_sha256=digest,
                      input=request_file.name, status='prepared', inference_performed=False)
        if a.mode != 'prepare':
            try:
                if a.mode == 'infer':
                    if a.backend == 'local':
                        if local is None:
                            local = LocalGraspGenX(a.checkpoint_root, a.assets_dir, a.seed)
                        response, metadata = local.infer(points, calibration, a.num_grasps, planner=a.planner)
                    else:
                        if a.planner != 'diffusion':
                            raise ValueError('GraspMoE currently requires --backend local or offline import')
                        response, metadata = request_inference(a.endpoint, points, calibration, a.num_grasps, a.timeout_ms)
                    poses, scores = response['grasps'], response['confidences']
                    tags = response.get('branch_tags', ['diff']*len(poses))
                    np.savez_compressed(out/f'response_{scene}.npz', grasps=poses, confidences=scores,
                        branch_tags=np.asarray(tags), point_cloud_sha256=np.array(digest),
                        metadata=np.array(json.dumps(metadata)), timing=np.array(json.dumps(response.get('timing', {}))))
                else:
                    response_path = a.responses/f'response_{scene}.npz'
                    record['response_sha256'] = hashlib.sha256(response_path.read_bytes()).hexdigest()
                    with np.load(response_path, allow_pickle=False) as z:
                        if str(z['point_cloud_sha256']) != digest:
                            raise ValueError('Response point-cloud SHA256 mismatch')
                        poses, scores = z['grasps'].copy(), z['confidences'].copy()
                        metadata = json.loads(str(z['metadata']))
                        tags = z['branch_tags'].tolist()
                allowed = {'diff'} if a.planner == 'diffusion' else {'diff', 'obb'}
                if len(tags) != len(poses) or any(tag not in allowed for tag in tags):
                    raise ValueError('Branch tags do not match requested planner')
                singles, stats = convert_grasps(poses, scores, calibration, points, normals, a.threshold)
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                shoulders = [data.xpos[model.body('base_link_ur5'+s).id].copy() for s in ('left', 'right')]
                screen = PadPairScreen(model, cfg.stage.pregrasp_offset, a.pair_margin,
                    closing_policy=a.closing_policy) if a.pair_screen else None
                pairs, pstats = pair_grasps(singles, points.mean(0), np.ptp(points, axis=0), *shoulders,
                    PairParams(n_pairs=a.num_pairs, pregrasp_offset=cfg.stage.pregrasp_offset), pair_filter=screen)
                # Original candidate metadata is the settled object frame used for the sensed cloud.
                with np.load(a.perception/f'candidates_{scene}.npz', allow_pickle=False) as z:
                    meta = json.loads(str(z['meta']))
                center = (points.min(0) + points.max(0))/2
                candidates = [GraspCandidate.from_world(p.left.pos, p.left.rot, p.right.pos, p.right.rot,
                    center, np.array(meta['obj_pos']), np.array(meta['obj_rot']), width_l=p.left.width,
                    width_r=p.right.width, score_l=p.left.score, score_r=p.right.score,
                    source='graspgenx' if a.planner == 'diffusion' else 'graspgenx_graspmoe',
                    meta={'pair_score': p.score}) for p in pairs]
                accepted_branches = [tags[i] for i in stats['accepted_prediction_indices']]
                meta.update(source='graspgenx_'+a.planner, point_cloud_sha256=digest, calibration=calibration,
                            server_metadata=metadata, filtering=stats, pairing=pstats,
                            pair_single_indices=[[p.left_i, p.right_i] for p in pairs],
                            pair_single_branches=[[accepted_branches[p.left_i], accepted_branches[p.right_i]] for p in pairs],
                            pair_screen=screen.description() if screen else None,
                            pair_screen_records=screen.records if screen else [])
                save_candidates(out/f'candidates_{scene}.npz', candidates, meta)
                record.update(status='inference_imported' if a.mode == 'import' else 'inferred',
                    inference_performed=True, predictions=len(poses), singles=len(singles), pairs=len(pairs),
                    filtering=stats, pairing=pstats)
                record['predictions_by_branch'] = {tag: tags.count(tag) for tag in sorted(set(tags))}
                record['accepted_singles_by_branch'] = {tag: accepted_branches.count(tag) for tag in sorted(set(tags))}
            except Exception as exc:
                record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        record['elapsed_s'] = time.perf_counter()-t0
        records.append(record)
        print(json.dumps(record), flush=True)
        (out/'manifest.json').write_text(json.dumps(dict(mode=a.mode, scenes=records,
            inference_performed=any(r['inference_performed'] for r in records)), indent=2), encoding='utf-8')
    (out/'gripper_calibration.json').write_text(json.dumps(calibration, indent=2), encoding='utf-8')
    if any(r['status'] == 'failed' for r in records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
