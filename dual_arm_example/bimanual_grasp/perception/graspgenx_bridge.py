"""GraspGen-X protocol adapter. No model import, auto-download or heuristic fallback.

Network frame N has +X closing and +Z approach. The MuJoCo adapter frame B
has +Y closing and +Z approach; T_N_TCP maps TCP coordinates into N.
"""
from __future__ import annotations

from itertools import product
import numpy as np
from scipy.spatial import cKDTree

from .grasp_sampler import GripperGeometry, SamplerParams, SingleGrasp, evaluate_grasp


R_B_N = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def validate_poses(poses):
    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError('Expected finite (K,4,4) SE(3) matrices')
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError('Invalid homogeneous last row')
    r = poses[:, :3, :3]
    if not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=2e-4) or not np.allclose(np.linalg.det(r), 1, atol=2e-4):
        raise ValueError('Rotation must be orthonormal with determinant +1')
    return poses


def tcp_poses(network_poses, T_network_tcp):
    """T_world_tcp = T_world_network @ T_network_tcp, including TCP offset."""
    p = validate_poses(network_poses)
    calibration = validate_poses(np.asarray(T_network_tcp)[None])[0]
    return p @ calibration


def calibrate_gripper(model, side='left'):
    """Annotate current MuJoCo pad geometry, open and half-gap FK states.

    Uses joint equality ratios, not simulation motor targets. The inner-pad
    surface AABB is a geometric sweep approximation; it is not NVIDIA's
    shipped gripper annotation. Half-open means half physical jaw gap.
    """
    import mujoco
    data = mujoco.MjData(model)
    suffix = f'_ur5{side}'
    base = model.body('robotiq_85_adapter_link' + suffix).id
    site = model.site('ur_grip_site_' + side).id
    pads = [model.geom(s + '_fingertip_visual' + suffix).id for s in ('left', 'right')]

    def state(theta):
        for s in ('left', 'right'):
            for stem, angle in [('outer_knuckle', theta), ('inner_knuckle', theta), ('inner_finger', -theta / 1.1)]:
                j = model.joint(s + '_' + stem + '_joint' + suffix)
                data.qpos[j.qposadr[0]] = angle
        mujoco.mj_forward(model, data)
        rb = data.xmat[base].reshape(3, 3)
        surfaces = []
        for gi in pads:
            rg = data.geom_xmat[gi].reshape(3, 3)
            c = data.geom_xpos[gi]
            toward = data.geom_xpos[pads[1] if gi == pads[0] else pads[0]] - c
            face_sign = np.sign(toward @ rg[:, 1])
            size = model.geom_size[gi]
            local = np.array([[x * size[0], face_sign * size[1], z * size[2]] for x, z in product((-1, 1), repeat=2)])
            surfaces.append(((local @ rg.T + c - data.xpos[base]) @ rb) @ R_B_N)
        points = np.concatenate(surfaces)
        lo, hi = points.min(0), points.max(0)
        gap = abs(surfaces[0][:, 0].mean() - surfaces[1][:, 0].mean())
        return hi - lo, (hi + lo) / 2, gap

    eo, oo, open_gap = state(0.)
    low, high = 0., .8
    for _ in range(40):
        mid = (low + high) / 2
        if state(mid)[2] > open_gap / 2:
            low = mid
        else:
            high = mid
    theta = (low + high) / 2
    em, om, mid_gap = state(theta)
    state(0.)
    rb = data.xmat[base].reshape(3, 3)
    T = np.eye(4)
    T[:3, :3] = R_B_N.T @ rb.T @ data.site_xmat[site].reshape(3, 3)
    T[:3, 3] = R_B_N.T @ rb.T @ (data.site_xpos[site] - data.xpos[base])
    return dict(T_network_tcp=T.tolist(), sweep_volume_params=dict(
        extents_open=eo.tolist(), offset_open=oo.tolist(), extents_mid=em.tolist(), offset_mid=om.tolist(),
        gripper_type=1, fingertip_depth=float(oo[2] + eo[2] / 2)),
        open_gap_m=float(open_gap), mid_gap_m=float(mid_gap), mid_joint_rad=float(theta),
        annotation='MuJoCo inner-pad surface AABBs, approximate sweep volumes; not official NVIDIA annotation')


def convert_grasps(poses, scores, calibration, points, normals, threshold=.35, max_singles=300):
    """Keep model score; apply existing sensed geometry/ground checks before pairing.

    The existing filter may recenter TCP along closing axis; this displacement
    is reported. No replacement grasps are sampled when predictions fail.
    """
    poses = tcp_poses(poses, calibration['T_network_tcp'])
    scores = np.asarray(scores, float)
    if scores.shape != (len(poses),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Expected one finite confidence in [0,1] per pose')
    points, normals = np.asarray(points), np.asarray(normals)
    if points.ndim != 2 or points.shape[1:] != (3,) or points.shape != normals.shape or not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError('Points/normals must be finite aligned (N,3) arrays')
    tree = cKDTree(points)
    singles, shifts, indices = [], [], []
    rejected, passed, suppressed, examined = {}, 0, 0, 0
    g, sp = GripperGeometry(), SamplerParams()
    for i in np.argsort(-scores, kind='stable'):
        if scores[i] < threshold:
            continue
        examined += 1
        p, r = poses[i, :3, 3], poses[i, :3, :3]
        result = evaluate_grasp(points, normals, tree, p.copy(), r, g, sp, diagnostics=rejected)
        if result is None:
            continue
        passed += 1
        centered, width, nl, nr, antipodal, _ = result
        if any(np.linalg.norm(centered - old.pos) < sp.nms_dist and
               np.arccos(np.clip((np.trace(old.rot.T @ r)-1)/2, -1, 1)) < np.deg2rad(sp.nms_angle_deg) for old in singles):
            suppressed += 1
            continue
        singles.append(SingleGrasp(centered, r.copy(), width, float(scores[i]), nl, nr, antipodal, -1, -1))
        shifts.append(float(np.linalg.norm(centered - p))); indices.append(int(i))
        if len(singles) >= max_singles:
            break
    return singles, dict(model_predictions=len(poses), above_threshold=int((scores >= threshold).sum()),
                         geometry_passed_before_nms=passed, nms_suppressed=suppressed, rejection_reasons=rejected,
                         examined_above_threshold=examined,
                         unexamined_due_to_single_cap=int((scores >= threshold).sum())-examined,
                         geometry_accepted=len(singles), accepted_prediction_indices=indices, tcp_recentering_m=shifts)


def request_inference(endpoint, points, calibration, num_grasps=300, timeout_ms=120000):
    """Official infer_object wire protocol, eager diffusion only for clean ablation."""
    try:
        import zmq
        import msgpack
        import msgpack_numpy
    except ImportError as exc:
        raise RuntimeError('Client requires: pip install pyzmq msgpack msgpack-numpy') from exc
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
    sock.connect(endpoint)
    def request(payload):
        sock.send(msgpack.packb(payload, default=msgpack_numpy.encode, use_bin_type=True))
        r = msgpack.unpackb(sock.recv(), object_hook=msgpack_numpy.decode, raw=False)
        if 'error' in r:
            raise RuntimeError(r['error'])
        return r
    try:
        metadata = request({'action': 'metadata'})
        response = request(dict(action='infer_object', point_cloud=np.asarray(points, np.float32),
            sweep_volume_params=calibration['sweep_volume_params'], planner='diffusion', num_grasps=num_grasps))
        validate_poses(response['grasps'])
        return response, metadata
    finally:
        sock.close(); ctx.term()


class LocalGraspGenX:
    """Same upstream eager planner, in process; avoids a localhost transport.

    Explicit existing checkpoint/gripper paths are required, so upstream import
    hooks never need to download anything. Load once and reuse for all scenes.
    """
    def __init__(self, checkpoint_root, assets_dir, seed=0):
        import os
        from pathlib import Path
        root = Path(checkpoint_root).resolve()
        assets = Path(assets_dir).resolve()
        if not assets.is_dir() or not all((root/s/'config.yaml').is_file() for s in ('gen', 'dis')):
            raise ValueError('Existing release/{gen,dis}/config.yaml and assets directory required')
        os.environ['GRASPGENX_CHECKPOINT_DIR'] = str(root.parent)
        os.environ['GRASPGENX_GRIPPER_CFG_DIR'] = str(assets)
        import torch
        from graspgenx.grasp_server import load_grasp_gen_model
        from graspgenx.utils.checkpoint_io import load_model_cfg
        if not torch.cuda.is_available():
            raise RuntimeError('Local pretrained inference requires CUDA PyTorch')
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.cfg = load_model_cfg(str(root/'gen'), str(root/'dis'))
        self.model = load_grasp_gen_model(self.cfg)
        self.seed = seed
        self.metadata = dict(transport='in_process', planner='diffusion', seed=seed,
            rng_seed_scope='python_numpy_torch',
            torch=torch.__version__, gpu=torch.cuda.get_device_name(0), checkpoint_root=str(root),
            generator_checkpoint=str(self.cfg.eval.gen_checkpoint), discriminator_checkpoint=str(self.cfg.eval.dis_checkpoint))
        provenance = root.parent/'provenance.json'
        if provenance.is_file():
            import json
            self.metadata['checkpoint_provenance'] = json.loads(provenance.read_text(encoding='utf-8'))

    def infer(self, points, calibration, num_grasps=100, planner='diffusion', obb_density='sparse'):
        import time
        import random
        import torch
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.serving.types import SweepVolumeParams
        from graspgenx.samplers import run_planner_on_object
        if planner not in ('diffusion', 'graspmoe'):
            raise ValueError('Unknown upstream planner')
        if obb_density not in ('sparse','dense','dense-topandside'):
            raise ValueError('Unknown OBB sampling density')
        # Reset per scene, making its sampling independent of batch order.
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        sampler = GraspGenXSampler.from_sweep_volume(self.cfg,
            SweepVolumeParams.coerce(calibration['sweep_volume_params']), model=self.model)
        sampler.using_fast_inference = False
        t0 = time.perf_counter()
        with torch.inference_mode():
            grasps, scores, tags, _ = run_planner_on_object(np.asarray(points, np.float32), sampler,
                planner=planner, num_grasps=num_grasps, grasp_threshold=-1., topk_num_grasps=-1,
                moe_obb_density=obb_density)
        torch.cuda.synchronize()
        result = dict(grasps=np.asarray(grasps, np.float32).reshape(-1, 4, 4),
            confidences=np.asarray(scores, np.float32).reshape(-1), branch_tags=list(tags),
            timing={'infer_ms': (time.perf_counter()-t0)*1000})
        validate_poses(result['grasps'])
        return result, dict(self.metadata, planner=planner, obb_density=obb_density)
