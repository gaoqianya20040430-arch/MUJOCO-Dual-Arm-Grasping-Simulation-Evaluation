"""Frozen existing GraspGen-X discriminator scores on fixed tabletop candidates.

No generator, downloads, fitting, filtering or physical outcome input.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def network_poses(tcp_poses,calibration,center):
    import numpy as np
    from bimanual_grasp.perception.graspgenx_bridge import validate_poses
    poses=validate_poses(tcp_poses)@np.linalg.inv(np.asarray(calibration,float))
    poses[:,:3,3]-=np.asarray(center)
    return validate_poses(poses)

def run(source,checkpoint,calibrations,out,smoke=False):
    source,checkpoint,calibrations,out=Path(source).resolve(),Path(checkpoint).resolve(),Path(calibrations).resolve(),Path(out).resolve()
    assets=checkpoint.parents[2]/'custom_gripper_assets'
    if not assets.is_dir():raise FileNotFoundError('Existing custom gripper assets required before model import')
    os.environ['GRASPGENX_CHECKPOINT_DIR']=str(checkpoint.parents[1])
    os.environ['GRASPGENX_GRIPPER_CFG_DIR']=str(assets)
    import numpy as np
    import torch
    import mujoco
    from omegaconf import OmegaConf
    from graspgenx.models.discriminator import GraspGenDiscriminator
    from graspgenx.utils.point_cloud import resample_point_cloud_fixed
    from bimanual_grasp.perception.graspgenx_bridge import calibrate_gripper,tcp_poses
    if out.exists():raise FileExistsError('Output must be new')
    cfg_path=checkpoint/'config.yaml';weights=checkpoint/'epoch_1056.pth'
    if not cfg_path.is_file() or not weights.is_file():raise FileNotFoundError('Existing local discriminator checkpoint required')
    cp=json.loads((source/'run_config.json').read_text())
    if cp['phase']!='FROZEN_TABLETOP_SENSING_CAMPAIGN' or cp['seeds']!=[1,2]:raise ValueError('Requires frozen development campaign')
    from run_pair_feasibility import SCENES
    if set(cp['scenes'])!=set(SCENES):raise ValueError('Only known development objects allowed')
    gm=json.loads(Path(cp['geometry']).read_text());mapping={r['scene']:r['scene_path'] for r in gm['scenes']}
    scenes=['scene_gso_box'] if smoke else cp['scenes']
    cal_manifest=json.loads((calibrations/'manifest.json').read_text())
    if cal_manifest['status']!='COMPLETE_CALIBRATION_EXPORT':raise ValueError('Calibration incomplete')
    cal_records={r['scene']:r for r in cal_manifest['records']}
    cfg=OmegaConf.load(cfg_path)
    if cfg.discriminator.object_backbone!='ptv3vanilla' or cfg.discriminator.gripper_backbone!='sweep_volume_v2':raise ValueError('Unexpected checkpoint architecture')
    code=Path(sys.modules[GraspGenDiscriminator.__module__].__file__).resolve();ptv3=code.parent/'ptv3/ptv3_vanilla.py'
    frozen={str(p):digest(p) for p in [cfg_path,weights,source/'run_config.json',Path(__file__).resolve(),code,ptv3]}
    for scene in scenes:
        for name in ('cloud','candidates'):
            p=source/f'dataset/{name}_{scene}.npz';frozen[str(p)]=digest(p)
        p=Path(mapping[scene]);frozen[str(p)]=digest(p)
        p=calibrations/f'calibration_{scene}.json'
        if digest(p)!=cal_records[scene]['calibration_sha256'] or digest(mapping[scene])!=cal_records[scene]['scene_sha256']:raise ValueError('Calibration/source mismatch')
        frozen[str(p)]=digest(p)
    out.mkdir(parents=True)
    protocol=dict(phase='SMOKE' if smoke else 'FROZEN_PRETRAINED_DISCRIMINATOR_FEATURES',command='python tools/score_tabletop_pretrained.py '+' '.join(sys.argv[1:]),
        source_campaign=str(source),inputs_sha256=frozen,scenes=scenes,seed=0,
        preprocessing='Upstream deterministic fixed3500-row resampling, subtract sampled point centroid, retain metres; upstream discriminator applies kappa internally. No outlier filter.',
        coordinate_conversion='T_world_network = T_world_tcp @ inverse(T_network_tcp), then subtract same sampled cloud center. Roundtrip asserted.',
        inference='Existing epoch1056 frozen PTv3vanilla discriminator. Both single poses scored in one object batch. Pair score=min(left,right), tie candidate ID; no training, no thresholds.',
        calibration='Existing approximate MuJoCo inner-pad sweep-volume calibration; not official gripper annotation. Left/right sweep/TCP equality verified.',
        checkpoint_scope='Object pretrained benchmark overlap is unknown; no unseen-object claim. No labels read by this exporter.',
        compatibility='v2: Use hash-bound calibration JSON from current simulation runtime; old neural MuJoCo never loads new XML. Explicit local checkpoint/assets paths prevent upstream downloads.',
        budget_seconds=900,no_test='Only known development scenes. No test object or seeds4001-4005.')
    (out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    if not torch.cuda.is_available():raise RuntimeError('Existing CUDA runtime required')
    model=GraspGenDiscriminator.from_config(cfg.discriminator)
    saved=torch.load(weights,map_location='cpu',weights_only=True);model.load_state_dict(saved['model'],strict=True);del saved
    model=model.cuda().eval()
    for param in model.parameters():param.requires_grad_(False)
    manifest=[];start=time.monotonic()
    for scene in scenes:
        if time.monotonic()-start>900:raise RuntimeError('Inference budget exhausted')
        torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        with np.load(source/f'dataset/cloud_{scene}.npz',allow_pickle=False) as z:points=z['points'].astype(np.float32)
        with np.load(source/f'dataset/candidates_{scene}.npz',allow_pickle=False) as z:
            meta=json.loads(str(z['meta']));pos=np.array(meta['obj_pos']);rot=np.array(meta['obj_rot']);poses=[]
            for side in ('left','right'):
                n=len(z[side+'_pos_obj']);p=np.tile(np.eye(4),(n,1,1));p[:,:3,3]=z[side+'_pos_obj']@rot.T+pos;p[:,:3,:3]=np.einsum('ij,njk->nik',rot,z[side+'_rot_obj']);poses.append(p)
        left=json.loads((calibrations/f'calibration_{scene}.json').read_text())
        (out/f'calibration_{scene}.json').write_text(json.dumps(left,indent=2),encoding='utf-8')
        pc=resample_point_cloud_fixed(torch.from_numpy(points).cuda(),int(cfg.data.num_points));center=pc.mean(0);c=center.cpu().numpy()
        combined=np.concatenate(poses);network=network_poses(combined,left['T_network_tcp'],c)
        restored=tcp_poses(network,left['T_network_tcp']);restored[:,:3,3]+=c
        if not np.allclose(restored,combined,atol=1e-6):raise ValueError('TCP/network frame roundtrip failed')
        sweep=np.concatenate([left['sweep_volume_params'][k] for k in ('extents_open','offset_open','extents_mid','offset_mid')])
        batch=dict(points=(pc-center)[None],grasps=torch.tensor(network,dtype=torch.float32,device='cuda')[None],
            sweep_volume_open_and_mid=torch.tensor(sweep,dtype=torch.float32,device='cuda')[None])
        with torch.inference_mode():outputs,_,_=model(batch)
        torch.cuda.synchronize();scores=outputs['grasp_confidence'].detach().cpu().numpy().reshape(-1);logits=outputs['logits'].detach().cpu().numpy().reshape(-1)
        embedding=outputs['object_embedding'].detach().cpu().numpy()
        if len(scores)!=2*n or not np.isfinite(scores).all() or not np.isfinite(embedding).all():raise ValueError('Invalid neural output')
        path=out/f'scores_{scene}.npz';np.savez_compressed(path,candidate_id=np.arange(n),left_confidence=scores[:n],right_confidence=scores[n:],
            pair_confidence=np.minimum(scores[:n],scores[n:]),left_logit=logits[:n],right_logit=logits[n:],object_embedding=embedding,sampled_center=c)
        manifest.append(dict(scene=scene,n_candidates=n,embedding_shape=list(embedding.shape),scores_sha256=digest(path),candidate_sha256=digest(source/f'dataset/candidates_{scene}.npz')))
        print(f'pretrained {scene}: {n} pairs, embedding{embedding.shape}, elapsed={time.monotonic()-start:.1f}s',flush=True)
    for p,h in frozen.items():
        if digest(p)!=h:raise ValueError('Frozen input changed: '+p)
    (out/'manifest.json').write_text(json.dumps(dict(status='COMPLETE_FROZEN_PRETRAINED_FEATURES',records=manifest,elapsed_s=time.monotonic()-start,torch=torch.__version__,gpu=torch.cuda.get_device_name(0)),indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--calibrations',required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event)
    existed=Path(a.out).exists()
    try:run(a.campaign,a.checkpoint,a.calibrations,a.out,a.smoke)
    except Exception as exc:
        if not existed and Path(a.out).exists():(Path(a.out)/'STOP.json').write_text(json.dumps(dict(complete=False,reason=f'{type(exc).__name__}: {exc}')),encoding='utf-8')
        raise
