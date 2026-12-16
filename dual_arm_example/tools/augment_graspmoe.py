"""Add actual upstream scored OBB predictions to saved diffusion responses.

The saved diffusion poses/scores remain byte-identical. GraspMoE's newly sampled
diffusion branch is discarded, isolating the added OBB branch in later comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import mujoco

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bimanual_grasp.config import SCENE_DIR
from bimanual_grasp.perception.graspgenx_bridge import LocalGraspGenX, calibrate_gripper, validate_poses


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    base=ROOT/'results/scanned_objects'
    ap.add_argument('--base-responses',type=Path,default=base/'graspgenx_expanded_raw')
    ap.add_argument('--out',type=Path,default=base/'graspmoe_responses')
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--obb-density',choices=['sparse','dense','dense-topandside'],default='sparse')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.glob('response_*.npz')):ap.error('Choose a fresh output directory')
    local=LocalGraspGenX(ROOT.parent/'.graspgenx-runtime/checkpoints/release',
                       ROOT.parent/'.graspgenx-runtime/custom_gripper_assets',a.seed)
    records=[]
    for src in sorted(a.base_responses.glob('response_scene_gso_*.npz')):
        scene=src.stem.removeprefix('response_')
        with np.load(a.base_responses/f'input_{scene}.npz') as z:points=z['point_cloud'].copy()
        with np.load(src) as z:
            old={k:z[k].copy() for k in z.files}
        assert all(tag=='diff' for tag in old['branch_tags'].tolist())
        digest=hashlib.sha256(np.ascontiguousarray(points,dtype=np.float32).tobytes()).hexdigest()
        assert str(old['point_cloud_sha256'])==digest
        model=mujoco.MjModel.from_xml_path(str(SCENE_DIR/f'{scene}.xml'))
        response,metadata=local.infer(points,calibrate_gripper(model),100,planner='graspmoe',obb_density=a.obb_density)
        keep=np.asarray(response['branch_tags'])=='obb'
        poses=np.concatenate([old['grasps'],response['grasps'][keep]])
        scores=np.concatenate([old['confidences'],response['confidences'][keep]])
        tags=np.array(['diff']*len(old['grasps'])+['obb']*int(keep.sum()))
        validate_poses(poses)
        assert np.array_equal(poses[:len(old['grasps'])],old['grasps'])
        assert np.array_equal(scores[:len(old['confidences'])],old['confidences'])
        metadata.update(augmentation='saved_diffusion_plus_upstream_scored_obb',
            base_response_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            newly_sampled_diffusion_discarded=int((~keep).sum()),base_metadata=json.loads(str(old['metadata'])))
        np.savez_compressed(a.out/src.name,grasps=poses,confidences=scores,branch_tags=tags,
            point_cloud_sha256=old['point_cloud_sha256'],metadata=np.array(json.dumps(metadata)),
            timing=np.array(json.dumps(response['timing'])))
        record=dict(scene=scene,density=a.obb_density,saved_diffusion=len(old['grasps']),added_obb=int(keep.sum()),
                    raw_obb_above_035=int((response['confidences'][keep]>=.35).sum()),
                    base_diffusion_unchanged=True,timing=response['timing'])
        records.append(record);print(json.dumps(record),flush=True)
        (a.out/'manifest.json').write_text(json.dumps(dict(seed=a.seed,scenes=records),indent=2))


if __name__=='__main__':main()
