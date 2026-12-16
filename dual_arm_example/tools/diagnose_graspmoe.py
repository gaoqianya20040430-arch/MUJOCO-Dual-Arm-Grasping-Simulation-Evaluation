"""Count first geometric rejection per branch, before NMS or single-grasp caps."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import mujoco
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bimanual_grasp.config import SCENE_DIR
from bimanual_grasp.perception.graspgenx_bridge import tcp_poses,calibrate_gripper
from bimanual_grasp.perception.grasp_sampler import evaluate_grasp,GripperGeometry,SamplerParams


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--responses',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
    for path in sorted(a.responses.glob('response_scene_gso_*.npz')):
        scene=path.stem.removeprefix('response_')
        model=mujoco.MjModel.from_xml_path(str(SCENE_DIR/f'{scene}.xml'))
        with np.load(path) as z:
            poses=tcp_poses(z['grasps'],calibrate_gripper(model)['T_network_tcp'])
            scores,tags=z['confidences'].copy(),z['branch_tags'].copy()
        with np.load(ROOT/f'results/scanned_objects/expanded/perception/cloud_{scene}.npz') as z:
            points,normals=z['points'].copy(),z['normals'].copy()
        tree=cKDTree(points)
        for branch in ('diff','obb'):
            mask=(tags==branch)&(scores>=.35);reasons={};passed=0
            for i in np.flatnonzero(mask):
                if evaluate_grasp(points,normals,tree,poses[i,:3,3].copy(),poses[i,:3,:3],
                                  GripperGeometry(),SamplerParams(),reasons) is not None:passed+=1
            assert sum(reasons.values())+passed==int(mask.sum())
            rows.append(dict(scene=scene,branch=branch,predictions=int((tags==branch).sum()),
                above_threshold=int(mask.sum()),geometry_passed_before_nms=passed,**reasons))
    pd.DataFrame(rows).fillna(0).to_csv(a.out/'first_rejection_counts.csv',index=False)
    (a.out/'first_rejection_counts.json').write_text(json.dumps(rows,indent=2))
    print(pd.DataFrame(rows).fillna(0).to_string(index=False))


if __name__=='__main__':main()
