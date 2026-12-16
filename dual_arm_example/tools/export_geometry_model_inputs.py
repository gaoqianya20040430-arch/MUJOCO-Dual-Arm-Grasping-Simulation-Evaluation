"""Export sensed XYZ/RGB/normals for pretrained point encoders or grasp networks.

No model is downloaded or invoked. Colors are nearest fused RGB-D sample colors;
world coordinates are retained in metres with MuJoCo's +Z up convention.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bimanual_grasp.perception.camera import RGBDView
from bimanual_grasp.perception.pointcloud import fuse_views


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--perception',required=True)
    ap.add_argument('--out',required=True)
    a=ap.parse_args();source=Path(a.perception);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    voxel=json.loads((source/'perception_summary.json').read_text())['params']['voxel']
    exports=[]
    for cloud in sorted(source.glob('cloud_scene_gso_*.npz')):
        scene=cloud.stem.removeprefix('cloud_')
        with np.load(cloud) as z:
            points,normals=z['points'],z['normals']
        with np.load(source/f'observations_{scene}.npz') as z:
            views=[RGBDView(str(name),z['rgb'][i],z['depth'][i],np.zeros(z['depth'][i].shape,dtype=int),
                            z['K'][i],z['T_wc'][i]) for i,name in enumerate(z['view_names'])]
            masks=z['object_masks']
        fused,colors,_=fuse_views(views,masks,voxel=voxel)
        color=np.clip(np.rint(colors[cKDTree(fused).query(points)[1]]*255),0,255).astype(np.uint8)
        np.savez_compressed(out/f'{scene}.npz',coord=points.astype(np.float32),color=color,
                            normal=normals.astype(np.float32),frame=np.array('mujoco_world_z_up'),
                            units=np.array('metres'))
        assert points.shape==normals.shape==color.shape
        exports.append(dict(scene=scene,points=len(points),file=f'{scene}.npz'))
    (out/'manifest.json').write_text(json.dumps(dict(exports=exports,
        inference_performed=False,source='Five-view RGB-D with simulator-provided object masks',
        pose_convention='World XYZ in metres; +Z up. External grasp frames require explicit TCP calibration.'),indent=2))
    print(json.dumps(exports,indent=2))


if __name__=='__main__':
    main()
