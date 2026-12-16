"""Plot actual model base frames, calibrated TCPs and conditioning boxes.

These are conditioning volumes, not full physical gripper collision meshes.
"""
import argparse
import json
from itertools import product
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bimanual_grasp.perception.graspgenx_bridge import tcp_poses, convert_grasps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--scene', default='scene_gso_mug')
    ap.add_argument('--perception', type=Path, default=ROOT/'results/scanned_objects/expanded/perception')
    a = ap.parse_args()
    with np.load(a.run/f'response_{a.scene}.npz') as z:
        poses, scores = z['grasps'], z['confidences']
    with np.load(a.perception/f'cloud_{a.scene}.npz') as z:
        points, normals = z['points'], z['normals']
    calibration = json.loads((a.run/'gripper_calibration.json').read_text())
    tcp = tcp_poses(poses, calibration['T_network_tcp'])
    singles, stats = convert_grasps(poses, scores, calibration, points, normals)
    ids = np.argsort(-scores)[:3].tolist()
    accepted = stats['accepted_prediction_indices'][:3]
    fig = plt.figure(figsize=(13, 8))
    box = calibration['sweep_volume_params']
    corners = np.array(list(product((-1, 1), repeat=3)))
    local = corners*np.array(box['extents_open'])/2 + box['offset_open']
    sampled = points[::max(1, len(points)//4000)]
    for row, indices in enumerate((ids, accepted)):
        for col in range(3):
            ax = fig.add_subplot(2, 3, row*3+col+1, projection='3d')
            ax.scatter(*sampled.T, s=1, c=sampled[:, 2], cmap='viridis', alpha=.6)
            if col >= len(indices):
                ax.set_title('No accepted prediction' if row else 'No prediction')
            else:
                i = indices[col]; p = poses[i].copy()
                tip = tcp[i, :3, 3].copy()
                if row:
                    p[:3, 3] += singles[col].pos - tip
                    tip = singles[col].pos
                world = local@p[:3, :3].T+p[:3, 3]
                for u in range(8):
                    for v in range(u+1, 8):
                        if np.count_nonzero(corners[u] != corners[v]) == 1:
                            ax.plot(*world[[u,v]].T, c='orange', lw=1)
                origin = p[:3, 3]
                ax.plot(*np.array([origin, tip]).T, c='black', lw=1)
                ax.scatter(*tip, c='red', s=25)
                for k, color in enumerate(('red', 'green', 'blue')):
                    ax.quiver(*tip, *tcp[i, :3, k], length=.025, color=color)
                ax.set_title(f'{"Raw" if row == 0 else "Filtered"} #{i}, confidence={scores[i]:.3f}')
            center = (points.min(0)+points.max(0))/2
            radius = max(np.ptp(points, axis=0).max()/2+.03, .07)
            ax.set_xlim(center[0]-radius, center[0]+radius)
            ax.set_ylim(center[1]-radius, center[1]+radius)
            ax.set_zlim(max(0, center[2]-radius), center[2]+radius)
            ax.set_box_aspect((1,1,1)); ax.view_init(elev=25, azim=-60)
            ax.set_xlabel('world X [m]'); ax.set_ylabel('world Y [m]'); ax.set_zlabel('world Z [m]')
    fig.suptitle('GraspGen-X: orange = open conditioning box; red dot = project TCP; axes = TCP XYZ')
    fig.tight_layout()
    fig.savefig(a.run/'prediction_inspection.png', dpi=150)
    plt.close(fig)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
