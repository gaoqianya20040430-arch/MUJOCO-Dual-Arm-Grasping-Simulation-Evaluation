"""Kinematic two-gripper pad screening, independent of outcomes/object labels.

Uses only the real enabled box collision pads in the MuJoCo grippers. Open
straight approach is checked continuously for translation with fixed rotation;
closing is a finite grid of independent left/right FK states. No arm IK or
dynamic actuator tracking is predicted, so execution guards remain necessary.
"""
from __future__ import annotations
import numpy as np
import mujoco


def _sat_axes(ra, rb):
    cross = np.cross(ra.T[:, None, :], rb.T[None, :, :]).reshape(-1, 3)
    axes = np.concatenate((ra.T, rb.T, cross))
    norms = np.linalg.norm(axes, axis=1)
    return axes[norms > 1e-10] / norms[norms > 1e-10, None]


def swept_boxes(a, b, va=None, vb=None, margin=0.):
    """SAT overlap sometime in t=[0,1], for fixed-orientation translating OBBs.

    box=(center, rotation columns, half extents). Margin is a conservative
    extra separation along each SAT axis, not an exact Euclidean distance.
    """
    ca, ra, ha = a
    cb, rb, hb = b
    axes = _sat_axes(ra, rb)
    radius = np.abs(axes @ ra) @ ha + np.abs(axes @ rb) @ hb + margin
    d = axes @ (cb-ca)
    v = axes @ ((np.zeros(3) if vb is None else vb)-(np.zeros(3) if va is None else va))
    moving = np.abs(v) > 1e-12
    if np.any(np.abs(d[~moving]) > radius[~moving]):
        return False
    if not moving.any():
        return True
    t1, t2 = (-radius[moving]-d[moving])/v[moving], (radius[moving]-d[moving])/v[moving]
    return max(0., np.minimum(t1, t2).max()) <= min(1., np.maximum(t1, t2).min())


class PadPairScreen:
    def __init__(self, model, pregrasp_offset=.10, margin=.001, closing_samples=9, closing_policy='full'):
        if margin < 0 or closing_samples < 2:
            raise ValueError('margin must be nonnegative and closing_samples >= 2')
        self.offset, self.margin = pregrasp_offset, margin
        if closing_policy not in ('full', 'estimated_width'):
            raise ValueError('Unknown closing policy')
        self.closing_policy = closing_policy
        self.angles = np.linspace(0., .8, closing_samples)
        self.templates = {}
        self.gaps = {}
        self.cache = {}
        self.records = []
        for side in ('left', 'right'):
            data = mujoco.MjData(model)
            suffix = '_ur5'+side
            site = model.site('ur_grip_site_'+side).id
            gids = [model.geom(s+'_fingertip_visual'+suffix).id for s in ('left', 'right')]
            for gi in gids:
                if model.geom_type[gi] != mujoco.mjtGeom.mjGEOM_BOX or not (model.geom_contype[gi] or model.geom_conaffinity[gi]):
                    raise ValueError('Expected enabled box pad collision geometry')
            states = []
            for theta in self.angles:
                for finger in ('left', 'right'):
                    for stem, angle in [('outer_knuckle', theta), ('inner_knuckle', theta), ('inner_finger', -theta/1.1)]:
                        joint = model.joint(finger+'_'+stem+'_joint'+suffix)
                        data.qpos[joint.qposadr[0]] = angle
                mujoco.mj_forward(model, data)
                rt = data.site_xmat[site].reshape(3, 3)
                states.append([((data.geom_xpos[g]-data.site_xpos[site]) @ rt,
                                 rt.T @ data.geom_xmat[g].reshape(3, 3), model.geom_size[g].copy()) for g in gids])
            self.templates[side] = states
            self.gaps[side] = [abs(s[0][0][1]-s[1][0][1]) -
                sum(np.abs(box[1][1])@box[2] for box in s) for s in states]

    def _world(self, grasp, side):
        key = (side, np.asarray(grasp.pos, dtype=np.float64).tobytes(),
               np.asarray(grasp.rot, dtype=np.float64).tobytes(), float(grasp.width))
        if key not in self.cache:
            states = self.templates[side]
            if self.closing_policy == 'estimated_width':
                if not np.isfinite(grasp.width):
                    raise ValueError('Estimated-width closure requires finite sensed opening')
                # Sampler width includes 3 mm margin per side. Undo that
                # margin, then include one sampled state past estimated contact.
                contact_gap = max(.004, float(grasp.width)-.006)
                below = np.flatnonzero(np.asarray(self.gaps[side]) <= contact_gap)
                if len(below):
                    states = states[:int(below[0])+1]
            self.cache[key] = [[(grasp.pos+grasp.rot@c, grasp.rot@r, h) for c, r, h in state]
                               for state in states]
        return self.cache[key]

    def check(self, left, right):
        l, r = self._world(left, 'left'), self._world(right, 'right')
        dl, dr = self.offset*left.rot[:, 2], self.offset*right.rot[:, 2]
        for a in l[0]:
            for b in r[0]:
                if swept_boxes((a[0]-dl, a[1], a[2]), (b[0]-dr, b[1], b[2]), dl, dr, self.margin):
                    return dict(accepted=False, stage='open_approach')
        # Independent motor progress; full mode includes impossible states
        # beyond object-stopped closure, estimated_width truncates using sensing.
        for i, ls in enumerate(l):
            for j, rs in enumerate(r):
                for a in ls:
                    for b in rs:
                        if swept_boxes(a, b, margin=self.margin):
                            return dict(accepted=False, stage='closing_grid', left_theta=float(self.angles[i]),
                                        right_theta=float(self.angles[j]))
        return dict(accepted=True, stage='clear_on_checked_geometry')

    def __call__(self, left, right):
        result = self.check(left, right)
        self.records.append(result)
        return result['accepted']

    def description(self):
        return dict(geometry='Four enabled MuJoCo fingertip box collision pads only', margin_m=self.margin,
                    approach='continuous fixed-orientation straight synchronous translation',
                    closing_policy=self.closing_policy,
                    closing='independent FK grid; estimated_width stops one grid state past sensed contact, full checks 0..0.8 rad',
                    sensed_width_margin_removed_m=.006,
                    closing_joint_angles_rad=self.angles.tolist(),
                    limitations='No arms, visual-only palms, object, early routing, actuator tracking, or continuous rotational sweep; sensed closure is an estimate')
