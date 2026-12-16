"""Collision auditing/command rejection using all enabled MuJoCo robot collision geoms.

Uses MuJoCo's collision masks and exclusion rules; does not invent collision meshes
for visual-only parts. Checks are discrete, not swept-volume certification.
"""
from __future__ import annotations

import mujoco
import numpy as np
import mink
from mink.limits.limit import Constraint

from .scene import _is_descendant


class RobotCollision(RuntimeError):
    pass


class FreezeFreeJoints(mink.Limit):
    """Never let IK move a free object to satisfy robot collision inequalities.

    Gripper hinge velocities remain available to ConfigurationLimit, which may
    need to recover transient out-of-range finger states under actuator control.
    """
    def __init__(self, ctx):
        frozen = [i for j in range(ctx.model.njnt) if ctx.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                  for i in range(ctx.model.jnt_dofadr[j],ctx.model.jnt_dofadr[j]+6)]
        projection = np.eye(ctx.model.nv)[frozen]
        self.G = np.vstack([projection,-projection])
        self.h = np.zeros(2*len(frozen))

    def compute_qp_inequalities(self, configuration, dt):
        return Constraint(self.G,self.h)


class RobotCollisionMonitor:
    def __init__(self, ctx, obj):
        self.ctx, self.obj = ctx, obj
        self.scratch = mujoco.MjData(ctx.model)
        self.robot = set()
        self.tip_side = {}
        for side, arm in enumerate((ctx.left, ctx.right)):
            bodies = {b for b in range(ctx.model.nbody) if _is_descendant(ctx.model, b, arm.base_body_id)}
            self.robot.update(g for g in range(ctx.model.ngeom)
                              if ctx.model.geom_bodyid[g] in bodies)
            self.tip_side.update({int(g):side for g in arm.fingertip_ids})
        self.object_geoms = set(map(int, obj.geom_ids))
        self.robot_qpos = np.concatenate([c.qpos_adr for c in ctx.chains])
        self.reset()

    def reset(self):
        self.actual_samples = self.predicted_samples = 0
        self.max_penetration = 0.0
        self.first_pair = ''
        self.pairs = set()

    def forbidden(self, a, b, allow_object_contact):
        a, b = int(a), int(b)
        if a not in self.robot and b not in self.robot:
            return False  # object-ground and static environment contacts are expected
        if a in self.tip_side and b in self.tip_side and self.tip_side[a] == self.tip_side[b]:
            return False  # fingers of the same gripper may close against each other
        if allow_object_contact and ((a in self.tip_side and b in self.object_geoms)
                                     or (b in self.tip_side and a in self.object_geoms)):
            return False
        return True

    def check(self, data, allow_object_contact=False, predicted=False):
        worst = None
        for c in data.contact:
            a, b = map(int, c.geom)
            if c.dist >= -self.ctx.cfg.planning.collision_tolerance or not self.forbidden(a,b,allow_object_contact):
                continue
            if worst is None or c.dist < worst[0]:
                worst = (float(c.dist),a,b)
        if worst is None:
            return
        dist, a, b = worst
        self.predicted_samples += int(predicted)
        self.actual_samples += int(not predicted)
        self.max_penetration = max(self.max_penetration, -dist)
        model = self.ctx.model
        names = [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g) or f'geom{g}' for g in (a,b)]
        pair = '|'.join(names)
        self.pairs.add(pair)
        self.first_pair = self.first_pair or pair
        if self.ctx.cfg.planning.collision_mode == 'reject':
            raise RobotCollision(('command_collision:' if predicted else 'execution_collision:')+pair)

    def check_command(self, qpos, allow_object_contact):
        # Only robot joint commands will be executed; retain live object and finger states.
        self.scratch.qpos[:] = self.ctx.data.qpos
        self.scratch.qpos[self.robot_qpos] = qpos[self.robot_qpos]
        mujoco.mj_forward(self.ctx.model, self.scratch)
        self.check(self.scratch,allow_object_contact,predicted=True)

    def check_actual(self, allow_object_contact):
        # Never run mj_forward on live data for auditing: it can alter solver state.
        self.scratch.qpos[:] = self.ctx.data.qpos
        mujoco.mj_forward(self.ctx.model, self.scratch)
        self.check(self.scratch,allow_object_contact,predicted=False)

    def metrics(self):
        return dict(collision_samples=self.actual_samples, predicted_collision_samples=self.predicted_samples,
                    max_collision_penetration=self.max_penetration, collision_pair=self.first_pair,
                    collision_pairs=';'.join(sorted(self.pairs)))

    def avoidance_limits(self):
        model = self.ctx.model
        active = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
        excluded = {int(s) for s in model.exclude_signature}
        pairs = []
        for i,a in enumerate(active):
            for b in active[i+1:]:
                if not self.forbidden(a,b,True):
                    continue
                ba,bb = sorted((int(model.geom_bodyid[a]),int(model.geom_bodyid[b])))
                if (ba<<16)+bb in excluded:
                    continue
                pairs.append(([a],[b]))
        pc = self.ctx.cfg.planning
        return [FreezeFreeJoints(self.ctx),
                mink.CollisionAvoidanceLimit(model,pairs,gain=.5,
                    minimum_distance_from_collisions=pc.collision_margin,
                    collision_detection_distance=pc.collision_detection_distance)]
