"""Optional, outcome-free bimanual kinematic preview; no live simulation mutation.

This is a local IK trajectory heuristic, not a feasibility certificate. The
object/finger states are frozen: actuator tracking, closure and lift dynamics
are deliberately outside this preview. Existing execution guards remain active.
"""
from __future__ import annotations

import math
import time

import mink
import mujoco
import numpy as np

from ..collision import RobotCollisionMonitor
from ..geometry import to_mink_se3, rotation_angle
from ..planning import PointToPointPlanner, Waypoint
from .pair_collision import PadPairScreen
from .grasp_sampler import SingleGrasp


def ranking_key(row, policy):
    """No trial labels or object identity may be used to determine ordering."""
    i = int(row['candidate_id'])
    residual = float(row['reach_normalized'])
    if not np.isfinite(residual):
        residual = 1e12
    if policy == 'original':
        return (i,)
    if policy == 'pads':
        return (not bool(row['pad_accept']), i)
    if policy == 'reach':
        return (not bool(row['reach_accept']), residual, i)
    if policy == 'combined':
        failed = sum(not bool(row[k]) for k in ('pad_accept','reach_accept','path_clear'))
        return (failed != 0, failed, residual, i)
    raise ValueError(f'Unknown policy {policy}')


def priority_ranking_key(row, policy):
    """V2 development proposal: preserve upstream grasp quality within each gate.

    Added after the v1 development result; does not change any v1 ranking key.
    """
    i = int(row['candidate_id'])
    if policy == 'original': return (i,)
    if policy == 'pads': return (not bool(row['pad_accept']), i)
    if policy == 'reach_gate': return (not bool(row['reach_accept']), i)
    if policy == 'combined_gate':
        return (not all(bool(row[k]) for k in ('pad_accept','reach_accept','path_clear')), i)
    raise ValueError(f'Unknown priority policy {policy}')


class PairFeasibilityPreview:
    def __init__(self, ctx, obj, aabb):
        self.ctx, self.obj = ctx, obj
        self.planner = PointToPointPlanner(ctx.cfg.planning, *aabb)
        self.pads = PadPairScreen(ctx.model, pregrasp_offset=ctx.cfg.stage.pregrasp_offset,
                                  margin=.001, closing_policy='estimated_width')
        self.monitor = RobotCollisionMonitor(ctx, obj)
        self.robot_qpos = np.concatenate([c.qpos_adr for c in ctx.chains])

    def check(self, candidate):
        ctx, model, sc, cc = self.ctx, self.ctx.model, self.ctx.cfg.stage, self.ctx.cfg.control
        started = time.perf_counter()
        def single(side):
            return SingleGrasp(getattr(candidate, side+'_pos_w'), getattr(candidate, side+'_rot_w'),
                               getattr(candidate, 'width_'+side[0]), .8, 0, 0, 0., -1, -1)
        pad = self.pads.check(single('left'), single('right'))
        q = ctx.data.qpos.copy()
        configuration = mink.Configuration(model, q=q)
        data = mujoco.MjData(model)
        tasks = [mink.FrameTask(frame_name=arm.site_name, frame_type='site',
                 position_cost=cc.ee_position_cost, orientation_cost=cc.ee_orientation_cost,
                 lm_damping=1.) for arm in (ctx.left, ctx.right)]
        posture = mink.PostureTask(model, cost=cc.posture_cost)
        posture.set_target(model.qpos0)
        all_tasks = tasks+[posture]
        targets = []
        for side in ('left','right'):
            r = getattr(candidate, side+'_rot_w')
            p = getattr(candidate, side+'_pos_w')
            targets.append((Waypoint(p-sc.pregrasp_offset*r[:,2],r,'pre'), Waypoint(p,r,'grasp')))
        collision_samples, first_pair, max_penetration, steps = 0, '', 0., 0
        reach_pos, reach_rot, separations = [], [], []
        error = ''
        def sync():
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
        sync()
        try:
            for stage in (0,1):
                if stage == 0:
                    sl, sr = [Waypoint(*arm.site_pose(data)) for arm in (ctx.left,ctx.right)]
                    gl, gr = targets[0][0], targets[1][0]
                    lp,rp = self.planner.plan_dual(sl,gl,sr,gr)
                else:
                    sl,gl = targets[0]
                    sr,gr = targets[1]
                    lp,rp = self.planner.plan_straight_dual(sl,gl,sr,gr,ctx.cfg.planning.approach_speed_scale)
                separations.append(self.planner.min_separation(lp,rp))
                duration = max(lp.duration,rp.duration)+ctx.cfg.planning.settle_time
                for k in range(max(1, math.ceil(duration/ctx.dt))):
                    for task,path in zip(tasks,(lp,rp)):
                        task.set_target(to_mink_se3(*path.sample(k*ctx.dt)))
                    velocity = mink.solve_ik(configuration,all_tasks,ctx.dt,cc.solver,cc.ik_damping,limits=ctx.limits)
                    configuration.integrate_inplace(velocity,ctx.dt)
                    # Only the commanded arm/base joints may move. Never let the
                    # preview move the object or close fingers to satisfy the QP.
                    q[self.robot_qpos] = configuration.q[self.robot_qpos]
                    configuration.update(q)
                    sync()
                    forbidden = [c for c in data.contact if c.dist < -ctx.cfg.planning.collision_tolerance
                                 and self.monitor.forbidden(*c.geom, allow_object_contact=stage==1)]
                    if forbidden:
                        collision_samples += 1
                        worst = min(forbidden,key=lambda c:c.dist)
                        max_penetration = max(max_penetration,-float(worst.dist))
                        if not first_pair:
                            first_pair = '|'.join(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or f'geom{g}' for g in worst.geom)
                    steps += 1
                for arm,goal in ((ctx.left,gl),(ctx.right,gr)):
                    p,r = arm.site_pose(data)
                    reach_pos.append(float(np.linalg.norm(p-goal.pos)))
                    reach_rot.append(float(np.degrees(rotation_angle(r,goal.rot))))
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        pos = max(reach_pos,default=float('inf')) if not error else float('inf')
        rot = max(reach_rot,default=float('inf')) if not error else float('inf')
        normalized = max(pos/sc.reach_pos_tol,rot/sc.reach_rot_tol_deg)
        path_clear = not error and collision_samples==0 and min(separations,default=0)>=ctx.cfg.planning.min_arm_separation
        return dict(pad_accept=bool(pad['accepted']), pad_stage=pad['stage'],
                    reach_accept=bool(not error and normalized<=1), path_clear=bool(path_clear),
                    reach_pos_m=pos, reach_rot_deg=rot, reach_normalized=normalized,
                    preview_collision_samples=collision_samples, preview_first_pair=first_pair,
                    preview_max_penetration_m=max_penetration, preview_steps=steps,
                    preview_error=error, preview_wall_s=time.perf_counter()-started)
