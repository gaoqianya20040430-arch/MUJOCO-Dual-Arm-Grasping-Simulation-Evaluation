"""Behavioral checks for the Ruckig limits and collision allow-list."""
from pathlib import Path
from types import SimpleNamespace
import sys

import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bimanual_grasp.config import PlanningConfig
from bimanual_grasp.planning import PointToPointPlanner, Waypoint, ObjectLiftPlan
from bimanual_grasp.planning import min_jerk, MINJERK_APEAK, MINJERK_VPEAK
from bimanual_grasp.ruckig_profile import RuckigProgress
from bimanual_grasp.collision import RobotCollisionMonitor, RobotCollision, FreezeFreeJoints


def test_off_cli_override_stays_a_string():
    from bimanual_grasp.runner import build_arg_parser, config_from_args
    args=build_arg_parser().parse_args(['--set','planning.collision_mode=off'])
    assert config_from_args(args).planning.collision_mode=='off'


def test_ruckig_bounds():
    for v,a,j in ((.5,1.,2.),(2.,.8,3.),(1.3,2.1,.7)):
        profile = RuckigProgress(v,a,j)
        ts = np.linspace(0,profile.duration,10001)
        p,vel,acc = np.array([profile.sample(t) for t in ts]).T
        assert np.all(np.diff(p)>=-1e-9)
        assert max(abs(vel))<=v+1e-8
        assert max(abs(acc))<=a+1e-8
        assert max(abs(np.diff(acc)/np.diff(ts)))<=j+1e-6
        assert profile.sample(-1)==(0.,0.,0.)
        assert profile.sample(profile.duration+1)==(1.,0.,0.)


def test_synchronised_cartesian_limits():
    cfg=PlanningConfig(profile='ruckig')
    l0=Waypoint(np.array([-.3,0.,.3]),np.eye(3))
    r0=Waypoint(np.array([.3,0.,.3]),np.eye(3))
    l1=Waypoint(np.array([-.3,.05,.3]),np.eye(3))
    r1=Waypoint(np.array([.3,.4,.3]),np.eye(3))
    lp,rp=PointToPointPlanner(cfg).plan_dual(l0,l1,r0,r1,avoid=False)
    assert lp.duration==rp.duration
    for path,p0,p1 in ((lp,l0.pos,l1.pos),(rp,r0.pos,r1.pos)):
        assert np.allclose(path.sample(path.duration)[0],p1)
        segment=path.segments[0]
        scale=segment.progress.duration/segment.duration
        values=np.array([segment.progress.sample(t*scale) for t in np.linspace(0,path.duration,2001)])
        distance=np.linalg.norm(p1-p0)
        assert values[:,1].max()*scale*distance<=cfg.max_lin_vel+1e-8
        assert abs(values[:,2]).max()*scale**2*distance<=cfg.max_lin_acc+1e-8
    lift=ObjectLiftPlan(np.zeros(3),np.eye(3),.3,cfg)
    assert np.allclose(lift.sample(lift.duration)[0],[0,0,.3])


def test_default_lift_preserves_legacy_pose_samples():
    cfg=PlanningConfig()
    p=np.array([.004,.601,.072]);R=np.eye(3);height=.3
    lift=ObjectLiftPlan(p,R,height,cfg)
    duration=max(cfg.min_segment_time,MINJERK_VPEAK*height/(cfg.max_lin_vel*cfg.lift_speed_scale),
                 np.sqrt(MINJERK_APEAK*height/(cfg.max_lin_acc*cfg.lift_speed_scale)))
    assert lift.duration==duration
    for t in np.linspace(0,duration,31):
        actual,rotation=lift.sample(t)
        expected=p+np.array([0.,0.,float(min_jerk(t/duration))*height])
        assert np.array_equal(actual,expected)
        assert rotation is R


def make_monitor(mode='audit'):
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="left"><joint type="slide" axis="1 0 0"/>
        <geom name="ltip" type="sphere" size=".04"/>
        <geom name="lshaft" type="sphere" pos="0 0 .2" size=".04"/></body>
      <body name="right" pos=".3 0 0"><joint type="slide" axis="1 0 0"/>
        <geom name="rtip" type="sphere" size=".04"/></body>
      <body name="object" pos="0 .5 0"><freejoint/>
        <geom name="obj" type="sphere" size=".03"/></body>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model)
    left=SimpleNamespace(base_body_id=1,fingertip_ids=np.array([0]),qpos_adr=np.array([0]),dof_adr=np.array([0]))
    right=SimpleNamespace(base_body_id=2,fingertip_ids=np.array([2]),qpos_adr=np.array([1]),dof_adr=np.array([1]))
    ctx=SimpleNamespace(model=model,data=data,left=left,right=right,chains=[left,right],
                        cfg=SimpleNamespace(planning=PlanningConfig(collision_mode=mode)))
    return RobotCollisionMonitor(ctx,SimpleNamespace(geom_ids=np.array([3])))


def test_robot_collision_and_contact_policy():
    monitor=make_monitor()
    m,d=monitor.ctx.model,monitor.ctx.data
    d.qpos[0]=.3
    mujoco.mj_forward(m,d)
    monitor.check(d,True)
    assert monitor.actual_samples==1 and 'ltip|rtip' in monitor.first_pair
    monitor.reset()
    d.qpos[0]=0
    d.qpos[2:5]=[0,0,0]
    mujoco.mj_forward(m,d)
    monitor.check(d,True)
    assert monitor.actual_samples==0  # fingertip/object grasp contact
    monitor.check(d,False)
    assert monitor.actual_samples==1  # forbidden during pregrasp
    monitor.reset()
    d.qpos[2:5]=[0,0,.2]
    mujoco.mj_forward(m,d)
    monitor.check(d,True)
    assert monitor.actual_samples==1 and 'lshaft' in monitor.first_pair


def test_command_rejected_before_live_state_changes():
    monitor=make_monitor('reject')
    live=monitor.ctx.data.qpos.copy()
    command=live.copy();command[0]=.3
    try:
        monitor.check_command(command,True)
    except RobotCollision:
        pass
    else:
        raise AssertionError('inter-arm collision was not rejected')
    assert np.array_equal(monitor.ctx.data.qpos,live)


def test_audit_does_not_modify_live_solver_state():
    monitor=make_monitor()
    data=monitor.ctx.data
    fields=('qpos','qvel','qacc','qacc_warmstart','efc_force','ctrl')
    snapshot={key:getattr(data,key).copy() for key in fields}
    monitor.check_actual(True)
    for key,value in snapshot.items():
        assert np.array_equal(value,getattr(data,key)),key


def test_ik_cannot_move_the_free_object():
    monitor=make_monitor()
    constraint=FreezeFreeJoints(monitor.ctx).compute_qp_inequalities(None,.01)
    allowed=np.zeros(monitor.ctx.model.nv);allowed[0]=.01
    assert np.all(constraint.G@allowed<=constraint.h)
    fictitious=allowed.copy();fictitious[2]=.01
    assert not np.all(constraint.G@fictitious<=constraint.h)


if __name__=='__main__':
    for name,f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('PASS',name)
