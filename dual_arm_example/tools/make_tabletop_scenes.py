"""New tabletop scenes and geometry qualification; originals are strictly read-only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_pair_feasibility import SCENES, POOL, CONFIG, digest
from bimanual_grasp.config import PROJECT_ROOT, SCENE_DIR, load_config
from bimanual_grasp.sim import SimContext
from bimanual_grasp.scene import discover_freejoint_object
from bimanual_grasp.collision import RobotCollisionMonitor

ASSETS=PROJECT_ROOT/'assets/dual_arm_and_single_arm'
TABLE_HEIGHT=.20
TABLE_SIZE=(.80,.70)
TABLE_CENTER=(0.,.65)
TOP_THICKNESS=.04


def robot_table_clearance(ctx,obj,data,table_ids):
    monitor=RobotCollisionMonitor(ctx,obj)
    active=[g for g in monitor.robot if ctx.model.geom_contype[g] or ctx.model.geom_conaffinity[g]]
    return min(float(mujoco.mj_geomDistance(ctx.model,data,int(g),int(t),1.,None))
               for g in active for t in table_ids)


def collision_vertices(model,data,ids):
    points=[]
    for g in ids:
        k=int(model.geom_dataid[g])
        if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH or k<0:
            raise ValueError('GSO qualification expects the original mesh collision parts')
        v=model.mesh_vert[model.mesh_vertadr[k]:model.mesh_vertadr[k]+model.mesh_vertnum[k]]
        points.append(v@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g])
    return np.vstack(points)


def qualify(scene,cfg):
    ctx=SimContext(scene,cfg);m=ctx.model;obj=discover_freejoint_object(m)
    table_ids=np.array([g for g in range(m.ngeom) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or '').startswith('work_table_')])
    scratch=mujoco.MjData(m);mujoco.mj_forward(m,scratch)
    initial=robot_table_clearance(ctx,obj,scratch,table_ids)
    # Exact evaluator settling, with no additional forward/measurement on live
    # data before settling. All initial geometry queries used scratch data.
    ctx.settle(cfg.stage.settle_steps)
    final=robot_table_clearance(ctx,obj,ctx.data,table_ids)
    v=collision_vertices(m,ctx.data,obj.collision_geom_ids)
    lo,hi=v.min(0),v.max(0)
    support=[]
    for contact in ctx.data.contact:
        a,b=map(int,contact.geom)
        if ((a in table_ids and b in obj.collision_geom_ids) or (b in table_ids and a in obj.collision_geom_ids)):
            support.append(float(contact.dist))
    # qvel is translational then rotational for a MuJoCo freejoint.
    j=next(j for j in range(m.njnt) if m.jnt_bodyid[j]==obj.body_id and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE)
    velocity=ctx.data.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j]+6]
    footprint_margin=min(lo[0]-(TABLE_CENTER[0]-TABLE_SIZE[0]/2),TABLE_CENTER[0]+TABLE_SIZE[0]/2-hi[0],
                         lo[1]-(TABLE_CENTER[1]-TABLE_SIZE[1]/2),TABLE_CENTER[1]+TABLE_SIZE[1]/2-hi[1])
    checks=dict(initial_robot_table_clearance=initial>=.002,
                settled_robot_table_clearance=final>=.002,
                object_on_table=bool(support) and abs(float(lo[2])-TABLE_HEIGHT)<=.003,
                footprint_inside_table=footprint_margin>=.005,
                settled_linear_speed=float(np.linalg.norm(velocity[:3]))<=.01,
                settled_angular_speed=float(np.linalg.norm(velocity[3:]))<=.05)
    checks={key:bool(value) for key,value in checks.items()}
    return dict(passed=all(checks.values()),checks=checks,initial_clearance_m=initial,settled_clearance_m=final,
        collision_bbox_min=lo.tolist(),collision_bbox_max=hi.tolist(),footprint_margin_m=float(footprint_margin),
        support_contact_count=len(support),support_min_distance_m=min(support) if support else None,
        settled_velocity=velocity.tolist(),object_body=obj.body_name,object_position=ctx.data.xpos[obj.body_id].tolist(),
        object_rotation=ctx.data.xmat[obj.body_id].reshape(3,3).tolist(),mass_kg=float(m.body_mass[obj.body_id]),nv=m.nv)


def build(out,scenes=SCENES):
    out=Path(out).resolve()
    if out.exists():raise FileExistsError(f'Output must be new: {out}')
    if not set(scenes)<=set(SCENES):raise ValueError('Only known development scenes are permitted')
    cfg=load_config(CONFIG)
    source_files=[CONFIG,ASSETS/'quad_dual.xml',ASSETS/'world_pure.xml',ASSETS/'dual_ur5.xml']
    for s in scenes:source_files.extend([SCENE_DIR/f'{s}.xml',ASSETS/'objects/scanned'/s.removeprefix('scene_')/'object.xml',POOL/f'candidates_{s}.npz'])
    hashes={str(p):digest(p) for p in source_files}
    out.mkdir(parents=True)
    protocol=dict(phase='TABLETOP_GEOMETRY_QUALIFICATION',command='python tools/make_tabletop_scenes.py '+' '.join(sys.argv[1:]),
        tabletop_height_m=TABLE_HEIGHT,table_size_m=list(TABLE_SIZE),table_center_xy=list(TABLE_CENTER),top_thickness_m=TOP_THICKNESS,
        scene_ids=list(scenes),inputs_sha256=hashes,code_sha256=digest(__file__),
        candidate_sha256={s:hashes[str(POOL/f'candidates_{s}.npz')] for s in scenes},
        generation='Copy object XML with absolute asset references and shift initial object z by +0.20m; original robot and object geometry/inertia unchanged.',
        rationale='Geometry choice before grasp outcomes: initial TCP z~.272m; low tabletop avoids requiring a new arm home pose.',
        qualification='All scenes: initial and settled robot-table clearance >=2mm; supported object mesh bottom within3mm of tabletop; footprint margin>=5mm; speed<=.01m/s and .05rad/s.',
        no_grasp_labels=True,settle_steps=cfg.stage.settle_steps,test_execution_allowed=False)
    (out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    robot=ET.parse(ASSETS/'quad_dual.xml')
    for include in robot.getroot().findall('include'):include.set('file',str(ASSETS/include.get('file')))
    wrapper=out/'robot_wrapper.xml';robot.write(wrapper,encoding='utf-8',xml_declaration=True)
    records=[]
    for s in scenes:
        original_model=mujoco.MjModel.from_xml_path(str(SCENE_DIR/f'{s}.xml'))
        original_obj=discover_freejoint_object(original_model)
        original_xml=ASSETS/'objects/scanned'/s.removeprefix('scene_')/'object.xml'
        tree=ET.parse(original_xml)
        for asset in tree.getroot().findall('./asset/*'):
            if 'file' in asset.attrib:asset.set('file',str(original_xml.parent/Path(asset.get('file')).name))
        body=tree.getroot().find(f".//body[@name='{original_obj.body_name}']")
        pos=np.fromstring(body.get('pos','0 0 0'),sep=' ');pos[2]+=TABLE_HEIGHT
        body.set('pos',' '.join(format(x,'.17g') for x in pos))
        objfile=out/f'{s}_object.xml';tree.write(objfile,encoding='utf-8',xml_declaration=True)
        root=ET.Element('mujoco');ET.SubElement(root,'include',file=str(wrapper));ET.SubElement(root,'include',file=str(objfile))
        ground=original_model.geom('ground').id
        table=ET.SubElement(ET.SubElement(root,'worldbody'),'body',name='work_table')
        props={name:' '.join(format(float(x),'.17g') for x in getattr(original_model,'geom_'+name)[ground]) for name in ('friction','solref','solimp')}
        props.update({name:str(int(getattr(original_model,'geom_'+name)[ground])) for name in ('contype','conaffinity','condim','priority')})
        props['solmix']=str(float(original_model.geom_solmix[ground]))
        ET.SubElement(table,'geom',name='work_table_top',type='box',pos=f'{TABLE_CENTER[0]} {TABLE_CENTER[1]} {TABLE_HEIGHT-TOP_THICKNESS/2}',
                      size=f'{TABLE_SIZE[0]/2} {TABLE_SIZE[1]/2} {TOP_THICKNESS/2}',rgba='.55 .42 .28 1',**props)
        for i,(sx,sy) in enumerate(((-1,-1),(-1,1),(1,-1),(1,1))):
            height=TABLE_HEIGHT-TOP_THICKNESS
            ET.SubElement(table,'geom',name=f'work_table_leg{i}',type='box',
                pos=f'{TABLE_CENTER[0]+sx*(TABLE_SIZE[0]/2-.04)} {TABLE_CENTER[1]+sy*(TABLE_SIZE[1]/2-.04)} {height/2}',
                size=f'.02 .02 {height/2}',rgba='.25 .25 .25 1',**props)
        ET.SubElement(root,'compiler',angle='radian',meshdir=str(ASSETS/'meshes'))
        scene=out/f'{s}.xml';ET.ElementTree(root).write(scene,encoding='utf-8',xml_declaration=True)
        model=mujoco.MjModel.from_xml_path(str(scene));b=model.body(original_obj.body_name).id
        if model.nv!=original_model.nv:raise ValueError('Robot/object DOFs changed')
        for name in ('body_mass','body_inertia','body_ipos','body_iquat'):
            np.testing.assert_allclose(getattr(model,name)[b],getattr(original_model,name)[original_obj.body_id],atol=1e-12)
        record=dict(scene=s,scene_path=str(scene),scene_sha256=digest(scene),object_path=str(objfile),object_sha256=digest(objfile),
                    qualification=qualify(scene,cfg))
        records.append(record)
        print(f'{s}: qualified={record["qualification"]["passed"]}, clearance={record["qualification"]["settled_clearance_m"]:.4f}m',flush=True)
    for p,h in hashes.items():
        if digest(p)!=h:raise ValueError(f'Source changed: {p}')
    manifest=dict(protocol=protocol,scenes=records,all_qualified=all(r['qualification']['passed'] for r in records))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True)
    a=p.parse_args();m=build(a.out)
    if not m['all_qualified']:raise SystemExit('Geometry qualification failed; do not launch baseline')
