"""Adapt newly acquired originals in a NEW directory and qualify static tabletop geometry.

No grasp candidates, IK reach trials, success labels or development/test assignment.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def adapt_object(folder,object_id,dest,mass=.2):
    import mujoco
    import numpy as np
    from integrate_scanned_objects import mesh_vertices_world
    original=ET.parse(folder/'model.xml').getroot();probe=copy.deepcopy(original)
    if original.find('.//joint') is not None or original.find('.//freejoint') is not None:raise ValueError('Expected static upstream mesh body')
    for asset in probe.find('asset'):
        if 'file' in asset.attrib:asset.set('file',str(folder/asset.get('file')))
    for g in probe.findall('.//geom'):
        if g.get('contype')=='0' and g.get('conaffinity')=='0':g.set('mass','0')
        else:g.set('density','1000')
    model=mujoco.MjModel.from_xml_string(ET.tostring(probe,encoding='unicode'));data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    ids=np.array([g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]],int)
    verts=mesh_vertices_world(model,data,ids);lo,hi=verts.min(0),verts.max(0);visual=mesh_vertices_world(model,data,np.arange(model.ngeom))
    total=float(model.body_mass.sum())
    if not np.isfinite(verts).all() or total<=0:raise ValueError('Invalid geometry or volume')
    density=1000*mass/total;adapted=copy.deepcopy(original)
    for node in adapted.iter():
        for key in ('name','mesh','material','texture'):
            if key in node.attrib:node.set(key,object_id+'_'+node.get(key))
    for asset in adapted.find('asset'):
        if 'file' in asset.attrib:asset.set('file',str(folder/asset.get('file')))
    bodies=adapted.findall('worldbody/body')
    if len(bodies)!=1:raise ValueError('Expected one rigid object')
    body=bodies[0];body.set('name',object_id)
    body.set('pos',' '.join(format(float(x),'.17g') for x in [-(lo[0]+hi[0])/2,.6-(lo[1]+hi[1])/2,.215-lo[2]]))
    ET.SubElement(body,'freejoint',name=object_id+'_joint')
    for i,g in enumerate(body.findall('.//geom')):
        g.set('name',object_id+'_geom_'+str(i))
        if g.get('contype')=='0' and g.get('conaffinity')=='0':g.set('mass','0')
        else:
            g.set('density',format(density,'.17g'));g.set('friction','1.2 0.02 0.002');g.set('condim','4')
    ET.indent(adapted);ET.ElementTree(adapted).write(dest,encoding='utf-8',xml_declaration=True)
    return dict(native_collision_extent_m=(hi-lo).tolist(),native_visual_extent_m=np.ptp(visual,axis=0).tolist(),assumed_mass_kg=mass,density=density,scale=1.,original_collision_geoms=len(ids))

def qualify(scene,cfg):
    import mujoco
    import numpy as np
    from bimanual_grasp.sim import SimContext
    from bimanual_grasp.scene import discover_freejoint_object
    from make_tabletop_scenes import collision_vertices,robot_table_clearance,TABLE_CENTER,TABLE_SIZE,TABLE_HEIGHT
    ctx=SimContext(scene,cfg);m=ctx.model;obj=discover_freejoint_object(m)
    table_ids=[g for g in range(m.ngeom) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or '').startswith('work_table_')]
    other=[g for g in range(m.ngeom) if g not in table_ids and g not in obj.geom_ids and (m.geom_contype[g] or m.geom_conaffinity[g]) and mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g)!='ground']
    def robot_object_gap(d):return min(float(mujoco.mj_geomDistance(m,d,int(g),int(o),1.,None)) for g in other for o in obj.collision_geom_ids)
    scratch=mujoco.MjData(m);mujoco.mj_forward(m,scratch)
    initial=robot_table_clearance(ctx,obj,scratch,table_ids);initial_object=robot_object_gap(scratch)
    ctx.settle(cfg.stage.settle_steps)
    final=robot_table_clearance(ctx,obj,ctx.data,table_ids);final_object=robot_object_gap(ctx.data)
    vertices=collision_vertices(m,ctx.data,obj.collision_geom_ids);lo,hi=vertices.min(0),vertices.max(0)
    support=[float(c.dist) for c in ctx.data.contact if ((int(c.geom1) in table_ids and int(c.geom2) in obj.collision_geom_ids) or (int(c.geom2) in table_ids and int(c.geom1) in obj.collision_geom_ids))]
    joint=next(j for j in range(m.njnt) if m.jnt_bodyid[j]==obj.body_id and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE);adr=m.jnt_dofadr[joint];vel=ctx.data.qvel[adr:adr+6]
    footprint=min(lo[0]+TABLE_SIZE[0]/2,TABLE_SIZE[0]/2-hi[0],lo[1]-(TABLE_CENTER[1]-TABLE_SIZE[1]/2),TABLE_CENTER[1]+TABLE_SIZE[1]/2-hi[1])
    checks=dict(finite_state=np.isfinite(ctx.data.qpos).all() and np.isfinite(vel).all(),initial_robot_table_clearance=initial>=.002,settled_robot_table_clearance=final>=.002,
        initial_robot_object_clearance=initial_object>=.002,settled_robot_object_clearance=final_object>=.002,
        object_on_table=bool(support) and abs(float(lo[2])-TABLE_HEIGHT)<=.003,footprint_inside_table=footprint>=.005,
        settled_linear_speed=np.linalg.norm(vel[:3])<=.01,settled_angular_speed=np.linalg.norm(vel[3:])<=.05)
    checks={k:bool(v) for k,v in checks.items()}
    return dict(passed=all(checks.values()),checks=checks,initial_robot_table_clearance_m=initial,settled_robot_table_clearance_m=final,
        initial_robot_object_clearance_m=initial_object,settled_robot_object_clearance_m=final_object,support_contact_count=len(support),
        collision_bbox_min=lo.tolist(),collision_bbox_max=hi.tolist(),footprint_margin_m=float(footprint),settled_velocity=vel.tolist(),mass_kg=float(m.body_mass[obj.body_id]),
        settled_position=ctx.data.xpos[obj.body_id].tolist(),settled_rotation=ctx.data.xmat[obj.body_id].reshape(3,3).tolist())

def run(assets,template,out,smoke=False):
    import numpy as np
    import pandas as pd
    from run_pair_feasibility import CONFIG,digest
    from bimanual_grasp.config import load_config
    assets,template,out=map(lambda p:Path(p).resolve(),(assets,template,out))
    if out.exists():raise FileExistsError('Output must be new')
    integrity=json.loads((assets/'asset_integrity.json').read_text());manifest=json.loads((assets/'transfer_manifest.json').read_text())
    if integrity['status']!='COMPLETE_VERIFIED_ORIGINAL_ASSETS' or manifest['split_status']!='unassigned':raise ValueError('Complete unassigned new originals required')
    files={str(assets/'transfer_manifest.json'):digest(assets/'transfer_manifest.json'),str(assets/'asset_integrity.json'):digest(assets/'asset_integrity.json'),str(template):digest(template),str(CONFIG):digest(CONFIG),str(Path(__file__).resolve()):digest(__file__)}
    for r in integrity['files']:
        p=assets/'assets'/r['object_id']/r['file']
        if digest(p)!=r['sha256']:raise ValueError('Original asset changed')
        files[str(p)]=r['sha256']
    rows=[r for r in manifest['models'] if r['id'] in ('gso_m2_002','gso_m2_003','gso_m2_005')] if smoke else manifest['models']
    cfg=load_config(CONFIG);root_template=ET.parse(template)
    wrapper=Path(root_template.getroot().findall('include')[0].get('file'));files[str(wrapper)]=digest(wrapper)
    out.mkdir(parents=True);(out/'objects').mkdir();(out/'scenes').mkdir()
    protocol=dict(phase='STATIC_QUALIFICATION_SMOKE' if smoke else 'STATIC_GEOMETRY_QUALIFICATION_BEFORE_SPLIT',command='python tools/qualify_new_gso_assets.py '+' '.join(sys.argv[1:]),
        inputs_sha256=files,object_ids=[r['id'] for r in rows],mass_assumed_kg=.2,object_friction=[1.2,.02,.002],scale=1.,tabletop='Same qualified .8x.7m slab at.20m, four legs; original robot home pose.',
        gates='Native largest extent>=.06m and<=.60m; finite state; initial/settled robot-table and robot-object>=2mm; support bottom within3mm; footprint margin>=5mm; linear speed<=.01m/s angular<=.05rad/s.',
        calibration_assumptions='Rigid scanned proxies, mass/friction controlled assumptions rather than measured properties; no geometry resizing.',
        no_grasp_candidates=True,no_grasp_labels=True,split='unassigned; geometry qualification does not assign test objects or run M6',settle_steps=cfg.stage.settle_steps,budget_seconds=1800)
    (out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');records=[];start=time.monotonic()
    for r in rows:
        if time.monotonic()-start>1800:raise RuntimeError('Geometry budget exhausted')
        result=dict(object_id=r['id'],upstream_name=r['name'],category=r['category'],family=r['family'],passed=False)
        try:
            dest=out/'objects'/(r['id']+'.xml');geometry=adapt_object(assets/'assets'/r['id'],r['id'],dest);result.update(geometry)
            scene=out/'scenes'/('scene_'+r['id']+'.xml');tree=copy.deepcopy(root_template);tree.getroot().findall('include')[1].set('file',str(dest));tree.write(scene,encoding='utf-8',xml_declaration=True)
            result.update(scene_path=str(scene),scene_sha256=digest(scene),object_path=str(dest),object_sha256=digest(dest))
            q=qualify(scene,cfg);max_extent=max(geometry['native_collision_extent_m']);q['checks']['native_scale_scope']=bool(.06<=max_extent<=.60);q['checks']['mass_normalization']=bool(abs(q['mass_kg']-.2)<=1e-8)
            q['passed']=all(q['checks'].values());result['qualification']=q;result['passed']=q['passed']
            result['rejection_reasons']=[k for k,v in q['checks'].items() if not v]
        except Exception as exc:result['rejection_reasons']=[f'{type(exc).__name__}: {str(exc)[:1000]}']
        records.append(result)
        (out/'progress.json').write_text(json.dumps(dict(phase='QUALIFYING',processed=len(records),passed=sum(r['passed'] for r in records),elapsed_s=time.monotonic()-start)),encoding='utf-8')
        print(r['id'],r['name'],'PASS' if result['passed'] else result['rejection_reasons'],flush=True)
    for p,h in files.items():
        if digest(p)!=h:raise ValueError('Original input changed: '+p)
    report=dict(status='COMPLETE_STATIC_QUALIFICATION',phase=protocol['phase'],n_models=len(records),n_passed=sum(r['passed'] for r in records),n_failed=sum(not r['passed'] for r in records),objects=records,
        caveat='Static qualification and metadata only. No grasp outcomes, learned sampling, dev/test assignment or M6 testing.')
    (out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    pd.DataFrame([dict(object_id=r['object_id'],upstream_name=r['upstream_name'],category=r['category'],passed=r['passed'],reasons=';'.join(r['rejection_reasons']),extent_m=r.get('native_collision_extent_m')) for r in records]).to_csv(out/'qualification.csv',index=False)
    (out/'progress.json').write_text(json.dumps(dict(phase='COMPLETE',processed=len(records),passed=report['n_passed'],elapsed_s=time.monotonic()-start)),encoding='utf-8')
    print(json.dumps(dict(n_models=report['n_models'],n_passed=report['n_passed'],n_failed=report['n_failed'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',required=True);p.add_argument('--template',required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event);run(a.assets,a.template,a.out,a.smoke)
