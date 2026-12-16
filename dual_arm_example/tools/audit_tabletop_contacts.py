"""Read-only asset audit: measure effective support contacts in memory."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def audit(geometry,out):
    import mujoco
    import numpy as np
    from run_pair_feasibility import CONFIG,SCENES,digest
    from bimanual_grasp.config import load_config
    from bimanual_grasp.sim import SimContext
    from bimanual_grasp.scene import discover_freejoint_object
    geometry,out=Path(geometry).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    gm=json.loads(geometry.read_text());scenes=gm['scenes']
    if not gm['all_qualified'] or {r['scene'] for r in scenes}!=set(SCENES):raise ValueError('Only qualified known development scenes')
    frozen={str(geometry):digest(geometry),str(CONFIG):digest(CONFIG),str(Path(__file__).resolve()):digest(__file__)}
    frozen.update(gm['protocol']['inputs_sha256'])
    frozen.update({str(p):digest(p) for p in geometry.parent.glob('*.xml')})
    out.mkdir(parents=True)
    protocol=dict(phase='SUPPORT_CONTACT_PARAMETER_AUDIT',command='python tools/audit_tabletop_contacts.py '+' '.join(sys.argv[1:]),inputs_sha256=frozen,
        interventions='In-memory only after identical nominal settling: object sliding friction .4/.8/1.2; object solref time .01/.02/.03. One parameter at a time. mj_forward only, no execution labels.',
        mass_and_geometry='Unchanged; no files edited',candidate_files='None: parameter audit, not grasp evaluation',no_test=True)
    (out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');rows=[]
    cfg=load_config(CONFIG)
    for scene in scenes:
        ctx=SimContext(scene['scene_path'],cfg);ctx.settle(cfg.stage.settle_steps);m,d=ctx.model,ctx.data;obj=discover_freejoint_object(m)
        table=int(m.geom('work_table_top').id);ids=obj.collision_geom_ids
        friction=m.geom_friction.copy();solref=m.geom_solref.copy()
        for kind,value in [('baseline',None)]+[('object_sliding_friction',x) for x in (.4,.8,1.2)]+[('object_solref_time',x) for x in (.01,.02,.03)]:
            m.geom_friction[:]=friction;m.geom_solref[:]=solref
            if kind=='object_sliding_friction':m.geom_friction[ids,0]=value
            if kind=='object_solref_time':m.geom_solref[ids,0]=value
            mujoco.mj_forward(m,d)
            contacts=[]
            for c in d.contact:
                pair={int(c.geom1),int(c.geom2)}
                if table in pair and pair.intersection(map(int,ids)):
                    other=int(c.geom2 if c.geom1==table else c.geom1)
                    contacts.append(dict(object_geom=other,dim=int(c.dim),distance=float(c.dist),friction=c.friction.tolist(),solref=c.solref.tolist(),solimp=c.solimp.tolist(),
                        object_geom_friction=m.geom_friction[other].tolist(),object_priority=int(m.geom_priority[other]),object_solmix=float(m.geom_solmix[other])))
            if not contacts:raise ValueError('No support contact for '+scene['scene'])
            rows.append(dict(scene=scene['scene'],intervention=kind,value=value,table_friction=friction[table].tolist(),table_priority=int(m.geom_priority[table]),
                table_solref=solref[table].tolist(),table_solmix=float(m.geom_solmix[table]),contacts=contacts))
    for p,h in frozen.items():
        if digest(p)!=h:raise ValueError('Source changed')
    report=dict(status='COMPLETE_READ_ONLY_CONTACT_AUDIT',n_objects=len(scenes),n_parameter_states=len(rows),rows=rows,
        caveat='Contact parameters at the nominal settled pose, without grasp trials. Does not establish dynamic robustness.')
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for scene in SCENES:
        subset=[r for r in rows if r['scene']==scene and r['intervention']=='object_sliding_friction']
        print(scene,[(r['value'],sorted({round(c['friction'][0],6) for c in r['contacts']})) for r in subset],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event)
    audit(a.geometry,a.out)
