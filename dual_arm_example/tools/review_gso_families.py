"""Geometry-only near-duplicate review across old development and new assets.

Similarity is a review aid, not proof of duplication and not an automatic split.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def describe(points):
    import numpy as np
    points=np.asarray(points,float);center=points.mean(0);p=points-center;scale=np.sqrt(np.mean(np.sum(p*p,axis=1)))
    if not np.isfinite(points).all() or scale<1e-9:raise ValueError('Invalid points')
    p=p/scale;vals,axes=np.linalg.eigh(p.T@p/len(p));axes=axes[:,::-1]
    if np.linalg.det(axes)<0:axes[:,-1]*=-1
    canonical=p@axes
    order=np.lexsort(canonical.T[::-1]);canonical=canonical[order]
    if len(canonical)>512:canonical=canonical[np.arange(512)*len(canonical)//512]
    rng=np.random.default_rng(0);a=rng.integers(0,len(p),10000);b=rng.integers(0,len(p),10000)
    descriptor=np.r_[np.quantile(np.linalg.norm(p[a]-p[b],axis=1),np.linspace(0,1,33)),np.quantile(np.linalg.norm(p,axis=1),np.linspace(0,1,17)),vals[::-1]/vals.sum()]
    return canonical,descriptor,scale

def proper_axes():
    import numpy as np
    rows=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1,1),repeat=3):
            r=np.eye(3)[list(perm)]*np.array(signs)[:,None]
            if np.linalg.det(r)>.5:rows.append(r)
    return rows

def chamfer(a,b):
    import numpy as np
    from scipy.spatial import cKDTree
    ta,tb=cKDTree(a),cKDTree(b)
    return min(float((tb.query(a@r.T)[0].mean()+ta.query(b@r)[0].mean())/2) for r in proper_axes())

def metadata_family(name):
    s=name.lower()
    if 'razer' in s and 'mouse' in s:return 'razer_gaming_mice'
    if 'olive_kids' in s and 'lunch_box' in s:return 'olive_kids_lunch_boxes'
    if 'threshold' in s and 'square_rim' in s and 'plate' in s:return 'threshold_square_rim_plates'
    if 'epson_labelworks' in s and 'tape' in s:return 'epson_labelworks_tape_reels'
    if 'remington' in s and 'straightener' in s:return 'remington_hair_straighteners'
    return None

def run(qualification,previous,out):
    import numpy as np
    import pandas as pd
    import mujoco
    from scipy.spatial.distance import cdist
    from run_pair_feasibility import digest
    from bimanual_grasp.scene import discover_freejoint_object
    from make_tabletop_scenes import collision_vertices
    qualification,previous,out=map(lambda p:Path(p).resolve(),(qualification,previous,out))
    if out.exists():raise FileExistsError('Output must be new')
    q=json.loads(qualification.read_text());old=json.loads(previous.read_text())
    records=[dict(object_id=r['object_id'],name=r['upstream_name'],scene_path=r['scene_path'],scope='new_unassigned',static_pass=r['passed']) for r in q['objects'] if r.get('scene_path')]
    for r in old['scenes']:records.append(dict(object_id=r['scene'].removeprefix('scene_'),name=r['scene'],scene_path=r['scene_path'],scope='previous_development',static_pass=r['qualification']['passed']))
    # Original aliases need upstream identity for family grouping.
    from bimanual_grasp.config import PROJECT_ROOT
    source=json.loads((PROJECT_ROOT/'config/scanned_objects.json').read_text());names={r['name']:r['upstream_name'] for r in source['objects']}
    for r in records:r['name']=names.get(r['object_id'],r['name']);r['metadata_family']=metadata_family(r['name'])
    frozen={str(p):digest(p) for p in (qualification,previous,Path(__file__).resolve(),PROJECT_ROOT/'config/scanned_objects.json')}
    out.mkdir(parents=True)
    protocol=dict(phase='GEOMETRY_FAMILY_REVIEW_NO_SPLIT',command='python tools/review_gso_families.py '+' '.join(sys.argv[1:]),inputs_sha256=frozen,
        descriptor='Collision vertices normalized by RMS radius; deterministic D2/radial quantiles and covariance ratios. No texture, identity features, contacts or grasp labels.',
        candidates='Union of each object nearest5 descriptor neighbors plus same conservative metadata families.',
        distance='Mean bidirectional nearest-vertex distance, minimum over24 proper principal-axis rotations. Approximate shape similarity, NOT exact surface Chamfer or duplicate proof.',
        use='Flag review pairs. Do not automatically merge all similarly shaped boxes/bowls or assign test objects.')
    (out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');clouds=[];descriptors=[]
    for r in records:
        model=mujoco.MjModel.from_xml_path(r['scene_path']);data=mujoco.MjData(model);mujoco.mj_forward(model,data);obj=discover_freejoint_object(model)
        cloud,desc,scale=describe(collision_vertices(model,data,obj.collision_geom_ids));clouds.append(cloud);descriptors.append(desc);r['rms_radius_m']=scale
        np.savez_compressed(out/(r['object_id']+'.npz'),canonical_collision_vertices=cloud,descriptor=desc)
    matrix=cdist(np.array(descriptors),np.array(descriptors));pairs=set()
    for i in range(len(records)):
        for j in np.argsort(matrix[i])[1:6]:pairs.add(tuple(sorted((i,int(j)))))
        for j in range(i):
            if records[i]['metadata_family'] and records[i]['metadata_family']==records[j]['metadata_family']:pairs.add((j,i))
    rows=[]
    for i,j in sorted(pairs):
        a,b=records[i],records[j];rows.append(dict(object_a=a['object_id'],object_b=b['object_id'],name_a=a['name'],name_b=b['name'],scope_a=a['scope'],scope_b=b['scope'],
            descriptor_distance=float(matrix[i,j]),normalized_vertex_distance=chamfer(clouds[i],clouds[j]),same_metadata_family=bool(a['metadata_family'] and a['metadata_family']==b['metadata_family'])))
    rows.sort(key=lambda r:r['normalized_vertex_distance']);pd.DataFrame(rows).to_csv(out/'review_pairs.csv',index=False)
    groups={}
    for r in records:
        if r['metadata_family']:groups.setdefault(r['metadata_family'],[]).append(r['object_id'])
    for p,h in frozen.items():
        if digest(p)!=h:raise ValueError('Source changed')
    (out/'manifest.json').write_text(json.dumps(dict(status='COMPLETE_REVIEW_AID_ONLY',n_objects=len(records),n_pairs=len(rows),metadata_groups=groups,objects=records,
        caveat='No final families or dev/test split frozen. Shape-neighbor flags require asset review; old10 objects remain development.'),indent=2),encoding='utf-8')
    print(json.dumps(dict(n_objects=len(records),n_pairs=len(rows),metadata_groups=groups,closest_pairs=rows[:10]),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--qualification',required=True);p.add_argument('--previous',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event);run(a.qualification,a.previous,a.out)
