"""Render all acquired original assets for geometry/family review, without labels."""
import argparse
import json
import os
from pathlib import Path
import sys
import textwrap
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def run(assets,qualification,out):
    import mujoco
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from run_pair_feasibility import digest
    from integrate_scanned_objects import mesh_vertices_world
    assets,qualification,out=map(lambda p:Path(p).resolve(),(assets,qualification,out))
    if out.exists():raise FileExistsError('Output must be new')
    manifest=json.loads((assets/'transfer_manifest.json').read_text());integrity=json.loads((assets/'asset_integrity.json').read_text());q=json.loads((qualification/'manifest.json').read_text())
    if integrity['status']!='COMPLETE_VERIFIED_ORIGINAL_ASSETS' or q['status']!='COMPLETE_STATIC_QUALIFICATION':raise ValueError('Complete sources required')
    qm={r['object_id']:r for r in q['objects']};models=[r for r in manifest['models'] if r['id'] in qm]
    frozen={str(p):digest(p) for p in [assets/'transfer_manifest.json',assets/'asset_integrity.json',qualification/'manifest.json',Path(__file__).resolve()]}
    for r in integrity['files']:frozen[str(assets/'assets'/r['object_id']/r['file'])]=r['sha256']
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(phase='STATIC_ASSET_REVIEW_RENDERS_NO_LABELS',command='python tools/render_gso_asset_review.py '+' '.join(sys.argv[1:]),inputs_sha256=frozen,
        view='Original standalone model, fixed azimuth135 elevation-25, camera fitted to native extent, 400x300; size annotated in mm. Render scale varies, actual geometry is never rescaled.',
        selection='Every object including static qualification failures; no outcome selection',candidate_files='None: asset review only'),indent=2),encoding='utf-8')
    previews=[]
    for r in models:
        m=mujoco.MjModel.from_xml_path(str(assets/'assets'/r['id']/'model.xml'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        v=mesh_vertices_world(m,d,np.arange(m.ngeom));lo,hi=v.min(0),v.max(0);extent=hi-lo
        cam=mujoco.MjvCamera();cam.lookat[:]=(lo+hi)/2;cam.distance=max(.12,float(extent.max())*2.1);cam.azimuth=135;cam.elevation=-25
        with mujoco.Renderer(m,height=300,width=400) as renderer:renderer.update_scene(d,camera=cam);frame=renderer.render().copy()
        path=out/(r['id']+'.png');plt.imsave(path,frame)
        previews.append(dict(object_id=r['id'],upstream_name=r['name'],category=r['category'],static_pass=qm[r['id']]['passed'],native_extent_m=extent.tolist(),image_sha256=digest(path)))
    pages=[]
    for first in range(0,len(previews),12):
        entries=previews[first:first+12];fig,axes=plt.subplots(4,3,figsize=(13,15))
        for ax in axes.flat:ax.axis('off')
        for ax,r in zip(axes.flat,entries):
            ax.imshow(plt.imread(out/(r['object_id']+'.png')))
            label=r['object_id']+' | '+('PASS' if r['static_pass'] else 'REJECT')+' | '+r['category']+'\n'+'\n'.join(textwrap.wrap(r['upstream_name'].replace('_',' '),40))+'\n'+'x'.join(str(round(x*1000)) for x in r['native_extent_m'])+' mm'
            ax.set_title(label,fontsize=8,color='#24593b' if r['static_pass'] else '#9b2929')
        fig.suptitle('Native scanned assets: static geometry review\nCamera fits each object; dimensions annotated. No grasp labels.',fontsize=13);fig.tight_layout(rect=(0,0,1,.96))
        page=out/f'review_page_{first//12+1:02d}.png';fig.savefig(page,dpi=130);plt.close(fig);pages.append(page.name)
    for p,h in frozen.items():
        if digest(p)!=h:raise ValueError('Source changed')
    (out/'manifest.json').write_text(json.dumps(dict(status='COMPLETE_STATIC_ASSET_REVIEW',n_objects=len(previews),pages=pages,objects=previews),indent=2),encoding='utf-8');print(json.dumps(dict(n_objects=len(previews),pages=pages)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',required=True);p.add_argument('--qualification',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event);run(a.assets,a.qualification,a.out)
