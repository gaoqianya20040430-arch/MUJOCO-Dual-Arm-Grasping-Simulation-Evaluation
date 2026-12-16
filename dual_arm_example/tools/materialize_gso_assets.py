"""Verify pinned GitHub blobs and materialize new assets without changing old ones.

Downloads are delivered as base64 through the GitHub connector, never fetched by
the simulation process. Hash every original byte before creating a local file.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def git_sha(data):return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
def child(root,relative):
    p=(root/relative).resolve()
    if not p.is_relative_to(root.resolve()):raise ValueError('Path leaves intended root')
    return p

def existing_blobs():
    from bimanual_grasp.config import PROJECT_ROOT
    directory=PROJECT_ROOT/'assets/dual_arm_and_single_arm/objects/scanned';found={}
    for p in directory.glob('*/*'):
        if p.is_file() and (p.name in ('model.xml','model.obj','texture.png') or p.name.startswith('model_collision_')):
            data=p.read_bytes();found[git_sha(data)]=p
    return found

def materialize(root,cache,prepare=False):
    from bimanual_grasp.config import PROJECT_ROOT
    root,cache=Path(root).resolve(),Path(cache).resolve()
    if not root.is_relative_to((PROJECT_ROOT/'results').resolve()):raise ValueError('New assets must be under results')
    manifest_path=root/'transfer_manifest.json';manifest=json.loads(manifest_path.read_text())
    if manifest['phase']!='PINNED_SOURCE_ASSET_ACQUISITION' or manifest['split_status']!='unassigned':raise ValueError('Unexpected acquisition scope')
    protocol=root/'run_config.json'
    if (root/'asset_integrity.json').exists():raise FileExistsError('Completed acquisition is read-only')
    if prepare:
        if protocol.exists():raise FileExistsError('Acquisition already prepared')
        protocol.write_text(json.dumps(dict(phase='NEW_PINNED_GSO_ASSETS',command='python tools/materialize_gso_assets.py --root '+str(root)+' --cache '+str(cache)+' --prepare; then --ingest',
            source_manifest_sha256=sha256(manifest_path),code_sha256=sha256(__file__),repository=manifest['repository'],commit=manifest['commit'],
            delivery='GitHub fetch_file encoding=base64, explicit pinned ref. Deduplicate by Git blob SHA. Reuse identical verified local originals. No shell downloads.',
            candidate_files='No grasp candidates; static qualification only',cache=str(cache),source_model_count=len(manifest['models'])),indent=2),encoding='utf-8')
        cache.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(protocol.read_text())
    if cfg['source_manifest_sha256']!=sha256(manifest_path) or cfg['code_sha256']!=sha256(__file__) or Path(cfg['cache'])!=cache:raise ValueError('Acquisition protocol changed')
    local=existing_blobs();requests={};records=[];missing=0;written=0
    for model in manifest['models']:
        if len(model['files'])!=35 or len({f['name'] for f in model['files']})!=35:raise ValueError('Unexpected file inventory')
        folder=child(root,'assets/'+model['id']);folder.mkdir(parents=True,exist_ok=True)
        for f in model['files']:
            if Path(f['name']).name!=f['name'] or not all(c in '0123456789abcdef' for c in f['sha']) or len(f['sha'])!=40:raise ValueError('Invalid path/SHA')
            dest=child(folder,f['name']);data=None;delivery=None
            if dest.exists():data=dest.read_bytes();delivery='already_materialized_verified'
            elif f['sha'] in local:data=local[f['sha']].read_bytes();delivery='identical_existing_original'
            elif (cache/(f['sha']+'.b64')).exists():data=base64.b64decode(''.join((cache/(f['sha']+'.b64')).read_text().split()),validate=True);delivery='connector_base64'
            if data is None:
                missing+=1;requests.setdefault(f['sha'],dict(sha=f['sha'],size=f['size'],path='models/'+model['name']+'/'+f['name']));continue
            if git_sha(data)!=f['sha'] or len(data)!=f['size']:raise ValueError('Blob bytes mismatch: '+str(dest))
            if data.startswith(b'version https://git-lfs.github.com/spec/'):raise ValueError('LFS pointer is not an asset')
            if not dest.exists():
                with dest.open('xb') as stream:stream.write(data)
                written+=1
            records.append(dict(object_id=model['id'],upstream_name=model['name'],file=f['name'],size=len(data),git_blob_sha=f['sha'],sha256=hashlib.sha256(data).hexdigest(),delivery=delivery))
    if prepare:
        (root/'request_queue.json').write_text(json.dumps(list(requests.values()),indent=2),encoding='utf-8')
    (root/'progress.json').write_text(json.dumps(dict(phase='COMPLETE' if not missing else 'ACQUIRING',files_present=len(records),files_missing=missing,newly_written=written),indent=2),encoding='utf-8')
    if not missing:
        (root/'asset_integrity.json').write_text(json.dumps(dict(status='COMPLETE_VERIFIED_ORIGINAL_ASSETS',models=len(manifest['models']),n_files=len(records),bytes=sum(r['size'] for r in records),
            source_manifest_sha256=sha256(manifest_path),files=records),indent=2),encoding='utf-8')
    print(json.dumps(dict(present=len(records),missing_files=missing,unique_downloads=len(requests),newly_written=written,complete=not missing)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--cache',required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--ingest',action='store_true');a=p.parse_args()
    materialize(a.root,a.cache,a.prepare)
