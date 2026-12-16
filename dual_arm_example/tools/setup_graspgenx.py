"""Isolated Windows GraspGen-X install/check/server/cup commands (stdlib only).

Install needs network access. All runtime writes stay in the repository; the
existing simulation Python is never modified. No elevation or policy changes.
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
RUNTIME = REPO/'.graspgenx-runtime'
VENV = REPO/'.graspgenx-venv'
PYTHON = VENV/'Scripts/python.exe'
SOURCE = RUNTIME/'source'
WEIGHTS = RUNTIME/'checkpoints'
ASSETS = RUNTIME/'custom_gripper_assets'
COMMIT = '16349a5c5d5cea1da6c3b0541d60c8312f0b0db6'
MODEL = 'adithyamurali/GraspGenXModel'
REPORT = PROJECT/'results/scanned_objects/graspgenx_setup/readiness.json'


def run(args, **kwargs):
    print('+', subprocess.list2cmdline([str(a) for a in args]), flush=True)
    return subprocess.run([str(a) for a in args], check=True, **kwargs)


def environment():
    env = os.environ.copy()
    env['UV_CACHE_DIR'] = str(REPO/'.uv-cache')
    env['GRASPGENX_CHECKPOINT_DIR'] = str(WEIGHTS)
    # Params-only inference uses no shipped URDFs or mesh assets. Existing
    # explicit directory prevents upstream import hooks from auto-cloning.
    env['GRASPGENX_GRIPPER_CFG_DIR'] = str(ASSETS)
    return env


def check():
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(), source_commit=COMMIT,
                  venv_python=str(PYTHON), venv_exists=PYTHON.is_file(), inference_performed=False)
    report['dns'] = {}
    for host in ('github.com', 'pypi.org', 'download.pytorch.org', 'huggingface.co'):
        try:
            socket.getaddrinfo(host, 443)
            report['dns'][host] = {'ok': True}
        except OSError as exc:
            report['dns'][host] = {'ok': False, 'error': str(exc)}
    probe = '''import importlib.util,json,sys
r={'python':sys.version,'modules':{n:bool(importlib.util.find_spec(n)) for n in ['torch','numpy','zmq','msgpack','msgpack_numpy','graspgenx','mujoco','mink']}}
if r['modules']['torch']:
 import torch
 r.update(torch=torch.__version__,cuda_available=torch.cuda.is_available())
 if torch.cuda.is_available():
  r['gpu']=torch.cuda.get_device_name(0)
  try:
   a=torch.ones((32,32),device='cuda');r['cuda_matmul_ok']=float((a@a)[0,0].item())==32.
  except Exception as e:r['cuda_error']=str(e)
print(json.dumps(r))'''
    if PYTHON.exists():
        proc = subprocess.run([str(PYTHON), '-c', probe], text=True, capture_output=True, env=environment(), timeout=60)
        try:
            report['runtime'] = json.loads(proc.stdout)
        except ValueError:
            report['runtime'] = {'error': proc.stderr[-2000:] or proc.stdout[-2000:]}
    report['checkpoint_files'] = {s: [str(p.relative_to(WEIGHTS)) for p in (WEIGHTS/'release'/s).glob('*.pth')]
                                  for s in ('gen', 'dis')}
    report['ready'] = (report.get('runtime', {}).get('cuda_matmul_ok', False)
                       and all(report.get('runtime', {}).get('modules', {}).values())
                       and all(report['checkpoint_files'].values())
                       and all((WEIGHTS/'release'/s/'config.yaml').is_file() for s in ('gen', 'dis'))
                       and (SOURCE/'client-server/graspgenx_server.py').is_file())
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


def install(python312=None):
    report = check()
    if not all(v['ok'] for v in report['dns'].values()):
        raise RuntimeError('Download host DNS failed. Install requires a network-enabled terminal; see readiness.json.')
    uv = shutil.which('uv') or str(Path.home()/'.local/bin/uv.exe')
    env = environment()
    if not PYTHON.exists():
        run([uv, 'venv', '--python', python312 or '3.12', VENV], env=env)
    RUNTIME.mkdir(exist_ok=True)
    if not SOURCE.exists():
        run(['git', 'init', SOURCE])
        run(['git', '-C', SOURCE, 'remote', 'add', 'origin', 'https://github.com/NVlabs/GraspGenX.git'])
    head = subprocess.run(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    if head.returncode != 0:
        run(['git', '-C', SOURCE, 'fetch', '--depth', '1', 'origin', COMMIT])
        run(['git', '-C', SOURCE, 'checkout', '--detach', COMMIT])
    elif head.stdout.strip() != COMMIT:
        raise RuntimeError('Existing source is at a different commit; choose a separate checkout rather than overwriting it.')
    if subprocess.check_output(['git', '-C', str(SOURCE), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Upstream checkout has local changes; preserve them and resolve before installation.')
    run([uv, 'pip', 'install', '--python', PYTHON, 'torch==2.9.1', '--index-url',
         'https://download.pytorch.org/whl/cu128'], env=env)
    # Keep the CUDA build selected when solving the rest of the environment.
    constraint = RUNTIME/'constraints.txt'
    constraint.write_text('torch==2.9.1+cu128\nnumpy==1.26.4\n', encoding='utf-8')
    run([uv, 'pip', 'install', '--python', PYTHON, '--constraint', constraint,
         str(SOURCE)+'[serve]', 'huggingface-hub', '-r', PROJECT/'requirements.txt'], env=env)
    ASSETS.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    downloader = '''import hashlib,json,sys
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
root=Path(sys.argv[1]);repo=sys.argv[2]
revision=HfApi().model_info(repo).sha
snapshot_download(repo_id=repo,revision=revision,local_dir=str(root),allow_patterns=['release/*'])
files=[]
for side in ['gen','dis']:
 d=root/'release'/side
 if not (d/'config.yaml').is_file() or not list(d.glob('*.pth')):raise RuntimeError('Missing release checkpoint: '+str(d))
for p in sorted((root/'release').rglob('*')):
 if not p.is_file():continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 files.append(dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=h.hexdigest()))
(root/'provenance.json').write_text(json.dumps(dict(repo=repo,revision=revision,files=files),indent=2))
'''
    run([PYTHON, '-c', downloader, WEIGHTS, MODEL], env=env)
    run([uv, 'pip', 'freeze', '--python', PYTHON], stdout=(RUNTIME/'requirements-installed.txt').open('w'), env=env)
    if not check()['ready']:
        raise RuntimeError('Installation finished but runtime/checkpoint/CUDA checks failed; inspect readiness.json.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['check', 'install', 'serve', 'cup'])
    ap.add_argument('--python312')
    ap.add_argument('--port', type=int, default=5556)
    ap.add_argument('--num-grasps', type=int, default=100, help='Start small on an 8 GB GPU')
    ap.add_argument('--backend', choices=['local', 'server'], default='local', help='Local avoids localhost transport restrictions')
    ap.add_argument('--out', type=Path, default=PROJECT/'results/scanned_objects/graspgenx_cup')
    a = ap.parse_args()
    if not 1 <= a.port <= 65535 or a.num_grasps <= 0:
        ap.error('port must be 1..65535; num-grasps must be positive')
    if a.action == 'check':
        raise SystemExit(0 if check()['ready'] else 1)
    if a.action == 'install':
        install(a.python312)
    elif a.action == 'serve':
        if not check()['ready']:
            raise RuntimeError('Inference environment is not ready; run install and inspect readiness.json.')
        run([PYTHON, SOURCE/'client-server/graspgenx_server.py', '--config', WEIGHTS/'release',
             '--assets_dir', ASSETS, '--host', '127.0.0.1', '--port', a.port], env=environment())
    elif a.action == 'cup':
        if not PYTHON.exists():
            raise RuntimeError('Missing isolated Python; run install first.')
        run([PYTHON, PROJECT/'tools/run_graspgenx.py', '--mode', 'infer', '--endpoint', f'tcp://127.0.0.1:{a.port}',
             '--backend', a.backend, '--scenes', 'scene_gso_mug', '--num-grasps', a.num_grasps,
             '--num-pairs', 40, '--out', a.out], env=environment())


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(1)
