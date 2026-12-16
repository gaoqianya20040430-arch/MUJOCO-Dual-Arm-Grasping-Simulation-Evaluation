"""Prepare a new recovery directory without altering any previous run.

Copies the completed seed1 byte-for-byte and keeps the original frozen V2
scientific protocol. Seed2 must be newly executed under the opt-out/guard.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_pair_feasibility import digest
from offline_guard import require_host_optout


def prepare(source,out):
    require_host_optout(os.environ)
    source,out=Path(source).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError(f'Output must be new: {out}')
    original=json.loads((source/'run_config.json').read_text(encoding='utf-8'))
    for section in ('inputs_sha256','code_sha256'):
        for path,h in original[section].items():
            if digest(path)!=h:raise ValueError(f'Original frozen input/code changed: {path}')
    complete=source/'seed1'
    integrity=json.loads((complete/'integrity.json').read_text(encoding='utf-8'))
    cfg=json.loads((complete/'run_config.json').read_text(encoding='utf-8'))
    cp=json.loads((complete/'prediction_checkpoint.json').read_text(encoding='utf-8'))
    if cfg['seed']!=1 or not cfg.get('priority_gates'):raise ValueError('Wrong source seed1 protocol')
    if not integrity['inputs_unchanged'] or not integrity['predictions_unchanged']:raise ValueError('Seed1 integrity failed')
    if digest(complete/'predictions.csv')!=cp['sha256']:raise ValueError('Seed1 predictions changed')
    hashes={str(p.relative_to(complete)):digest(p) for p in complete.rglob('*') if p.is_file()}
    frozen=dict(original)
    frozen.update(phase='FROZEN_V2_RECOVERY_SAME_SCIENTIFIC_PROTOCOL',
        command='python tools/recover_priority_replication.py '+' '.join(sys.argv[1:]),
        original_parent=str(source),original_parent_config_sha256=digest(source/'run_config.json'),
        recovery_reason='User saved opt-out and restarted host. Current process inherits opt-out=1; offline diagnostic passed. Original interrupted seed2 remains read-only.',
        reused_seed1=dict(source=str(complete),files_sha256=hashes),
        new_trials=328,reused_trials=328,
        telemetry_controls=dict(inherited_powershell_optout=os.environ['POWERSHELL_TELEMETRY_OPTOUT'],
            python_guard='offline_guard.py blocks Python Internet sockets/DNS/subprocesses; not OS-level native DLL isolation'),
        execution_commands=[f'python tools/offline_guard.py tools/run_pair_feasibility.py --seed 2 --priority-gates --out {out / "seed2"}'],
        smoke='Fresh guarded seed2 smoke of first3 mug/bowl/hammer; exclude its nine repetitions from formal counts.')
    frozen['code_sha256']=dict(original['code_sha256'])
    for p in (Path(__file__).resolve(),Path(__file__).with_name('offline_guard.py').resolve()):
        frozen['code_sha256'][str(p)]=digest(p)
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    shutil.copytree(complete,out/'seed1')
    for relative,h in hashes.items():
        if digest(out/'seed1'/relative)!=h:raise ValueError('Seed1 copy mismatch')
    print(f'Frozen recovery: {out}; seed1 copied unchanged ({len(hashes)} files), new seed2 pending.')
    return frozen


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();prepare(a.source,a.out)
