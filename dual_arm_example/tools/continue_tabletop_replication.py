"""Wait for frozen development predictions, smoke, then replicate at seed3."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--head',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event)
    source,head,out=Path(a.campaign).resolve(),Path(a.head).resolve(),Path(a.out).resolve()
    if out.exists():raise FileExistsError('Orchestration output must be new')
    hashes={str(p):digest(p) for p in [Path(__file__).resolve(),Path(__file__).with_name('replicate_tabletop_geometry.py')]}
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(phase='PREDECLARED_WAIT_SMOKE_REPLICATE',command='python tools/continue_tabletop_replication.py '+' '.join(sys.argv[1:]),
        campaign=str(source),head=str(head),code_sha256=hashes,wait_budget_seconds=1800,physical_budget_seconds_each=1800,
        smoke='box first2, excluded from formal',formal='known ten development objects, same fixed646 candidates, seed3, fixed existing predictions',
        candidate_files='Use source/head candidate hashes; written to each child protocol before physical execution'),indent=2),encoding='utf-8')
    started=time.monotonic()
    try:
        while not (head/'analysis.json').exists():
            if (source/'STOP.json').exists():raise RuntimeError('Source stopped')
            if time.monotonic()-started>1800:raise RuntimeError('Wait budget exhausted')
            time.sleep(10)
        for path,h in hashes.items():
            if digest(path)!=h:raise ValueError('Frozen replication code changed')
        from replicate_tabletop_geometry import run
        run(source,head,out/'smoke',True)
        print('SMOKE complete; starting fixed seed3 formal replication',flush=True)
        run(source,head,out/'formal',False)
        (out/'progress.json').write_text(json.dumps(dict(phase='COMPLETE',elapsed_s=time.monotonic()-started)),encoding='utf-8')
    except Exception as exc:
        (out/'STOP.json').write_text(json.dumps(dict(reason=f'{type(exc).__name__}: {exc}',complete=False)),encoding='utf-8')
        raise
