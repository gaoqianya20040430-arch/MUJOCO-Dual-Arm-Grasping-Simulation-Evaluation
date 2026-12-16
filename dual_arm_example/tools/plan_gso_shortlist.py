"""Metadata-only provisional object shortlist; never downloads or simulates assets."""
import argparse
import hashlib
import json
from pathlib import Path
import re

PATTERNS={
    'electronics':r'mouse|remote|camera|phone|speaker|headphone|controller|calculator|usb|charger',
    'tools':r'hammer|scissor|screwdriver|wrench|plier|stapler|tape|clamp|spoon|fork|brush',
    'containers':r'bowl|mug|cup|ramekin|bottle|pitcher|vase|(^|_)pot(_|$)|frypan|basket|(^|_)jar(_|$)',
    'household':r'box|clock|candle|frame|tray|rack|plate|coaster|canister',
    'toys':r'schleich|lego|figur|toy|air_hogs|dollhouse|construction|jenga'}


def family(name):
    tokens=re.split(r'[_\W]+',name.lower())
    colors={'red','blue','black','white','green','yellow','purple','pink','orange','silver','gold','brown','grey','gray','violet'}
    return '_'.join(t for t in tokens if t and t not in colors and not t.isdigit())


def select(catalog,n=70):
    known={r['upstream_name'] for r in catalog['known_development']};used={family(s) for s in known}
    buckets={k:[] for k in PATTERNS}
    for record in catalog['models']:
        name=record['name']
        if name in known or family(name) in used:continue
        if re.search(r'shoe|sneaker|sandals|slipper|sock|boot|glove|pillow|cloth',name,re.I):continue
        for cat,pat in PATTERNS.items():
            if re.search(pat,name,re.I):buckets[cat].append(dict(record,category=cat,family=family(name)));break
    for cat in buckets:buckets[cat].sort(key=lambda r:hashlib.sha256(('m2-shortlist-v1:'+r['name']).encode()).hexdigest())
    chosen=[]
    while len(chosen)<n:
        added=False
        for category in buckets:
            while buckets[category] and buckets[category][0]['family'] in used:buckets[category].pop(0)
            if buckets[category] and len(chosen)<n:
                row=buckets[category].pop(0);chosen.append(row);used.add(row['family']);added=True
        if not added:raise ValueError('Insufficient eligible unique families; do not relax filters to fill quota')
    return chosen,buckets


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    source,out=Path(a.catalog).resolve(),Path(a.out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    catalog=json.loads(source.read_text());chosen,reserves=select(catalog)
    out.mkdir(parents=True)
    protocol=dict(phase='PROVISIONAL_METADATA_SHORTLIST_NOT_FROZEN',source_catalog_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_commit=catalog['commit'],known_development=catalog['known_development'],new_shortlist=chosen,
        reserves=reserves,selection='Name-derived categories, deterministic SHA ranking, round-robin availability, strip color/numeric family variants; no execution labels.',
        blockers=['Actual geometry/extents/fit not checked','Family normalization is heuristic and requires duplicate review','Native-scale suitability and licensing/provenance need per-file verification','No final dev/test assignment or protocol approval'],
        test_execution=False,downloads=0,simulations=0)
    (out/'shortlist.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (out/'run_config.json').write_text(json.dumps(dict(command='python tools/plan_gso_shortlist.py --catalog '+str(source)+' --out '+str(out),
        phase=protocol['phase'],source_catalog_sha256=protocol['source_catalog_sha256'],candidate_files='None: metadata planning only'),indent=2),encoding='utf-8')
    print(json.dumps(dict(known=len(catalog['known_development']),proposed_new=len(chosen),counts={k:sum(r['category']==k for r in chosen) for k in PATTERNS},status='Not downloaded, not split, not frozen'),indent=2))
