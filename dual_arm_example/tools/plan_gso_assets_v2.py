"""Correct metadata-only eligibility/category matches before asset acquisition."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from plan_gso_shortlist import family

def category(name):
    s=name.lower()
    if re.search(r'shoe|sneaker|sandal|slipper|sock|boot|glove|pillow|cloth|fabric|loafer|pureflow|purecadence|mouse_mat|cable|diaper_pail_refill|(^|_)asv(_|$)',s):return None
    if re.search(r'schleich|lego|figur|toy|air_hogs|dollhouse|construction|jenga|xylophone|android|moving_mouse',s):return 'toys'
    # Underscore/token boundaries prevent USB matching hiBISCU SBlk and Cup matching cupcakes.
    if re.search(r'(^|_)(mouse|remote|camera|phone|speaker|headphone|headphones|controller|calculator|usb|charger|coffeemaker|straightener)(_|$)',s):return 'electronics'
    if re.search(r'(^|_)(box|packs|kit)(_|$)',s):return 'household'
    if re.search(r'(^|_)(bowl|mug|cup|ramekin|bottle|pitcher|vase|pot|frypan|basket|jar|holder)(_|$)',s):return 'containers'
    if re.search(r'(^|_)(hammer|scissors|scissor|screwdriver|wrench|plier|pliers|stapler|tape|clamp|spoon|fork|brush)(_|$)',s):return 'tools'
    if re.search(r'(^|_)(clock|candle|frame|tray|rack|plate|coaster|canister)(_|$)',s):return 'household'
    return None

def select(catalog,n=70):
    known={r['upstream_name'] for r in catalog['known_development']};used={family(s) for s in known}
    buckets={k:[] for k in ('electronics','tools','containers','household','toys')}
    for r in catalog['models']:
        cat=category(r['name'])
        if cat and r['name'] not in known and family(r['name']) not in used:
            buckets[cat].append(dict(r,category=cat,family=family(r['name'])))
    for cat in buckets:buckets[cat].sort(key=lambda r:hashlib.sha256(('m2-shortlist-v1:'+r['name']).encode()).hexdigest())
    chosen=[]
    while len(chosen)<n:
        added=False
        for cat in buckets:
            while buckets[cat] and buckets[cat][0]['family'] in used:buckets[cat].pop(0)
            if buckets[cat] and len(chosen)<n:
                r=buckets[cat].pop(0);chosen.append(r);used.add(r['family']);added=True
        if not added:raise ValueError('Insufficient eligible metadata; do not relax rules')
    return chosen,buckets

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    source,out=Path(a.catalog).resolve(),Path(a.out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    catalog=json.loads(source.read_text());chosen,reserves=select(catalog);out.mkdir(parents=True)
    result=dict(phase='PRE_ACQUISITION_METADATA_SHORTLIST_V2_NOT_SPLIT',source_commit=catalog['commit'],known_development=catalog['known_development'],new_shortlist=chosen,reserves=reserves,
        reason='V1 substring matching misclassified footwear, mouse mat, tooth-brush holder and product names. Correct token matches and soft-asset exclusions BEFORE any new simulation labels.',
        limitations='Names are provisional semantics. Native dimensions, mesh integrity, static stability, family duplicates and robot/table clearance require actual geometry qualification. No grasp success selection.',
        test_execution=False)
    (out/'shortlist.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (out/'run_config.json').write_text(json.dumps(dict(command='python tools/plan_gso_assets_v2.py --catalog '+str(source)+' --out '+str(out),
        phase=result['phase'],source_catalog_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),candidate_files='Metadata only, no grasp candidates'),indent=2),encoding='utf-8')
    print(json.dumps([dict(name=r['name'],category=r['category']) for r in chosen],indent=2))
