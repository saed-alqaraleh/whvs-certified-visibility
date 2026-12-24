"""Read-only archived-evidence verification (not full interval regeneration)."""
from pathlib import Path
import ast
import hashlib
import json
from decimal import Decimal as D

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / 'verification'

def read(path):
    return json.loads(path.read_text())

def bounds(value):
    a, b = map(D, value.strip('[]').split(','))
    assert a.is_finite() and b.is_finite() and a <= b
    return a, b

inventory = (ROOT / 'SHA256SUMS').read_text().splitlines()
for line in inventory:
    digest, name = line.split('  ', 1)
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
print(f'{len(inventory)} archived file hashes verified')
for p in ROOT.rglob('*.py'):
    ast.parse(p.read_text(), filename=str(p))

m2 = V / 'WHVS_Milestone_2_Package/WHVS_M2/results'
linked = read(m2 / 'linked.json')
segments = linked['segments']
assert len(segments) == 20 and len(linked['shared_endpoint_certificates']) == 21
assert list(map(D, linked['eps_range'])) == [D('.0001'), D('.000104')]
assert all(s['valid'] and s['positive_ldl'] for s in segments)
assert all(D(a['connected_through']) == D(b['connected_from']) for a,b in zip(segments,segments[1:]))
region = read(m2 / 'region.json')
assert D(str(region['radius'])) == D('.06')
assert bounds(region['K'])[1] < D('11.36')
q = bounds(region['eta'])[1]
assert q < D('.852') and 1-(1-q)*D('.02') <= D('.99704')
assert (1+q)/(1-q) < D('12.51')
assert min(bounds(x)[0] for x in region['depth_bounds']) > 2
assert min(bounds(x)[0] for x in region['signed_plane_bounds']) > D('.0036')
print('20 linked segments and terminal constants verified from archived records')

case = sorted((V / 'WHVS_Sampled_Visibility_Certificate').glob('certificate_*.json'))
assert len(case) == 10
entries, margins = [], []
for p in case:
    r = read(p)['route']
    assert D(str(r['half_width'])) == D('1e-7')
    assert bounds(r['terminal_entry_norm_upper'])[1] <= D('.06')
    entries.append(r['initial_ratio_50_updates'] + r['updates_at_ratio_zero'])
    assert len(r['tube']) == r['initial_ratio_50_updates']
    for t in r['tube'] + [r['radial']]:
        margins.append(bounds(t['margin_lower'])[0])
        assert bounds(t['depth_lower'])[0] > 0
assert (min(entries), max(entries)) == (201, 204)
assert min(margins) > D('1.07e-5')
branches = read(V / 'WHVS_Start9_Verified_Routes/branches.json')
assert len(branches) == 10 and all(r['status'] == 'certified' for r in branches)
assert max(r['steps']+r['radial_updates'] for r in branches) == 203
planar = read(V / 'WHVS_Planar_Target_Transfer/results.json')
assert len(planar) == 12 and all(r['status'] == 'certified' for r in planar)
assert len({r['start'] for r in planar}) == 4
entries = [r['steps']+r['radial_updates'] for r in planar]
assert (min(entries),max(entries)) == (199,211)
for target, bound in [('case1','4e-7'),('planar','2e-6')]:
    trials = read(V / f'WHVS_Pose_Estimation_Error/{target}_refined_trials.json')
    accepted = [r for r in trials if r['status']=='certified']
    assert max(D(r['translation_m']) for r in accepted) == D(bound)
    assert max(D(r['rotation_rad']) for r in accepted) == D(bound)
print('10 prescribed, 10 alternative, 12 planar and 2 bounded-error route summaries verified')
summary = read(ROOT / 'simulation_study/out/summary.json')
for model in ['baseline','realistic']:
    for geom, n in [('case1',10),('planar',4)]:
        for group, count in [('random',150),('certified',n)]:
            r = summary[model][f'{geom}|{group}|whvs']
            assert r['n'] == r['succ'] == count and r['vis_loss'] == 0
extra = read(ROOT / 'simulation_study/out/extra.json')
noisy = [r for r in extra if r['method']=='sched' and r['kw'].get('noisy')]
assert len(noisy) == 14 and all(r['min_margin'] > 0 for r in noisy)
print('State-based simulation counts and noisy scheduled visibility records verified')
print('Archived evidence verification passed.')
