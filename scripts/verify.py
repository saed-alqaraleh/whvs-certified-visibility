"""Read-only integrity and archived-record checks; not interval regeneration."""
from pathlib import Path
import ast, hashlib, json
from decimal import Decimal
ROOT=Path(__file__).resolve().parents[1]
for line in (ROOT/'SHA256SUMS').read_text().splitlines():
    digest, name=line.split('  ',1)
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
for p in ROOT.rglob('*.py'):
    ast.parse(p.read_text(),filename=str(p))
v=ROOT/'verification'
def read(p): return json.loads(p.read_text())
case=sorted((v/'WHVS_Sampled_Visibility_Certificate').glob('certificate_*.json'))
assert len(case)==10
for p in case:
    r=read(p)['route']; assert Decimal(str(r['half_width']))==Decimal('1e-7')
    assert 201<=r['initial_ratio_50_updates']+r['updates_at_ratio_zero']<=204
branches=read(v/'WHVS_Start9_Verified_Routes/branches.json')
assert len(branches)==10 and all(r['status']=='certified' for r in branches)
planar=read(v/'WHVS_Planar_Target_Transfer/results.json')
assert len(planar)==12 and all(r['status']=='certified' for r in planar)
for target,bound in [('case1','4e-7'),('planar','2e-6')]:
    trials=read(v/f'WHVS_Pose_Estimation_Error/{target}_refined_trials.json')
    assert any(r['status']=='certified' and Decimal(r['translation_m'])==Decimal(bound) for r in trials)
print('Integrity, syntax and selected archived-record checks passed.')
