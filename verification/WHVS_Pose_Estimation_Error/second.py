"""Plane target transfer test. Screen nominally, then certify entire holds."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from interval_ad import I, Q
from oriented import prove
from model import FOV, error_jac, features, field

HERE=Path(__file__).resolve().parent
TARGET=[['-.55','-.40','2.40'],['.55','-.40','2.40'],
        ['.55','.40','2.40'],['-.55','.40','2.40']]
POINTS=np.array(TARGET,dtype=float)
# All imported verification functions refer to this same list object.
Q[:]=[[I(v) for v in row] for row in TARGET]
DT=.02
LIMIT=np.tile(FOV,4)

def geometry(x):
    image,positions=features(x,POINTS)
    return float((LIMIT-abs(image)).min()),float(positions[:,2].min())

def slack(x,rho):
    e,J=error_jac(x,POINTS)
    y=features(x,POINTS)[0]
    v=field(x,rho,POINTS)
    return min(np.min(5*(LIMIT-y)-J@v),np.min(5*(LIMIT+y)+J@v),
               -x@v-.2*(x@x))

def nominal(start,rho):
    x=start.copy()
    for k in range(61):
        if k and min(geometry(t*x)[0] for t in np.linspace(0,1,41))>.004:
            return k+2
        if slack(x,rho)<.0001:return None
        v=field(x,rho,POINTS)
        for t in [.005,.01,.015,.02]:
            m,z=geometry(x+t*v)
            if m<=0 or z<=.15:return None
        x=x+DT*v
    return None

def screen():
    rng=np.random.default_rng(20261118)
    accepted=[]
    trial=0
    for trial in range(1,1501):
        x=np.r_[rng.uniform(-1.35,1.35,3),rng.uniform(-1.2,1.2,3)]
        rotation=Rotation.from_rotvec(x[3:]).as_matrix()
        _,p=features(x,POINTS)
        if p[:,2].min()<=.35:continue
        direction=int(rng.integers(0,2))
        other=1-direction
        if np.max(abs(p[:,other]/p[:,2]))>=FOV[other]-.005:continue
        lower=np.max(p[:,direction]-(FOV[direction]-.002)*p[:,2])
        upper=np.min(p[:,direction]+(FOV[direction]-.002)*p[:,2])
        if lower>=upper:continue
        x[:3]+=rotation[:,direction]*(lower if rng.integers(0,2)==0 else upper)
        if min(geometry(t*x)[0] for t in np.linspace(0,1,81))>-.002:continue
        candidates={r:nominal(x,r) for r in [35,40,50]}
        candidates={r:n for r,n in candidates.items() if n is not None}
        if 50 not in candidates or len(candidates)<2:continue
        row=dict(draw=trial,initial=x.tolist(),first_slack25=float(slack(x,25)),routes=candidates)
        accepted.append(row)
        print('screened',row,flush=True)
        if len(accepted)==4:break
    return accepted,trial

def main():
    accepted,draws=screen()
    (HERE/'screen.json').write_text(json.dumps(dict(points=TARGET,draws=draws,starts=accepted),indent=2))
    rows=[]
    for index,start in enumerate(accepted):
        for rho,steps in start['routes'].items():
            lo=str(rho) if rho<50 else '49.999'
            hi=f'{rho}.001' if rho<50 else '50'
            row=dict(start=index,draw=start['draw'],interval=[lo,hi],steps=steps,half_width='1e-6')
            try:
                ans=prove(start['initial'],'1e-6','0',steps=steps,schedule=[(lo,hi)]*steps)
            except (ValueError,AssertionError,ZeroDivisionError) as exc:
                row.update(status='inconclusive',reason=str(exc))
            else:
                row.update(status='certified',radial_updates=ans['radial_updates'])
                ans['geometry']=TARGET
                ans['schedule']=[(lo,hi)]*steps
                (HERE/f'certificate_{index}_{rho}.json').write_text(json.dumps(ans,indent=2))
            rows.append(row)
            (HERE/'results.json').write_text(json.dumps(rows,indent=2))
            print(row,flush=True)

if __name__=='__main__':
    main()
