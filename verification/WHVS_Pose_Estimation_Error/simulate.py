"""Numerical stress test for the same routes under constant or varying errors."""
import json
from pathlib import Path
import numpy as np
from model import POINTS, FOV, field, features

HERE=Path(__file__).resolve().parent

def main():
    rng=np.random.default_rng(20261119)
    records=[]
    for case in ['case1','planar']:
        data=json.loads((HERE/(case+'_route.json')).read_text())
        points=np.array(data.get('geometry',POINTS),dtype=float)
        weights=[(float(a)+float(b))/2 for a,b in data['schedule']]
        weights += [0]*data['radial_updates'] +[25]*100
        for level in [1e-6,1e-5,1e-4,1e-3,1e-2]:
            for trial in range(12):
                x=np.array(data['start'])
                bias=level*rng.choice([-1,1],size=6)
                mode='constant' if trial<6 else 'changing'
                minimum=1.
                boundary=False
                entry=None
                for step,rho in enumerate(weights):
                    error=bias if mode=='constant' else level*rng.choice([-1,1],size=6)
                    v=field(x+error,rho,points)
                    for t in [.005,.01,.015,.02]:
                        y,p=features(x+t*v,points)
                        minimum=min(minimum,float(np.min(FOV-abs(y.reshape(-1,2)))))
                        if minimum<=0 or p[:,2].min()<=0:
                            boundary=True
                            break
                    if boundary:break
                    x=x+.02*v
                    if step==len(weights)-101:entry=float(np.linalg.norm(x))
                records.append(dict(case=case,level=level,trial=trial,mode=mode,
                                    boundary=boundary,minimum_sampled_margin=minimum,
                                    terminal_switch_norm=entry,final_norm=float(np.linalg.norm(x))))
    (HERE/'simulations.json').write_text(json.dumps(records,indent=2))
    for case in ['case1','planar']:
        for level in [1e-6,1e-5,1e-4,1e-3,1e-2]:
            rows=[r for r in records if r['case']==case and r['level']==level]
            print(case,level,sum(r['boundary'] for r in rows),min(r['minimum_sampled_margin'] for r in rows),flush=True)

if __name__=='__main__':main()
