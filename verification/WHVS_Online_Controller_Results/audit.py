"""Check whether a single constraint excludes every ratio in [0,25]."""
from pathlib import Path
import json
import numpy as np
from model import FOV, features, image_jacobian

HERE=Path(__file__).resolve().parent
goal=features(np.zeros(6))[0]
data=json.loads((HERE/'results.json').read_text())
records=[]
for run in data:
    if run['outcome']!='scalar_grid_empty' or run['cap']!=25:
        continue
    x=np.array(run['trace'][-1][1:7])
    image=features(x)[0]
    J=image_jacobian(x)
    limits=np.tile(FOV,len(image)//2)
    A=np.vstack((-J,J,-x))
    lower=np.r_[-5*np.r_[limits-image,limits+image],.2*(x@x)]
    B=J.T@J
    b=J.T@(image-goal)
    ratios=np.linspace(0,25,25001)
    v=np.linalg.solve(np.eye(6)+ratios[:,None,None]*B,
                      -(x+ratios[:,None]*b)[...,None])[...,0]
    # v'(rho)=-(I+rho B)^(-2)(b-Bx), and B is positive semidefinite.
    # Bound every inter-grid slack using the distance to its nearest grid point.
    upper=(v@A.T-lower).max(axis=0)+.0005*np.linalg.norm(A,axis=1)*np.linalg.norm(b-B@x)
    i=int(np.argmin(upper))
    records.append(dict(start=run['start'],dt=run['dt'],time=run['time'],
                        constraint=i,slack_upper_estimate=float(upper[i])))
(HERE/'audit.json').write_text(json.dumps(records,indent=2))
print(records)
