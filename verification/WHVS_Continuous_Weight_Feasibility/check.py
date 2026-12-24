"""Compare interval classifications to direct velocity solves."""
import json
import numpy as np
from scipy.optimize import brentq
from model import features,error_jac
from heldout import HERE, inequalities
from intervals import feasible_intervals, velocity

def main():
    ratios=np.r_[0,np.geomspace(.001,1e4,1000)]
    goal=features(np.zeros(6))[0]
    rows=[]
    for source in ['starts.json','old_starts_audit.json']:
        if source=='starts.json':
            states=[r['initial'] for r in json.loads((HERE/source).read_text())]
        else:
            base={r['start']:r['initial'] for r in json.loads((HERE/'previous_stress.json').read_text())}
            states=[base[i] for i in [8,9]]
        for x in map(np.array,states):
            e,J=error_jac(x)
            A,b=inequalities(x,J,e,goal)
            boxes=feasible_intervals(x,J,e,A,b,1e4)
            predicted=np.array([any(l<=r<=h for l,h in boxes) for r in ratios])
            v=np.linalg.solve(np.eye(6)+ratios[:,None,None]*(J.T@J),
                              -(x+ratios[:,None]*(J.T@e))[...,None])[...,0]
            slack=(v@A.T-b).min(1)
            away=abs(slack)>1e-8
            assert np.all(predicted[away]==(slack[away]>0))
            exact=None
            if source=='old_starts_audit.json':
                exact=brentq(lambda r:np.min(A@velocity(x,J,e,r)-b),25,50,xtol=1e-12)
                assert abs(exact-boxes[0][0])<1e-8
            rows.append(dict(source=source,checked_ratios=int(away.sum()),intervals=boxes,
                             direct_brent_lower_endpoint=exact))
    (HERE/'checks.json').write_text(json.dumps(rows,indent=2))
    print(len(rows),'direct classifications passed')

if __name__=='__main__':
    main()
