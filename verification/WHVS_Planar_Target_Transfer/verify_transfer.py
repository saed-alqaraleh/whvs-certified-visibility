"""Verify a direct ratio-zero visibility violation for each selected center."""
import json
import numpy as np
from second import HERE, geometry
from certify import I, project

def main():
    starts=json.loads((HERE/'screen.json').read_text())['starts']
    rows=[]
    for n,s in enumerate(starts):
        start=np.array(s['initial'])
        step=min(range(301),key=lambda k:geometry((.98**k)*start)[0])
        x=[I(repr(v)) for v in s['initial']]
        projected,_=project(x,scale=I('.98')**step)
        margins=[I('.8' if i%2==0 else '.7')-abs(y) for i,y in enumerate(projected)]
        bound=min(t.b for t in margins)
        assert bound<0
        rows.append(dict(start=n,update=step,visibility_margin_upper=str(bound)))
    (HERE/'radial_counterexamples.json').write_text(json.dumps(rows,indent=2))
    print(rows)
if __name__=='__main__': main()
