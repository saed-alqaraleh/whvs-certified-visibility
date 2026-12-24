"""Prespecified local perturbations of the two known bounded-scalar failures."""
from collections import Counter
import json
import numpy as np
from heldout import HERE, run
from stress import WRONG
from scipy.optimize import brentq
from stress import margin

def main():
    archived={r['start']:r['initial'] for r in json.loads((HERE/'previous_stress.json').read_text())}
    rng=np.random.default_rng(20261117)
    starts=[]
    for index in [8,9]:
        direction=np.array(archived[index])-WRONG
        for _ in range(4):
            delta=rng.normal(size=6)
            delta*=.01/np.linalg.norm(delta)
            ray=direction+delta
            t=brentq(lambda t:margin(WRONG+t*ray)[0]-.002,0.,1.5)
            pose=WRONG+t*ray
            assert margin(pose)[1]>.15
            starts.append(dict(original_start=index,initial=pose.tolist()))
    with (HERE/'neighborhoods.jsonl').open('w') as out:
        for controller,cap in [('scalar',25),('scalar',50),('fallback',25),('fixed',25),('fixed',10000),('adaptive',None)]:
            group=[]
            for i,start in enumerate(starts):
                row=dict(start=i,controller=controller,cap=cap,**start,**run(start['initial'],controller,cap))
                group.append(row)
                out.write(json.dumps(row,separators=(',',':'))+'\n')
                out.flush()
            print(controller,cap,Counter(r['outcome'] for r in group),sum(r['qp_steps'] for r in group),flush=True)

if __name__=='__main__':
    main()
