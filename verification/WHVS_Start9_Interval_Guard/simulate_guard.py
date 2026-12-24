"""Illustrate the guarded choices at the center of the verified start box."""
import json
import re
import numpy as np
from guard import HERE
from model import FOV, features, field

def interval(text):
    lo,hi=re.fullmatch(r'\[([^,]+), ([^\]]+)\]',text).groups()
    return float(lo),float(hi)

def main():
    import sys
    name=sys.argv[1] if len(sys.argv)>1 else 'refined_5'
    cert=json.loads((HERE/(name+'.json')).read_text())
    x=np.array(cert['start'])
    u=x[:3]/np.linalg.norm(x[:3])
    rows=[]
    phase=[interval(r['weights']) for r in cert['first_phase']]
    phase.extend([(0.,0.)]*cert['radial_updates'])
    for k,(lo,hi) in enumerate(phase):
        y=features(x)[0]
        d=min(np.tile(FOV,4)-abs(y))
        lateral=x[:3]-u*(u@x[:3])
        preferred=np.exp(np.clip(2*np.log(2)+(lateral@lateral)/.05**2-(d/.025)**2,-700,np.log(50)))
        # Clamp in the certified range. The backup is its upper endpoint.
        selected=float(np.clip(preferred,lo,hi))
        x=x+.02*field(x,selected)
        rows.append(dict(update=k,preferred=float(preferred),selected=selected,backup=hi,
                         different=bool(abs(selected-hi)>1e-8),next_norm=float(np.linalg.norm(x))))
    assert np.linalg.norm(x)<.06
    output=dict(certificate=name,updates_to_terminal=len(rows),distinct_choices=sum(r['different'] for r in rows),trace=rows)
    (HERE/'guard_trace.json').write_text(json.dumps(output,indent=2))
    print(output['updates_to_terminal'],output['distinct_choices'])

if __name__=='__main__':
    main()
