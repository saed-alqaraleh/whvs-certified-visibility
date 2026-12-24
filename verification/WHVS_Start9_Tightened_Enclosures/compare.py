"""Matched ablation and nominal illustration for the selected certificate."""
import json
import numpy as np
from oriented import HERE, prove
from model import field, features, FOV

def main():
    cert=json.loads((HERE/'certificate_6.json').read_text())
    start=cert['start']
    try:
        proof=prove(start,'1e-6','.001',basis_mode='axis')
    except ValueError as e:
        axis=dict(status='inconclusive',reason=str(e))
    else:
        axis=dict(status='certified',radial_updates=proof['radial_updates'])
        (HERE/'axis_certificate.json').write_text(json.dumps(proof,indent=2))
    source=cert['certificate']
    x=np.array(start)
    unit=x[:3]/np.linalg.norm(x[:3])
    trace=[]
    for step in range(len(source)+cert['radial_updates']):
        y=features(x)[0]
        margin=min(np.tile(FOV,4)-abs(y))
        lateral=x[:3]-unit*(unit@x[:3])
        preference=np.exp(np.clip(2*np.log(2)+(lateral@lateral)/.05**2-(margin/.025)**2,-700,np.log(50)))
        rho=float(np.clip(preference,np.nextafter(49.999,50),50)) if step<len(source) else 0.
        trace.append(dict(step=step,pose=x.tolist(),preference=float(preference),selected=rho))
        x=x+.02*field(x,rho)
    assert np.linalg.norm(x)<.06
    def low(s):return float(s.split(',')[0][1:])
    margin=min([low(t['margin_lower']) for t in source]+[low(cert['radial']['margin_lower'])])
    result=dict(axis=axis,nominal_distinct_from_backup=sum(r['selected']<50-1e-8 for r in trace[:len(source)]),
                entry_norm=float(np.linalg.norm(x)),guaranteed_entry_seconds=.02*len(trace),
                preterminal_margin_lower=margin,trace=trace)
    (HERE/'comparison.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!='trace'})

if __name__=='__main__':
    main()
