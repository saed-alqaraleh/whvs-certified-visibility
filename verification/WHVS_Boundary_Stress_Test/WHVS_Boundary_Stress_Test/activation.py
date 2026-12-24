"""Force entry into the verified weight range via the Gaussian prefactor."""
from stress import *
from collections import Counter
def run_activation():
    rows=[]
    for index,(family,x) in enumerate(starts()):
        direction=x[:3]/np.linalg.norm(x[:3])
        sd=.002
        # Path deviation is zero initially. Set the prefactor so rho(0)=10,000.
        sr=sd*np.exp((np.log(HIGH)+(margin(x)[0]/sd)**2)/2)
        fn=schedule(direction,sd,sr,'common_sum')
        assert np.isclose(fn(x),np.log(HIGH))
        result=simulate(x,fn,step=.035,resolve_initial=True)
        rows.append(dict(start=index,family=family,initial=x.tolist(),sd=sd,sr=sr,**result))
    return rows
if __name__=='__main__':
    rows=run_activation()
    (HERE/'activation.json').write_text(json.dumps(rows,indent=2))
    print(Counter(r['outcome'] for r in rows))
