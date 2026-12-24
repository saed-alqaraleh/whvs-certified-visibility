"""Synthetic tests only. No instrument or estimator measurements are used."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import numpy as np
from model import field, POINTS
from replay import ROOT, POSE, run, read

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def synthetic(case, dropout=False):
    c=json.loads((ROOT/(case+'_route.json')).read_text())
    points=np.array(c.get('geometry',POINTS),dtype=float)
    x=np.array(c['start'])
    weights=[(float(l)+float(h))/2 for l,h in c['schedule']]+[0]*c['radial_updates']+[25]*100
    ref=[];est=[]
    for i,rho in enumerate(weights):
        ref.append(dict(time_s=i*.02,**dict(zip(POSE,x))))
        measured=x.copy()
        if i>0:measured[0]+=1e-6
        est.append(dict(capture_s=i*.02,arrival_s=i*.02,
                        valid=str(int(not dropout or i!=5)),**dict(zip(POSE,measured))))
        x=x+.02*field(x,rho,points)
    return ref,est

def main():
    records=[]
    with TemporaryDirectory() as folder:
        folder=Path(folder)
        for case in ['case1','planar']:
            for drop in [False,True]:
                ref,est=synthetic(case,drop)
                write(folder/'ref.csv',ref);write(folder/'est.csv',est)
                s,_=run(case,read(folder/'ref.csv'),read(folder/'est.csv'),0,.04,.021,100,'midpoint')
                assert s['outcome']==('dropout_stop' if drop else 'completed')
                if drop:assert s['interruption']['update']==5
                else:assert s['final_normalized_pose_norm']<.02 and s['minimum_sampled_visibility_margin']>0
                records.append(dict(synthetic=True,dropout_injected=drop,**s))
        ref,est=synthetic('case1')
        # Retain an initial packet so the 5 ms latency case starts with data.
        for row in est[1:]:row['arrival_s']+=.005
        write(folder/'ref.csv',ref);write(folder/'est.csv',est)
        s,_=run('case1',read(folder/'ref.csv'),read(folder/'est.csv'),0,.04,.021,100,'midpoint')
        assert abs(s['valid_packet_delivery_latency_s']['p95']-.005)<1e-10
        assert s['effective_residual']['translation_m']['max']>s['capture_residual']['translation_m']['max']
        records.append(dict(synthetic=True,latency_injected_s=.005,**s))
    (ROOT/'synthetic_smoke_results.json').write_text(json.dumps(records,indent=2))
    print([(r['case'],r['outcome']) for r in records])

if __name__=='__main__':main()
