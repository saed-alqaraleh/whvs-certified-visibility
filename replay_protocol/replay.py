"""Characterize synchronized pose logs and replay effective errors at 50 Hz."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from model import FOV, POINTS, features, field

ROOT=Path(__file__).resolve().parent
DT=.02
POSE=('cx_m','cy_m','cz_m','rx_rad','ry_rad','rz_rad')

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def pose(row):
    out=np.array([float(row[k]) for k in POSE])
    if not np.isfinite(out).all() or np.linalg.norm(out[3:])>=np.pi:
        raise ValueError('Pose is non-finite or outside the principal chart')
    return out

def reference(rows,max_gap):
    times=np.array([float(row['time_s']) for row in rows])
    poses=np.array([pose(row) for row in rows])
    if len(times)<2 or not np.isfinite(times).all() or not np.all(np.diff(times)>0):
        raise ValueError('Reference timestamps must be finite and strictly increasing')
    if np.max(np.linalg.norm(np.diff(poses[:,3:],axis=0),axis=1))>1:
        raise ValueError('Reference rotation coordinates jump by over 1 radian')
    def evaluate(t):
        i=np.searchsorted(times,t)
        if i<len(times) and times[i]==t:
            return poses[i]
        if i==0 or i==len(times) or times[i]-times[i-1]>max_gap:
            raise ValueError(f'Reference unavailable within allowed gap at t={t:.9f}')
        alpha=(t-times[i-1])/(times[i]-times[i-1])
        return (1-alpha)*poses[i-1]+alpha*poses[i]
    return evaluate

def stats(values):
    if len(values)==0:return None
    a=np.asarray(values)
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.quantile(a,.95)),
                max=float(np.max(a)),rms=float(np.sqrt(np.mean(a*a))))

def normstats(values):
    e=np.asarray(values).reshape(-1,6)
    if not len(e):return None
    return dict(translation_m=stats(np.linalg.norm(e[:,:3],axis=1)),
                rotation_chart_deg=stats(np.rad2deg(np.linalg.norm(e[:,3:],axis=1))),
                signed_component_mean=e.mean(axis=0).tolist(),component_max_abs=abs(e).max(axis=0).tolist())

def run(case,ref_rows,est_rows,t0,max_age,max_ref_gap,terminal_updates,weights_choice):
    ref=reference(ref_rows,max_ref_gap)
    packets=[]
    for row in est_rows:
        capture,arrival=map(float,(row['capture_s'],row['arrival_s']))
        if not np.isfinite([capture,arrival]).all() or arrival<capture:
            raise ValueError('Capture and arrival times invalid or unsynchronized')
        if row['valid'] not in ('0','1'):
            raise ValueError('valid must be 0 or 1')
        packets.append((arrival,capture,pose(row) if row['valid']=='1' else None))
    if any(packets[i][0]<packets[i-1][0] for i in range(1,len(packets))):
        raise ValueError('Estimator rows must be ordered by arrival time')
    c=json.loads((ROOT/(case+'_route.json')).read_text())
    x=np.array(c['start'])
    points=np.array(c.get('geometry',POINTS),dtype=float)
    weights=[float(a) if weights_choice=='lower' else (float(a)+float(b))/2
             if weights_choice=='midpoint' else float(b) for a,b in c['schedule']]
    weights.extend([0.]*c['radial_updates'])
    terminal_switch=len(weights)
    weights.extend([25.]*terminal_updates)
    cursor=0
    latest=None
    rows=[]
    errors=[]
    measurement=[]
    interruption=None
    minimum=float('inf')
    entry=None
    for k,rho in enumerate(weights):
        tick=t0+k*DT
        truth=ref(tick)
        while cursor<len(packets) and packets[cursor][0]<=tick+1e-12:
            packet=packets[cursor]
            if latest is None or packet[1]>=latest[1]:
                latest=packet
            cursor+=1
        age=None if latest is None else tick-latest[1]
        valid=latest is not None and latest[2] is not None and age<=max_age+1e-12
        reference_image,reference_points=features(truth,points)
        if reference_points[:,2].min()<=0:
            raise ValueError(f'Invalid reference depth at t={tick:.9f}')
        reference_margin=float(np.min(FOV-abs(reference_image.reshape(-1,2))))
        row=dict(update=k,tick_s=tick,ratio=rho,reference_pose=truth.tolist(),
                 reference_visibility_margin=reference_margin,
                 capture_s=None if latest is None else latest[1],
                 arrival_s=None if latest is None else latest[0],age_s=age,
                 acquisition_to_delivery_s=None if latest is None else latest[0]-latest[1],
                 state='valid' if valid else 'no_packet' if latest is None else
                       'invalid_packet' if latest[2] is None else 'stale_packet')
        if k==terminal_switch and interruption is None:entry=float(np.linalg.norm(x))
        if valid:
            raw=latest[2]-ref(latest[1])
            effective=latest[2]-truth
            row.update(capture_residual=raw.tolist(),effective_residual=effective.tolist())
            errors.append(effective)
            measurement.append(raw)
        if not valid and interruption is None:
            interruption=dict(outcome='dropout_stop',update=k,packet_state=row['state'])
        if interruption is None:
            y=x+effective
            if np.linalg.norm(y[3:])>=np.pi:
                interruption=dict(outcome='chart_exit',update=k)
                rows.append(row)
                continue
            v=field(y,rho,points)
            hold_minimum=float("inf")
            for j in range(11):
                time=DT*j/10
                candidate=x+time*v
                if np.linalg.norm(candidate[3:])>=np.pi:
                    interruption=dict(outcome='chart_exit',update=k,hold_time_s=time)
                    break
                pixels,pc=features(candidate,points)
                if min(pc[:,2])<=0:
                    interruption=dict(outcome='nonpositive_depth',update=k,hold_time_s=time)
                    break
                margin=float(np.min(FOV-abs(pixels.reshape(-1,2))))
                hold_minimum=min(hold_minimum,margin)
                minimum=min(minimum,margin)
                if margin<=0:
                    interruption=dict(outcome='sampled_visibility_loss',update=k,hold_time_s=time)
                    break
            row['sampled_hold_visibility_margin']=hold_minimum if np.isfinite(hold_minimum) else None
            if interruption is None:
                x=candidate
                row['simulated_successor']=x.tolist()
        rows.append(row)
    delivery=[a-c for a,c,p in packets if p is not None and t0<=a<=t0+(len(weights)-1)*DT]
    summary=dict(case=case,update_period_s=DT,scheduled_ticks=len(weights),simulated_holds=sum('simulated_successor' in row for row in rows),
                 weight_choice=weights_choice,configured_max_age_s=max_age,
                 capture_residual=normstats(measurement),effective_residual=normstats(errors),
                 valid_packet_delivery_latency_s=stats(delivery),
                 valid_tick_estimate_age_s=stats([r['age_s'] for r in rows if r['state']=='valid']),
                 tick_states={s:sum(r['state']==s for r in rows) for s in sorted({r['state'] for r in rows})},
                 outcome='completed' if interruption is None else interruption['outcome'],interruption=interruption,
                 minimum_sampled_visibility_margin=None if not np.isfinite(minimum) else minimum,
                 terminal_switch_pose_norm=entry,
                 final_normalized_pose_norm=float(np.linalg.norm(x)) if interruption is None else None,
                 final_translation_m=float(np.linalg.norm(x[:3])) if interruption is None else None,
                 final_rotation_chart_deg=float(np.rad2deg(np.linalg.norm(x[3:]))) if interruption is None else None)
    edge=[r for r in rows if r['reference_visibility_margin']<=.02]
    summary['near_edge_reference_margin_threshold']=.02
    summary['near_edge_ticks']=len(edge)
    summary['near_edge_invalid_ticks']=sum(r['state']!='valid' for r in edge)
    summary['near_edge_effective_residual']=normstats([r['effective_residual'] for r in edge if r['state']=='valid'])
    streak=longest=0
    for row in rows:
        streak=0 if row['state']=='valid' else streak+1
        longest=max(streak,longest)
    summary['longest_invalid_streak_s']=longest*DT
    return summary,rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=['case1','planar'])
    for name in ['reference','estimator','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--start-s',type=float,required=True)
    p.add_argument('--max-age-s',type=float,required=True)
    p.add_argument('--max-reference-gap-s',type=float,required=True)
    p.add_argument('--terminal-updates',type=int,default=100)
    p.add_argument('--weight-choice',choices=['lower','midpoint','upper'],default='midpoint')
    args=p.parse_args()
    if args.max_age_s<=0 or args.max_reference_gap_s<=0 or args.terminal_updates<1:p.error('Limits must be positive')
    summary,rows=run(args.case,read(args.reference),read(args.estimator),args.start_s,args.max_age_s,
                     args.max_reference_gap_s,args.terminal_updates,args.weight_choice)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    (args.out/'ticks.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
