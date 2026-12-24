"""Run a frozen trial manifest and write per-trial plots and decision metrics."""
import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from replay import run, read

def plot(rows,path,interruption):
    t=np.array([r['tick_s']-rows[0]['tick_s'] for r in rows])
    invalid=[i for i,r in enumerate(rows) if r['state']!='valid']
    fig,ax=plt.subplots(4,1,sharex=True,figsize=(8,8),layout='constrained')
    for key,label in [('capture_residual','Capture'),('effective_residual','Effective')]:
        e=np.array([r.get(key,[np.nan]*6) for r in rows])
        ax[0].plot(t,1000*np.linalg.norm(e[:,:3],axis=1),label=label)
        ax[1].plot(t,np.rad2deg(np.linalg.norm(e[:,3:],axis=1)),label=label)
    ax[0].legend()
    ax[2].plot(t,[np.nan if r['age_s'] is None else 1000*r['age_s'] for r in rows])
    ax[3].plot(t,[r.get('sampled_hold_visibility_margin') if r.get('sampled_hold_visibility_margin') is not None else np.nan for r in rows])
    ax[3].axhline(0,color='k',lw=.7)
    for a,label in zip(ax,['Translation (mm)','Rotation chart (deg)','Estimate age (ms)','Image margin']):
        a.set_ylabel(label)
        for i in invalid:a.axvline(t[i],color='gray',alpha=.15)
        if interruption:a.axvline(t[interruption['update']],color='red',ls='--')
        a.grid(alpha=.2)
    ax[-1].set_xlabel('Time from start (s)')
    fig.savefig(path,dpi=150)
    plt.close(fig)

def run_manifest(path,out):
    cfg=json.loads(path.read_text())
    gates=cfg['acceptance']
    keys=['min_sampled_margin','max_final_translation_m','max_final_rotation_chart_deg','max_interruption_rate']
    if any(gates.get(k) is None for k in keys):
        raise ValueError('Set all acceptance thresholds before running the study')
    if not all(np.isfinite(float(gates[k])) for k in keys):
        raise ValueError('Acceptance thresholds must be finite')
    if (min(gates[k] for k in keys[:3])<0 or not 0<=gates[keys[3]]<=1):
        raise ValueError('Tolerance out of range')
    out.mkdir(parents=True,exist_ok=True)
    (out/'manifest_used.json').write_text(json.dumps(cfg,indent=2))
    table=[]
    seen=set()
    for t in cfg['trials']:
        ident=t['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',ident) or ident in seen:
            raise ValueError('Invalid or duplicate trial ID')
        seen.add(ident)
        row=dict(id=ident,route=t['route'],speed=t['speed'])
        if t.get('exclude_reason'):
            row.update(outcome='excluded',reason=t['exclude_reason'])
        else:
            directory=out/ident
            directory.mkdir(exist_ok=True)
            try:
                if t['route'] not in ('case1','planar') or t.get('weight_choice','midpoint') not in ('lower','midpoint','upper'):
                    raise ValueError('Invalid route or weight choice')
                if (not all(np.isfinite(float(t[k])) for k in ('start_s','max_age_s','max_reference_gap_s'))
                        or t['max_age_s']<=0 or t['max_reference_gap_s']<=0 or t.get('terminal_updates',100)<1):
                    raise ValueError('Invalid timestamp limits or terminal horizon')
                s,trace=run(t['route'],read(path.parent/t['reference']),read(path.parent/t['estimator']),
                            t['start_s'],t['max_age_s'],t['max_reference_gap_s'],
                            t.get('terminal_updates',100),t.get('weight_choice','midpoint'))
            except (OSError,KeyError,ValueError,TypeError) as e:
                row.update(outcome='input_error',reason=str(e))
            else:
                for name,result in [('summary',s),('ticks',trace)]:
                    (directory/(name+'.json')).write_text(json.dumps(result,indent=2))
                plot(trace,directory/'diagnostics.png',s['interruption'])
                row.update(outcome=s['outcome'],margin=s['minimum_sampled_visibility_margin'],
                           translation_m=s['final_translation_m'],rotation_chart_deg=s['final_rotation_chart_deg'])
                if s['outcome']=='completed':
                    row['meets_thresholds']=bool(row['margin']>=gates[keys[0]]
                        and row['translation_m']<=gates[keys[1]]
                        and row['rotation_chart_deg']<=gates[keys[2]])
        table.append(row)
    with (out/'trial_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        w.writeheader();w.writerows(table)
    by_route={}
    for route in sorted({r['route'] for r in table}):
        rows=[r for r in table if r['route']==route]
        usable=[r for r in rows if r['outcome'] not in ('excluded','input_error')]
        completed=[r for r in usable if r['outcome']=='completed']
        rate=1-len(completed)/len(usable) if usable else None
        errors=sum(r['outcome']=='input_error' for r in rows)
        by_route[route]=dict(usable=len(usable),completed=len(completed),excluded=sum(r['outcome']=='excluded' for r in rows),
            input_errors=errors,interruption_rate=rate,
            numerical_criteria_met=bool(completed and not errors and rate<=gates[keys[3]]
                and all(r['meets_thresholds'] for r in completed)
                and not any(r['outcome'] in ('sampled_visibility_loss','nonpositive_depth','chart_exit') for r in usable)))
    (out/'route_summary.json').write_text(json.dumps(by_route,indent=2))
    # Added: the same decision per route AND speed, so slow (diagnostic) passes,
    # whose motion does not follow the route's 20 ms timing, are not pooled
    # with operating-speed passes.
    by_route_speed={}
    for route,speed in sorted({(r['route'],str(r['speed'])) for r in table}):
        rows=[r for r in table if r['route']==route and str(r['speed'])==speed]
        usable=[r for r in rows if r['outcome'] not in ('excluded','input_error')]
        completed=[r for r in usable if r['outcome']=='completed']
        rate=1-len(completed)/len(usable) if usable else None
        errors=sum(r['outcome']=='input_error' for r in rows)
        by_route_speed[f'{route}/{speed}']=dict(usable=len(usable),completed=len(completed),
            excluded=sum(r['outcome']=='excluded' for r in rows),input_errors=errors,interruption_rate=rate,
            numerical_criteria_met=bool(completed and not errors and rate<=gates[keys[3]]
                and all(r['meets_thresholds'] for r in completed)
                and not any(r['outcome'] in ('sampled_visibility_loss','nonpositive_depth','chart_exit') for r in usable)))
    (out/'route_speed_summary.json').write_text(json.dumps(by_route_speed,indent=2))
    return by_route

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    print(json.dumps(run_manifest(args.manifest,args.output),indent=2))
