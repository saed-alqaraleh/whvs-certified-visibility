import json, numpy as np, collections
O='out/'
M=['whvs','fixed25','ibvs','pbvs','2.5d','switch','qp']
def ok(a,noisy=False):
    if noisy: return a['outcome'] in ('goal','no_convergence') and a['final_norm']<0.01
    return a['outcome']=='goal'
def grp(r,g,b): return [a for a in r if a['geom']==g and (a['bin']==b if b!='random' else a['bin']!='certified')]
S={}
for name,noisy in (('baseline',False),('realistic',True)):
    r=json.load(open(O+name+'.json')); S[name]={}
    for g in ('case1','planar'):
        for b in ('random','certified'):
            for m in M:
                x=[a for a in grp(r,g,b) if a['method']==m]
                k=[a for a in x if ok(a,noisy)]
                S[name][f'{g}|{b}|{m}']=dict(n=len(x),succ=len(k),
                    vis_loss=sum(a['outcome']=='visibility_loss' for a in x),
                    min_margin_px=float(np.min([a['min_margin'] for a in k]))*800 if k else None,
                    t1cm_med=float(np.median([a['t_1cm'] for a in k if a['t_1cm'] is not None])) if k else None,
                    path_med=float(np.median([a['path_m'] for a in k])) if k else None,
                    final_med=float(np.median([a['final_norm'] for a in k])) if k else None)
# failures by bin (random) for baseline
r=json.load(open(O+'baseline.json'))
S['bins']={f'{g}|{b}|{m}':sum(ok(a) for a in r if a['geom']==g and a['bin']==b and a['method']==m)
           for g in ('case1','planar') for b in ('0.002-0.01','0.01-0.05','0.05-1.0') for m in M}
S['ibvs_fail_final']=[round(a['final_norm'],3) for a in r if a['method']=='ibvs' and a['outcome']!='goal']
s=json.load(open(O+'sensitivity.json')); S['sens']={}
for key in [('whvs','T',.01),('whvs','T',.04),('whvs','T',.06),('qp','T',.01),('qp','T',.04),('qp','T',.06),('whvs','rho1',25.),('whvs','rho1',100.)]:
    for b in ('random','certified'):
        x=[a for a in s if a['method']==key[0] and a.get(key[1])==key[2] and (a['bin']=='certified')==(b=='certified')]
        S['sens'][f'{key[0]}|{key[1]}={key[2]}|{b}']=dict(n=len(x),succ=sum(ok(a) for a in x),
            min_margin_px=float(np.min([a['min_margin'] for a in x if ok(a)]))*800 if any(ok(a) for a in x) else None)
p=json.load(open(O+'perturb.json')); S['perturb']={}
for h in ('h=0.0001','h=0.001','h=0.01','h=0.05'):
    for g in ('case1','planar'):
        x=[a for a in p if a['bin']==h and a['geom']==g]
        S['perturb'][f'{g}|{h}']=dict(n=len(x),succ=sum(ok(a) for a in x),min_margin_px=float(np.min([a['min_margin'] for a in x]))*800)
h=json.load(open(O+'hold.json')); b=json.load(open(O+'baseline.json'))
bw={(a['geom'],a['bin'],a['idx']):a for a in b if a['method']=='whvs'}
d=[(a['bin']=='certified',a['geom'],ok(a),a['min_margin']-bw[(a['geom'],a['bin'],a['idx'])]['min_margin'],a['t_goal'],bw[(a['geom'],a['bin'],a['idx'])]['t_goal']) for a in h]
S['hold']=dict(succ=sum(x[2] for x in d),n=len(d),
   cert_margin_change_px=[float(min(x[3] for x in d if x[0]))*800,float(max(x[3] for x in d if x[0]))*800],
   all_margin_change_px=[float(min(x[3] for x in d))*800,float(max(x[3] for x in d))*800])
S['phase1_updates_cert']=[a['phase1'] for a in b if a['method']=='whvs' and a['bin']=='certified']
json.dump(S,open(O+'summary.json','w'),indent=1)
for k,v in S.items():
    if isinstance(v,dict):
        print('==',k)
        for kk,vv in v.items(): print(' ',kk,vv)
    else: print('==',k,v)
