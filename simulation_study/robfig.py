import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open('makefigs.py').read().split('T=json.load')[0])   # shared style
r=json.load(open('out/robust.json'))
kept=lambda a:a['outcome'] not in ('visibility_loss','divergence','solver_failure') and a['final_norm']<1.0
def rate(m,cond,border=True):
    x=[a for a in r if a['method']==m and a['cond']==cond and ((a['bin']=='certified')==border)]
    return 100*sum(kept(a) for a in x)/len(x)
def lat(l): return {'latency':l} if l!=1 else {'sigma_px':0.5}
sweeps=[('Image noise $\\sigma$ (px)',[0,.5,1,2,3],lambda v:{'sigma_px':float(v)}),
        ('Command latency (updates)',[0,1,2,3],lat),
        ('Focal-length error (%)',[-10,-5,0,5,10],lambda v:{'focal_err':v/100} if v else {'sigma_px':0.5})]
ms=[('sched','-','o'),('whvs','--','s'),('qp','-','^'),('fixed25','-','D'),('2.5d','-','v')]
fig,axs=plt.subplots(1,4,figsize=(7.1,2.2))
for ax,(lab,vals,f) in zip(axs[:3],sweeps):
    for m,ls,mk in ms:
        ax.plot(vals,[rate(m,f(v)) for v in vals],ls,marker=mk,ms=3.5,lw=1.1,color=COL[m],label=NAME[m] if m!='whvs' else 'State-based WHVS')
    ax.set_xlabel(lab); ax.set_ylim(-5,105); clean(ax); ax.grid(axis='y',color=GRID,lw=.5)
axs[0].set_ylabel('Visibility kept, border starts (%)')
ax=axs[3]
for m,ls,mk in ms[:3]:
    med=[np.median([a['final_t_mm'] for a in r if a['method']==m and a['cond']=={'sigma_px':float(v)} and kept(a)]) for v in [0,.5,1,2,3]]
    ax.plot([0,.5,1,2,3],med,ls,marker=mk,ms=3.5,lw=1.1,color=COL[m])
ax.set_xlabel('Image noise $\\sigma$ (px)'); ax.set_ylabel('Median final transl. error (mm)'); clean(ax); ax.grid(axis='y',color=GRID,lw=.5)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=5,fontsize=7,bbox_to_anchor=(.5,1.0),handlelength=2)
fig.tight_layout(pad=.4,rect=(0,0,1,.87)); fig.savefig(F+'robust.pdf'); fig.savefig(F+'robust.png',dpi=150); plt.close(fig)
