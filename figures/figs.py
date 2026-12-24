import sys,json,numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,sys.argv[1])
from model import features, FOV
B=sys.argv[1].rstrip('/')+'/'
BLUE,ORANGE,INK,MUTED='#2a78d6','#eb6834','#222222','#8a8a85'
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6,'axes.edgecolor':MUTED,
 'xtick.color':INK,'ytick.color':INK,'xtick.major.width':0.6,'ytick.major.width':0.6,'pdf.fonttype':42,'axes.labelcolor':INK})
# ---------- Fig: equilibrium projections
xe=np.load('eq.npy')
sg,_=features(np.zeros(6)); sw,_=features(xe)
fig,ax=plt.subplots(figsize=(3.4,2.75))
ax.add_patch(plt.Rectangle((-FOV[0],-FOV[1]),2*FOV[0],2*FOV[1],fill=False,lw=1.0,ec=INK))
order=[0,1,2,3,0]
for s,c,m,lab in [(sg,BLUE,'o','Goal pose'),(sw,ORANGE,'s','Undesired equilibrium ($\\rho=10^4$)')]:
    P=s.reshape(-1,2)
    ax.plot(P[order,0],P[order,1],'-',color=c,lw=1.0,alpha=.55)
    ax.plot(P[:,0],P[:,1],m,color=c,ms=5,mec='white',mew=1.0,label=lab,ls='none')
    if c==BLUE:
        for i,(u,v) in enumerate(P): ax.annotate(str(i+1),(u,v),xytext=(-9,4),textcoords='offset points',fontsize=6.5,color=INK)
ax.set_xlim(-.9,.9); ax.set_ylim(-.78,.78); ax.set_aspect('equal')
ax.set_xlabel('Normalized image coordinate $u$'); ax.set_ylabel('Normalized image coordinate $v$')
ax.legend(loc='upper left',frameon=False,fontsize=7,handletextpad=.3,borderaxespad=1.2)
ax.text(.78,-.68,'image boundary',ha='right',va='bottom',fontsize=6.5,color=MUTED)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
fig.tight_layout(pad=.3); fig.savefig('equilibrium_image.pdf'); plt.close(fig)
# ---------- Fig: certificate margins
res=json.load(open(B+'results.json'))
lo=lambda s: float(str(s).strip('[]').split(',')[0])
fig,ax=plt.subplots(figsize=(3.4,2.75))
summary=[]
for i in range(10):
    c=json.load(open(B+f'certificate_{i}.json'))['route']
    tube=[lo(u['margin_lower']) for u in c['tube']]
    n1,n0=c['initial_ratio_50_updates'],c['updates_at_ratio_zero']
    rad=lo(c['radial']['margin_lower'])
    row=[r for r in res if r['fixture']==f'certificate_{i}.json' and r['method']=='scheduled'][0]
    tr=np.array(row['trace']); t=tr[:,0]; m=tr[:,7]
    hl=(i==9)
    a=1 if hl else .18
    ax.plot(t,m,'-',color=BLUE,lw=1.4 if hl else .7,alpha=a,label='Simulated sampled margin' if hl else None)
    ax.plot(0.02*np.arange(n1),tube,'.',color=ORANGE,ms=4 if hl else 2,alpha=a,label='Certified lower bound, Phase 1' if hl else None)
    ax.plot([0.02*n1,0.02*(n1+n0)],[rad,rad],'-',color=ORANGE,lw=1.4 if hl else .7,alpha=a,label='Certified lower bound, Phase 2' if hl else None)
    summary.append((i,n1,n0,min(tube),rad,lo(c['terminal_entry_norm_upper']),0.02*(n1+n0),float(np.min(m))))
ax.axvspan(0,0.02*27,color='#eeeeea',lw=0,zorder=0)
ax.text(0.27,3.5e-1,'Phase 1, $\\rho=50$',ha='center',fontsize=6.5,color=INK)
ax.text(2.3,3.5e-1,'Phase 2, $\\rho=0$',ha='center',fontsize=6.5,color=INK)
ax.axvline(4.08,color=MUTED,lw=.6,ls='--'); ax.text(4.55,3.5e-1,'Phase 3, $\\rho=25$',ha='center',fontsize=6.5,color=INK)
ax.set_yscale('log'); ax.set_ylim(5e-6,0.8); ax.set_xlim(0,5)
ax.set_xlabel('Time (s)'); ax.set_ylabel('Min. normalized image margin')
for sp in ['top','right']: ax.spines[sp].set_visible(False)
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=2,frameon=False,fontsize=6.5,columnspacing=1.0,handlelength=1.5)
fig.tight_layout(pad=.3); fig.savefig('certificate_margins.pdf',bbox_inches='tight',pad_inches=.02); fig.savefig('certificate_margins.png',dpi=200,bbox_inches='tight',pad_inches=.02); plt.close(fig)
json.dump(summary,open('summary.json','w'))
for s in summary: print(s)
