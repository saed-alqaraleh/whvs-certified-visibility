import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
import sim
O='out/'; F='figs/'
INK,MUTED,GRID='#222222','#8a8a85','#e6e6e2'
COL=dict(sched='#2a78d6',whvs='#2a78d6',qp='#eb6834',fixed25='#1baf7a',ibvs='#e87ba4',pbvs='#6250d6',**{'2.5d':'#eda100'},switch='#e34948')
NAME=dict(sched='Certified schedule',whvs='WHVS schedule',qp='CLF--CBF QP',fixed25=r'Fixed $\rho=25$',ibvs='IBVS',pbvs='PBVS',**{'2.5d':'2.5D VS'},switch='Switched IBVS/PBVS')
FEAT=['#2a78d6','#eb6834','#1baf7a','#e87ba4']
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':.6,'axes.edgecolor':MUTED,'pdf.fonttype':42,
  'xtick.major.width':.6,'ytick.major.width':.6,'legend.frameon':False,'axes.titlesize':8.5,'mathtext.fontset':'dejavuserif'})
def clean(ax):
    for sp in ('top','right'): ax.spines[sp].set_visible(False)
T=json.load(open(O+'traces.json'))
def fovbox(ax):
    ax.add_patch(plt.Rectangle((-.8,-.7),1.6,1.4,fill=False,lw=.9,ec=INK))
# ---------- Fig: image trajectories
for geom,idx in (('case1',9),('planar',0)):
    P=sim.GEOMS[geom]; sd,_=sim.project(np.zeros(6),P); sd=sd.reshape(-1,2)
    ms=['sched','qp','fixed25','ibvs','2.5d','pbvs']
    fig,axs=plt.subplots(2,3,figsize=(7.1,4.3))
    for ax,m in zip(axs.ravel(),ms):
        r=T[f'{geom}|{idx}|{m}|exact']; S=np.array(r['trace']['s']).reshape(len(r['trace']['s']),-1,2)
        fovbox(ax)
        for i in range(S.shape[1]):
            ax.plot(S[:,i,0],S[:,i,1],'-',color=FEAT[i],lw=1.0)
            ax.plot(S[0,i,0],S[0,i,1],'o',ms=4,mfc='white',mec=FEAT[i],mew=1)
            ax.plot(sd[i,0],sd[i,1],'+',ms=6,color=INK,mew=1)
        if r['outcome']=='visibility_loss':
            j=int(np.argmin(sim.FOV-np.abs(S[-1])) // 2) if False else None
            ax.plot(S[-1,:,0],S[-1,:,1],'x',ms=6,color='#d03b3b',mew=1.4)
        lab={'goal':'goal reached','visibility_loss':'feature lost','no_convergence':'local minimum'}[r['outcome']]
        ax.set_title(f"{NAME[m]}: {lab}",color=INK)
        ax.set_xlim(-.95,.95); ax.set_ylim(-.82,.82); ax.set_aspect('equal'); ax.tick_params(labelsize=7)
        clean(ax)
    for ax in axs[1]: ax.set_xlabel('$u$ (normalized)')
    for ax in axs[:,0]: ax.set_ylabel('$v$ (normalized)')
    fig.tight_layout(pad=.4,h_pad=.6,w_pad=.4); fig.savefig(F+f'img_traj_{geom}.pdf'); fig.savefig(F+f'img_traj_{geom}.png',dpi=150); plt.close(fig)
# ---------- Fig: 3D camera trajectories
fig=plt.figure(figsize=(3.45,3.0)); ax=fig.add_subplot(111,projection='3d')
P=sim.CASE1
for m in ['sched','qp','ibvs','fixed25','2.5d','pbvs']:
    X=np.array(T[f'case1|9|{m}|exact']['trace']['x']); 
    ax.plot(X[:,0],X[:,2],-X[:,1],'-',color=COL[m],lw=1.2 if m=='sched' else .9,label=NAME[m])
    if T[f'case1|9|{m}|exact']['outcome']!='goal': ax.plot([X[-1,0]],[X[-1,2]],[-X[-1,1]],'x',color=COL[m],ms=5,mew=1.3)
X0=np.array(T['case1|9|sched|exact']['trace']['x'])[0]
ax.plot([X0[0]],[X0[2]],[-X0[1]],'o',color=INK,ms=4); ax.plot([0],[0],[0],'*',color=INK,ms=7)
ax.plot(P[:,0],P[:,2],-P[:,1],'s',color=MUTED,ms=3.5)
ax.set_xlabel('$X$ (m)',labelpad=-4); ax.set_ylabel('$Z$ (m)',labelpad=-4); ax.set_zlabel('$-Y$ (m)',labelpad=-4)
ax.tick_params(labelsize=6,pad=-2); ax.view_init(22,-58)
ax.legend(loc='upper left',fontsize=6,bbox_to_anchor=(-.02,1.02),ncol=2,handlelength=1.4)
fig.subplots_adjust(left=0,right=.97,bottom=.03,top=.98); fig.savefig(F+'cam3d.pdf'); fig.savefig(F+'cam3d.png',dpi=150); plt.close(fig)
# ---------- Fig: time histories exact vs realistic (certified schedule, case1|9)
fig,axs=plt.subplots(4,2,figsize=(7.1,6.2),sharex=True)
for c,mode in enumerate(('exact','realistic')):
    tr=T[f'case1|9|sched|{mode}']['trace']; t=np.array(tr['t']); X=np.array(tr['x']); U=np.array(tr['u']); S=np.array(tr['s'])
    sd,_=sim.project(np.zeros(6),sim.CASE1); rho=np.array(tr['rho'],float)
    p1=t[np.argmax(rho==0)] if (rho==0).any() else None; p2=t[np.argmax(rho==25)] if (rho==25).any() else None
    ax=axs[0,c]; ax.semilogy(t,np.linalg.norm(X[:,:3],axis=1),color=COL['sched'],lw=1,label='translation (m)')
    ax.semilogy(t,np.linalg.norm(X[:,3:],axis=1),color='#eb6834',lw=1,label='rotation (rad)')
    ax.semilogy(t,np.linalg.norm(S-sd,axis=1),color='#1baf7a',lw=1,label='image error (normalized)')
    ax.set_ylim(1e-4,6); ax.set_title(['Exact pose, held twist','Realistic: noise, PnP pose, one-update latency'][c])
    if c==0: ax.legend(fontsize=6.5,loc='lower left'); ax.set_ylabel('Error norm')
    ax=axs[1,c]; ax.semilogy(t,np.maximum(np.array(tr['margin'])*800,1e-2),color=COL['sched'],lw=1)
    ax.axhline(1.6,color=MUTED,lw=.6,ls=':'); 
    ax.set_yticks([1,2,5,10,20,50,100]); ax.set_yticklabels(['1','2','5','10','20','50','100']); ax.minorticks_off(); ax.set_ylim(1,150)
    if c==0: ax.set_ylabel('Min. margin (px)')
    ax=axs[2,c]
    for j,(lab,cc) in enumerate(zip(['$v_x$','$v_y$','$v_z$'],FEAT)): ax.plot(t,U[:,j],color=cc,lw=.9,label=lab)
    if c==0: ax.set_ylabel('Linear vel. (m/s)'); ax.legend(fontsize=6.5,ncol=3,loc='lower right')
    ax=axs[3,c]
    for j,(lab,cc) in enumerate(zip([r'$\omega_x$',r'$\omega_y$',r'$\omega_z$'],FEAT)): ax.plot(t,U[:,3+j],color=cc,lw=.9,label=lab)
    if c==0: ax.set_ylabel('Angular vel. (rad/s)'); ax.legend(fontsize=6.5,ncol=3,loc='lower right')
    ax.set_xlabel('Time (s)')
    for a in axs[:,c]:
        clean(a); a.grid(axis='y',color=GRID,lw=.5)
        for tt in (p1,p2):
            if tt is not None: a.axvline(tt,color=MUTED,lw=.6,ls='--')
    for a in (axs[2,c],):
        a.text(p1/2,1.05,r'$\rho$=50',ha='center',va='bottom',fontsize=6.5,rotation=90,color=INK)
        a.text((p1+p2)/2,1.05,r'$\rho$=0',ha='center',va='bottom',fontsize=6.5,color=INK)
        a.text(p2+1.2,1.05,r'$\rho$=25',ha='center',va='bottom',fontsize=6.5,color=INK)
        a.set_ylim(-2.0,1.6)
fig.tight_layout(pad=.4,h_pad=.5); fig.savefig(F+'time_hist.pdf'); fig.savefig(F+'time_hist.png',dpi=150); plt.close(fig)
# ---------- Fig: statistics over random starts (realistic model)
R=json.load(open(O+'realistic.json')); Q=json.load(open(O+'qpbuf.json'))
ok=lambda a:(a['outcome'] in ('goal','no_convergence') and a['final_norm']<0.01)
ms=['whvs','fixed25','ibvs','2.5d','pbvs','qp']
data={m:[a for a in R if a['method']==m and a['bin']!='certified' and ok(a)] for m in ms if m!='qp'}
data['qp']=[a for a in Q if a['bin']!='certified' and a['kw'].get('noisy') and ok(a)]
fig,axs=plt.subplots(1,3,figsize=(7.1,2.3))
for ax,(key,lab,sc) in zip(axs,[('t_1cm','Time to $\\|x\\|<0.01$ (s)',1),('path_m','Camera path length (m)',1),('final_norm','Final pose error ($\\times10^{-3}$, normalized)',1e3)]):
    vals=[[a[key]*sc for a in data[m] if a[key] is not None] for m in ms]
    b=ax.boxplot(vals,widths=.55,patch_artist=True,showfliers=True,flierprops=dict(marker='.',ms=2,mec=MUTED),medianprops=dict(color=INK,lw=1))
    for patch,m in zip(b['boxes'],ms): patch.set(facecolor=COL[m],alpha=.55,edgecolor=COL[m])
    ax.set_xticks(range(1,len(ms)+1)); ax.set_xticklabels(['WHVS','Fixed 25','IBVS','2.5D','PBVS','QP'],rotation=35,fontsize=7)
    ax.set_ylabel(lab); clean(ax); ax.grid(axis='y',color=GRID,lw=.5)
fig.tight_layout(pad=.4); fig.savefig(F+'stats.pdf'); fig.savefig(F+'stats.png',dpi=150); plt.close(fig)
print('done')
