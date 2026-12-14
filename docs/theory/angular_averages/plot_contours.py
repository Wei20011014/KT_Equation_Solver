from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
navy='#315579'; green='#16866b'; orange='#c66a29'; grey='#999999'
def arrow(ax,a,b,col=navy,lw=1.8):
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':col,'lw':lw})
def leg(ax,a,b,col=green,ls='-'):
    ax.plot([a.real,b.real],[a.imag,b.imag],color=col,lw=2,ls=ls)
    arrow(ax,(.55*a.real+.45*b.real,.55*a.imag+.45*b.imag),(.45*a.real+.55*b.real,.45*a.imag+.55*b.imag),col)

fig,axs=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
for ax in axs:
    ax.axhline(0,color='#cccccc',lw=.7)
    ax.plot([0,3],[0,0],color=orange,lw=4,label='Unitarity cut')
    ax.plot(0,0,'o',color=orange)
    ax.text(.04,.08,r'$x_{\rm th}$',color=orange)
    ax.set_xlim(-1.15,3);ax.set_ylim(-1.05,1.05)
    ax.set_xlabel(r'Re $x$ (schematic)');ax.set_ylabel(r'Im $x$')
    ax.set_xticks([]);ax.set_yticks([])
    ax.text(-.86,.10,r'$x_0$',color=green)
x0=-.8+0j
xm=1.05-.18j;xp=2.6+.18j
leg(axs[0],xm,x0);leg(axs[0],x0,xp)
axs[0].plot([xm.real,xp.real],[xm.imag,xp.imag],'o',color=navy)
axs[0].text(xm.real+.03,xm.imag-.20,r'$x_- - i0$')
axs[0].text(xp.real-.43,xp.imag+.16,r'$x_+ + i0$')
axs[0].set_title(r'Real endpoints: $q_c<q<a_q$')
xm=1.4-.83j;xp=1.4+.83j
axs[1].plot([xm.real,xp.real],[xm.imag,xp.imag],ls='--',lw=1.4,color=grey)
leg(axs[1],xm,x0);leg(axs[1],x0,xp)
leg(axs[1],xm,-.4-.5j,col=navy,ls=':');leg(axs[1],-.4-.5j,-.55+0j,col=navy,ls=':');leg(axs[1],-.55+0j,-.4+.5j,col=navy,ls=':');leg(axs[1],-.4+.5j,xp,col=navy,ls=':')
axs[1].plot([xm.real,xp.real],[xm.imag,xp.imag],'o',color=navy)
axs[1].text(xm.real+.10,xm.imag,r'$x_-$');axs[1].text(xp.real+.10,xp.imag,r'$x_+$')
axs[1].set_title(r'Complex endpoints: $a_q<q<q_d$')
for ext in ['pdf','png']:fig.savefig(out/f'hat_contour_rims.{ext}',dpi=180)
plt.close(fig)

M=2.420;m=1.867;p=.13957039
S=M*M+m*m+2*p*p;A=(M*M-p*p)*(m*m-p*p)
lam=lambda x,a,b:x*x+a*a+b*b-2*x*a-2*x*b-2*a*b
sp=4*p*p;sd=(m+p)**2
cases=[('sD',r'$s\leftarrow D\pi$',(M-m)**2,(M+m)**2,sd,S-2*sd,lambda q:S-q),
('Dpi',r'$t,u\leftarrow\pi\pi$',(M-p)**2,(M+p)**2,sp,(S-2*sp+np.sqrt((S-2*sp)**2-4*A))/2,lambda q:S-q-A/q),
('DD',r'$t,u\leftarrow D\pi$',(M-p)**2,(M+p)**2,sd,(S-2*sd+np.sqrt((S-2*sd)**2+4*A))/2,lambda q:S-q+A/q)]
fig,axs=plt.subplots(1,3,figsize=(12.4,4.2),layout='constrained')
for ax,(name,title,a,b,th,d,C) in zip(axs,cases):
    theta=np.linspace(0,np.pi/2,900);q=a+(b-a)*np.sin(theta)**2
    if name=='sD':K=1j*np.sqrt(np.maximum(0,-lam(q,M*M,m*m)*(1-sp/q)))
    else:K=1j*np.sqrt(np.maximum(0,-lam(q,M*M,p*p)*lam(q,m*m,p*p)/q**2))
    xm=(C(q)-K)/2;xp=(C(q)+K)/2
    ax.plot(xm.real,xm.imag,color=navy,lw=1.6,label='Endpoint locus');ax.plot(xp.real,xp.imag,color=navy,lw=1.6)
    qa=(a+d)/2
    if name=='sD':ka=1j*np.sqrt(-lam(qa,M*M,m*m)*(1-sp/qa))
    else:ka=1j*np.sqrt(-lam(qa,M*M,p*p)*lam(qa,m*m,p*p)/qa**2)
    e1=(C(qa)-ka)/2;e2=(C(qa)+ka)/2
    xspan=max(xp.real)-min(xp.real);x0=th-.06*xspan
    ax.plot([e1.real,e2.real],[e1.imag,e2.imag],color=grey,ls='--',lw=1.4)
    leg(ax,e1,complex(x0));leg(ax,complex(x0),e2)
    ax.plot([e1.real,e2.real],[e1.imag,e2.imag],'o',color=green,ms=4)
    left=min(xp.real)-.08*xspan;right=max(xp.real)+.12*xspan
    ax.axhline(0,color='#cccccc',lw=.7)
    ax.plot([th,right],[0,0],color=orange,lw=3.0)
    ax.plot(th,0,'o',color=orange,ms=4)
    ax.set_xlim(left,right)
    yspan=max(xp.imag)
    ax.text(C(a)/2,.07*yspan,r'$x_a$',ha='right')
    ax.text(C(b)/2,.07*yspan,r'$x_b$',ha='left')
    ax.text(x0,-.13*yspan,r'$x_0$',ha='right',color=green)
    ax.set_ylim(-1.18*yspan,1.18*yspan)
    ax.set_title(title)
    ax.set_xlabel(r'Re $x$ [GeV$^2$]');ax.set_ylabel(r'Im $x$ [GeV$^2$]')
    ax.tick_params(labelsize=9)
    print(name,'a,b,q_d,x_a,x_b,threshold',a,b,d,C(a)/2,C(b)/2,th)
for ext in ['pdf','png']:fig.savefig(out/f'hat_contour_eggs.{ext}',dpi=180)
plt.close(fig)
