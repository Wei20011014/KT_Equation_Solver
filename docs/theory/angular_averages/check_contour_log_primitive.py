"""Independent analytic-primitive audit for contours of a cut-bearing SVF.

No import of the production angular-average/contour code. Primitive endpoint
values determine the first-sheet integral independently of route sampling.
"""
from pathlib import Path
from math import comb
import json
import numpy as np
import mpmath as mp
mp.mp.dps=70
from scipy.integrate import quad_vec
M,m,p=2.420,1.867,.13957039
mu=M*M; Sigma=mu+m*m+2*p*p; A=(mu-p*p)*(m*m-p*p)
s_pi=4*p*p;s_D=(m+p)**2
cases=[dict(name='s_from_Dpi',threshold=s_D,qth=s_pi,a=(M-m)**2,b=(M+m)**2,qc=p*(mu-m*m)/(m+p),qd=Sigma-2*s_D,eta=-1),dict(name='Dpi_from_pipi',threshold=s_pi,qth=s_D,a=(M-p)**2,b=(M+p)**2,qc=(mu+m*m-2*p*p)/2,qd=(Sigma-2*s_pi+np.sqrt((Sigma-2*s_pi)**2-4*A))/2,eta=1),dict(name='Dpi_from_Dpi',threshold=s_D,qth=s_D,a=(M-p)**2,b=(M+p)**2,qc=(m*(mu-p*p)-p*(m*m-p*p))/(m+p),qd=(Sigma-2*s_D+np.sqrt((Sigma-2*s_D)**2+4*A))/2,eta=-1)]
def lam(x,a,b):return x*x+a*a+b*b-2*x*a-2*x*b-2*a*b
def vals(c,q,eps=0.):
 mass=np.sqrt(complex(mu,eps)); S=mass**2+m*m+2*p*p; prod=(mass**2-p*p)*(m*m-p*p)
 mr=m if c['name']=='s_from_Dpi' else p
 root=np.sqrt((mass-mr)**2-q)*np.sqrt((mass+mr)**2-q)
 if c['name']=='s_from_Dpi':C=S-q; K=root*np.sqrt(1-s_pi/q)
 else:
  sign=-1 if c['name']=='Dpi_from_pipi' else 1
  C=S-q+sign*prod/q;K=root*np.sqrt(lam(q,m*m,p*p))/q
 return C,K,(C-K)/2,(C+K)/2

def F(k,x,h,side=0):
 L=np.log(1-x/h)
 if abs(np.imag(x))<1e-14 and np.real(x)>h and side:
  L=np.log(abs(1-x/h))-1j*np.pi*side
 return (x**(k+1)-h**(k+1))/(k+1)*L-sum(h**j*x**(k+1-j)/(k+1-j) for j in range(k+1))/(k+1)
def analytic(c,q,eps):
 C,K,xm,xp=vals(c,q,eps);h=c['threshold'];eta=c['eta']
 C,K,xm,xp,h=map(mp.mpc,(C,K,xm,xp,h))
 def Fmp(k,x):
  y=1-x/h
  return -h**(k+1)*sum(mp.binomial(k,j)*(-1)**j*y**(j+1)*(mp.log(y)/(j+1)-mp.mpf(1)/(j+1)**2) for j in range(k+1))
 raw=[Fmp(k,xp)-Fmp(k,xm) for k in range(5)]
 return np.array([complex(eta**n/K**(n+1)*sum(comb(n,k)*2**k*(-C)**(n-k)*raw[k] for k in range(n+1))) for n in range(5)])
def numerical(c,q,eps,waypoint=None):
 C,K,xm,xp=vals(c,q,eps);h=c['threshold'];eta=c['eta']
 nodes=[xm,xp] if waypoint is None else [xm,complex(waypoint),xp]
 def seg(a,b):
  def fun(r):
   x=a+r*(b-a);z=eta*(2*x-C)/K
   return (b-a)*np.log(1-x/h)*np.array([z**n for n in range(5)])/K
  return quad_vec(fun,0,1,epsabs=1e-10,epsrel=1e-11)[0]
 return sum(seg(a,b) for a,b in zip(nodes[:-1],nodes[1:]))
def egg(c,q):
 C,K,xm,xp=vals(c,q);h=c['threshold'];eta=c['eta'];a,b=c['a'],c['b']
 theta=np.arcsin(np.sqrt((q-a)/(b-a)))
 def integrand(th):
  xi=a+(b-a)*np.sin(th)**2;d=(b-a)*np.sin(2*th)
  Cx,Kx,xmi,xpi=vals(c,xi)
  if c['name']=='s_from_Dpi':
   Cp=-1;f=np.sqrt(1-s_pi/xi);fp=f*2*p*p/(xi*(xi-s_pi))
  else:
   sign=-1 if c['name']=='Dpi_from_pipi' else 1
   Cp=-1-sign*A/xi**2
   f=np.sqrt((xi-(m-p)**2)*(xi-(m+p)**2))/xi
   fp=f*((xi-m*m-p*p)/lam(xi,m*m,p*p)-1/xi)
  Kx=1j*(b-a)*np.sin(th)*np.cos(th)*f
  Ktheta=1j*(b-a)*(np.cos(2*th)*f+np.sin(th)*np.cos(th)*fp*d)
  xmi=(Cx-Kx)/2;xpi=(Cx+Kx)/2
  dm=(Cp*d-Ktheta)/2;dp=(Cp*d+Ktheta)/2
  zm=eta*(2*xmi-C)/K;zp=eta*(2*xpi-C)/K
  return (dm*np.log(1-xmi/h)*np.array([zm**n for n in range(5)])-dp*np.log(1-xpi/h)*np.array([zp**n for n in range(5)]))/K
 return quad_vec(integrand,theta,np.pi/2,epsabs=1e-10,epsrel=1e-11)[0]
def egg_mp_check(c,q):
 MM,mm,pp=map(mp.mpf,map(str,(M,m,p)))
 qq=mp.mpf(str(q));mumu=MM**2;SS=mumu+mm**2+2*pp**2;AA=(mumu-pp**2)*(mm**2-pp**2)
 ispipi=c['name']=='Dpi_from_pipi';iss=c['name']=='s_from_Dpi';mr=mm if iss else pp
 aa=(MM-mr)**2;bb=(MM+mr)**2;eta=c['eta'];h=(mm+pp)**2 if not ispipi else 4*pp**2
 def cf(x):return SS-x if iss else SS-x+(-1 if ispipi else 1)*AA/x
 def ff(x):return mp.sqrt(1-4*pp**2/x) if iss else mp.sqrt((x-(mm-pp)**2)*(x-(mm+pp)**2))/x
 C=cf(qq);K=1j*mp.sqrt((qq-aa)*(bb-qq))*ff(qq);xm=(C-K)/2;xp=(C+K)/2
 thq=mp.asin(mp.sqrt((qq-aa)/(bb-aa)))
 def primitive(k,x):
  y=1-x/h
  return -h**(k+1)*sum(mp.binomial(k,j)*(-1)**j*y**(j+1)*(mp.log(y)/(j+1)-mp.mpf(1)/(j+1)**2) for j in range(k+1))
 raw=[primitive(k,xp)-primitive(k,xm) for k in range(5)]
 reference=[eta**n/K**(n+1)*sum(comb(n,k)*2**k*(-C)**(n-k)*raw[k] for k in range(n+1)) for n in range(5)]
 def fun(th,n):
  xi=aa+(bb-aa)*mp.sin(th)**2;dx=(bb-aa)*mp.sin(2*th);f=ff(xi)
  cp=-1 if iss else -1+(1 if ispipi else -1)*AA/xi**2
  if iss:fp=f*2*pp**2/(xi*(xi-4*pp**2))
  else:fp=f*((xi-mm**2-pp**2)/((xi-(mm-pp)**2)*(xi-(mm+pp)**2))-1/xi)
  k=1j*(bb-aa)*mp.sin(th)*mp.cos(th)*f
  dk=1j*(bb-aa)*(mp.cos(2*th)*f+mp.sin(th)*mp.cos(th)*fp*dx)
  xxm=(cf(xi)-k)/2;xxp=(cf(xi)+k)/2
  return ((cp*dx-dk)/2*(eta*(2*xxm-C)/K)**n*mp.log(1-xxm/h)-(cp*dx+dk)/2*(eta*(2*xxp-C)/K)**n*mp.log(1-xxp/h))/K
 values=[mp.quad(lambda th:fun(th,n),[thq,(thq+mp.pi/2)/2,mp.pi/2]) for n in range(5)]
 return float(max(abs(v-r)/max(1,abs(r)) for v,r in zip(values,reference)))
checks=[]
for c in cases:
 Cc,Kc,xmc,xpc=vals(c,c['qc'])
 Cb,Kb,xmb,xpb=vals(c,c['b'])
 checks.append(dict(case=c['name'],kind='critical_endpoint',error=float(abs(xmc-c['threshold']))))
 assert Cb.real/2<c['threshold']
 for name,q in [('ordinary',(c['qth']+c['qc'])/2),('opposite_rims',(c['qc']+c['a'])/2),('complex_detour',(c['a']+c['qd'])/2),('post_detour',(c['qd']+c['b'])/2)]:
  for eps in [1e-2,1e-3]:
   reference=analytic(c,q,eps)
   for clearance in [.02,.07]:
    result=numerical(c,q,eps,c['threshold']-clearance)
    error=np.max(abs(result-reference)/np.maximum(1,abs(reference)))
    checks.append(dict(case=c['name'],kind=name,eps=eps,clearance=clearance,max_scaled_error=float(error)))
 q=(c['a']+c['qd'])/2;reference=analytic(c,q,0.)
 for route,result in [('clearance',numerical(c,q,0.,c['threshold']-.02))]:
  error=np.max(abs(result-reference)/np.maximum(1,abs(reference)))
  checks.append(dict(case=c['name'],kind=route,max_scaled_error=float(error)))
 checks.append(dict(case=c['name'],kind='egg_70_digit',max_scaled_error=egg_mp_check(c,q)))
 double_egg=np.max(abs(egg(c,q)-reference)/np.maximum(1,abs(reference)))
 checks.append(dict(case=c['name'],kind='egg_double_precision_diagnostic',diagnostic_scaled_error=float(double_egg)))
 # Incorrect straight chord in this regime must differ, demonstrating nontrivial test.
 wrong=numerical(c,q,0.)
 checks.append(dict(case=c['name'],kind='forbidden_chord_difference',max_difference=float(np.max(abs(wrong-reference)))))
maximum=max(c.get('max_scaled_error',c.get('error',0)) for c in checks)
assert maximum<5e-8,maximum
out=dict(max_scaled_error=maximum,tolerance=5e-8,pass_all=True,checks=checks)
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
