"""Compare explicit moment formula to existing reduced-helicity hat_s backend.

A logarithm has an actual crossed threshold cut and explicit upper/lower
boundary evaluators.  This checks algebra, isospin/Bose signs, and compatibility
with each implemented contour regime; it is not a proof of contour homotopy.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
from dpipi import kinematics as kin
from dpipi import angular_averages as aa
class Toy:
 supports_complex_contour=True
 def __init__(self,c): self.c=c
 def evaluate_boundary(self,x,side):
  x=np.asarray(x,dtype=complex); side=np.broadcast_to(side,x.shape)
  log=np.log(1-x/kin.t_threshold)
  mask=(x.imag==0)&(x.real>kin.t_threshold)&(side!=0)
  log=np.where(mask,np.log(np.abs(1-x/kin.t_threshold))-1j*np.pi*side,log)
  c=self.c
  return (1+.2j*c)*(x/kin.t_threshold)**(c%3)+(.07*c+.04j)*log
 def __call__(self,x): return self.evaluate_boundary(x,np.ones(np.shape(x),int))
D={iso:{name:Toy(1+3*j+k) for k,name in enumerate(('D0','D1','Dtilde1'))} for j,iso in enumerate(('1/2','3/2'))}
def explicit(s,n):
 mu=kin.m_D1**2; Delta=kin.Delta_D; A=kin.Delta_Dpi
 a=(kin.Sigma-s)/2; B=kin.K_s_continued(s)/2
 gamma=aa.E_D1_s(s)*kin.sigma_pi_continued(s)/aa.X_s_continued(s)
 U=3*mu/(2*B); V=3*mu*(s+mu-kin.m_D**2)/(2*kin.kallen(s,mu,kin.m_D**2))
 Q0,Q1,Q2=(a*(s-a)+A)/mu**2,-B*s/mu**2,B**2/mu**2
 R0,R1=(3*a-Delta)/(2*mu),-3*B/(2*mu)
 S0,S1=(Delta+a)/(2*mu),-B/(2*mu)
 z,w,side=aa.source_contour_grid('s','N',s,n,return_boundaries=True)
 t=a-B*z
 mom={iso:{name:np.array([np.sum(w*z**k*f.evaluate_boundary(t,side))/2 for k in range(5)]) for name,f in funcs.items()} for iso,funcs in D.items()}
 plus={name:mom['1/2'][name]+2*mom['3/2'][name] for name in mom['1/2']}
 minus={name:mom['1/2'][name]-mom['3/2'][name] for name in mom['1/2']}
 d0,d1,dt=(plus[name] for name in ('D0','D1','Dtilde1'))
 M0=2*np.sqrt(6)/3*(d0[0]+gamma*d0[1]+Q0*d1[0]+(Q1+gamma*Q0)*d1[1]+(Q2+gamma*Q1)*d1[2]+gamma*Q2*d1[3]+R0*dt[0]+(R1-gamma*S0)*dt[1]-gamma*S1*dt[2])
 d0,d1,dt=(minus[name] for name in ('D0','D1','Dtilde1'))
 M1=-4/3*(-V*d0[0]+U*d0[1]+3*V*d0[2]-V*Q0*d1[0]+(U*Q0-V*Q1)*d1[1]+(U*Q1-V*Q2+3*V*Q0)*d1[2]+(U*Q2+3*V*Q1)*d1[3]+3*V*Q2*d1[4]+V*S0*dt[0]+(U*R0+V*S1)*dt[1]+(U*R1-3*V*S0)*dt[2]-3*V*S1*dt[3])
 Mt=2*(d0[0]-d0[2]+Q0*d1[0]+Q1*d1[1]+(Q2-Q0)*d1[2]-Q1*d1[3]-Q2*d1[4]-S0*dt[0]-S1*dt[1]+S0*dt[2]+S1*dt[3])
 return {'M0':M0,'M1':M1,'Mtilde1':Mt}
qc,qa,qd=kin.s_contour_start_dpi,kin.s_parent_lower,kin.s_contour_end_dpi
samples={'ordinary_upper_rim':(kin.s_threshold+qc)/2,'two_real_rims':(qc+qa)/2,'complex_detour':(qa+qd)/2,'post_detour_complex_chord':qd+.3,'above_upper_parent_branch':kin.s_parent_upper+1}
checks=[]
for regime,s in samples.items():
 for n in (48,96):
  ref=aa.hat_s(s,D,D,n_points=n)['0']; val=explicit(s,n)
  errors={k:float(abs(val[k]-ref[k])/max(1,abs(ref[k]))) for k in val}
  checks.append({'regime':regime,'s_GeV2':s,'n':n,'scaled_errors':errors})
maximum=max(v for c in checks for v in c['scaled_errors'].values())
result={'max_scaled_error':maximum,'tolerance':1e-10,'pass':maximum<1e-10,'checks':checks,'scope':'Algebra/projector/contour-regime compatibility, not a homotopy or convergence proof'}
assert result['pass'],result
Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
