"""Compare expanded moments to independent helicity projector backend.
Uses logarithmic cut functions with unrelated complex coefficients; hence
lower-rim evaluations are explicitly computed, never complex-conjugated.
This checks algebra and source-contour orientation, not physical convergence.
"""
import contextlib,io,json,sys,runpy
from pathlib import Path
import numpy as np
import sympy as sp
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from dpipi import angular_averages as aa,kinematics as kin
with contextlib.redirect_stdout(io.StringIO()):
 n=runpy.run_path(str(Path(__file__).with_name('check_d_hats.py')))
class LogToy:
 supports_complex_contour=True
 def __init__(self,th,c):self.th,self.c=th,c
 def __call__(self,y):return self.evaluate_boundary(y,np.zeros(np.shape(y),dtype=int))
 def evaluate_boundary(self,y,side):
  y=np.asarray(y,dtype=complex);side=np.broadcast_to(side,y.shape)
  w=1-y/self.th
  val=np.log(w.astype(complex))
  cut=(np.abs(y.imag)<1e-12)&(y.real>self.th)&(side!=0)
  val=np.where(cut,np.log(np.maximum(np.abs(w),1e-300))-1j*np.pi*side,val)
  return self.c*(0.3+0.02*y+val)
M={'0':dict(zip(('M0','M1','Mtilde1'),[LogToy(kin.s_threshold,c) for c in (0.7+0.2j,-0.4+0.1j,0.2-0.3j)]))}
D={iso:dict(zip(('D0','D1','Dtilde1'),[LogToy(kin.t_threshold,c) for c in co])) for iso,co in
 [('1/2',(0.3+0.5j,-0.7+0.1j,0.2+0.8j)),('3/2',(-0.2+0.1j,0.1+0.3j,0.5-0.2j))]}
def expanded(x,N=256):
 mu=kin.m_D1**2;delta=kin.Delta_D;A=kin.Delta_Dpi
 b=kin.K_dpi_continued(x)/2
 a=(kin.Sigma-x-A/x)/2;c=(kin.Sigma-x+A/x)/2
 ee=(x-delta)/(2*x);ff=(x+mu-kin.m_pi**2)*b/kin.kallen(x,mu,kin.m_pi**2)
 vals={'e':ee,'f':ff,'h':3*mu/(4*x),'k':3*mu**2/(4*x*b),
 'l0':(c-x)/mu,'l1':-b/mu,'q0':(c*(a-x)+A)/mu**2,
 'q1':b*(c-a+x)/mu**2,'q2':-b*b/mu**2,'r0':(c-delta)/mu,
 'r1':-b/mu,'v0':2*c/mu,'v1':-2*b/mu}
 subs={n[k]:v for k,v in vals.items()}
 def response(polys,src,center,slope,functions,symbols):
  z,w,side=aa.source_contour_grid('t',src,x,N,return_boundaries=True)
  y=center+slope*z
  moments={sym:np.array([np.sum(w*z**j*fn.evaluate_boundary(y,side))/2 for j in range(5)]) for sym,fn in zip(symbols,functions)}
  result=[]
  for poly in polys:
   total=0j
   for sym in symbols:
    coeff=sp.Poly(sp.expand(poly).coeff(sym),n['z'])
    for (power,),cv in coeff.terms():total+=complex(cv.subs(subs))*moments[sym][power]
   result.append(total)
  return np.array(result)
 L=response(n['L'],'M',a,b,[M['0']['M0']],[n['M0']])
 P=response(n['P'],'M',a,b,[M['0']['M1'],M['0']['Mtilde1']],[n['M1'],n['MT']])
 R={iso:response(n['R'],'R',c,-b,list(D[iso].values()),[n['D0'],n['D1'],n['DT']]) for iso in D}
 out={}
 for iso,cP,cu0,cu1 in [('1/2',-1,-1/3,4/3),('3/2',0.5,2/3,1/3)]:
  v=np.sqrt(6)/6*L+cP*P+cu0*R['1/2']+cu1*R['3/2']
  out[iso]=dict(zip(('D0','D1','Dtilde1'),v))
 return out
cases=[];mx=0
for x in [4.2,4.9,5.195,5.205,5.4,5.8,6.8]:
 ex=expanded(x);ht=aa.hat_t(x,M,D,n_points=256);hu=aa.hat_u(x,M,D,n_points=256)
 errors={}
 for iso in ex:
  for wave in ex[iso]:
   for ch,back in [('t',ht),('u',hu)]:
    err=abs(ex[iso][wave]-back[iso][wave])/max(1,abs(ex[iso][wave]),abs(back[iso][wave]))
    errors[f'{ch}/{iso}/{wave}']=float(err);mx=max(mx,err)
 cases.append({'x_GeV2':x,'max_scaled_error':max(errors.values()),'errors':errors})
assert mx<2e-11,mx
out={'passed':True,'samples':7,'hat_comparisons':84,'quadrature_nodes_requested':256,
 'max_scaled_error':mx,'note':'Algebra and orientations checked; these are not physical convergence or epsilon-limit checks.', 'cases':cases}
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))
