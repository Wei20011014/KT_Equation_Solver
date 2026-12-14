from pathlib import Path
import json
import numpy as np
import sympy as sy

M,m,p,q=sy.symbols('M m p q',positive=True)
lam=lambda x,a,b:x*x+a*a+b*b-2*x*a-2*x*b-2*a*b
S=M*M+m*m+2*p*p;A=(M*M-p*p)*(m*m-p*p)
exprs=[('s_D',S-q,lam(q,M*M,m*m)*(1-4*p*p/q),(m+p)**2,p*(M*M-m*m)/(m+p)),
('D_pi',S-q-A/q,lam(q,M*M,p*p)*lam(q,m*m,p*p)/q**2,4*p*p,(M*M+m*m-2*p*p)/2),
('D_D',S-q+A/q,lam(q,M*M,p*p)*lam(q,m*m,p*p)/q**2,(m+p)**2,(m*(M*M-p*p)-p*(m*m-p*p))/(m+p))]
result={'squared_threshold_equations':{}}
for name,C,K2,th,qc in exprs:
    f=sy.factor((C-2*th)**2-K2)
    assert sy.factor(f.subs(q,qc))==0
    result['squared_threshold_equations'][name]=str(f)
M=2.420;m=1.867;p=.13957039
S=M*M+m*m+2*p*p;A=(M*M-p*p)*(m*m-p*p);sp=4*p*p;sd=(m+p)**2
cases=[('s_D',sp,(M-m)**2,(M+m)**2,sd,p*(M*M-m*m)/(m+p),S-2*sd),
('D_pi',sd,(M-p)**2,(M+p)**2,sp,(M*M+m*m-2*p*p)/2,(S-2*sp+np.sqrt((S-2*sp)**2-4*A))/2),
('D_D',sd,(M-p)**2,(M+p)**2,sd,(m*(M*M-p*p)-p*(m*m-p*p))/(m+p),(S-2*sd+np.sqrt((S-2*sd)**2+4*A))/2)]

def endpoints(name,q,eps=0):
    me=np.sqrt(M*M+1j*eps);se=me*me+m*m+2*p*p;ae=(me*me-p*p)*(m*m-p*p)
    recoil=m if name=='s_D' else p
    R=np.sqrt((me-recoil)**2-q)*np.sqrt((me+recoil)**2-q)
    if name=='s_D':K=R*np.sqrt(1-sp/q);C=se-q
    else:K=R*np.sqrt(lam(q,m*m,p*p))/q;C=se-q+(-1 if name=='D_pi' else 1)*ae/q
    return (C-K)/2,(C+K)/2,C,K
result['numerics']={}
for name,threshold,a,b,th,qc,qd in cases:
    xm,xp,_,_=endpoints(name,qc)
    assert abs(xm-th)<2e-12
    _,_,C,_=endpoints(name,qd)
    assert abs(C/2-th)<2e-12
    for r,expected in [(0.5*(threshold+qc),1),(0.5*(qc+a),-1)]:
        xm,xp,_,_=endpoints(name,r,1e-7)
        assert np.sign(xm.imag)==expected and xp.imag>0
    _,_,Ca,_=endpoints(name,a);_,_,Cb,_=endpoints(name,b)
    assert Ca.real/2>th and Cb.real/2<th
    for r,expected in [(0.5*(threshold+a),1),(0.5*(a+b),1j),(b+1,-1)]:
        *_,K=endpoints(name,r)
        assert abs(K/abs(K)-expected)<1e-12
    result['numerics'][name]={'q_c':qc,'a_q':a,'q_d':qd,'b_q':b,'x_a':Ca.real/2,'x_b':Cb.real/2,'x_threshold':th}
result['status']='All symbolic threshold equations, numeric endpoint contacts, finite-epsilon rim signs, egg-join positions, and continued K signs passed.'
Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
