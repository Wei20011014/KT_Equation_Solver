"""Exact independent polynomial check of the explicit s-channel hat moments."""
from pathlib import Path
import json
import sympy as sp
z,s,mu,m2,Delta,Sigma,A,a,B,g,U,V=sp.symbols('z s mu m2 Delta Sigma A a B gamma U V', nonzero=True)
Q0,Q1,Q2=(a*(s-a)+A)/mu**2,-B*s/mu**2,B**2/mu**2
R0,R1=(3*a-Delta)/(2*mu),-3*B/(2*mu)
S0,S1=(Delta+a)/(2*mu),-B/(2*mu)
t,u=a-B*z,a+B*z
Q=(t*(s-u)+A)/mu**2
R=(3*t-Delta)/(2*mu)
S=(Delta+t)/(2*mu)
checks={}
checks['Q expansion']=sp.simplify(Q-Q0-Q1*z-Q2*z**2)==0
checks['R expansion']=sp.simplify(R-R0-R1*z)==0
checks['S expansion']=sp.simplify(S-S0-S1*z)==0
# Three independent crossed-source SVFs D0,D1,Dtilde1.
CA=[1,Q,R]; CB=[-1,-Q,S]
expected=[
 [[1,g],[Q0,Q1+g*Q0,Q2+g*Q1,g*Q2],[R0,R1-g*S0,-g*S1]],
 [[-V,U,3*V],[-V*Q0,U*Q0-V*Q1,U*Q1-V*Q2+3*V*Q0,U*Q2+3*V*Q1,3*V*Q2],[V*S0,U*R0+V*S1,U*R1-3*V*S0,-3*V*S1]],
 [[1,0,-1],[Q0,Q1,Q2-Q0,-Q1,-Q2],[-S0,-S1,S0,S1]],
]
for i in range(3):
 for j in range(3):
  actual=[CA[j]-g*z*CB[j],U*z*CA[j]+V*(1-3*z*z)*CB[j],-(1-z*z)*CB[j]][i]
  explicit=sum(c*z**n for n,c in enumerate(expected[i][j]))
  checks[f'hat{i} source{j} all polynomial coefficients']=sp.simplify(actual-explicit)==0
# Verify redefinition of reduced helicity projectors without tying functions to polynomials.
X,q,E,sigma=sp.symbols('X q E sigma',nonzero=True)
fA,fB=sp.symbols('fA fB')
kappa=X*q/mu
H0=sp.sqrt(s)/mu*(X*fA-E*sigma*z*fB)
# Values below are local integrands for normalized average <...>, not full waves.
hat10=z*H0/(X*kappa)
hatperp=sp.sqrt(s)*sigma/sp.sqrt(mu)/2*(1-z*z)*fB
hatmt=3*sp.sqrt(mu)/(sigma*sp.sqrt(s))*hatperp
L=mu*E/(2*sp.sqrt(s)*X**2)
hatm1=3*mu/(4*sp.sqrt(s))*hat10+L*hatmt
projector=3*mu/(4*X*q)*z*fA+(sp.Rational(3,2)*L)*(1-3*z*z)*fB
checks['Mtilde transverse normalization']=sp.simplify(hatmt-sp.Rational(3,2)*(1-z*z)*fB)==0
checks['M1 mixed projector normalization']=sp.simplify((hatm1-projector).subs(sigma,2*q/sp.sqrt(s)))==0
# Self-projection of direct channels must return the original SVFs.
M0,M1,Mt=sp.symbols('M0 M1 Mt')
avg=lambda e:sp.integrate(sp.expand(e),(z,-1,1))/2
checks['direct M0 identity']=avg(M0)==M0
checks['direct M1 identity']=sp.simplify(avg((3*mu/(2*B))*z*(2*B*z/mu)*M1+V*(1-3*z*z)*Mt)-M1)==0
checks['direct Mtilde identity']=avg(sp.Rational(3,2)*(1-z*z)*Mt)==Mt
assert all(checks.values()),checks
out={'checks':checks,'passed':len(checks),'failed':0}
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
