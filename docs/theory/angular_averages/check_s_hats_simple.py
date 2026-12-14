"""Independent coefficient-by-coefficient audit of Stoffer-style expanded hats.

The new coefficient list is hand-transcribed from s_hats_simple.tex, and is
compared to the previously audited polynomial/projector representation.
"""
from pathlib import Path
import json
import sympy as sp
s,mu,D,S,A,X,E,sig=sp.symbols('s mu D S A X E sig', nonzero=True)
a=(S-s)/2;B=sp.sqrt(s)*X*sig;g=E*sig/X
U=3*mu/(2*B);V=3*mu*E/(4*sp.sqrt(s)*X**2)
Q0,Q1,Q2=(a*(s-a)+A)/mu**2,-B*s/mu**2,B**2/mu**2
R0,R1=(3*a-D)/(2*mu),-3*B/(2*mu)
S0,S1=(D+a)/(2*mu),-B/(2*mu)
P=3*s*s-4*s*S+S*S-4*A
old0=[1,g,Q0,Q1+g*Q0,Q2+g*Q1,g*Q2,R0,R1-g*S0,-g*S1]
new0=[1,E*sig/X,-P/(4*mu**2),-sig*(E*P+4*s**sp.Rational(3,2)*X**2)/(4*mu**2*X),s*sig**2*(X**2-sp.sqrt(s)*E)/mu**2,s*E*X*sig**3/mu**2,(3*S-3*s-2*D)/(4*mu),-sig*(E*(2*D+S-s)+6*sp.sqrt(s)*X**2)/(4*mu*X),E*sp.sqrt(s)*sig**2/(2*mu)]
old1=[-sp.Rational(4,3)*c for c in [-V,U,3*V,-V*Q0,U*Q0-V*Q1,U*Q1-V*Q2+3*V*Q0,U*Q2+3*V*Q1,3*V*Q2,V*S0,U*R0+V*S1,U*R1-3*V*S0,-3*V*S1]]
new1=[mu*E/(sp.sqrt(s)*X**2),-2*mu/(sp.sqrt(s)*sig*X),-3*mu*E/(sp.sqrt(s)*X**2),-E*P/(4*mu*sp.sqrt(s)*X**2),(P-2*E*s**sp.Rational(3,2)*sig**2)/(2*mu*sp.sqrt(s)*sig*X),3*E*P/(4*mu*sp.sqrt(s)*X**2)+(2*s+E*sp.sqrt(s)*sig**2)/mu,sp.sqrt(s)*sig*(3*E*sp.sqrt(s)-2*X**2)/(mu*X),-3*E*sp.sqrt(s)*sig**2/mu,-E*(2*D+S-s)/(4*sp.sqrt(s)*X**2),(2*D+3*s-3*S+E*sp.sqrt(s)*sig**2)/(2*sp.sqrt(s)*sig*X),3+3*E*(2*D+S-s)/(4*sp.sqrt(s)*X**2),-3*E*sig/(2*X)]
oldt=[2*c for c in [1,-1,Q0,Q1,Q2-Q0,-Q1,-Q2,-S0,-S1,S0,S1]]
newt=[2,-2,-P/(2*mu**2),-2*s**sp.Rational(3,2)*X*sig/mu**2,(P+4*s*X**2*sig**2)/(2*mu**2),2*s**sp.Rational(3,2)*X*sig/mu**2,-2*s*X**2*sig**2/mu**2,-(2*D+S-s)/(2*mu),sp.sqrt(s)*X*sig/mu,(2*D+S-s)/(2*mu),-sp.sqrt(s)*X*sig/mu]
checks={f'{hat}_coefficient_{i}':sp.simplify(a-b)==0 for hat,old,new in [('M0',old0,new0),('M1',old1,new1),('Mtilde1',oldt,newt)] for i,(a,b) in enumerate(zip(old,new))}
text=Path(__file__).with_name('s_hats_simple.tex').read_text()
for forbidden in ['\\mu','\\gamma','Q_0','Q_1','Q_2','R_0','R_1','S_0','S_1','D_{\\ell','T_n','a_s','B_s','U_s','V_s']:
 checks['no auxiliary '+forbidden]=forbidden not in text
assert all(checks.values()),checks
result=dict(passed=len(checks),failed=0,coefficient_checks=len(old0)+len(old1)+len(oldt),checks=checks)
Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
