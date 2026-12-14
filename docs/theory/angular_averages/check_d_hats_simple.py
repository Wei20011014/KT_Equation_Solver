"""Parse the ACTUAL delivered LaTeX's three RHS and compare every moment
coefficient with the separately audited Dpi projector derivation."""
from pathlib import Path
import re,runpy,contextlib,io,json
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr,standard_transformations,implicit_multiplication_application,convert_xor
path=Path(__file__).with_name('d_hats_simple.tex')
tex=path.read_text()
with contextlib.redirect_stdout(io.StringIO()):
 old=runpy.run_path(str(path.with_name('check_d_hats.py')))
M,t,p,q,Epi,ED,delta,delta1,Sigma,C0,C1,Cu=sp.symbols('M t p q Epi ED delta delta1 Sigma C0 C1 Cu',nonzero=True)
local={str(v):v for v in [M,t,p,q,Epi,ED,delta,delta1,Sigma,C0,C1,Cu]}
mom={}
for ch in ['s','u']:
 for fun in ['M0','M1','MT','D0','D1','DT']:
  for n in range(5):
   key=f'{ch}{fun}n{n}';mom[ch,fun,n]=local[key]=sp.Symbol(key)
def moment_repl(m):
 st=m.group(1);ch=m.group(2)[0]
 power=re.search(r'z(?:\^\{?(\d)\}?)?',st)
 n=0 if power is None else (int(power.group(1)) if power.group(1) else 1)
 if r'\mathcal M' in st: fun='MT' if r'\widetilde' in st else ('M0' if '_0' in st else 'M1')
 elif r'\mathcal D' in st: fun='DT' if r'\widetilde' in st else ('D0' if '_0' in st else 'D1')
 else:raise ValueError(st)
 return ' '+str(mom[ch,fun,n])+' '
def braced(st,pos):
 assert st[pos]=='{',(st,pos)
 dep=1;i=pos+1
 while dep:
  if st[i]=='{':dep+=1
  if st[i]=='}':dep-=1
  i+=1
 return st[pos+1:i-1],i

def fractions(st):
 while r'\frac' in st:
  j=st.index(r'\frac');i=j+len(r'\frac')
  if st[i]=='{':num,i=braced(st,i)
  else:num=st[i];i+=1
  if st[i]=='{':den,i=braced(st,i)
  else:den=st[i];i+=1
  st=st[:j]+'(('+fractions(num)+')/('+fractions(den)+'))'+st[i:]
 return st

def parse_rhs(label):
 end=tex.index(r'\label{'+label+'}')
 start=tex.rfind(r'\begin{align}',0,end)
 block=tex[start:end].split('={}&',1)[1]
 block=re.sub(r'\s+',' ',block)
 block=re.sub(r'\\langle(.*?)\\rangle_\{(s_t|u_t)\}',moment_repl,block)
 block=block.replace(r"\sum_{I'=1/2,3/2}C_{t\leftarrow u}^{II'}",'Cu')
 block=block.replace(r'C_{t\leftarrow s}^{I0}','C0').replace(r'C_{t\leftarrow s}^{I1}','C1')
 for a,b in [(r'E_{D_1}^{(t)}','ED'),(r'E_\pi^{(t)}','Epi'),(r'M_{D_1}','M'),(r'\Delta_{D_1\pi}','delta1'),(r'\Delta_{D\pi}','delta'),(r'\Sigma_0','Sigma'),('p_t','p'),('q_t','q')]:block=block.replace(a,' '+b+' ')
 for a in [r'\Bigg',r'\Big',r'\left',r'\right',r'\quad',r'\qquad',r'\notag',r'\\','&']:block=block.replace(a,'')
 block=block.replace(r'\times','*').replace(r'\{','(').replace(r'\}',')').replace(r'\sqrt t',' sqrt(t) ')
 block=fractions(block).replace('{','(').replace('}',')').replace('[','(').replace(']',')').strip().rstrip('.')
 assert '\\' not in block,block
 return parse_expr(block,local_dict={**local,'sqrt':sp.sqrt},transformations=standard_transformations+(implicit_multiplication_application,convert_xor))

a=(Sigma-t-delta1*delta/t)/2;c=(Sigma-t+delta1*delta/t)/2;b=2*p*q
sub={old['e']:Epi/sp.sqrt(t),old['f']:ED*q/(p*sp.sqrt(t)),old['h']:3*M**2/(4*t),old['k']:3*M**4/(8*t*p*q),
 old['l0']:(c-t)/M**2,old['l1']:-b/M**2,
 old['q0']:(c*(a-t)+delta1*delta)/M**4,old['q1']:b*(c-a+t)/M**4,old['q2']:-b*b/M**4,
 old['r0']:(c-delta)/M**2,old['r1']:-b/M**2,old['v0']:2*c/M**2,old['v1']:-2*b/M**2}
def integrate_poly(expr,ch,funlist):
 out=0
 for name in funlist:
  poly=sp.Poly(sp.expand(expr).coeff(old[name]),old['z'])
  for (n,),coeff in poly.terms():out+=coeff*mom[ch,name,n]
 return out
checks={}
for i,name in enumerate(['D0','D1','Dtilde']):
 actual=parse_rhs('eq:hat-dpi-simple-'+name)
 expect=(C0*integrate_poly(old['L'][i],'s',['M0'])+C1*integrate_poly(old['P'][i],'s',['M1','MT'])+Cu*integrate_poly(old['R'][i],'u',['D0','D1','DT'])).subs(sub)
 diff=sp.Poly(sp.expand(actual-expect),*[mom[k] for k in mom])
 errors=[sp.factor(v) for v in diff.coeffs() if sp.factor(v)!=0]
 checks[name]={'all_moment_coefficients_identical':not errors,'residuals':[str(v) for v in errors]}
 assert not errors,(name,errors)
# Auxiliary identifiers forbidden in delivered note.
forbidden=[r'\mu',r'\mathsf',r'\ell_',r'\widetilde R',r'\widetilde L',r'\widetilde P',r'R_j',r'L_j',r'P_j']
checks['no_auxiliary_notation']=all(x not in tex for x in forbidden)
assert checks['no_auxiliary_notation']
result={'passed':True,'method':'Actual delivered LaTeX RHS parsed; all coefficients of all independent angular moments agree exactly with prior independently validated kernels.','checks':checks}
path.with_name('check_d_hats_simple.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
