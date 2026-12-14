"""Parse the ACTUAL s_hats_simple.tex RHS, including isospin combinations,
and compare all independent angular-moment coefficients with the original
symbolically audited crossed-source projector expansion."""
from pathlib import Path
import re,runpy,contextlib,io,json
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr,standard_transformations,implicit_multiplication_application,convert_xor
path=Path(__file__).with_name('s_hats_simple.tex');tex=path.read_text()
with contextlib.redirect_stdout(io.StringIO()):old=runpy.run_path(str(path.with_name('check_s_hats.py')))
s,M,E,X,sig,D,D1,S=sp.symbols('s M E X sig D D1 S',nonzero=True)
local={str(v):v for v in [s,M,E,X,sig,D,D1,S]}
mom={}
for source in ('D0','D1','T'):
 for iso in ('h','q'):
  for n in range(5):
   key=f'{source}{iso}n{n}';mom[source,iso,n]=local[key]=sp.Symbol(key)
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
  j=st.index(r'\frac');i=j+5
  if st[i]=='{':num,i=braced(st,i)
  else:num=st[i];i+=1
  if st[i]=='{':den,i=braced(st,i)
  else:den=st[i];i+=1
  st=st[:j]+'(('+fractions(num)+')/('+fractions(den)+'))'+st[i:]
 return st

def roots(st):
 while r'\sqrt' in st:
  j=st.index(r'\sqrt');i=j+5
  if st[i]=='{':a,i=braced(st,i)
  else:a=st[i];i+=1
  st=st[:j]+' sqrt('+a+') '+st[i:]
 return st

def moment_repl(match):
 st=match.group(1)
 power=re.match(r'\s*(z(?:\^\{(\d)\})?)?',st)
 n=0 if not power.group(1) else (int(power.group(2)) if power.group(2) else 1)
 st=st[power.end():]
 for source,field in [('T',r'\widetilde{\mathcal D}_1'),('D0',r'\mathcal D_0'),('D1',r'\mathcal D_1')]:
  for iso,frac in [('h','1/2'),('q','3/2')]:st=st.replace(field+'^{'+frac+'}',' '+str(mom[source,iso,n])+' ')
 for token in [r'\bigl',r'\bigr']:st=st.replace(token,'')
 assert '\\' not in st,st
 return '('+st+')'
def rhs(label):
 end=tex.index(r'\label{'+label+'}')
 start=tex.rfind(r'\begin{align}',0,end)
 block=re.sub(r'\s+',' ',tex[start:end].split('={}&',1)[1])
 block=re.sub(r'\\bigl\\langle(.*?)\\bigr\\rangle_\{t_s\}',moment_repl,block,flags=re.S)
 for a,b in [(r'M_{D_1}','M'),(r'E_{D_1}','E'),(r'\Delta_{D_1\pi}','D1'),(r'\Delta_{D\pi}','D'),(r'\Sigma_0','S'),(r'\sigma_\pi','sig')]:block=block.replace(a,' '+b+' ')
 for token in [r'\Bigl',r'\Bigr',r'\bigl',r'\bigr',r'\left',r'\right',r'\notag',r'\\','&']:block=block.replace(token,'')
 block=block.replace(r'\{','(').replace(r'\}',')')
 block=fractions(roots(block)).replace('{','(').replace('}',')').replace('[','(').replace(']',')').strip().rstrip('.')
 assert '\\' not in block,block
 return parse_expr(block,local_dict={**local,'sqrt':sp.sqrt},transformations=standard_transformations+(implicit_multiplication_application,convert_xor))
sub={old['s']:s,old['a']:(S-s)/2,old['B']:sp.sqrt(s)*X*sig,old['mu']:M**2,old['A']:D1*D,old['Delta']:D,old['g']:E*sig/X,old['U']:3*M**2/(2*sp.sqrt(s)*X*sig),old['V']:3*M**2*E/(4*sp.sqrt(s)*X**2)}
checks={}
for i,label in enumerate(['eq:hat-M0-explicit','eq:hat-M1-explicit','eq:hat-Mtilde-explicit']):
 actual=rhs(label);expected=0
 factor=[2*sp.sqrt(6)/3,-sp.Rational(4,3),sp.Integer(2)][i]
 for source,coefs in zip(('D0','D1','T'),old['expected'][i]):
  for n,coef in enumerate(coefs):
   expected+=factor*sp.sympify(coef).subs(sub)*(mom[source,'h',n]+(2 if i==0 else -1)*mom[source,'q',n])
 diff=sp.Poly(sp.expand(actual-expected),*mom.values())
 errors=[sp.factor(v) for v in diff.coeffs() if sp.factor(v)!=0]
 assert not errors,(label,errors)
 checks[label]={'all_independent_moment_coefficients_match':True,'residuals':[]}
result={'passed':True,'method':'Actual delivered LaTeX RHS parsed, including powers and isospin weights; coefficients of all independent angular averages compared exactly with original audited projector polynomials.','checks':checks}
path.with_name('check_s_hats_actual_tex.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
