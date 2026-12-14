"""Independent algebra checks; reads the authored sources without regenerating them."""
from pathlib import Path
import ast
import re
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application

SRC = Path(__file__).resolve().parents[1]
out = []

def check(name, expr):
    result = sp.simplify(sp.expand_power_base(expr, force=True))
    if result != 0:
        raise AssertionError(f'{name}: {result}')
    out.append('PASS ' + name)

x, y = sp.symbols('x y', positive=True)
n = sp.symbols('n', integer=True, positive=True)
a,b,c = sp.symbols('a b c')
base = x**n/((y-x)*y**n)
one = x**(n-1)/((y-x)*y**(n-1)) - x**(n-1)/y**n
two = x**(n-2)/((y-x)*y**(n-2)) - x**(n-2)/y**(n-1) - x**(n-1)/y**n
linear = (a+b*x)*x**(n-1)/((y-x)*y**(n-1)) - a*x**(n-1)/y**n
quadratic = (a+b*x+c*x*x)*x**(n-2)/((y-x)*y**(n-2)) - (a+b*x)*x**(n-2)/y**(n-1) - a*x**(n-1)/y**n
check('general n elementary one-step kernel', base-one)
check('general n elementary two-step kernel', base-two)
check('general n linear numerator and negative remainder', base*(a+b*y)-linear)
check('general n quadratic numerator and both negative remainders', base*(a+b*y+c*y*y)-quadratic)

s,t,u,S,D1,D,M = sp.symbols('s t u S D1 D M', real=True)
mapping_cases = [
    ('s at fixed u', {a:2*u-S,b:1}, linear, (u-t)),
    ('s at fixed t', {a:S-2*t,b:-1}, linear, (u-t)),
]
for name,sub,expr,pref in mapping_cases:
    check(name+' extracted factor', (a+b*x).subs(sub).subs(x,s).subs(u,S-s-t)-pref.subs(u,S-s-t))
for name,var,sub,pref in [
    ('t at fixed u',t,{a:D1*D,b:S-2*u,c:-1},t*(s-u)+D1*D),
    ('u at fixed t',u,{a:D1*D,b:S-2*t,c:-1},u*(s-t)+D1*D),
    ('t at fixed s',t,{a:D1*D,b:2*s-S,c:1},t*(s-u)+D1*D),
    ('u at fixed s',u,{a:D1*D,b:2*s-S,c:1},u*(s-t)+D1*D),
]:
    check(name+' extracted quadratic factor', ((a+b*x+c*x*x).subs(sub).subs(x,var)-pref).subs(u,S-s-t))
    check(name+' integral remainder', (base*(a+b*y+c*y*y)-quadratic).subs(sub))
for slope in (-3,1):
    check(f'transverse slope {slope} remainder', (base*(a+b*y)-linear).subs({a:D,b:slope}))
for order in (2,3,4,5):
    rem = (-(a+b*x)*x**(n-2)/y**(n-1)-a*x**(n-1)/y**n).subs(n,order)
    assert sp.Poly(rem,x).degree() <= order-1
out.append('PASS remainders have degree at most n-1 (structural factors n-2 and n-1; n=2..5 checked)')

# Load generator definitions only, avoiding its file-writing statements.
generator = SRC / 'generate_dispersive_steps.py'
tree = ast.parse(generator.read_text())
nodes = [node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
nodes += [node for node in tree.body if isinstance(node,ast.Assign)
          and any(isinstance(target,ast.Name) and target.id in ('BASE','DEL') for target in node.targets)]
ns = {'__file__':str(generator)}
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(generator),'exec'),ns)

locals_ = {str(v):v for v in (s,t,u,S,D1,D,M)}
locals_.update({'pi':sp.pi,'sqrt':sp.sqrt})
for name in ('M0s','M1s','Mt1s','N0t','N0u','N1t','N1u','Nt1t','Nt1u','R0t','R0u','R1t','R1u','Rt1t','Rt1u'):
    locals_[name] = sp.Symbol(name)

def group(text,pos):
    if text[pos] != '{':
        return text[pos],pos+1
    depth=1
    for j in range(pos+1,len(text)):
        if text[j]=='{':depth+=1
        if text[j]=='}':depth-=1
        if depth==0:return text[pos+1:j],j+1
    raise ValueError(text)

def convert_frac(text):
    while '\\frac' in text:
        pos=text.index('\\frac')
        top,end=group(text,pos+5)
        bottom,end=group(text,end)
        text=text[:pos]+'(('+convert_frac(top)+')/('+convert_frac(bottom)+'))'+text[end:]
    return text

def normalize_source_notation(text):
    """Map the source note's notation to private symbols used by this audit."""
    text=text.replace(r'M_{D_1}','M')
    for isospin,family in [('1/2','N'),('3/2','R')]:
        text=text.replace(r'\widetilde{\mathcal D}_1^{'+isospin+'}',r'\widetilde '+family+'_1')
        for j in ('0','1'):
            text=text.replace(r'\mathcal D_'+j+'^{'+isospin+'}',family+'_'+j)
    text=text.replace(r'\widetilde{\mathcal M}_1',r'\widetilde M_1')
    text=text.replace(r'\mathcal M_0','M_0').replace(r'\mathcal M_1','M_1')
    text=text.replace(r'\\*','').replace('[','(').replace(']',')')
    return text

def parse_math(text,order_n=2):
    text=normalize_source_notation(text)
    text=text.replace('\\Delta_{D_1\\pi}','(D1)').replace('\\Delta_{D\\pi}','(D)')
    text=text.replace('\\Sigma_0','S').replace('\\sqrt6','sqrt(6)').replace('\\pi','pi')
    text=text.replace('^{n-2}','^{'+str(order_n-2)+'}').replace('^{n-1}','^{'+str(order_n-1)+'}')
    text=text.replace('^{n}','^{'+str(order_n)+'}').replace('^n','^{'+str(order_n)+'}')
    for letter in ('N','R','M'):
        for arg in ('s','t','u'):
            text=text.replace('\\widetilde '+letter+'_1('+arg+')',letter+'t1'+arg)
            for j in ('0','1'):
                text=text.replace(letter+'_'+j+'('+arg+')',letter+j+arg)
    text=convert_frac(text)
    while r'\sqrt' in text:
        pos=text.index(r'\sqrt')
        radicand,end=group(text,pos+5)
        text=text[:pos]+'(sqrt('+radicand+'))'+text[end:]
    text=text.replace('\\notag','').replace('\\nonumber','').replace('\\\\','').replace('&','')
    text=text.replace('^','**').replace('{','(').replace('}',')')
    text=text.replace('()','')
    text=' '.join(text.split()).rstrip('.,')
    return parse_expr(text,local_dict=locals_,transformations=standard_transformations+(implicit_multiplication_application,))

tex=(SRC/'04_polynomials_functions.tex').read_text()
finals={}
for F in ('F','G'):
    for iso in (0,1):
        label=f'final:{F}{iso}'
        match=re.search(r'\\begin\{align\}((?:(?!\\end\{align\}).)*?)\\label\{'+re.escape(label)+r'\}',tex,re.S)
        assert match,label
        body=match.group(1).split('={}',1)[1]
        finals[(F,iso)]=parse_math(body)
        expected=0
        terms=ns['s_terms'](F,iso,'u',False)
        if terms:
            name = 'M0s' if (F,iso)==('F',0) else ('M1s' if F=='F' else 'Mt1s')
            power=1 if name=='M1s' else 2
            coeff=parse_math(terms[0][0].split('\\int_',1)[0])
            expected+=sp.simplify(coeff/(s**power/sp.pi))*locals_[name]
        for ch in ('t','u'):
            terms=ns['cross_terms'](F,iso,ch,'u' if ch=='t' else 't',False)
            var=t if ch=='t' else u
            for j,term in enumerate(terms):
                family='N' if j<3 else 'R'
                local=j%3
                name=family+('0' if local==0 else '1' if local==1 else 't1')+ch
                power=(2,0,1)[local]
                coeff=parse_math(term[0].split('\\int_',1)[0])
                expected+=sp.simplify(coeff/(var**power/sp.pi))*locals_[name]
        check(f'actual 04 {F}{iso} matches generator common coefficients',finals[(F,iso)]-expected)
        swaps={t:u,u:t}
        for family in ('N0','N1','Nt1','R0','R1','Rt1'):
            swaps[locals_[family+'t']]=locals_[family+'u']
            swaps[locals_[family+'u']]=locals_[family+'t']
        parity=(-1)**(iso+(F=='G'))
        check(f'actual 04 {F}{iso} Bose parity',finals[(F,iso)].subs(swaps,simultaneous=True)-parity*finals[(F,iso)])

# Verify actual reconstructed expressions realize the inverse polynomial map.
pF0,pF1,qG,qF,pG0,pG1=sp.symbols('pF0 pF1 qG qF pG0 pG1')
n01=3*qG/sp.sqrt(6)
allocation={v:0 for key,v in locals_.items() if key.startswith(('M0s','M1s','Mt1s','N0','N1','Nt1','R0','R1','Rt1'))}
allocation.update({locals_['M0s']:pF0-S*qG/M**2+(pF1+qG)*s/M**2,
                   locals_['M1s']:qF-2*qG/sp.sqrt(6),
                   locals_['Mt1s']:pG0-2*S*qG/(sp.sqrt(6)*M**2)+(pG1+2*qG/sp.sqrt(6))*s/M**2,
                   locals_['N0t']:n01*t/M**2,locals_['N0u']:n01*u/M**2})
targets={('F',0):pF0+pF1*s/M**2,('G',0):qG*(u-t)/M**2,('F',1):qF*(u-t)/M**2,('G',1):pG0+pG1*s/M**2}
for key,expression in finals.items():
    check(f'actual 04 {key} inverse map spans residual polynomial',(expression.subs(allocation)-targets[key]).subs(u,S-s-t))

# Three-direction polynomial compatibility.
aa,bb,cc,dd=sp.symbols('aa bb cc dd')
check('n=2 third-direction second derivative is -2d',sp.diff((aa+bb*s+cc*t+dd*s*t).subs(t,S-u-s),s,2)+2*dd)
aa21,aa12,aa22=sp.symbols('a21 a12 a22')
trial=(aa21*s*s*t+aa12*s*t*t+aa22*s*s*t*t).subs(t,S-u-s).expand()
check('n=3 quartic coefficient is a22',trial.coeff(s,4)-aa22)
check('n=3 cubic coefficient after a22=0 is a12-a21',trial.subs(aa22,0).coeff(s,3)-(aa12-aa21))
v=sp.symbols('v')
check('n=3 extra direction cubic term',(s*s*t+s*t*t).subs(t,(S-s+v)/2)-s*((S+v)**2-s*s)/4)

# Parse each actually generated raw/rearranged term and verify its entire
# difference is precisely the generic signed polynomial moment integrand.
Y=sp.symbols('Y', positive=True)
locals_['Y']=Y
massD,sigma,Ls,L,Q=sp.symbols('massD sigma Ls L Q', nonzero=True)
locals_.update({str(v):v for v in (massD,sigma,Ls,L,Q)})
wave_pattern=re.compile(r"\\operatorname\{Im\}f_\{([01]),(0|\\perp)(?:;([tu]))?\}\^\{\((0|1|1/2|3/2)\)\}\(([stu])'\)")

def original_wave(ch,isospin,J,helicity):
    name='wave'+ch+isospin.replace('/','over')+str(J)+('p' if helicity==r'\perp' else 'z')
    if name not in locals_:locals_[name]=sp.Symbol(name)
    return locals_[name]

def original_spectrum(ch,isospin,kind):
    if ch=='s':
        if kind==0:return M**2/sp.sqrt(Y)*original_wave('s','0',0,'0')
        if kind==2:return 3*M/(sp.sqrt(Y)*sigma)*original_wave('s','1',1,r'\perp')
        return (3*M**2/(4*sp.sqrt(Y))*original_wave('s','1',1,'0')
                +3*M**3*(Y+M**2-massD**2)/(sp.sqrt(Y)*sigma*Ls)*original_wave('s','1',1,r'\perp'))
    if kind==0:return -M**2/(2*sp.sqrt(Y))*original_wave(ch,isospin,0,'0')
    if kind==2:return 3*M**3/(2*Y*Q)*original_wave(ch,isospin,1,r'\perp')
    return (-3*M**4/(8*Y*sp.sqrt(Y))*original_wave(ch,isospin,1,'0')
            +3*M**5*(Y+D1)/(4*Y*Q*L)*original_wave(ch,isospin,1,r'\perp'))

def parse_original(text,order_n):
    def replace_wave(match):
        J,helicity,channel,isospin,arg=match.groups()
        assert channel==arg or (channel is None and arg=='s'),('wrong original channel label',match.group(0))
        return '('+str(original_wave(arg,isospin,int(J),helicity))+')'
    text=wave_pattern.sub(replace_wave,text)
    for ch in ('s','t','u'):
        z=ch+"'"
        text=text.replace(r'\lambda('+z+r',M_{D_1}^2,M_D^2)','(Ls)')
        text=text.replace(r'\lambda('+z+r',M_{D_1}^2,M_\pi^2)','(L)')
        text=text.replace(r'\sigma_\pi('+z+')','(sigma)')
        text=text.replace(r'q_{D\pi}('+z+')','(Q)')
        text=text.replace(z,'Y')
    text=text.replace('M_D','massD')
    text=re.sub(r'\\\\\[[^]]*\]','',text)
    for command in (r'\qquad',r'\quad',r'\left',r'\right',r'\begin{aligned}',r'\end{aligned}',r'\,'):
        text=text.replace(command,'')
    text=text.replace('-i0','')
    return parse_math(text,order_n)

def literal_generated_integrand(term,order_n):
    text=term[0]
    left,right=text.split('\\int_',1)
    right=right.split('^\\infty',1)[1]
    right=re.sub(r"\\,d[stu]'",'',right)
    value=parse_original(left,order_n)*parse_original(right,order_n)
    if len(term)==2:
        continuation=term[1].split(r'\times',1)[1]
        continuation=re.sub(r"\\,d[stu]'",'',continuation)
        value*=parse_original(continuation,order_n)
    return value

def generated_integrand(term,order_n):
    match=wave_pattern.search(' '.join(term))
    assert match,('missing original wave',term)
    J,helicity,channel,isospin,ch=match.groups()
    kind=1 if len(term)==2 else (0 if J=='0' else 2)
    value=literal_generated_integrand(term,order_n)
    return sp.cancel(value/original_spectrum(ch,isospin,kind)),locals_[ch]

def independent_descriptors(F,iso,fixed):
    descriptors=[]
    if fixed!='s' and (F,iso)!=('G',0):
        descriptors.append(('s','0' if iso==0 else '1',0 if iso==0 else (1 if F=='F' else 2)))
    for ch in ('t','u'):
        if fixed==ch:continue
        for isospin in ('1/2','3/2'):
            for kind in (0,1,2):descriptors.append((ch,isospin,kind))
    return descriptors

def independent_channel_kernel(F,iso,fixed,descriptor,order_n,raw):
    ch,isospin,kind=descriptor
    var=locals_[ch]
    power=order_n if raw or kind==0 or (ch=='s' and kind==2) else order_n-(2 if ch!='s' and kind==1 else 1)
    if ch=='s':
        coefficient=sp.Integer(1)
        if kind==1:
            coefficient=((Y+2*u-S) if fixed=='u' else (S-2*t-Y)) if raw else u-t
            coefficient/=M**2
    else:
        if iso==0:weight=sp.sqrt(6)/3 if isospin=='1/2' else 2*sp.sqrt(6)/3
        else:weight=(-sp.Rational(2,3) if isospin=='1/2' else sp.Rational(2,3))*(1 if ch=='t' else -1)
        orientation=-1 if F=='G' and ch=='t' else 1
        coefficient=weight*orientation
        if kind==1:
            if raw:
                other=u if ch=='t' else t
                angular=Y*(2*s-S+Y)+D1*D if fixed=='s' else Y*(S-2*other-Y)+D1*D
            else:angular=var*(s-(u if ch=='t' else t))+D1*D
            coefficient*=angular/M**4
        elif kind==2:
            argument=Y if raw else var
            coefficient*=-(D-3*argument if F=='F' else D+argument)/(2*M**2)
    return coefficient*var**power/(sp.pi*(Y-var)*Y**power)

for order_n in (2,3,4):
    total=0
    for fixed in ('u','t','s'):
        active=s if fixed!='s' else t
        replacement={t:S-u-s} if fixed=='u' else ({u:S-t-s} if fixed=='t' else {u:S-s-t})
        for F in ('F','G'):
            for iso in (0,1):
                raw=ns['all_terms'](F,iso,fixed,True)
                rearr=ns['all_terms'](F,iso,fixed,False)
                descriptors=independent_descriptors(F,iso,fixed)
                assert len(raw)==len(rearr)==len(descriptors)
                for old,new,descriptor in zip(raw,rearr,descriptors):
                    expected_ch,expected_isospin,expected_kind=descriptor
                    for written_term in (old,new):
                        written_waves=[m.groups() for m in wave_pattern.finditer(' '.join(written_term))]
                        expected_helicities=['0',r'\perp'] if expected_kind==1 else (['0'] if expected_kind==0 else [r'\perp'])
                        assert [w[1] for w in written_waves]==expected_helicities,('helicity labels',descriptor,written_waves)
                        assert all(w[0]==('0' if expected_kind==0 else '1') and w[3]==expected_isospin and w[4]==expected_ch for w in written_waves),('partial-wave labels',descriptor,written_waves)
                    old_expr,var=generated_integrand(old,order_n)
                    new_expr,_=generated_integrand(new,order_n)
                    assert sp.cancel(old_expr-independent_channel_kernel(F,iso,fixed,descriptor,order_n,True))==0,('raw original-wave coefficient',order_n,F,iso,fixed,descriptor)
                    assert sp.cancel(new_expr-independent_channel_kernel(F,iso,fixed,descriptor,order_n,False))==0,('rearranged original-wave coefficient',order_n,F,iso,fixed,descriptor)
                    q=sp.cancel(old_expr*(Y-var)*Y**order_n/var**order_n)
                    qpoly=sp.Poly(q,Y)
                    degree=qpoly.degree()
                    if degree==0:
                        expected=0
                    elif degree==1:
                        expected=-qpoly.nth(0)*var**(order_n-1)/Y**order_n
                    elif degree==2:
                        expected=-(qpoly.nth(0)+qpoly.nth(1)*var)*var**(order_n-2)/Y**(order_n-1)-qpoly.nth(0)*var**(order_n-1)/Y**order_n
                    else: raise AssertionError(('unexpected numerator degree',degree))
                    residual=sp.cancel((old_expr-new_expr-expected).subs(replacement))
                    assert sp.simplify(residual)==0,(fixed,F,iso,old,new,residual)
                    difference=sp.cancel((old_expr-new_expr).subs(replacement))
                    assert sp.Poly(difference,active).degree()<=order_n-1
                    total+=1
    out.append(f'PASS n={order_n}: all {total} literal original-wave slice terms have correct scalar/P-wave coefficients, crossing signs, exact remainders and degree <= n-1')

# Independent check against the original Section 4.4 S/P wave expansion.
# Here the spectra are prescribed by 01_discontinuities.tex. The expected
# invariant amplitudes are built directly from the unrescaled f waves,
# including the opposite t/u signs of the B invariant.
massD,sigma,Ls,Lt,Lu,qt,qu=sp.symbols('massD sigma Ls Lt Lu qt qu', nonzero=True)
fs0,fs1,fsperp=sp.symbols('fs0 fs1 fsperp')
spectra={
    locals_['M0s']:M**2/sp.sqrt(s)*fs0,
    locals_['M1s']:3*M**2/(4*sp.sqrt(s))*fs1+3*M**3*(s+M**2-massD**2)/(sp.sqrt(s)*sigma*Ls)*fsperp,
    locals_['Mt1s']:3*M/(sp.sqrt(s)*sigma)*fsperp,
}
original_direct={
    ('F',0):M**2/sp.sqrt(s)*fs0,
    ('G',0):sp.Integer(0),
    ('F',1):3*(u-t)/(4*sp.sqrt(s))*fs1+3*M*(s+M**2-massD**2)*(u-t)/(sp.sqrt(s)*sigma*Ls)*fsperp,
    ('G',1):3*M/(sp.sqrt(s)*sigma)*fsperp,
}
for ch,var,other,q,L in [('t',t,u,qt,Lt),('u',u,t,qu,Lu)]:
    angular=var*(s-other)+D1*D
    alpha=(var-D)/(2*var)+(var+D1)*angular/(2*var*L)
    for family in ('N','R'):
        fzero,fone,fperp=sp.symbols(f'{family}{ch}zero {family}{ch}one {family}{ch}perp')
        spectra[locals_[family+'0'+ch]]=-M**2/(2*sp.sqrt(var))*fzero
        spectra[locals_[family+'1'+ch]]=-3*M**4/(8*var*sp.sqrt(var))*fone+3*M**5*(var+D1)/(4*var*q*L)*fperp
        spectra[locals_[family+'t1'+ch]]=3*M**3/(2*var*q)*fperp
        longitudinal=M**2/(2*sp.sqrt(var))*(fzero+3*angular/(4*var*M**2)*fone)
        directA=-longitudinal+3*M/(2*q)*(1+alpha)*fperp
        directB=(longitudinal+3*M/(2*q)*(1-alpha)*fperp) if ch=='t' else (-longitudinal+3*M/(2*q)*(alpha-1)*fperp)
        weight0=sp.sqrt(6)/3 if family=='N' else 2*sp.sqrt(6)/3
        weight1=(-sp.Rational(2,3) if family=='N' else sp.Rational(2,3))*(1 if ch=='t' else -1)
        for iso,weight in [(0,weight0),(1,weight1)]:
            original_direct[('F',iso)]+=weight*directA
            original_direct[('G',iso)]+=weight*directB
for key,expression in finals.items():
    check(f'actual 04 {key} with prescribed spectra equals original Section 4.4 S/P waves and crossing',expression.subs(spectra)-original_direct[key])

# Check the required derivational order in the actual source files.
svf_name=re.compile(r'\\mathcal [MD](?:_|\})')
early_sources=list(SRC.glob('01*.tex'))+list(SRC.glob('02*.tex'))+list(SRC.glob('03*.tex'))
for source in early_sources:
    assert svf_name.search(source.read_text()) is None,('premature named SVF',source.name)
final_source=(SRC/'04_polynomials_functions.tex').read_text()
introduction=final_source.index(r'\label{svf:definitions}')
assert svf_name.search(final_source[:introduction]) is None
assert final_source.index(r'\label{poly:G1}')<introduction
out.append('PASS logical order: original partial waves throughout 01/02/03; all six polynomial coefficients established before the nine named SVFs')

log='\n'.join(out)+'\n'
print(log)
(SRC/'checks/algebra_audit.log').write_text(log)
