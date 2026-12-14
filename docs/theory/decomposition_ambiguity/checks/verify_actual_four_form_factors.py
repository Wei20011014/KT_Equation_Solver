#!/opt/anaconda3/bin/python
"""Independent Laurent-kernel audit of the four reconstructed form factors.

The normalized arguments s,t,u are physical invariants / M_D1**2.
No derivation sources are changed.  Symbolic identities below retain arbitrary
sigma, delta, beta; numeric-rational matrices are supplementary degree checks.
"""
import sympy as S

s,t,u,x = S.symbols('s t u x')
sigma,delta,beta = S.symbols('sigma delta beta')
r = sigma-s
q0,q1,q2,a,b,c,h,j,k = S.symbols('q0 q1 q2 a b c h j k')
sqrt6=S.sqrt(6)

def A(ds, at, other):
    d0,d1,dt=ds
    return d0.subs(x,at)+(at*(s-other)+beta)*d1.subs(x,at)-(delta-3*at)*dt.subs(x,at)/2

def B(ds, at, other):
    d0,d1,dt=ds
    return -d0.subs(x,at)-(at*(s-other)+beta)*d1.subs(x,at)+(delta+at)*dt.subs(x,at)/2

def actual_four(m0,m1,mt,half,threehalf):
    # Signs transcribed directly from final:F0, final:G0, final:F1, final:G1.
    ah,au=A(half,t,u),A(half,u,t)
    bh,bu=B(half,t,u),B(half,u,t)
    aq,av=A(threehalf,t,u),A(threehalf,u,t)
    bq,bv=B(threehalf,t,u),B(threehalf,u,t)
    return [m0+sqrt6*(ah+au+2*aq+2*av)/3,
            sqrt6*(bh-bu+2*bq-2*bv)/3,
            (u-t)*m1+S.Rational(2,3)*(-ah+au+aq-av),
            mt+S.Rational(2,3)*(-bh-bu+bq+bv)]

def crossed_from_QTU(Q,T,U):
    return [S.expand(T-(sigma-x)*Q-beta*Q/x+(delta-3*x)*(T+U)/(4*x)),
            Q/x,(T+U)/(2*x)]

Qe=q0+q1*x
Te=a+b*x-2*q1*x**2
Ue=c+2*q0*x
E=crossed_from_QTU(Qe,Te,Ue)
Me=-2*a-(b-2*q0)*r+2*q1*r**2
Qo=h+j*x+k*x**2
To=S.Symbol('d')+S.Symbol('e')*x+S.Symbol('f')*x**2-2*k*x**3
Uo=S.Symbol('g')+S.Symbol('i')*x+2*j*x**2+S.Rational(2,3)*k*x**3
d,e,f,g,i=S.symbols('d e f g i')
O=crossed_from_QTU(Qo,To,Uo)
Mo=e+2*h+f*r-2*k*r**2
Mto=-2*g-(i+2*h)*r-2*j*r**2-S.Rational(2,3)*k*r**3
half=[v/sqrt6-w for v,w in zip(E,O)]
threehalf=[v/sqrt6+w/2 for v,w in zip(E,O)]
result=actual_four(Me,Mo,Mto,half,threehalf)
for idx,amplitude in enumerate(result):
    assert S.cancel(amplitude.subs(u,sigma-s-t))==0,idx
print('PASS: full 13-parameter family annihilates all four original form factors symbolically.')
print('      sigma, delta and beta remained independent throughout this verification.')

# Show injectivity: the displayed 13 parameters all change at least one function.
params=[q0,q1,a,b,c,h,j,k,d,e,f,g,i]
coeffs=[]
for fun,var in [(Me,s),(Mo,s),(Mto,s)]+[(z,x) for z in E+O]:
    coeffs+=S.Poly(S.expand(var*fun),var).all_coeffs()
parammat=S.linear_eq_to_matrix(coeffs,params)[0]
assert parammat.subs({sigma:S.Rational(13,7),delta:S.Rational(5,11),beta:S.Rational(17,23)}).rank()==13
print('PASS: parameter-to-function map is injective (rank 13).')

def polynomial(name,variable,lo,hi):
    if hi<lo:return S.Integer(0),[]
    cs=list(S.symbols(' '.join(f'{name}_{z+20}' for z in range(lo,hi+1)),seq=True))
    return sum(cc*variable**power for cc,power in zip(cs,range(lo,hi+1))),cs

def dimension(shift=0,lower=-1,m_lower=0,ordinary=False,regular=False):
    unknown=[]
    def make(name,var,lo,hi):
        val,cs=polynomial(name,var,lo,hi)
        unknown.extend(cs)
        return val
    if ordinary:
        m0=make('m0',s,0,1);m1=make('m1',s,0,0);mt=make('mt',s,0,1)
        hds=[make('h0',x,0,1),S.Integer(0),make('ht',x,0,0)]
        qds=[make('q0',x,0,1),S.Integer(0),make('qt',x,0,0)]
    else:
        if regular:lower=0
        m0=make('m0',s,m_lower,2+shift)
        m1=make('m1',s,m_lower,2+shift)
        mt=make('mt',s,m_lower,3+shift)
        hds=[make('h0',x,lower,2+shift),make('h1',x,lower,1+shift),make('ht',x,lower,2+shift)]
        qds=[make('q0',x,lower,2+shift),make('q1',x,lower,1+shift),make('qt',x,lower,2+shift)]
    # hds/qds are sqrt(6) times the original functions, making the matrix rational.
    fs=actual_four(m0,m1,mt,[v/sqrt6 for v in hds],[v/sqrt6 for v in qds])
    fs[2]*=sqrt6;fs[3]*=sqrt6
    # Also scale independent odd-channel M coefficients to remove sqrt(6).
    oddcs=[v for v in unknown if str(v).startswith(('m1_','mt_'))]
    fs=[z.subs({v:v/sqrt6 for v in oddcs},simultaneous=True) for z in fs]
    vals={sigma:S.Rational(13,7),delta:S.Rational(5,11),beta:S.Rational(17,23)}
    eqs=[]
    for amp in fs:
        num=S.cancel(amp.subs(vals).subs(s,S.Rational(13,7)-t-u)).as_numer_denom()[0]
        eqs+=S.Poly(S.expand(num),t,u).coeffs()
    matrix=S.linear_eq_to_matrix(eqs,unknown)[0]
    rank=matrix.rank()
    n=len(unknown)-rank
    print(f'ANSATZ shift={shift}, crossed_min={lower}, s_min={m_lower}, ordinary={ordinary}, regular={regular}: variables={len(unknown)}, rank={rank}, nullity={n}',flush=True)
    assert n==(5 if ordinary else 9 if regular else 13)

dimension()
dimension(shift=1)
dimension(shift=2)
dimension(shift=1,lower=-2,m_lower=-1)
dimension(shift=0,lower=-3,m_lower=-2)
dimension(regular=True)
dimension(ordinary=True)

# Confirm fully expanded, residue-adapted parameterization.
er,ec,or_,oc,ol,ot0,ot1=S.symbols('er ec or oc ol ot0 ot1')
Ealt=[(delta*er/2-beta*q0)/x+a-sigma*q0-beta*q1-S.Rational(3,2)*er+delta*ec/2
      +(ec/2-q0-(sigma+delta/2)*q1)*x+q1*x*x/2,
      q0/x+q1,er/x+ec-q1*x]
Echeck=[S.expand(z.subs({b:2*ec-2*q0,c:2*er-a})) for z in E]
assert all(S.cancel(aa-bb)==0 for aa,bb in zip(Ealt,Echeck))
Oalt=[(delta*or_/2-beta*h)/x+ot0-sigma*h-beta*j+delta*oc/2-S.Rational(3,2)*or_
      +(ot1+h-sigma*j-beta*k+delta*ol/2-S.Rational(3,2)*oc)*x
      +(ol/2-j-(sigma+delta/3)*k)*x*x,
      h/x+j+k*x,or_/x+oc+ol*x-S.Rational(2,3)*k*x*x]
Ocheck=[S.expand(z.subs({d:ot0,e:ot1,f:2*ol-2*j,g:2*or_-ot0,i:2*oc-ot1})) for z in O]
assert all(S.cancel(aa-bb)==0 for aa,bb in zip(Oalt,Ocheck))
print('PASS: residue-adapted expanded formulas agree identically with the compact Q,T,U solution.')

# Audit the common hierarchy of supplementary conditions, independent of the
# initial finite-degree matrix calculation.
pole_constraints=[q0,h,a+c,d+g]
growth_constraints=[k]
regular_subs={q0:0,h:0,c:-a,g:-d,k:0}
hr=[S.cancel(z.subs(regular_subs)) for z in half]
qr=[S.cancel(z.subs(regular_subs)) for z in threehalf]
taylor_constraints=[hr[0].subs(x,0),qr[0].subs(x,0),
                    hr[2].subs(x,0),qr[2].subs(x,0),S.diff(qr[0],x).subs(x,0)]
all_base=pole_constraints+growth_constraints+taylor_constraints
def constraints_dimension(eqs):
    return 13-S.linear_eq_to_matrix(eqs,params)[0].rank()
assert constraints_dimension(pole_constraints)==9
assert constraints_dimension(pole_constraints+growth_constraints)==8
assert constraints_dimension(all_base)==3
assert constraints_dimension(all_base+[q1,j,f])==0
assert constraints_dimension(all_base+[qr[1].subs(x,0),S.diff(qr[2],x).subs(x,0),
                                      S.diff(qr[0],x,2).subs(x,0)/2])==0
print('PASS: supplementary conditions give 13 -> regular 9 -> broad-growth 8 -> five Taylor zeros 3.')
print('PASS: either n=2 growth restrictions or n=3 extra Taylor slots remove the final three modes.')

A0,B0,C0=S.symbols('A B C')
pvalue=sqrt6*(2*A0-B0+2*C0)/4
jvalue=A0+B0/2-C0
fvalue=2*B0+4*C0
evalue=(2*sigma+delta)*pvalue/sqrt6-delta*fvalue/4+(sigma-delta/2)*jvalue
threepar={q0:0,h:0,k:0,q1:pvalue,j:jvalue,f:fvalue,
          a:beta*pvalue,c:-beta*pvalue,b:0,
          d:beta*jvalue,g:-beta*jvalue,e:evalue,i:-evalue}
qthree=[S.cancel(z.subs(threepar)) for z in threehalf]
assert S.cancel(qthree[0]-C0*x*x)==0
assert S.cancel(qthree[1]-A0)==0
assert S.cancel(qthree[2]-B0*x)==0
print('PASS: the final three parameters can be exactly the D^(3/2) shifts (C x^2, A, B x).')
print('PASS: all independent algebra and degree-extension checks completed.')
