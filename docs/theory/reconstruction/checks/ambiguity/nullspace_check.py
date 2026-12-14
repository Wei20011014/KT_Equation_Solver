import sympy as S

# S,T,U denote s,t,u divided by M_D1^2. All equations are the four
# final reconstruction formulas, with U=Sigma/M_D1^2-S-T.
s,t,sigma,delta,kappa=S.symbols('s t sigma delta kappa')
u=sigma-s-t
v=S.symbols('a b c d e f g h i j k l')
a,b,c,d,e,f,g,h,i,j,k,l=v
m00,m01,m02,m10,m11,mt0,mt1,mt2=S.symbols('m00 m01 m02 m10 m11 mt0 mt1 mt2')
M0=m00+m01*s+m02*s*s
M1=m10+m11*s
Mt=mt0+mt1*s+mt2*s*s
D0h=lambda x:a+b*x+k*x*x
D0q=lambda x:c+d*x+l*x*x
Dth=lambda x:e+i*x
Dtq=lambda x:f+j*x
K=lambda x,y:x*(s-y)+kappa
A=S.sqrt(6)/3
C=S.Rational(2,3)
FA0=M0+A*(D0h(t)+D0h(u)+2*D0q(t)+2*D0q(u)+K(t,u)*g+K(u,t)*g+2*K(t,u)*h+2*K(u,t)*h-(delta-3*t)*Dth(t)/2-(delta-3*u)*Dth(u)/2-(delta-3*t)*Dtq(t)-(delta-3*u)*Dtq(u))
FB0=A*(-D0h(t)+D0h(u)-2*D0q(t)+2*D0q(u)-K(t,u)*g+K(u,t)*g-2*K(t,u)*h+2*K(u,t)*h+(delta+t)*Dth(t)/2-(delta+u)*Dth(u)/2+(delta+t)*Dtq(t)-(delta+u)*Dtq(u))
FA1=(u-t)*M1+C*(-D0h(t)+D0h(u)+D0q(t)-D0q(u)-K(t,u)*g+K(u,t)*g+K(t,u)*h-K(u,t)*h+(delta-3*t)*Dth(t)/2-(delta-3*u)*Dth(u)/2-(delta-3*t)*Dtq(t)/2+(delta-3*u)*Dtq(u)/2)
FB1=Mt+C*(D0h(t)+D0h(u)-D0q(t)-D0q(u)+K(t,u)*g+K(u,t)*g-K(t,u)*h-K(u,t)*h-(delta+t)*Dth(t)/2-(delta+u)*Dth(u)/2+(delta+t)*Dtq(t)/2+(delta+u)*Dtq(u)/2)
forms=[S.expand(x) for x in [FA0,FB0,FA1,FB1]]
coeffs=[x for form in forms for x in S.Poly(form,s,t).coeffs()]
unknowns=[m00,m01,m02,m10,m11,mt0,mt1,mt2,*v]
matrix,rhs=S.linear_eq_to_matrix(coeffs,unknowns)
print('N3 variables',len(unknowns),'rank',matrix.rank(),'nullity',len(matrix.nullspace()))
targets=[b,k,l,i,m00,m01,m02,m10,m11,mt0,mt1,mt2]
sol=S.solve(coeffs,targets,dict=True)[0]
for x in targets:print(x,'=',S.factor(sol[x]))
print('Verification', [S.simplify(form.subs(sol)) for form in forms])
small={g:0,h:0,i:0,j:0,k:0,l:0,m02:0,m11:0,mt2:0}
coeffs2=[x for form in forms for x in S.Poly(form.subs(small),s,t).coeffs()]
unknowns2=[x for x in unknowns if x not in small]
matrix2,rhs2=S.linear_eq_to_matrix(coeffs2,unknowns2)
print('N2 variables',len(unknowns2),'rank',matrix2.rank(),'nullity',len(matrix2.nullspace()))
sol2=S.solve(coeffs2,[b,m00,m01,m10,mt0,mt1],dict=True)[0]
for x,y in sol2.items():print('N2',x,'=',S.factor(y))
# Five gauge conditions correspond to a,c,d,e,f, so the gauge-condition
# map is explicitly the identity for our five free parameters.
print('N2 five Taylor changes', [a,c,d,e,f])
print('N3 residual gauge with same five conditions', {x:S.factor(y.subs({a:0,c:0,d:0,e:0,f:0})) for x,y in sol.items()})

# Compact five-parameter n=2 expressions, with arguments in dimensionless units.
compact2={
    M0:S.expand(-A*(2*a+4*c+(e+2*f)*(2*(sigma-s)-delta))),
    M1:2*d-S.Rational(4,3)*e+f/3,
    Mt:-S.Rational(4,3)*(a-c)+(2*d-f)*(sigma-s)+C*(e-f)*delta,
}
for form,wanted in compact2.items():
    assert S.simplify(form.subs(small).subs(sol2)-wanted)==0

# Extra three modes preserving all five of the n=2 Taylor gauge conditions.
extra={
    M0:2*A*(g+2*h)*((sigma-s)**2-kappa),
    M1:(-3*delta*j+(8*g+10*h+12*j)*sigma-4*(2*g+h+3*j)*s)/3,
    Mt:((sigma-s)*(-3*delta*j+(4*g+2*h)*sigma-4*(g-h)*s)-4*(g-h)*kappa)/3,
}
for form,wanted in extra.items():
    assert S.simplify(form.subs(sol).subs({a:0,c:0,d:0,e:0,f:0})-wanted)==0
print('Compact formula checks passed')

# Match the parent's proposed mass-replaced Stoffer (2.96) parametrization.
AA,BB,CC=S.symbols('AA BB CC')
abc={g:(6*CC-2*AA-3*BB)/4,h:AA,j:BB}
stoffer_M0=(2*AA-BB+2*CC)*((sigma-s)**2-kappa)/2
stoffer_M1=-(AA+BB+2*CC)*sigma+BB*delta/2+(BB+2*CC)*s
stoffer_Mt=((BB-2*CC)*sigma**2-(2*AA+BB-2*CC)*kappa+BB*sigma*delta)/2-(BB*delta+2*(AA+BB-2*CC)*sigma)*s/2+(2*AA+BB-2*CC)*s*s/2
assert S.simplify(extra[M0].subs(abc)-S.sqrt(6)*stoffer_M0)==0
assert S.simplify(extra[M1].subs(abc)+2*stoffer_M1)==0
assert S.simplify(extra[Mt].subs(abc)+2*stoffer_Mt)==0
print('Stoffer 2.96 factors sqrt(6), -2, -2 verified')
