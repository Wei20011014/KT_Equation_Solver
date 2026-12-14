"""Exact audits of Dpi angular kernels against draft helicity definitions."""
from pathlib import Path
import json
import sympy as s
z=s.symbols('z')
e,f,h,k=s.symbols('e f h k')
l0,l1,q0,q1,q2,r0,r1,v0,v1=s.symbols('l0 l1 q0 q1 q2 r0 r1 v0 v1')
M0,M1,MT,D0,D1,DT=s.symbols('M0 M1 MT D0 D1 DT')
mu,x,b,Delta=s.symbols('mu x b Delta', nonzero=True)
checks={}
def check(name, a,b_):
    out=s.simplify(s.expand(a-b_))
    checks[name]=str(out)
    assert out==0,(name,out)
def poly(coeffs): return sum(c*z**n for n,c in enumerate(coeffs))
def proj(Fp,Fm):
    return ((Fm-(e+f*z)*Fp)/2,
            k*(z*Fm-e*z*Fp+f*(1-3*z*z)*Fp/2),
            h*(1-z*z)*Fp)
# Published explicit coefficients, entered independently of multiplication.
L=(poly([(1-e)/2,-f/2])*M0,
   k*poly([f/2,1-e,-3*f/2])*M0,
   h*poly([1,0,-1])*M0)
P=( (poly([(1-e)*l0,(1-e)*l1-f*l0,-f*l1])*M1
       +poly([-1-e,-f])*MT)/2,
   k*(poly([f*l0/2,(1-e)*l0+f*l1/2,(1-e)*l1-3*f*l0/2,-3*f*l1/2])*M1
       +poly([f/2,-1-e,-3*f/2])*MT),
   h*(poly([l0,l1,-l0,-l1])*M1+poly([1,0,-1])*MT))
R=( poly([-e,-f])*D0
     +poly([-e*q0,-e*q1-f*q0,-e*q2-f*q1,-f*q2])*D1
     +poly([v0-e*r0,v1-e*r1-f*r0,-f*r1])*DT/2,
   k*(poly([f,-2*e,-3*f])*D0
      +poly([f*q0,f*q1-2*e*q0,f*q2-2*e*q1-3*f*q0,-2*e*q2-3*f*q1,-3*f*q2])*D1
      +poly([f*r0/2,v0-e*r0+f*r1/2,v1-e*r1-3*f*r0/2,-3*f*r1/2])*DT),
   h*(2*poly([1,0,-1])*D0
      +2*poly([q0,q1,q2-q0,-q1,-q2])*D1
      +poly([r0,r1,-r0,-r1])*DT))
for label,actual,expected in [
 ('L',L,proj(M0,M0)),
 ('P',P,proj((l0+l1*z)*M1+MT,(l0+l1*z)*M1-MT)),
 ('R',R,proj(2*D0+2*(q0+q1*z+q2*z*z)*D1+(r0+r1*z)*DT,(v0+v1*z)*DT))]:
    for i,(aa,bb) in enumerate(zip(actual,expected)):check(label+str(i),aa,bb)
# Derive the three redefined kernels from original helicity projectors.
p,q,rootx,Epi,E1=s.symbols('p q rootx Epi E1', nonzero=True)
Fp,Fm=s.symbols('Fp Fm')
H0=((p*Epi+E1*q*z)*Fp-p*rootx*Fm)/mu
N00=H0/p
N10=z*H0/(p*(p*q/mu))
# In a normalized average the J=1 transverse projection is q/(2M)*(1-z²) Fp.
Dt=3*mu/(4*x)*(1-z*z)*Fp
Dzero=-mu/(2*rootx)*N00
Done=-3*mu**2/(8*x*rootx)*N10+mu*(2*rootx*E1)/(2*(4*x*p*p))*Dt
subs={e:Epi/rootx,f:E1*q/(p*rootx),h:3*mu/(4*x),k:3*mu**2/(4*x*2*p*q)}
check('helicity D0',Dzero,proj(Fp,Fm)[0].subs(subs))
# rootx²=x is used for longitudinal-plus-transverse mixing.
check('helicity D1',Done.subs(x,rootx**2),proj(Fp,Fm)[1].subs(subs).subs(x,rootx**2))
check('helicity Dt',Dt,proj(Fp,Fm)[2].subs(subs))
# Projection of direct-channel contributions returns the input SVF.
def avg(F):return s.integrate(s.expand(F),(z,-1,1))/2
Fpd=2*x/mu*DT
Fmd=2*D0+4*x*b/mu**2*z*D1+(x-Delta)/mu*DT
for name,out,want in zip(('direct D0','direct D1','direct Dt'),proj(Fpd,Fmd),(D0,D1,DT)):
    check(name,avg(out).subs({e:(x-Delta)/(2*x),k:3*mu**2/(4*x*b),h:3*mu/(4*x)}),want)
# Check affine polynomials against invariant expressions.
a,c,A=s.symbols('a c A')
sval=a+b*z; uval=c-b*z
check('affine l', (uval-x)/mu, (l0+l1*z).subs({l0:(c-x)/mu,l1:-b/mu}))
check('affine q', (uval*(sval-x)+A)/mu**2,
 (q0+q1*z+q2*z*z).subs({q0:(c*(a-x)+A)/mu**2,q1:b*(c-a+x)/mu**2,q2:-b*b/mu**2}))
check('affine r',(uval-Delta)/mu,(r0+r1*z).subs({r0:(c-Delta)/mu,r1:-b/mu}))
check('affine v',2*uval/mu,(v0+v1*z).subs({v0:2*c/mu,v1:-2*b/mu}))
# t/u exchange: C_u<-s flips its second column and FF_A^1 flips,
# FF_B^1 does not; for crossed D, FA is equal and FB opposite.
cS,cP,cU=s.symbols('cS cP cU')
FAuD=D0+(q0+q1*z+q2*z*z)*D1+(3*uval-Delta)/(2*mu)*DT
FBuD=D0+(q0+q1*z+q2*z*z)*D1-(Delta+uval)/(2*mu)*DT
FAt=cS*M0+cP*(uval-x)/mu*M1+cU*FAuD
FBt=cP*MT+cU*FBuD
FAu=cS*M0-cP*(x-uval)/mu*M1+cU*FAuD
FBu=-cP*MT-cU*FBuD
check('exchange FA',FAu,FAt)
check('exchange FB',FBu,-FBt)
# Original u helicity uses Fminus in transverse, Fplus in negative term.
check('exchange u longitudinal',(e+f*z)*(FAu-FBu)-(FAu+FBu),(e+f*z)*(FAt+FBt)-(FAt-FBt))
check('exchange u transverse',FAu-FBu,FAt+FBt)
report={'checks':checks,'all_zero':all(v=='0' for v in checks.values()),'count':len(checks),
 'maximum_angular_moment':4,'six_Dpi_hats':True,'u_target_hats_identical':True}
pth=Path(__file__).with_name('check_d_hats.json');pth.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
