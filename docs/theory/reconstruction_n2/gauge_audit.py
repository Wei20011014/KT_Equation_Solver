#!/usr/bin/env python3
"""Exact symbolic audit of the n=2 D1 -> D pi pi polynomial reconstruction.

Run with /opt/anaconda3/bin/python. All parameters remain symbolic;
there is no floating-point rank threshold or numerical mass substitution.
"""
from pathlib import Path
import sympy as S

mu = S.symbols('mu', nonzero=True)
Delta, Sigma, s, v, x = S.symbols('Delta Sigma s v x')
k = S.sqrt(6) / 3
t, u = (Sigma - s - v) / 2, (Sigma - s + v) / 2
r = (S.Rational(-2, 3), S.Rational(2, 3))

# Eleven raw ordinary-SVF polynomial coefficients.
a, b, m, e, f, ah, bh, gh, aq, bq, gq = S.symbols(
    'a b m e f ah bh gh aq bq gq')
raw = (a, b, m, e, f, ah, bh, gh, aq, bq, gq)

def At(z, ac, bc, gc):
    return ac + bc*z/mu - (Delta - 3*z)*gc/(2*mu)

def Bt(z, ac, bc, gc):
    return -ac - bc*z/mu + (Delta + z)*gc/(2*mu)

def reconstruct(m0, m1, mt, da_h, db_h, dg_h, da_q, db_q, dg_q):
    out = []
    for iso in (0, 1):
        ct = (k, 2*k) if iso == 0 else r
        cu = ct if iso == 0 else tuple(-z for z in ct)
        fa = m0 if iso == 0 else v*m1/mu
        fb = S.Integer(0) if iso == 0 else mt
        for wt, wu, ac, bc, gc in zip(
            ct, cu, (da_h, da_q), (db_h, db_q), (dg_h, dg_q)
        ):
            fa += wt*At(t, ac, bc, gc) + wu*At(u, ac, bc, gc)
            fb += wt*Bt(t, ac, bc, gc) - wu*Bt(u, ac, bc, gc)
        out.extend((S.expand(fa), S.expand(fb)))
    return S.Matrix(out)  # FA0, FB0, FA1, FB1

ff = reconstruct(a+b*s/mu, m, e+f*s/mu, ah,bh,gh,aq,bq,gq)
coeffs = S.Matrix([
    ff[0].coeff(s, 0), mu*ff[0].coeff(s, 1),
    mu*ff[1].coeff(v, 1), mu*ff[2].coeff(v, 1),
    ff[3].coeff(s, 0), mu*ff[3].coeff(s, 1)
])
R = S.simplify(coeffs.jacobian(raw))
assert R.shape == (6, 11)
assert R.rank() == 6
assert len(R.nullspace()) == 5

# Explicit five-parameter zero mode.
Ah, Aq, Bq, Gh, Gq = S.symbols('Ah Aq Bq Gh Gq')
Bh = (Gh + 2*Gq)/2 - 2*Bq
dM0 = -2*k*(Ah+2*Aq) + k*(Delta-2*Sigma)*(Gh+2*Gq)/mu \
      + 2*k*(Gh+2*Gq)*s/mu
dM1 = 2*Bq - 4*Gh/3 + Gq/3
dMt = 4*(Aq-Ah)/3 + 2*Delta*(Gh-Gq)/(3*mu) \
      + Sigma*(2*Bq-Gq)/mu + (-2*Bq+Gq)*s/mu
zero_ff = reconstruct(dM0,dM1,dMt,Ah,Bh,Gh,Aq,Bq,Gq).applyfunc(S.simplify)
assert zero_ff == S.zeros(4, 1)

zero_raw = S.Matrix([
    dM0.subs(s,0), mu*S.diff(dM0,s), dM1,
    dMt.subs(s,0), mu*S.diff(dMt,s), Ah,Bh,Gh,Aq,Bq,Gq
])
N = S.simplify(zero_raw.jacobian((Ah,Aq,Bq,Gh,Gq)))
assert N.rank() == 5
assert (R*N).applyfunc(S.simplify) == S.zeros(6,5)

# Parent's compact forms are exactly equivalent to the expanded forms.
Aplus, Bplus, Gplus = Ah+2*Aq, Bh+2*Bq, Gh+2*Gq
compact0 = -k*(2*Aplus + Bplus*(Sigma-s)/mu
               + Gplus*(-Delta + 3*(Sigma-s)/2)/mu)
compact1 = sum(w*(bc+S.Rational(3,2)*gc)
               for w,bc,gc in zip(r,(Bh,Bq),(Gh,Gq)))
compactT = sum(w*(2*ac+bc*(Sigma-s)/mu
                  -gc*(2*Delta+Sigma-s)/(2*mu))
               for w,ac,bc,gc in zip(r,(Ah,Aq),(Bh,Bq),(Gh,Gq)))
assert S.simplify(Bplus-Gplus/2) == 0
compact_residuals = [S.simplify(compact0-dM0),
                     S.simplify(compact1-dM1),
                     S.simplify(compactT-dMt)]
assert compact_residuals == [0,0,0]

# The five gauge conditions select a unique representative.
# Gauge data are D0h(0), D0q(0), mu D0q'(0), Dt_h(0), Dt_q(0).
gauge_rows = (5,8,9,7,10)
G = N[list(gauge_rows), :]
assert G == S.eye(5)

# Explicit inverse map from six physical residual-polynomial coefficients.
A0,A1,B0,C0,E0,E1 = S.symbols('A0 A1 B0 C0 E0 E1')
d01 = B0/k
gauge_m00 = A0-Sigma*B0/mu
gauge_m01 = A1+B0
gauge_m10 = C0-2*B0/S.sqrt(6)
gauge_mt00 = E0-2*Sigma*B0/(S.sqrt(6)*mu)
gauge_mt01 = E1+2*B0/S.sqrt(6)
gf = reconstruct(gauge_m00+gauge_m01*s/mu,gauge_m10,
                 gauge_mt00+gauge_mt01*s/mu,0,d01,0,0,0,0)
target = S.Matrix([A0+A1*s/mu,B0*v/mu,C0*v/mu,E0+E1*s/mu])
inverse_residual = (gf-target).applyfunc(S.simplify)
assert inverse_residual == S.zeros(4,1)

lines = [
    'Exact n=2 polynomial reconstruction audit',
    'SymPy version: '+S.__version__,
    'Symbols: mu != 0; Delta, Sigma, s, v arbitrary; v=u-t; s+t+u=Sigma.',
    'Raw coefficient order: '+str(raw),
    'Physical coefficient order: (A0,A1,B0,C0,E0,E1).',
    'Raw-to-physical coefficient matrix (6 x 11):', str(R),
    'Exact symbolic rank = '+str(R.rank()),
    'Exact nullity = '+str(11-R.rank()),
    'Displayed five-mode matrix has rank = '+str(N.rank()),
    'All four reconstructed zero-mode residuals: '+str(list(zero_ff)),
    'Raw-to-physical map times displayed zero-mode matrix: identically zero.',
    'Compact-vs-expanded zero-mode residuals: '+str(compact_residuals),
    'Five gauge conditions on displayed modes: identity 5 x 5.',
    'Inverse residual-polynomial mapping residuals: '+str(list(inverse_residual)),
    'PASS: all assertions succeeded with exact symbolic arithmetic.'
]
output = '\n'.join(lines)+'\n'
print(output,end='')
Path(__file__).with_suffix('.txt').write_text(output)
