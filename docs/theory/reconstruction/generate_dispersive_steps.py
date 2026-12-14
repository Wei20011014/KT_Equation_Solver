"""Generate explicitly expanded channel equations; no shorthand blocks in the note."""
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEL = r"\Delta_{D_1\pi}\Delta_{D\pi}"

def frac(a,b): return rf"\frac{{{a}}}{{{b}}}"
def power(x,n): return x if n=='1' else ('' if n=='0' else rf"{x}^{{{n}}}")
def weight(i,ch,I):
    if i==0: return (1, r"\frac{\sqrt6}{3}" if I=='1/2' else r"\frac{2\sqrt6}{3}")
    sign=-1 if I=='1/2' else 1
    return (sign if ch=='t' else -sign, r"\frac{2}{3}")
def wave(ch,I,J,helicity):
    channel='' if ch=='s' else ';'+ch
    return rf"\operatorname{{Im}}f_{{{J},{helicity}{channel}}}^{{({I})}}({ch}')"
def density(ch,I=None):
    """Literal original partial waves, never a named SVF or density alias."""
    if ch=='s':
        return (r"\frac{3M_{D_1}^2}{4\sqrt{s'}}"+wave('s','1',1,'0')
          +r"\\[2pt]&{}+\frac{3M_{D_1}^3(s'+M_{D_1}^2-M_D^2)}"
           r"{\sqrt{s'}\,\sigma_\pi(s')\lambda(s',M_{D_1}^2,M_D^2)}"
          +wave('s','1',1,r'\perp'))
    return (rf"-\frac{{3M_{{D_1}}^4}}{{8{ch}'\sqrt{{{ch}'}}}}"+wave(ch,I,1,'0')
      +rf"\\[2pt]&{{}}+\frac{{3M_{{D_1}}^5({ch}'+\Delta_{{D_1\pi}})}}"
       rf"{{4{ch}'q_{{D\pi}}({ch}')\lambda({ch}',M_{{D_1}}^2,M_\pi^2)}}"
      +wave(ch,I,1,r'\perp'))
def transverse(ch,I):
    return (rf"\frac{{3M_{{D_1}}^3}}{{2{ch}'q_{{D\pi}}({ch}')}}"
            +wave(ch,I,1,r'\perp'))
def kinematic(ch,fixed,raw):
    if not raw:
        return rf"{ch}(s-{'u' if ch=='t' else 't'})+{DEL}"
    if fixed=='s': return rf"{ch}'(2s-\Sigma_0+{ch}')+{DEL}"
    other='u' if ch=='t' else 't'
    return rf"{ch}'(\Sigma_0-2{other}-{ch}')+{DEL}"
def make_term(sign,coefficient,integrand,ch,order,cont=None,extra_den=''):
    den=rf"({ch}'-{ch}-i0){ch}'^{{{order}}}"
    # Keep the n-2 power explicit, including n=2, to display its origin.
    threshold=r's_{\rm th}' if ch=='s' else r't_{\rm th}'
    line=('+' if sign>0 else '-')+coefficient+rf"\int_{{{threshold}}}^\infty"
    line+=frac(integrand,extra_den+den)
    if cont:
        return [line,rf"\qquad\times\left[\begin{{aligned}}&{cont}\end{{aligned}}\right]\,d{ch}'"]
    return [line+rf"\,d{ch}'"]
def s_terms(F,i,fixed,raw):
    if F=='G' and i==0:return []
    if F=='F' and i==0:
        return [make_term(1,frac('s^n',r'\pi'),r"M_{D_1}^2"+wave('s','0',0,'0'),'s','n',extra_den=r"\sqrt{s'}")]
    if F=='G':
        return [make_term(1,frac('s^n',r'\pi'),r"3M_{D_1}"+wave('s','1',1,r'\perp'),'s','n',extra_den=r"\sqrt{s'}\,\sigma_\pi(s')")]
    if raw:
        fac=r"s'+2u-\Sigma_0" if fixed=='u' else r"\Sigma_0-2t-s'"
        return [make_term(1,frac('s^n',r'\pi M_{D_1}^2'),rf'({fac})','s','n',density('s'))]
    return [make_term(1,frac('u-t','M_{D_1}^2')+frac('s^{n-1}',r'\pi'),'1','s','n-1',density('s'))]
def cross_terms(F,i,ch,fixed,raw):
    terms=[]
    for I in ('1/2','3/2'):
        sg,w=weight(i,ch,I)
        # F: +f0,+K f1,-(Delta-3x)g1. G_t opposite first two;
        # G_u has the overall Q -> -Q sign relative to G_t.
        orient=1 if F=='F' or ch=='u' else -1
        if F=='F':orient=1
        fac0=sg*orient
        terms.append(make_term(fac0,w+frac(rf'{ch}^n',r'\pi'),
                    r"-M_{D_1}^2"+wave(ch,I,0,'0'),ch,'n',extra_den=rf"2\sqrt{{{ch}'}}"))
        K=kinematic(ch,fixed,raw)
        if raw:
            terms.append(make_term(fac0,w+frac(rf'{ch}^n',r'\pi M_{D_1}^4'),rf'[{K}]',ch,'n',density(ch,I)))
        else:
            terms.append(make_term(fac0,w+frac(K,'M_{D_1}^4')+frac(rf'{ch}^{{n-2}}',r'\pi'),
                        '1',ch,'n-2',density(ch,I)))
        linear=rf'\Delta_{{D\pi}}-3{ch}' if F=='F' else rf'\Delta_{{D\pi}}+{ch}'
        lin_sign=-fac0
        if raw:
            linear_prime=rf"\Delta_{{D\pi}}-3{ch}'" if F=='F' else rf"\Delta_{{D\pi}}+{ch}'"
            terms.append(make_term(lin_sign,w+frac(rf'{ch}^n',r'2\pi M_{D_1}^2'),
                        rf"3M_{{D_1}}^3({linear_prime})"+wave(ch,I,1,r'\perp'),ch,'n',extra_den=rf"2{ch}'q_{{D\pi}}({ch}')"))
        else:
            terms.append(make_term(lin_sign,w+frac(linear,'2M_{D_1}^2')+frac(rf'{ch}^{{n-1}}',r'\pi'),
                        r"3M_{D_1}^3"+wave(ch,I,1,r'\perp'),ch,'n-1',extra_den=rf"2{ch}'q_{{D\pi}}({ch}')"))
    return terms
def equation(lhs,poly,terms,label):
    lines=[r'\begin{align}',lhs+'&='+poly]
    for ti,term in enumerate(terms):
        for j,line in enumerate(term):
            lines[-1]+=r'\nonumber\\*' if j>0 or (ti==0 and j==0) else r'\nonumber\\'
            lines.append(r'&\quad'+line if j==0 else r'&\quad'+line)
    lines.extend([rf'\label{{{label}}}',r'\end{align}'])
    return '\n'.join(lines)+'\n'
def lhs(F,i,fixed):
    active='t' if fixed=='s' else 's'
    component='A' if F=='F' else 'B'
    return rf'\mathcal F_{{{component},{active}}}^{{({i}),{fixed}}}({active})'
def polynomial(F,i,fixed,bar=False):
    active='t' if fixed=='s' else 's'
    P=r'\overline P' if bar else 'P'
    component='A' if F=='F' else 'B'
    return rf'{P}_{{{component},n-1}}^{{({i}),{fixed}}}({active})'
def all_terms(F,i,fixed,raw):
    terms=[]
    if fixed!='s':terms+=s_terms(F,i,fixed,raw)
    if fixed!='t':terms+=cross_terms(F,i,'t',fixed,raw)
    if fixed!='u':terms+=cross_terms(F,i,'u',fixed,raw)
    return terms

intro=r'''
\section{Insertion of the partial-wave expansions, with crossing}
\label{sec:insert}

We now insert the imaginary parts derived above into each of the three
dispersion relations. The numerical coefficients below are the isospin
crossing coefficients, not adjustable parameters. In particular the
$u$-channel sign of $\mathcal F_B$ and the $I_s=1$ crossing sign are both included.
No sum over isospin is suppressed. Equalities in this and subsequent
sections are within the stated $S/P$ approximation to the imaginary parts.

For readability, in a fixed-$u$ equation $t$ always means $t^u(s)$;
in a fixed-$t$ equation $u=u^t(s)$; in a fixed-$s$ equation $u=u^s(t)$.
Inside each integral the corresponding relation must use the primed
integration variable. In particular,
\begin{align}
u-t^u(s')&=2u-\Sigma_0+s',&u^t(s')-t&=\Sigma_0-2t-s',\\
t'[s^u(t')-u]+\Delta_{D_1\pi}\Delta_{D\pi}
 &=t'(\Sigma_0-2u-t')+\Delta_{D_1\pi}\Delta_{D\pi},\\
u'[s^t(u')-t]+\Delta_{D_1\pi}\Delta_{D\pi}
 &=u'(\Sigma_0-2t-u')+\Delta_{D_1\pi}\Delta_{D\pi},\\
t'[s-u^s(t')]+\Delta_{D_1\pi}\Delta_{D\pi}
 &=t'(2s-\Sigma_0+t')+\Delta_{D_1\pi}\Delta_{D\pi},\\
u'[s-t^s(u')]+\Delta_{D_1\pi}\Delta_{D\pi}
 &=u'(2s-\Sigma_0+u')+\Delta_{D_1\pi}\Delta_{D\pi}.
\label{eq:insert-angular-factors}
\end{align}
These substitutions account for every primed kinematic factor in the
twelve equations that follow.
'''

out=[intro]
for fixed in ('u','t','s'):
    out.append(rf'\subsection{{Fixed ${fixed}$}}'+'\n')
    for i in (0,1):
        for F in ('F','G'):
            out.append(equation(lhs(F,i,fixed),polynomial(F,i,fixed),
                     all_terms(F,i,fixed,True),f'insert-{F}{i}-{fixed}'))

out.append((BASE/'03_kernel_algebra.tex').read_text())
out.append(r'''
\section{The three rearranged representations}
\label{sec:rearranged}

Apply the preceding identities separately to every term in
Section~\ref{sec:insert}. The integrals of the remainders are included
in the subtraction polynomials, whose names are retained. The longitudinal $S$-wave integrals and the transverse $s$-channel
integral in $\mathcal F_B^{(1)}$ remain $n$-subtracted. The factor $u-t$ lowers its integral order to $n-1$;
the crossed quadratic factors lower theirs to $n-2$; the crossed
linear factors lower theirs to $n-1$. The explicit results are:
''')
for fixed in ('u','t','s'):
    out.append(rf'\subsection{{Fixed ${fixed}$ after rearrangement}}'+'\n')
    for i in (0,1):
        for F in ('F','G'):
            out.append(equation(lhs(F,i,fixed),polynomial(F,i,fixed),
                     all_terms(F,i,fixed,False),f'rearranged-{F}{i}-{fixed}'))

out.append(r'''
\section{Restoring the third channel and matching the representations}
\label{sec:restore}

Each rearranged expression contains two channels explicitly. The third
channel is contained in its subtraction functions. To see this
without making an additional ansatz, hold $u$ fixed. The $u$-channel
integrals are then functions of the fixed number $u$, and their only
remaining $s$ dependence is through
\begin{equation}
u(s-t)+\Delta_{D_1\pi}\Delta_{D\pi}
=2us+u(u-\Sigma_0)+\Delta_{D_1\pi}\Delta_{D\pi}.
\end{equation}
This is affine in $s$. At fixed $t$, the missing $t$-channel factor is
\begin{equation}
t(s-u)+\Delta_{D_1\pi}\Delta_{D\pi}
=2ts+t(t-\Sigma_0)+\Delta_{D_1\pi}\Delta_{D\pi},
\end{equation}
again affine in $s$. At fixed $s$, the only nonconstant factor of the
missing $s$ channel is
\begin{equation}
u-t=\Sigma_0-s-2t,
\end{equation}
which is affine in $t$. All other coefficients in a missing channel
are constant in the active variable. Hence every missing-channel
expression is an allowed part of the polynomial for $n\geq2$.

For this paragraph only, denote the polynomial in the preceding section
by $\overline P$, and the residual polynomial after extracting the
third channel by $P$. The complete extraction is written out below.
This merely adds and subtracts the displayed expression; it leaves
each fixed-variable identity unchanged.
''')
for fixed in ('u','t','s'):
    out.append(rf'\subsection{{Polynomial change at fixed ${fixed}$}}'+'\n')
    for i in (0,1):
        for F in ('F','G'):
            terms=s_terms(F,i,fixed,False) if fixed=='s' else cross_terms(F,i,fixed,fixed,False)
            out.append(equation(polynomial(F,i,fixed,True),polynomial(F,i,fixed),terms,f'restore-{F}{i}-{fixed}'))

out.append(r'''
\subsection{Common three-channel expressions}

After the preceding substitutions the nonpolynomial parts of all three
representations agree term by term. Their residual polynomials must
therefore satisfy, separately for $X=A,B$ and $I=0,1$,
\begin{equation}
P_{X,n-1}^{(I),u}(s)=P_{X,n-1}^{(I),t}(s)
=P_{X,n-1}^{(I),s}(t),\qquad u=\Sigma_0-s-t.
\label{eq:restore-match}
\end{equation}
Call this common residual $P_{X,n-1}^{(I)}(s,t,u)$. Before assigning
its coefficients to single-variable functions, the four full
dispersive expressions are as follows. Here $s,t,u$ are free subject
only to their sum constraint.
''')
for i in (0,1):
    for F in ('F','G'):
        terms=s_terms(F,i,'u',False)+cross_terms(F,i,'t','u',False)+cross_terms(F,i,'u','t',False)
        component='A' if F=='F' else 'B'
        out.append(equation(rf'\mathcal F_{{{component}}}^{{({i})}}(s,t,u)',rf'P_{{{component},n-1}}^{{({i})}}(s,t,u)',terms,f'common-{F}{i}'))

(BASE/'03_dispersive_steps.tex').write_text('\n'.join(out))
print('Wrote explicit insertions, rearrangements, polynomial extractions and common formulas.')
