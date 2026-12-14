from pathlib import Path
base=Path(__file__).parent
p=r'3s^2-4s\Sigma_0+\Sigma_0^2-4\Delta_{D_1\pi}\Delta_{D\pi}'
def avg(wave,n,sign):
 field=r'\widetilde{\mathcal D}_1' if wave=='T' else r'\mathcal D_'+str(wave)
 z='' if n==0 else ('z' if n==1 else 'z^{'+str(n)+'}')
 combo=field+r'^{1/2}'+(' +2' if sign=='+' else ' -')+field+r'^{3/2}'
 return r'\bigl\langle '+z+r'\bigl('+combo+r'\bigr)\bigr\rangle_{t_s}'
M0=[(r'1',0,0),(r'\frac{E_{D_1}\sigma_\pi}{X}',0,1),
 (rf'-\frac{{{p}}}{{4M_{{D_1}}^4}}',1,0),
 (rf'-\frac{{\sigma_\pi\bigl[E_{{D_1}}({p})+4s^{{3/2}}X^2\bigr]}}{{4M_{{D_1}}^4X}}',1,1),
 (r'\frac{s\sigma_\pi^2(X^2-\sqrt{s}E_{D_1})}{M_{D_1}^4}',1,2),
 (r'\frac{sE_{D_1}X\sigma_\pi^3}{M_{D_1}^4}',1,3),
 (r'\frac{3\Sigma_0-3s-2\Delta_{D\pi}}{4M_{D_1}^2}','T',0),
 (r'-\frac{\sigma_\pi\bigl[E_{D_1}(2\Delta_{D\pi}+\Sigma_0-s)+6\sqrt{s}X^2\bigr]}{4M_{D_1}^2X}','T',1),
 (r'\frac{E_{D_1}\sqrt{s}\sigma_\pi^2}{2M_{D_1}^2}','T',2)]
M1=[(r'\frac{M_{D_1}^2E_{D_1}}{\sqrt{s}X^2}',0,0),
 (r'-\frac{2M_{D_1}^2}{\sqrt{s}\sigma_\pi X}',0,1),
 (r'-\frac{3M_{D_1}^2E_{D_1}}{\sqrt{s}X^2}',0,2),
 (rf'-\frac{{E_{{D_1}}({p})}}{{4M_{{D_1}}^2\sqrt{{s}}X^2}}',1,0),
 (rf'\frac{{{p}-2E_{{D_1}}s^{{3/2}}\sigma_\pi^2}}{{2M_{{D_1}}^2\sqrt{{s}}\sigma_\pi X}}',1,1),
 (rf'\left[\frac{{3E_{{D_1}}({p})}}{{4M_{{D_1}}^2\sqrt{{s}}X^2}}+\frac{{2s+E_{{D_1}}\sqrt{{s}}\sigma_\pi^2}}{{M_{{D_1}}^2}}\right]',1,2),
 (r'\frac{\sqrt{s}\sigma_\pi(3E_{D_1}\sqrt{s}-2X^2)}{M_{D_1}^2X}',1,3),
 (r'-\frac{3E_{D_1}\sqrt{s}\sigma_\pi^2}{M_{D_1}^2}',1,4),
 (r'-\frac{E_{D_1}(2\Delta_{D\pi}+\Sigma_0-s)}{4\sqrt{s}X^2}','T',0),
 (r'\frac{2\Delta_{D\pi}+3s-3\Sigma_0+E_{D_1}\sqrt{s}\sigma_\pi^2}{2\sqrt{s}\sigma_\pi X}','T',1),
 (r'\left[3+\frac{3E_{D_1}(2\Delta_{D\pi}+\Sigma_0-s)}{4\sqrt{s}X^2}\right]','T',2),
 (r'-\frac{3E_{D_1}\sigma_\pi}{2X}','T',3)]
Mt=[('2',0,0),('-2',0,2),
 (rf'-\frac{{{p}}}{{2M_{{D_1}}^4}}',1,0),
 (r'-\frac{2s^{3/2}X\sigma_\pi}{M_{D_1}^4}',1,1),
 (rf'\frac{{{p}+4sX^2\sigma_\pi^2}}{{2M_{{D_1}}^4}}',1,2),
 (r'\frac{2s^{3/2}X\sigma_\pi}{M_{D_1}^4}',1,3),
 (r'-\frac{2sX^2\sigma_\pi^2}{M_{D_1}^4}',1,4),
 (r'-\frac{2\Delta_{D\pi}+\Sigma_0-s}{2M_{D_1}^2}','T',0),
 (r'\frac{\sqrt{s}X\sigma_\pi}{M_{D_1}^2}','T',1),
 (r'\frac{2\Delta_{D\pi}+\Sigma_0-s}{2M_{D_1}^2}','T',2),
 (r'-\frac{\sqrt{s}X\sigma_\pi}{M_{D_1}^2}','T',3)]
head=r'''\subsection{Explicit $s$-channel hat functions}
\label{app:hat-s-explicit}
The angular averages are written in the notation of the supplied example:
\begin{equation}
 \langle z^nH\rangle_{t_s}(s)
 =\frac12\int dz\,z^nH\!\left(\frac{\Sigma_0-s}{2}
             -\sqrt{s}X(s)\sigma_\pi(s)z\right).
 \label{eq:hat-s-moment}
\end{equation}
Before continuation the integral runs from $-1$ to $1$. In the decay region
it denotes the continued contour described in
Sec.~\ref{sec:explicit-hat-contours}. Bose symmetry gives
$\langle z^nH\rangle_{u_s}=(-1)^n\langle z^nH\rangle_{t_s}$,
with both contours continued consistently. No complex conjugation is implied.
Within an angular bracket a sum of SVFs means that all its terms are evaluated
at the same crossed argument. To keep the expressions legible, the arguments
$s$ of the already defined $X(s)$, $E_{D_1}(s)$ and $\sigma_\pi(s)$ are
suppressed on the right-hand sides below.

The isoscalar $S$-wave hat is
'''
def render(name,terms,sign,label,outer=None):
 lines=[r'\begin{align}',name+r'={}&'+(outer+r'\Bigl\{' if outer else '')]
 for i,(coeff,w,n) in enumerate(terms):
  term=('' if coeff=='1' else coeff)+avg(w,n,sign)
  if i:
   if term[0]!='-':term='+'+term
   lines.append(r'&'+term)
  else:lines[-1]+=term
  if i<len(terms)-1:lines[-1]+=r'\notag\\'
 if outer:lines[-1]+=r'\Bigr\}'
 lines[-1]+=r'.\label{'+label+'}'
 lines.append(r'\end{align}')
 return '\n'.join(lines)+'\n'
body=head+render(r'\widehat{\mathcal M}_0(s)',M0,'+','eq:hat-M0-explicit',r'\frac{2\sqrt6}{3}')
body+='\nThe longitudinal-transverse combination defining $\mathcal M_1$ gives\n'+render(r'\widehat{\mathcal M}_1(s)',M1,'-','eq:hat-M1-explicit')
body+='\nThe transverse $P$-wave hat is\n'+render(r'\widehat{\widetilde{\mathcal M}}_1(s)',Mt,'-','eq:hat-Mtilde-explicit')
body+=r'''
These expressions follow by applying the helicity projectors to the crossed
form factors and then applying the same redefinitions as in
\eqref{eq:poly-basis-s}:
\begin{align}
 \widehat{\mathcal M}_0(s)
 &=\frac12\int dz\,\left[
 \mathcal F_{A,s}^{(0),\mathrm{cross}}
 -\frac{E_{D_1}\sigma_\pi}{X}z\mathcal F_{B,s}^{(0),\mathrm{cross}}
 \right],\notag\\
 \widehat{\mathcal M}_1(s)
 &=\frac{3M_{D_1}^2}{4\sqrt{s}X\sigma_\pi}
   \int dz\,z\mathcal F_{A,s}^{(1),\mathrm{cross}}
 +\frac{3M_{D_1}^2E_{D_1}}{8\sqrt{s}X^2}
   \int dz\,(1-3z^2)\mathcal F_{B,s}^{(1),\mathrm{cross}},\notag\\
 \widehat{\widetilde{\mathcal M}}_1(s)
 &=\frac34\int dz\,(1-z^2)\mathcal F_{B,s}^{(1),\mathrm{cross}}.
 \label{eq:hat-s-redefined-projectors}
\end{align}
Each crossed-source term has its own continued contour. For example,
substitution of $t=(\Sigma_0-s)/2-\sqrt{s}X\sigma_\pi z$ gives
\begin{align}
 t(s-u)+\Delta_{D_1\pi}\Delta_{D\pi}
 ={}&-\frac{3s^2-4s\Sigma_0+\Sigma_0^2
                  -4\Delta_{D_1\pi}\Delta_{D\pi}}4\notag\\
 &-s^{3/2}X\sigma_\pi z+sX^2\sigma_\pi^2z^2.
\end{align}
Inserting this polynomial and the two linear coefficients of
$\widetilde{\mathcal D}_1$ into the projectors, using the crossing factors
$(\sqrt6/3,2\sqrt6/3)$ and $(-2/3,2/3)$, and combining the Bose-related
$t$ and $u$ integrals produces the expressions above.
The fourth angular moments arise from the quadratic crossed-channel
coefficient multiplied by $1-z^2$ or $1-3z^2$; they do not require
retaining a $D$-wave discontinuity. At vanishing $X$ or $\sigma_\pi$,
the complete analytically continued expression must be treated with the
endpoint prescription, rather than evaluating its separate singular terms.
'''
(base/'s_hats_simple.tex').write_text(body)
