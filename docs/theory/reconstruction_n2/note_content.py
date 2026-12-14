"""Content for the derivation note; equations use standard LaTeX math syntax."""
import json
from pathlib import Path

pages=[]
def page(title, subtitle=''):
    pages.append({'title':title,'subtitle':subtitle,'blocks':[]})
def p(s): pages[-1]['blocks'].append({'type':'p','text':s})
def eq(s, label=None):
    for v in ['s','t']:
        s=s.replace(v+r'\prime',v+r'^{\prime}')
        s=s.replace(v+r'^{\prime}^2',r'{'+v+r'^{\prime}}^2')
    s=s.replace(r'\Omega_H\prime',r'\Omega_H^{\prime}')
    pages[-1]['blocks'].append({'type':'eq','tex':s,'label':label})
def table(rows,widths=None): pages[-1]['blocks'].append({'type':'table','rows':rows,'widths':widths})

page('Reconstruction of D1 -> D pi pi', 'A derivation with two subtractions in the complete form factors | 5 November 2026')
p('<b>Purpose.</b> Adapt the fixed-variable dispersion argument of Stoffer, Appendix C, to the two invariant form factors of our axial-vector decay. Derive the single-variable-function (SVF) decomposition, identify the origin of every subtraction parameter, and compare with the current Overleaf notes.')
eq(r'\mathcal M=\frac{1}{M}\epsilon_\mu(k)\left[P^\mu\mathcal F_A(s,t,u)+Q^\mu\mathcal F_B(s,t,u)\right].')
p('<b>Result.</b> Within the stated S/P-wave discontinuity approximation, the reconstruction agrees with the present nine-SVF basis. The ordinary dispersion relations contain eleven polynomial coefficients before fixing five redundancies, leaving six. With the phase limits used in the present notes, the Omnes representation has seventeen polynomial coefficients before the same five conditions, leaving twelve.')
eq(r'N_{\mathrm{ordinary}}=11-5=6,\qquad N_{\Omega}=17-5=12.')
p('These are different counts. The six ordinary constants accompany unknown spectral functions. Factoring out Omnes functions exposes six additional allowed homogeneous directions, represented by spectral moments. The twelve Omnes coefficients are therefore compatible with n = 2 for the complete form factors; they do not constitute an n = 3 reconstruction.')
p('<b>Scope and assumptions.</b> We assume isospin symmetry, equal pion masses, parity conservation, polynomial boundedness sufficient for two subtractions along each fixed-variable line, and that only S- and P-wave two-body discontinuities are retained. Isolated first-sheet poles require explicit pole contributions. The derivation is exact within this dispersive model; no chiral-order error estimate for this charmed decay is asserted.')
p('The algebra below establishes the polynomial parameter count. Existence and uniqueness of the coupled integral-equation solution, numerical conditioning, additional matching information, and experimental identifiability remain separate questions.')
p('<b>Source convention.</b> Reference [1] is the supplied Stoffer thesis: Appendix C, printed pp. 95-114 (PDF pp. 107-126). Its Sec. 2.6.1 is essential for the separate Omnes count. Reference [2] is the current 29-page Overleaf note, especially Eqs. (8.1.1)-(8.3.5). The browser still displays the same compiled build as the source snapshot reviewed here. Full references and the validation record appear at the end.')

page('1. Kinematics and the nine functions')
p('Use the conventions of the current notes. The letters h and q below denote D-pion isospins 1/2 and 3/2, respectively; q is not a momentum in this notation.')
eq(r'M=M_{D_1},\quad m=M_D,\quad \mu=M^2,\quad h=\frac12,\quad q=\frac32.')
eq(r's=(p_1+p_2)^2,\quad t=(p_D+p_1)^2,\quad u=(p_D+p_2)^2,\quad s+t+u=\Sigma.')
eq(r'\Sigma=\mu+m^2+2m_\pi^2,\quad \Delta=m^2-m_\pi^2,\quad A=(\mu-m_\pi^2)\Delta.')
eq(r'P=p_1+p_2,\quad Q=p_1-p_2,\quad \lambda(a,b,c)=a^2+b^2+c^2-2ab-2ac-2bc.')
p('Bose parity is imposed on fixed s-channel isospin form factors. It fixes which polynomial structures and partial waves can occur.')
eq(r'\mathcal F_A^I(s,t,u)=(-1)^I\mathcal F_A^I(s,u,t),\quad \mathcal F_B^I(s,t,u)=(-1)^{I+1}\mathcal F_B^I(s,u,t).')
p('For brevity, write M0, M1 and M-tilde1 for the calligraphic redefined functions of [2], and D0, D1 and D-tilde1 for the corresponding D-pion functions. This is only a typographical abbreviation. Their definitions in terms of the original reduced helicity SVFs are:')
eq(r'M_0(s)=\frac{\mu}{\sqrt{s}}M_{0,0}^{0}(s),\qquad \widetilde M_1(s)=\frac{3M}{\sigma_\pi(s)\sqrt{s}}M_{1,\perp}^{1}(s).')
eq(r'M_1(s)=\mu\left[\frac{3}{4\sqrt{s}}M_{1,0}^{1}(s)+\frac{s+\mu-m^2}{\lambda(s,\mu,m^2)}\widetilde M_1(s)\right].')
eq(r'D_0^I(x)=-\frac{\mu}{2\sqrt{x}}D_{0,0}^I(x),\qquad \widetilde D_1^I(x)=\frac{3M^3}{2xq_{D\pi}(x)}D_{1,\perp}^I(x).')
eq(r'D_1^I(x)=-\frac{3\mu^2}{8x\sqrt{x}}D_{1,0}^I(x)+\frac{\mu(x+\mu-m_\pi^2)}{2\lambda(x,\mu,m_\pi^2)}\widetilde D_1^I(x).')
eq(r'\sigma_\pi(s)=\sqrt{1-4m_\pi^2/s},\qquad q_{D\pi}(x)=\frac{\sqrt{\lambda(x,m^2,m_\pi^2)}}{2\sqrt{x}}.')
p('The same D functions occur in the t and u contributions by Bose symmetry. There are three pion-pion functions and three D-pion functions for each of two isospins: nine functions, not fifteen. The P-wave redefinitions mix both helicity components.')

page('2. Explicit form-factor reconstruction')
p('Introduce the two direct D-pion blocks. In these expressions x is the direct D-pion invariant and y,z are the remaining invariants, with x+y+z = Sigma.')
eq(r'T_A^I(x;y,z)=D_0^I(x)+\frac{x(y-z)+A}{\mu^2}D_1^I(x)-\frac{\Delta-3x}{2\mu}\widetilde D_1^I(x).')
eq(r'T_B^I(x;y,z)=-D_0^I(x)-\frac{x(y-z)+A}{\mu^2}D_1^I(x)+\frac{\Delta+x}{2\mu}\widetilde D_1^I(x).')
p('The t-channel blocks are T_A(t;s,u), T_B(t;s,u). The u-channel blocks are T_A(u;s,t), -T_B(u;s,t). The minus sign in the latter is required by Q -> -Q under pion exchange. Define the crossing weights')
eq(r'k=\frac{\sqrt6}{3},\qquad (w_h,w_q)=(k,2k),\qquad (r_h,r_q)=\left(-\frac23,\frac23\right).')
p('The complete fixed-isospin form factors, after absorbing the residual polynomial into the SVFs, are')
eq(r'\mathcal F_A^0=M_0(s)+\sum_{I=h,q}w_I\left[T_A^I(t;s,u)+T_A^I(u;s,t)\right].')
eq(r'\mathcal F_B^0=\sum_{I=h,q}w_I\left[T_B^I(t;s,u)-T_B^I(u;s,t)\right].')
eq(r'\mathcal F_A^1=\frac{u-t}{\mu}M_1(s)+\sum_{I=h,q}r_I\left[T_A^I(t;s,u)-T_A^I(u;s,t)\right].')
eq(r'\mathcal F_B^1=\widetilde M_1(s)+\sum_{I=h,q}r_I\left[T_B^I(t;s,u)+T_B^I(u;s,t)\right].')
p('These formulas display all nine functions and all crossing signs explicitly. They immediately satisfy the Bose parities in Sec. 1. The six physical charge amplitudes follow from the isospin coefficients of [2], Sec. 2; no additional dynamical SVFs are required.')
p('<b>What is to be derived.</b> The blocks follow from the S/P helicity expansion and the redefinitions above. The reconstruction theorem additionally has to show that their sum reproduces all retained channel discontinuities and that the cut-free remainder can be placed in their subtraction polynomials. Sections 3-6 establish this step by the three fixed-variable dispersion relations, rather than assuming the polynomial allocation.')

page('3. Fixed-variable dispersion relations')
p('For any fixed-isospin component X = F_A or F_B, define X_s^u(s) = X(s, Sigma-u-s, u). Let rho_s and rho_t denote the corresponding two-body channel discontinuities divided by 2i. They are evaluated with the other independent invariant fixed as indicated.')
eq(r'\rho_s^X(s\prime,u)=\frac{1}{2i}\operatorname{disc}_s X(s\prime,\Sigma-u-s\prime,u).')
eq(r'\rho_t^X(t\prime,u)=\frac{1}{2i}\operatorname{disc}_t X(\Sigma-u-t\prime,t\prime,u).')
p('Assume X_s^u(s)/s^2 -> 0 at infinity, and the analogous bounds on the other two families of lines. Cauchy dispersion first gives a right-hand s integral and a left-hand s integral. In the latter use s-prime = Sigma-u-t-prime. The reversed rim and Jacobian give the positive t-channel term. Moving its subtraction point to zero changes only a degree-one polynomial. This is Stoffer (C.4)-(C.8), with n = 2:')
eq(r'X_s^u(s)=a^u+b^u s+\frac{s^2}{\pi}\int_{s_0}^{\infty}\frac{\rho_s^X(s\prime,u)\,ds\prime}{s\prime^2(s\prime-s)}')
eq(r'\hspace{22}\ +\frac{t^2}{\pi}\int_{t_0}^{\infty}\frac{\rho_t^X(t\prime,u)\,dt\prime}{t\prime^2(t\prime-t)},\qquad t=\Sigma-u-s.')
eq(r's_0=4m_\pi^2,\qquad t_0=u_0=(m+m_\pi)^2.')
p('The coefficients a^u,b^u are initially functions of u. Similarly, fixed t gives s- and u-cut integrals, and fixed s gives t- and u-cut integrals. All three must be matched. The zero subtraction point above is a convenient analytic convention; if it lies on a slice cut, derive the relation at an admissible subtraction point first and then continue it. It is not a physical Dalitz point.')
p('<b>Adaptation to a decay.</b> Stoffer begins in a real subthreshold Mandelstam triangle. For our physical mass, there is no point below all three two-body thresholds:')
eq(r'(s_0+2t_0)-\Sigma=(m+2m_\pi)^2-M^2<0.')
p('Thus the argument must first be formulated in an analytic region (for example by lowering the parent mass below decay threshold) and then continued with M^2 -> M^2+i epsilon and deformed contours, as prescribed in [2], Sec. 7. One must carry that continuation through the outer integrals too. In the physical decay region rho is a discontinuity, not necessarily the numerical imaginary part of X. The displayed kernels describe the analytic starting representation; physical boundary values inherit the continuation prescription.')

page('4. Extracting kinematic prefactors')
p('Insert the S/P-wave channel discontinuities obtained from the blocks in Sec. 2. Because their kinematic factors carry no two-body dynamical discontinuity in the starting region, replace each SVF by its spectral density in those blocks. Define the ordinary dispersive operator and spectral moments')
eq(r'I_p[\rho](z)=\frac{z^p}{\pi}\int_{z_0}^{\infty}\frac{\rho(y)\,dy}{y^p(y-z)},\qquad J_r[\rho]=\frac{1}{\pi}\int_{z_0}^{\infty}\frac{\rho(y)}{y^{r+1}}\,dy.')
eq(r'I_p[\rho](z)=I_{p-1}[\rho](z)-z^{p-1}J_{p-1}[\rho],\qquad p\geq1.')
p('For a linear factor L(y)=c0+c1 y, the exact n=2 identity is')
eq(r'I_2[L\rho](z)=L(z)I_1[\rho](z)-c_0 zJ_1[\rho].')
p('For a quadratic factor Q(y)=c0+c1 y+c2 y^2, applying the same identity twice gives')
eq(r'I_2[Q\rho](z)=Q(z)I_0[\rho](z)-c_0J_0[\rho]-z\left(c_0J_1[\rho]+c_1J_0[\rho]\right).')
p('Every remainder is affine in the active variable and can be absorbed in that slice subtraction polynomial. For example, at fixed u, u-t(s-prime)=2u-Sigma+s-prime is linear, while t-prime(s(t-prime)-u)+A=A+(Sigma-2u)t-prime-t-prime^2 is quadratic. The same manipulation works on the other two slices. These identities are the compact version of Stoffer (C.25)-(C.33). When separating moments, use a common finite cutoff first; take its limit only when the separated expressions converge or specify a common renormalized prescription.')
table([
 ['SVF','Prefactor degree on varying slices','Ordinary order p'],
 ['M0','0','2'],['M1','1: (u-t)/mu','1'],['M-tilde1','0','2'],
 ['D0, either isospin','0','2'],['D1, either isospin','2: [x(y-z)+A]/mu^2','0'],
 ['D-tilde1, either isospin','1: (Delta+c x)/(2mu)','1']
],[105,270,90])
p('Thus n = 2 for complete form factors does not mean two subtractions for every SVF. Here p = 2-d, where d is the displayed polynomial degree. At fixed direct variable, the same block is constant or linear in the other variable and can be extracted from that slice subtraction function.')

page('5. Matching all three slices')
p('After the manipulations in Sec. 4, each channel integral appears in two slice representations. In the third, its direct invariant is fixed and its remaining dependence is at most affine, so it can be separated from the slice subtraction function. This produces the common sum of the three channel blocks, initially constructed with the pure integrals I_p. What remains is a cut-free polynomial P for each form-factor component.')
p('Eliminate u = Sigma-s-t. Since the residual is affine on each of the three kinds of line, it obeys')
eq(r'\partial_s^2P=0,\qquad\partial_t^2P=0,\qquad(\partial_s-\partial_t)^2P=0.')
p('The first two conditions permit P=a+bs+ct+dst. The last forces d=0. Matching only two slice representations would incorrectly leave the st term. This is the essential content of Stoffer (C.46). Applying Bose parity to the four fixed-isospin components leaves')
eq(r'P_A^0=A_0+A_1\frac{s}{\mu},\qquad P_B^0=B_0\frac{u-t}{\mu}.')
eq(r'P_A^1=C_0\frac{u-t}{\mu},\qquad P_B^1=E_0+E_1\frac{s}{\mu}.')
eq(r'N_{\mathrm{residual}}=2+1+1+2=6.')
p('The six coefficients A0,A1,B0,C0,E0,E1 originate in the three matched subtraction functions, including the spectral-moment polynomials generated in Sec. 4. They are not, in general, Taylor coefficients of the full physical form factors before the dispersive pieces have been removed. Isospin recoupling is invertible and introduces no additional independent coefficients.')
p('One may now absorb these six residual structures into SVF polynomials. Before choosing an allocation, allow all polynomials compatible with the ordinary subtraction orders:')
eq(r'M_0:\ a+b\frac{s}{\mu},\quad M_1:\ c,\quad\widetilde M_1:\ e+f\frac{s}{\mu}.')
eq(r'D_0^I:\ \alpha_I+\beta_I\frac{x}{\mu},\quad D_1^I:\ 0,\quad\widetilde D_1^I:\ \gamma_I,\quad I=h,q.')
eq(r'N_{\mathrm{raw,ordinary}}=(2+1+2)+2(2+0+1)=11.')
p('These eleven coefficients map into six residual structures. The next section displays the entire five-dimensional kernel of that map, rather than identifying the five zero conditions by inspection.')

page('6. The five polynomial redundancies')
p('Keep all spectral densities unchanged and shift only the allowed SVF polynomials. Let a_I,b_I,g_I be constants and set')
eq(r'\delta D_0^I(x)=a_I+b_I\frac{x}{\mu},\qquad\delta\widetilde D_1^I(x)=g_I,\qquad\delta D_1^I(x)=0.')
p('Define weighted sums Aplus, Bplus and Gplus, without the crossing factor k:')
eq(r'A_+=a_h+2a_q,\quad B_+=b_h+2b_q,\quad G_+=g_h+2g_q.')
p('The requirement that F_B^0 remain unchanged gives one relation:')
eq(r'\delta\mathcal F_B^0=\frac{k(u-t)}{\mu}\left(B_+-\frac{G_+}{2}\right)=0,\qquad B_+=\frac{G_+}{2}.')
p('The other three form factors are unchanged precisely when their direct-channel SVFs shift as')
eq(r'\delta M_0(s)=-k\left[2A_++\frac{B_+(\Sigma-s)}{\mu}+\frac{G_+}{\mu}\left(-\Delta+\frac32(\Sigma-s)\right)\right].')
eq(r'\delta M_1=\sum_{I=h,q}r_I\left(b_I+\frac32g_I\right).')
eq(r'\delta\widetilde M_1(s)=\sum_{I=h,q}r_I\left[2a_I+b_I\frac{\Sigma-s}{\mu}-g_I\frac{2\Delta+\Sigma-s}{2\mu}\right].')
p('There are six crossed polynomial shifts and one relation, hence five free shifts. The direct shifts are then fixed uniquely. Conversely, any polynomial zero mode must obey the F_B^0 relation and these three cancellation equations. This proves completeness of the five-dimensional kernel within the stated subtraction class.')
p('Choose the gauge used in the current notes:')
eq(r'D_0^h(0)=D_0^q(0)=D_0^{q\,\prime}(0)=\widetilde D_1^h(0)=\widetilde D_1^q(0)=0.')
p('To reach it, choose a_h,a_q as minus the two D0 values; b_q as minus mu times the D0^q slope; and g_h,g_q as minus the two D-tilde values. The relation above fixes b_h, and the direct shifts follow. The choice is unique. There is therefore no residual polynomial ambiguity in this gauge, within the allowed ordinary polynomial degrees.')
eq(r'\operatorname{rank}(\mathrm{reconstruction\ map})=6,\qquad\dim\ker=5,\qquad11-5=6.')

page('7. Ordinary SVF dispersion relations')
p('Write rho_H = disc H/(2i). Use the analytic operator I_p from Sec. 4; on an ordinary upper rim its kernel is (y-z-i0)^(-1). The inherited parent-mass continuation and any contour deformation remain part of the definition. In the gauge of Sec. 6, all nine relations are')
eq(r'M_0(s)=m_0^0+m_0^1\frac{s}{\mu}+I_2[\rho_{M_0}](s).')
eq(r'M_1(s)=m_1^0+I_1[\rho_{M_1}](s).')
eq(r'\widetilde M_1(s)=\widetilde m_1^0+\widetilde m_1^1\frac{s}{\mu}+I_2[\rho_{\widetilde M_1}](s).')
eq(r'D_0^h(x)=d_0^1\frac{x}{\mu}+I_2[\rho_{D_0^h}](x),\qquad D_0^q(x)=I_2[\rho_{D_0^q}](x).')
eq(r'D_1^I(x)=I_0[\rho_{D_1^I}](x),\qquad \widetilde D_1^I(x)=I_1[\rho_{\widetilde D_1^I}](x),\quad I=h,q.')
p('The lower limit is s0 for the three M functions and t0 for all six D functions. Explicitly, the three possible kernels are')
eq(r'I_2[\rho](z)=\frac{z^2}{\pi}\int_{z_0}^{\infty}\frac{\rho(y)\,dy}{y^2(y-z-i0)}.')
eq(r'I_1[\rho](z)=\frac{z}{\pi}\int_{z_0}^{\infty}\frac{\rho(y)\,dy}{y(y-z-i0)},\qquad I_0[\rho](z)=\frac{1}{\pi}\int_{z_0}^{\infty}\frac{\rho(y)\,dy}{y-z-i0}.')
p('This reproduces [2], Eqs. (8.1.7)-(8.1.8), with the unambiguous discontinuity notation replacing a literal imaginary part. The six ordinary constants are')
eq(r'\left(m_0^0,m_0^1,m_1^0,\widetilde m_1^0,\widetilde m_1^1,d_0^1\right).')
p('<b>Two points about zeros.</b> An unsubtracted dispersion relation does not imply D1(0)=0: its value is a spectral integral. Also, a vanishing polynomial for an I=3/2 function does not imply that the function vanishes. It can be generated by the inhomogeneous, crossed-channel rescattering term.')
p('Masses, the crossing coefficients and the choice of subtraction point are specified kinematic or convention inputs, not additional subtraction parameters. All six ordinary constants have the same units as the form factors because powers of s and x are divided by mu.')

page('8. Origin of each ordinary constant')
p('Allocate the six residual polynomial structures of Sec. 5 into the gauge of Sec. 6. The only crossed polynomial that survives is D0^h(x)=d0^1 x/mu. Substituting it in the four reconstruction equations gives the invertible map')
eq(r'd_0^1=\frac{B_0}{k}=\sqrt{\frac32}\,B_0.')
eq(r'm_0^0=A_0-\frac{\Sigma}{\mu}B_0,\qquad m_0^1=A_1+B_0.')
eq(r'm_1^0=C_0-\sqrt{\frac23}\,B_0.')
eq(r'\widetilde m_1^0=E_0-\sqrt{\frac23}\frac{\Sigma}{\mu}B_0,\qquad\widetilde m_1^1=E_1+\sqrt{\frac23}\,B_0.')
p('For example, the D0^h polynomial contributes k d0^1(u-t)/mu to F_B^0, so d0^1 is fixed by B0. Its contributions to the other three components must be subtracted from their residual polynomials; this gives the remaining five equations. This is the analogue of Stoffer (C.51), with our crossing normalization and Bose basis.')
table([
 ['Ordinary constant','Taylor-data definition in this gauge','Origin'],
 ['m0^0','M0(0)','Constant in P_A^0, after crossed allocation'],
 ['m0^1','mu M0-prime(0)','Slope in P_A^0, after crossed allocation'],
 ['m1^0','M1(0)','Coefficient of (u-t) in P_A^1'],
 ['m-tilde1^0','M-tilde1(0)','Constant in P_B^1, after crossed allocation'],
 ['m-tilde1^1','mu M-tilde1-prime(0)','Slope in P_B^1, after crossed allocation'],
 ['d0^1','mu D0^h-prime(0)','Odd polynomial P_B^0']
],[85,160,220])
p('Neither crossing nor n = 2 determines their numerical values. They encode the unfixed subtraction data after the spectral-moment redefinitions of Sec. 4. They can be supplied by matching, normalization information, or a fit once the dynamics is solved.')
p('The count is a count over the chosen coefficient field. In a real-analytic starting problem they may be chosen real there. After continuation to a physical unstable-parent decay, real versus complex subtraction data must be justified by the production and analytic-continuation assumptions; it is not fixed by the integer six. The same caution applies to the later twelve Omnes coefficients.')

page('9. From ordinary dispersion to Omnes form')
p('Elastic two-body unitarity closes the spectral functions in terms of the SVFs and their crossed-channel hats. The hats are the projections in [2], Sec. 7. Their detailed contour evaluation is unchanged by the polynomial derivation above.')
eq(r'\operatorname{disc}H(z)=2i\left[H(z+i0)+\widehat H(z)\right]e^{-i\delta_H(z)}\sin\delta_H(z).')
eq(r'\Omega_H(z)=\exp\left[\frac{z}{\pi}\int_{z_0}^{\infty}\frac{\delta_H(y)}{y(y-z)}\,dy\right],\qquad\Omega_H(0)=1.')
eq(r'\operatorname{disc}\frac{H}{\Omega_H}=\frac{2i\widehat H\sin\delta_H}{|\Omega_H|}.')
p('Let p_H be the ordinary subtraction order, and assume the individual SVF power bound H=O(z^(p_H-1)), with no additional pole terms. If delta_H(infinity)=nu_H pi, then Omega_H=O(z^(-nu_H)). The quotient needs N_H=p_H+nu_H subtractions for these integer phase indices:')
eq(r'H(z)=\Omega_H(z)\left[P_H(z)+\frac{z^{N_H}}{\pi}\int_{z_0}^{\infty}\frac{\widehat H(y)\sin\delta_H(y)\,dy}{|\Omega_H(y)|y^{N_H}(y-z-i0)}\right].')
eq(r'\deg P_H\leq N_H-1,\qquad N_H=p_H+\nu_H,\qquad\nu_H=\delta_H(\infty)/\pi.')
p('For N_H=0 there is no polynomial. These individual asymptotic assumptions are the ones adopted in [2]; they are additional dynamical/asymptotic input, not a consequence of n = 2 alone. The present phase assignment gives:')
table([
 ['H','p_H','nu_H','N_H','Raw','After gauge'],
 ['M0','2','1','3','3','3'],['M1','1','1','2','2','2'],['M-tilde1','2','1','3','3','3'],
 ['D0^h','2','1','3','3','2'],['D1^h','0','1','1','1','1'],['D-tilde1^h','1','1','2','2','1'],
 ['D0^q','2','0','2','2','0'],['D1^q','0','0','0','0','0'],['D-tilde1^q','1','0','1','1','0'],
 ['Total','11','6','17','17','12']
],[120,55,55,55,70,110])
p('A phase shared by two helicity-derived functions contributes once per independent SVF: M1 and M-tilde1 share a phase, but each gains a coefficient. The same is true of D1^h and D-tilde1^h.')

page('10. All twelve Omnes coefficients')
p('Use the current notes\' unscaled powers of s and x. With the integral term of Sec. 9 and the N_H values in its table, the polynomials are')
eq(r'P_{M_0}=a_0+b_0s+c_0s^2,\qquad P_{M_1}=a_1+b_1s.')
eq(r'P_{\widetilde M_1}=\widetilde a_1+\widetilde b_1s+\widetilde c_1s^2.')
eq(r'P_{D_0^h}=b_{D0}^h x+c_{D0}^h x^2,\quad P_{D_1^h}=a_{D1}^h,\quad P_{\widetilde D_1^h}=\widetilde b_{D1}^h x.')
eq(r'P_{D_0^q}=P_{D_1^q}=P_{\widetilde D_1^q}=0.')
p('The five raw coefficients removed by the Taylor gauge are a_D0^h, a_D0^q, b_D0^q, a-tilde_D1^h and a-tilde_D1^q; each equals zero. The D1^q representation has no polynomial slot even before gauge fixing.')
p('To identify every coefficient, expand each channel\'s Omnes function and define moments of that channel\'s actual self-consistent spectral density:')
eq(r'\Omega_H(z)=1+w_Hz+v_Hz^2+O(z^3),\quad w_H=\Omega_H\prime(0),\quad v_H=\frac12\Omega_H^{\prime\prime}(0).')
eq(r'J_{H,r}=\frac{1}{\pi}\int_{z_0}^{\infty}\frac{\rho_H(y)}{y^{r+1}}\,dy,\qquad \rho_H=\frac{\operatorname{disc}H}{2i}.')
p('These moments use the same parent-mass continuation and contour prescription as the ordinary relations. Taylor expansion under the integral requires convergence; a nonintegrable pseudothreshold singularity retains its prescribed limiting treatment.')
p('For M0, expanding H/Omega through quadratic order gives')
eq(r'a_0=m_0^0,\qquad b_0=\frac{m_0^1}{\mu}-w_{M_0}m_0^0.')
eq(r'c_0=J_{M_0,2}-w_{M_0}\frac{m_0^1}{\mu}+(w_{M_0}^2-v_{M_0})m_0^0.')
p('For M1 the two coefficients are')
eq(r'a_1=m_1^0,\qquad b_1=J_{M_1,1}-w_{M_1}m_1^0.')
p('For M-tilde1 the three coefficients are')
eq(r'\widetilde a_1=\widetilde m_1^0,\qquad\widetilde b_1=\frac{\widetilde m_1^1}{\mu}-w_{\widetilde M_1}\widetilde m_1^0.')
eq(r'\widetilde c_1=J_{\widetilde M_1,2}-w_{\widetilde M_1}\frac{\widetilde m_1^1}{\mu}+(w_{\widetilde M_1}^2-v_{\widetilde M_1})\widetilde m_1^0.')
p('These equations already identify eight of the twelve coefficients. The remaining four and the interpretation of the spectral moments follow on the next page.')

page('11. Why six and twelve are compatible')
p('The four remaining Omnes coefficients arise in the isospin-1/2 D-pion functions:')
eq(r'b_{D0}^h=\frac{d_0^1}{\mu},\qquad c_{D0}^h=J_{D_0^h,2}-w_{D_0^h}\frac{d_0^1}{\mu}.')
eq(r'a_{D1}^h=J_{D_1^h,0},\qquad\widetilde b_{D1}^h=J_{\widetilde D_1^h,1}.')
p('Together, the twelve coefficients can be viewed as six ordinary subtraction data plus one spectral moment for each of the six SVFs whose Omnes phase tends to pi:')
eq(r'J_{M_0,2},\quad J_{M_1,1},\quad J_{\widetilde M_1,2},\quad J_{D_0^h,2},\quad J_{D_1^h,0},\quad J_{\widetilde D_1^h,1}.')
p('These moments are not fixed numbers until the spectral functions have been determined. The identities above are not six externally imposed constraints that automatically reduce the Omnes count to six. Changing an Omnes coefficient changes H, its discontinuity, and the corresponding moment self-consistently.')
p('<b>A direct check.</b> Temporarily switch off a channel\'s hat. If its phase tends to pi and its ordinary subtraction order is p, the function below is allowed:')
eq(r'H(z)=C\left(\frac{z}{\mu}\right)^p\Omega_H(z),\qquad H(z)=O(z^{p-1}).')
p('It has zero ordinary subtraction polynomial (all derivatives below order p vanish), yet is generally nonzero and satisfies its ordinary p-subtracted relation. For p = 0 it is simply C Omega, satisfying an unsubtracted relation. Thus ordinary polynomial counting alone cannot remove the extra Omnes freedom. In the coupled problem these freedoms enter coupled basis solutions.')
p('<b>Check against Stoffer.</b> Appendix C gives six ordinary constants for n = 2. His Eq. (2.107) gives nine Omnes coefficients when the three pion-pion SVFs have phase index one and all crossed SVFs have index zero. The paragraph immediately following states that taking the relevant crossed phases to pi introduces three additional constants. Our isospin-1/2 D-pion phase assignment makes precisely that extension: six + three + three = twelve.')
p('<b>Distinction from oversubtraction.</b> If one adds a subtraction beyond the stated N_H while demanding the same solution and asymptotic class, its new coefficient is constrained by a moment of the Omnes inhomogeneity. That operation is different from the phase-index increase used here. Additional matching conditions or high-energy conditions may still reduce a chosen fit parameter set, but none follows merely from the ordinary count being six.')

page('12. Consistency verdict and limits')
table([
 ['Item in current notes [2]','Result of this derivation'],
 ['Nine redefined SVFs; Eqs. (8.1.1)-(8.1.6)','Consistent with the helicity expansion, Bose parity and crossing.'],
 ['Ordinary relations; Eqs. (8.1.7)-(8.1.8)','Consistent: orders (2,1,2; 2,0,1; 2,0,1), six constants after gauge.'],
 ['Five Taylor conditions; Eq. (8.3.1)','A complete gauge fixing of the five polynomial zero modes in this class.'],
 ['Omnes orders; table after Eq. (8.1.9)','Consistent with the stated individual powers and phase indices.'],
 ['17 -> 12; Eqs. (8.2.14), (8.3.5)','Consistent as an Omnes polynomial count, not the ordinary count.'],
 ['Im in ordinary relations','Use disc/(2i), or explicitly define Im as an absorptive discontinuity.'],
 ['Unqualified Watson phase equality','Do not impose it on full decay partial waves with crossed-channel rescattering.']
],[204,261])
p('<b>What can now be stated more strongly.</b> The last paragraph of [2], Sec. 8.3, leaves residual gauge freedom open. The explicit kernel and gauge calculation in Sec. 6 settle the polynomial part under the adopted asymptotic/subtraction class. They do not prove numerical conditioning or the uniqueness of the full coupled system.')
p('<b>What does not transfer automatically from Stoffer.</b> His O(p^8) control of neglected higher-wave absorptive parts belongs to the chiral analysis of K_l4. We use an S/P-wave discontinuity truncation as a model assumption for D1 decay. Also, a real subthreshold triangle at the physical parent mass is absent. The analytic-continuation qualification in Sec. 3 is essential.')
p('The asymptotic phase limits and individual SVF power bounds are genuine assumptions. If they change, the Omnes polynomial count can change. Additional first-sheet poles or channels require corresponding contributions. Second-sheet resonance poles described by the phase input do not automatically require extra first-sheet Cauchy pole terms. Two subtractions do not by themselves determine phase shifts, masses, resonance parameters, or subtraction values.')
p('<b>Use for the numerical calculation.</b> Retain the present nine-SVF reconstruction and twelve-column Omnes parametrization with its declared phase input. Label the six ordinary constants separately and implement the five gauge conditions as exact conventions. Test the discontinuity and polynomial identities with the same analytic continuation used in the solver. These statements concern consistency of the representation, not numerical convergence of existing basis files.')

page('References and verification record')
p('<b>[1]</b> P. Stoffer, <i>Dispersive Treatments of K_l4 Decays and Hadronic Light-by-Light Scattering</i>, arXiv:1412.5171 (2014), supplied file stoffer.pdf. Appendix C: printed pp. 95-114, PDF pp. 107-126. Key steps: (C.4)-(C.14), fixed-variable dispersions; (C.25)-(C.33), kinematic factors and polynomial moments; (C.46), matching all three slices; (C.49)-(C.51), n = 2 polynomial constants. Sec. 2.6.1, Eq. (2.107), printed p. 47/PDF p. 59: the separate Omnes count and the effect of crossed-channel phase limits. <link href="https://arxiv.org/abs/1412.5171" color="#245A81">https://arxiv.org/abs/1412.5171</link>')
p('<b>[2]</b> Internal theoretical notes, Dpipi_main.tex, Overleaf source snapshot, 29-page compiled version. Source snapshot downloaded in the preceding review, with the same compiled build visible on 5 November 2026. Sections 6-8 and the definitions in Sec. 4 are used. The source is retained with this note\'s supporting files for comparison.')
p('<b>[3]</b> P. Guo, I. V. Danilkin and A. P. Szczepaniak, <i>Dispersive approaches for three-particle final states interaction</i>, arXiv:1409.8652, Sec. III. This supports the distinction between a decay amplitude\'s discontinuity and numerical imaginary part, and the qualification of Watson\'s phase relation in the presence of crossed-channel rescattering. <link href="https://arxiv.org/abs/1409.8652" color="#245A81">https://arxiv.org/abs/1409.8652</link>')
p('<b>Algebraic checks performed.</b> The reconstruction map from the eleven ordinary polynomial coefficients to the six Bose-compatible residual coefficients was evaluated symbolically. Its rank is six and its nullity is five. The five-parameter transformations of Sec. 6 cancel all four reconstructed form factors identically after u = Sigma-s-t. The map of Sec. 8 reproduces each prescribed residual polynomial. The kernel identities of Sec. 4 and the Taylor-series coefficient identities of Secs. 10-11 were also checked algebraically.')
p('<b>Interpretation of verification.</b> These are exact algebraic checks of the displayed parametrization. They do not validate a phase-shift model, the physical applicability of the S/P truncation, or the limiting numerical solution of the KT equations. The stated parameter counts apply within the specified analytic and asymptotic class.')
p('<b>Supporting material.</b> The editable LaTeX transcription, the source snapshot used for comparison, and the symbolic audit script accompany the generated PDF. Equation numbering in this note is sequential and independent of [1] and [2].')

if __name__=='__main__':
    Path(__file__).with_name('note_content.json').write_text(json.dumps(pages,indent=2))
