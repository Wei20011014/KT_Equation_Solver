from pathlib import Path
B=Path(__file__).resolve().parent
original=(B/'Jiwei_Draft.before.tex').read_text()
intro=r'''\clearpage
\section{Appendix C\\Explicit Angular Projections of the Hat Functions}
\label{app:explicit-hats}
This appendix gives the nine inhomogeneities used in the Omn\`es equations
in the redefined single-variable basis of
\eqref{eq:poly-basis-s} and \eqref{eq:poly-basis-dpi}. The hat on a
redefined function means that exactly the same linear kinematic
redefinition is applied to the corresponding reduced-helicity hat
functions. In particular, both helicity projections contribute to
$\widehat{\mathcal M}_1$ and $\widehat{\mathcal D}_1^I$.
The angular coefficients below follow from the S/P-truncated reconstruction;
they do not depend on the number of dispersive subtractions. Thus they
apply directly to the adopted $n=2$ scheme and introduce no additional
subtraction parameters.

We follow the organization into angular moments illustrated in
P.~Stoffer's supplied \emph{Hat Functions} excerpt, Appendix D.2,
Eqs.~(D.8)--(D.10), printed p.~118. The masses, crossing coefficients,
helicity projectors and single-variable basis here are those of this draft.
All moments refer to the source-dependent contours of
Section~\ref{sec:explicit-hat-contours}; a sum of moments with different
crossed arguments is a sum of separately continued integrals.
Only the right-hand-cut SVFs in the chosen pole-free representation are
assumed below. Additional first-sheet poles or cuts, if introduced in a
future model, must also be avoided in the continuation.

'''
body=original.replace(r'\usepackage{braket}',r'\usepackage{braket}'+'\n'+r'\usepackage{graphicx}')
old=r'''\section{Numerical Calculation}
\subsection{Strategy}
\subsection{Hat Function and Angular Projection}'''
new=r'''\section{Numerical Calculation}
\subsection{Strategy}
At each dispersive iteration, evaluate the crossed SVFs by their analytic
representations and form the source-dependent angular moments specified
in Section~\ref{sec:explicit-hat-contours}. Assemble the nine hats from
Appendix C, then insert them into the Omn\`es equations.
The angular-contour and pseudothreshold prescriptions must be kept
consistent with the outer dispersive integration.
\subsection{Hat Function and Angular Projection}
The explicit moment expressions and their derivation are collected in
Appendix C. The following section specifies the
contours, their orientation, their numerical evaluation, and the checks
needed before applying them in a fit.

\allowdisplaybreaks[2]
'''
assert old in body
body=body.replace(old,new+'\n'+(B/'contours.tex').read_text(),1)
assert body.count(r'\end{document}')==1
body=body.replace(r'\end{document}',intro+(B/'s_hats.tex').read_text()+'\n\n'+(B/'d_hats.tex').read_text()+(B/'checks_note.tex').read_text()+r'\end{document}')
(B/'Jiwei_Draft.tex').write_text(body)
print('Wrote',B/'Jiwei_Draft.tex',len(body.splitlines()),'lines')
