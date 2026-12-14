from pathlib import Path
BASE=Path(__file__).resolve().parent
preamble=r'''\documentclass[11pt,a4paper]{article}
\usepackage{amsmath,amssymb,geometry}
\geometry{left=22mm,right=22mm,top=22mm,bottom=23mm}
\numberwithin{equation}{section}
\allowdisplaybreaks[2]
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt plus 1pt minus 1pt}
\setlength{\emergencystretch}{2em}
\setlength{\jot}{5pt}
\renewcommand{\emph}[1]{\textbf{#1}}
\title{Reconstruction theorem for\\[3pt] $D_1\to D\pi\pi$\\[7pt]
\large A complete fixed-variable derivation following Appendix C}
\author{Derivation note}
\date{9 November 2026}
\begin{document}
\maketitle
\begin{abstract}
This note derives the reconstruction of the two invariant form factors
for $D_1\to D\pi\pi$ from fixed-$u$, fixed-$t$, and fixed-$s$ dispersion
relations. It uses the convention $\operatorname{disc}X=2i\operatorname{Im}X$
as an explicit assumption and retains the S- and P-wave imaginary parts.
The helicity reduction and isospin crossing coefficients are derived first.
All twelve partial-wave insertions, all twelve rearranged representations,
and the extraction of each missing channel are written explicitly.
Matching the residual polynomials gives six ordinary subtraction
coefficients for two subtractions in the complete form factors.
Nine single-variable functions and their full dispersion relations are
then identified. The final section explains precisely what changes for
three subtractions.
\end{abstract}

\textbf{Assumptions and scope.} Isospin symmetry, equal pion masses,
the fixed-variable asymptotic bounds stated below, and the S/P
approximation to channel imaginary parts are assumed. Integrals and
spectral moments are understood with a consistent convergence and
continuation prescription. We assume the displayed Cauchy representations
contain the required cut contributions and no additional isolated
first-sheet pole terms. The calculation uses ordinary imaginary parts
throughout, as requested; it does not attempt a separate proof of the
analytic continuation into the physical decay region. No $K_{\ell4}$
chiral error estimate is assigned to the charmed decay.

\textbf{Notation.} $F,G$ are the two invariant form factors. The symbols
$f_0,f_1,g_1$ denote partial waves with the reference-style normalization
defined below. $M_0,M_1,\widetilde M_1$ describe the dipion channel;
$N_0,N_1,\widetilde N_1$ and $R_0,R_1,\widetilde R_1$ describe
$D\pi$ isospin $1/2$ and $3/2$, respectively. The same $N$ and $R$
functions enter both crossed channels. In particular $R$ here labels
isospin $3/2$, not a second independent set of $u$-channel functions.

\clearpage
\begingroup
\small
\setlength{\parskip}{0pt}
\tableofcontents
\endgroup
\clearpage
'''
parts=['01_kinematics_crossing.tex','02_fixed_variable.tex','03_dispersive_steps.tex','04_polynomials_functions.tex']
body='\n\n'.join((BASE/p).read_text() for p in parts)
body=body.replace('remainder by $\\mathcal P(s,t,u)$.',
                  'remainder by $\\mathcal P(s,t,u)$, that is, the corresponding $P_{X,1}^{(I)}(s,t,u)$ in the preceding section.')
ending=r'''
\section*{Sources and checks}
\addcontentsline{toc}{section}{Sources and checks}
\begin{enumerate}
\item P.~Stoffer, \emph{Dispersive Treatments of $K_{\ell4}$ Decays and
Hadronic Light-by-Light Scattering}, arXiv:1412.5171 (2014), Appendix C,
``Derivation of the Reconstruction Theorem'', printed pp.~95--114.
The supplied file \texttt{Appendix\_C.pdf} contains these twenty pages.
The fixed-variable construction and kernel manipulations here follow
Eqs.~(C.1)--(C.51), with the spin, masses and isospin conventions of
the charmed decay derived explicitly.
\item Project theory notes, \texttt{docs/theory/Dpipi\_revised.tex},
Sections 1--6, 8--9 and Appendix B; inspected 9 November 2026.
These supply the existing Lorentz, helicity and charge-state conventions
and serve as an independent comparison for the resulting coefficient map.
\end{enumerate}
\end{document}
'''
out=BASE/'dpipi_appendix_c_derivation.tex'
out.write_text(preamble+body+ending)
print(out)
