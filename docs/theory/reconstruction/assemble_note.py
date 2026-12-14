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
\renewenvironment{abstract}{\begin{center}\bfseries Abstract\end{center}\normalsize}{\par}
\title{Reconstruction theorem for\\[3pt] $D_1\to D\pi\pi$\\[7pt]
\large A complete fixed-variable derivation following Appendix C}
\author{Derivation note}
\date{10 November 2026}
\begin{document}
\maketitle
\begin{abstract}
This note supplies the fixed-variable derivation of the reconstruction
used in the accompanying theoretical note, \texttt{D1Dpipi.pdf}.
It starts with the explicit form-factor expansions of Section 4.4,
truncated through the P wave, in the original reduced partial waves.
Taking their imaginary parts gives the retained discontinuities of
$\mathcal F_A$ and $\mathcal F_B$, using
$\operatorname{disc}\mathcal F_X=2i\operatorname{Im}\mathcal F_X$.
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

\textbf{Notation and relation to the theoretical note.}
The masses are written as $M_{D_1},M_D,M_\pi$ throughout; $M_\pi$
is the requested capitalization of the pion mass. All momenta, energies,
angular factors and mass differences retain the notation of
\texttt{D1Dpipi.pdf}. The kinematic and isospin derivations already
contained there are not repeated. Its crossing coefficients are used
explicitly when each channel enters a dispersion relation.
The original partial waves remain explicit throughout the Cauchy
representations, kernel rearrangements and polynomial matching.
Only after that derivation are the recurring combinations identified
and the single-variable functions of Section 7.1 defined.
The partial-wave normalization is kept unchanged.

\clearpage
\begingroup
\small
\setlength{\parskip}{0pt}
\setcounter{tocdepth}{1}
\tableofcontents
\endgroup
\clearpage
'''
parts=['01_partial_waves.tex','01_discontinuities.tex','02_fixed_variable.tex','03_dispersive_steps.tex','04_polynomials_functions.tex']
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
Eqs.~(C.1)--(C.51), using the conventions of the accompanying charmed-decay note.
\item The supplied theoretical note \texttt{D1Dpipi.pdf}, dated
8 November 2026, 23 pages. Section 4.4, Eqs.~(4.4.2)--(4.4.6), supplies
the form-factor partial-wave expansions. The required crossing
coefficients are Eq.~(5.1.7), and Section 7.1 defines the redefined
single-variable functions. This reconstruction note provides the
detailed ordinary-dispersion derivation underlying Eq.~(7.1.8).
The supplied theoretical note itself is unchanged.
\end{enumerate}
\end{document}
'''
out=BASE/'dpipi_appendix_c_derivation.tex'
out.write_text(preamble+body+ending)
print(out)
