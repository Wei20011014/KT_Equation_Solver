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
\title{Ambiguity of the decomposition for\\[3pt] $D_1\to D\pi\pi$\\[7pt]
\large A detailed analysis following Stoffer, Section 2.5.2}
\author{Derivation note}
\date{10 November 2026}
\begin{document}
\maketitle
\begin{abstract}
We derive all redefinitions of the nine single-variable functions that
leave the four reconstructed form factors
$\mathcal F_A^{(0)},\mathcal F_B^{(0)},\mathcal F_A^{(1)},\mathcal F_B^{(1)}$
unchanged. Starting with the explicit crossing-weighted invariance
equations, differentiation gives five independent even-sector
parameters and eight odd-sector parameters. No polynomial ansatz is
used to establish completeness. The general solution permits correlated
simple poles in the individual functions. Regularity, asymptotic bounds,
and Taylor conditions reduce this thirteen-parameter family to the
chosen two- or three-subtraction convention. We give all nine shifts
in the remaining three-parameter family, the full five-parameter
regular two-subtraction ambiguity, and the spectral moment relations
needed to pass between subtraction representations.
\end{abstract}

The notation and normalization are those of the supplied theoretical
note and the completed reconstruction derivation. The masses remain
$M_{D_1},M_D,M_\pi$ throughout. The original notes are used as references;
this is a separate analysis of their decomposition convention.

\clearpage
\begingroup
\small
\setlength{\parskip}{0pt}
\setcounter{tocdepth}{1}
\tableofcontents
\endgroup
\clearpage
'''
parts=['01_invariance.tex','02_even_sector.tex','03_odd_sector.tex',
       '03b_general_family.tex','04_restrictions_gauges.tex','05_sum_rules.tex']
body='\n\n'.join((BASE/p).read_text() for p in parts)
ending=r'''
\section*{Sources and verification}
\addcontentsline{toc}{section}{Sources and verification}
\begin{enumerate}
\item P.~Stoffer, supplied excerpt \texttt{Ambiguity\_of\_decomposition.pdf},
Section 2.5.2, printed pp.~42--43, Eqs.~(2.92)--(2.96).
The functional-invariance, differentiation, and gauge-fixing strategy is
followed here with the crossing coefficients of $D_1\to D\pi\pi$.
\item Supplied theoretical note \texttt{D1Dpipi.pdf}, dated
8 November 2026. Section 7.1 fixes the single-variable-function notation
and the reconstructed form factors; the earlier sections fix the
kinematics and isospin conventions.
\item \emph{Reconstruction theorem for $D_1\to D\pi\pi$:
A complete fixed-variable derivation following Appendix C}, revised
10 November 2026, 65 pages. The present note analyzes the ambiguity
only after that reconstruction and its partial-wave origin have been
established.
\end{enumerate}

The thirteen-parameter family was substituted into all four original
form factors and checked symbolically. The independent coefficient
counts, pole and Taylor constraints, the three-parameter transformation,
and the five-parameter two-subtraction family were also checked.
Supplementary calculations allowing extra positive powers and higher
poles recovered the same thirteen-dimensional family. These checks
support the explicit differentiation proof rather than replace it.
\end{document}
'''
out=BASE/'dpipi_decomposition_ambiguity.tex'
out.write_text(preamble+body+ending)
print(out)
