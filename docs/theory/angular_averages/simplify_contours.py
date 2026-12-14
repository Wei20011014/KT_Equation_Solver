from pathlib import Path
import re
BASE = Path(__file__).resolve().parent
src=(BASE/'contours.tex').read_text()
s=src
s=s.replace(' M^2\\longrightarrow M^2+i\\epsilon,\\qquad \\epsilon>0,\n \\qquad M=M_{D_1},\\quad m=M_D,\\quad p=m_\\pi.', ' M_{D_1}^2\\longrightarrow M_{D_1}^2+i\\epsilon,\\qquad \\epsilon>0.')
s=s.replace(' \\Sigma_0&=M^2+m^2+2p^2,& A&=(M^2-p^2)(m^2-p^2),\\notag\\\\\n', '')
s=s.replace('Define\n\\begin{align}\n s_\\pi', 'We keep the masses, $\\Sigma_0$, $\\Delta_{D_1\\pi}$ and\n$\\Delta_{D\\pi}$ defined earlier. Only the contour geometry needs short\nlabels:\n\\begin{align}\n s_\\pi')
s=s.replace('A/t', r'\Delta_{D_1\pi}\Delta_{D\pi}/t').replace('A/u',r'\Delta_{D_1\pi}\Delta_{D\pi}/u')
s=s.replace('A/\\xi^2', r'\Delta_{D_1\pi}\Delta_{D\pi}/\xi^2')
s=s.replace('4A', r'4\Delta_{D_1\pi}\Delta_{D\pi}')
start=s.index('This follows directly by expanding the endpoints in $\\epsilon$.')
end=s.index('\\begin{align}\n s_c^{D}',start)
s=s[:start]+r'''The rim change follows by expanding the same endpoint formula,
\begin{equation}
 2x_\pm(M_{D_1}^2+i\epsilon)
 =2x_\pm(M_{D_1}^2)+i\epsilon
 \left[\frac{\partial C_x}{\partial M_{D_1}^2}
 \pm\frac{\partial K_q}{\partial M_{D_1}^2}\right]
 +O(\epsilon^2).
\end{equation}
The coefficient for $x_-$ changes sign when $x_-=x_{\rm th}$.
Solving this endpoint condition gives
'''+s[end:]
s=s.replace(r'Write $G_n(x)=[z_\eta(x)]^nH(x)$. The following prescription implements the', 'The following prescription implements the')
s=s.replace(r'\int_{\mathcal C_x}G_n(x)\,dx',r'\int_{\mathcal C_x}dx\,[z_\eta(x)]^nH(x)')
s=s.replace(r'\int_{x_-}^{x_{\rm th}}G_n(x-i0)\,dx',r'\int_{x_-}^{x_{\rm th}}dx\,[z_\eta(x)]^nH(x-i0)')
s=s.replace(r'\int_{x_{\rm th}}^{x_+}G_n(x+i0)\,dx',r'\int_{x_{\rm th}}^{x_+}dx\,[z_\eta(x)]^nH(x+i0)')
s=s.replace(r'$\int_{x_{\rm th}}^{x_-}[G_n(x+i0)-G_n(x-i0)]dx$.', r'$\int_{x_{\rm th}}^{x_-}dx\,[z_\eta(x)]^n[H(x+i0)-H(x-i0)]$.')
old=r'''\begin{align}
 \langle z^nH\rangle_q^x
 =\frac1{K_q}\Bigg[&(x_0-x_-)
   \int_0^1dr\,G_n\bigl(x_-+r(x_0-x_-)\bigr)\notag\\
 &+(x_+-x_0)
   \int_0^1dr\,G_n\bigl(x_0+r(x_+-x_0)\bigr)\Bigg].
 \label{eq:hc-piecewise-quadrature}
\end{align}'''
new=r'''\begin{align}
 \langle z^nH\rangle_q^x
 ={}&\frac{x_0-x_-}{K_q}\int_0^1dr\,
  \bigl[z_\eta(x_-+r(x_0-x_-))\bigr]^n
  H(x_-+r(x_0-x_-))\notag\\
 &+\frac{x_+-x_0}{K_q}\int_0^1dr\,
  \bigl[z_\eta(x_0+r(x_+-x_0))\bigr]^n
  H(x_0+r(x_+-x_0)).
 \label{eq:hc-piecewise-quadrature}
\end{align}'''
assert old in s
s=s.replace(old,new)
s=s.replace('$M_\\epsilon=\\sqrt{M^2+i\\epsilon}$ and\n', 'the explicit factorization\n')
s=s.replace(r'\lambda^{1/2}(q,M_\epsilon^2,m_r^2)',r'\lambda^{1/2}(q,M_{D_1}^2+i\epsilon,m_{\rm recoil}^2)')
s=s.replace(r'\sqrt{(M_\epsilon-m_r)^2-q}\,',r'\sqrt{\bigl(\sqrt{M_{D_1}^2+i\epsilon}-m_{\rm recoil}\bigr)^2-q}\,')
s=s.replace(r'\sqrt{(M_\epsilon+m_r)^2-q},',r'\sqrt{\bigl(\sqrt{M_{D_1}^2+i\epsilon}+m_{\rm recoil}\bigr)^2-q},')
s=s.replace(r'\qquad m_r=m\ \hbox{or}\ p,',r'')
s=s.replace('where the two individual square roots are principal roots.', 'where $m_{\\rm recoil}=M_D$ for $s$ and $m_\\pi$ for $t,u$, and\nthe individual square roots are principal roots.')
s=re.sub(r'(?<![A-Za-z_\\])M(?![A-Za-z_])',lambda _:r'M_{D_1}',s)
s=re.sub(r'(?<![A-Za-z_\\])m(?![A-Za-z_])',lambda _:r'M_D',s)
s=re.sub(r'(?<![A-Za-z_\\])p(?![A-Za-z_])',lambda _:r'm_\pi',s)
s=s.replace('The complete dictionary is\n\\begin{center}', 'These are geometric labels only; no new amplitude or fit parameter is\nintroduced. The six crossed arguments are\n\\begin{center}\n\\small')
# Avoid the long product on one equation line.
s=s.replace(r'''\begin{equation}
 \lambda^{1/2}(q,M_{D_1}^2+i\epsilon,m_{\rm recoil}^2)
 =\sqrt{\bigl(\sqrt{M_{D_1}^2+i\epsilon}-m_{\rm recoil}\bigr)^2-q}\,
  \sqrt{\bigl(\sqrt{M_{D_1}^2+i\epsilon}+m_{\rm recoil}\bigr)^2-q},
 
 \label{eq:hc-factor-root}
\end{equation}''',r'''\begin{align}
 \lambda^{1/2}(q,M_{D_1}^2+i\epsilon,m_{\rm recoil}^2)
 ={}&\sqrt{\bigl(\sqrt{M_{D_1}^2+i\epsilon}-m_{\rm recoil}\bigr)^2-q}\notag\\
 &\times\sqrt{\bigl(\sqrt{M_{D_1}^2+i\epsilon}+m_{\rm recoil}\bigr)^2-q}.
 \label{eq:hc-factor-root}
\end{align}''')
(BASE/'contours_simple.tex').write_text(s)
print('Wrote',len(s.splitlines()),'lines')
