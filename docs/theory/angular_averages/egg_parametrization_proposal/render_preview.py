"""Render the proposed derivation as a standalone PDF preview."""
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).parent
TMP = Path('/tmp/dpipi_egg_preview')
TMP.mkdir(exist_ok=True)

if '--render' in sys.argv:
    os.environ['MPLCONFIGDIR'] = str(TMP / 'mpl')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.mathtext import math_to_image
    from matplotlib.font_manager import FontProperties
    matplotlib.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'STIXGeneral', 'pdf.fonttype': 42})
    equations = json.loads((TMP / 'equations.json').read_text())
    for i, equation in enumerate(equations):
        math_to_image('$' + equation + '$', TMP / f'eq{i}.pdf', prop=FontProperties(size=12), format='pdf')
    sys.exit()

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Flowable
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader, PdfWriter, Transformation

fontdir = Path('/opt/anaconda3/lib/python3.13/site-packages/matplotlib/mpl-data/fonts/ttf')
for name, file in [('Body', 'DejaVuSerif.ttf'), ('Bold', 'DejaVuSerif-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(fontdir / file)))
styles = {
    'body': ParagraphStyle('body', fontName='Body', fontSize=10.3, leading=15, spaceAfter=8),
    'title': ParagraphStyle('title', fontName='Bold', fontSize=14, leading=19, spaceAfter=12),
    'small': ParagraphStyle('small', fontName='Body', fontSize=9, leading=12, spaceAfter=8),
}
pages = [[], [], []]
equations = []
def p(page, text, style='body'):
    pages[page].append(('text', text, style))
def eq(page, tex, number=''):
    i = len(equations)
    equations.append(tex)
    pages[page].append(('eq', i, number))

p(0, '9.5  Explicit parametrization of the egg contour', 'title')
p(0, 'Proposal for insertion after the current Sec. 9.4. Existing contour choices are retained. This preview uses the draft’s masses and notation.', 'small')
p(0, 'Hold the direct invariant q fixed inside the egg interval. The running invariant ξ parametrizes the endpoint curves:')
eq(0, r'x_\pm(\xi)=\frac{\Sigma_0-\xi\pm K_s(\xi)}{2}\qquad(s\leftarrow D\pi)', '9.5.1')
eq(0, r'x_\pm(\xi)=\frac{1}{2}\left[\Sigma_0-\xi-\frac{\Delta_{D_1\pi}\Delta_{D\pi}}{\xi}\pm K_D(\xi)\right]\quad(t,u\leftarrow\pi\pi)')
eq(0, r'x_\pm(\xi)=\frac{1}{2}\left[\Sigma_0-\xi+\frac{\Delta_{D_1\pi}\Delta_{D\pi}}{\xi}\pm K_D(\xi)\right]\quad(t,u\leftarrow D\pi)')
eq(0, r'a_q\leq\xi\leq b_q,\qquad a_q<q<b_q')
p(0, 'Our minus branch is the lower arc, and the plus branch the upper arc. The labels are algebraic endpoint labels, rather than labels for angular z = ±1. For our masses, the two joining points obey:')
eq(0, r'x_b=\frac{C_x(b_q)}{2}<x_{\rm th},\qquad x_a=\frac{C_x(a_q)}{2}>x_{\rm th}')
eq(0, r'x_-(q)\ \longrightarrow\ x_b\ \longrightarrow\ x_+(q)', '9.5.2')
p(0, 'The lower arc is traversed with ξ increasing from q to b; the upper arc with ξ decreasing back to q. The route through xₐ crosses our cut and requires an additional cut-discontinuity term.')
eq(0, r'\langle z^nH\rangle_{x_q}=\frac{1}{K_q(q)}\left[\int_{x_-(q)}^{x_b}dx\,[z_\eta(x)]^nH(x)-\int_{x_+(q)}^{x_b}dx\,[z_\eta(x)]^nH(x)\right]', '9.5.3')
eq(0, r'=\frac{1}{K_q(q)}\int_q^{b_q}d\xi\,\left[x_-^{\prime}(\xi)[z_\eta(x_-(\xi))]^nH(x_-(\xi))-x_+^{\prime}(\xi)[z_\eta(x_+(\xi))]^nH(x_+(\xi))\right]')
eq(0, r'z_\eta(x_\pm(\xi))=\frac{C_x(\xi)-C_x(q)\pm K_q(\xi)}{\eta_xK_q(q)}', '9.5.4')
p(0, 'The relative minus sign comes from the arc orientations. The angular weight keeps q fixed and contains the η dependence.')

p(1, 'A smooth parameter and explicit Jacobians', 'title')
p(1, 'Set ξ = ξ(θ) to remove the square-root behavior of the ξ Jacobian at the joins:')
eq(1, r'\xi(\theta)=a_q+(b_q-a_q)\sin^2\theta,\qquad\theta_q=\arcsin\sqrt{\frac{q-a_q}{b_q-a_q}}', '9.5.5')
eq(1, r'\theta_q\leq\theta\leq\frac{\pi}{2},\qquad\frac{d\xi}{d\theta}=(b_q-a_q)\sin2\theta')
p(1, 'The continued parent-recoil square root becomes:')
eq(1, r'+i\sqrt{(\xi-a_q)(b_q-\xi)}=i(b_q-a_q)\sin\theta\cos\theta')
eq(1, r'K_s(\xi(\theta))=\frac{i(b_q-a_q)}{2}\sin2\theta\sqrt{1-\frac{s_{\pi\pi}}{\xi}}', '9.5.6')
eq(1, r'K_D(\xi(\theta))=\frac{i(b_q-a_q)}{2}\sin2\theta\frac{\sqrt{\lambda(\xi,M_D^2,m_\pi^2)}}{\xi}')
p(1, 'Use the appropriate a and b from Sec. 9.2 in each line. All ξ on this page mean ξ(θ). Writing x±(θ) = x±(ξ(θ)), the chain rule gives:')
eq(1, r'\frac{dx_\pm}{d\theta}=\frac{1}{2}\left[(b_q-a_q)\sin2\theta\,C_x^{\prime}(\xi)\pm\frac{dK_q}{d\theta}\right]', '9.5.7')
eq(1, r'C_x^{\prime}(\xi)=-1\quad(s\leftarrow D\pi)', '9.5.8')
eq(1, r'C_x^{\prime}(\xi)=-1+\frac{\Delta_{D_1\pi}\Delta_{D\pi}}{\xi^2}\quad(t,u\leftarrow\pi\pi)')
eq(1, r'C_x^{\prime}(\xi)=-1-\frac{\Delta_{D_1\pi}\Delta_{D\pi}}{\xi^2}\quad(t,u\leftarrow D\pi)')
eq(1, r'\frac{dK_s}{d\theta}=i(b_q-a_q)\sqrt{1-\frac{s_{\pi\pi}}{\xi}}\left[\cos2\theta+\frac{(b_q-a_q)s_{\pi\pi}\sin^2 2\theta}{4\xi(\xi-s_{\pi\pi})}\right]', '9.5.9')
eq(1, r'\frac{dK_D}{d\theta}=i(b_q-a_q)\frac{\sqrt{\lambda(\xi,M_D^2,m_\pi^2)}}{\xi}\left[\cos2\theta+\frac{b_q-a_q}{2}\sin^2 2\theta\left(\frac{\xi-M_D^2-m_\pi^2}{\lambda(\xi,M_D^2,m_\pi^2)}-\frac{1}{\xi}\right)\right]')
p(1, 'These Jacobians remain finite at θ = 0 and π/2. This regularizes the contour geometry, without removing a genuine external pseudothreshold singularity as q approaches a.')

p(2, 'Quadrature and continuation', 'title')
p(2, 'The final one-dimensional quadrature is:')
eq(2, r'\langle z^nH\rangle_{x_q}(q)=\frac{1}{K_q(q)}\int_{\theta_q}^{\pi/2}d\theta\,\left[\frac{dx_-}{d\theta}[z_\eta(x_-)]^nH(x_-)-\frac{dx_+}{d\theta}[z_\eta(x_+)]^nH(x_+)\right]', '9.5.10')
p(2, 'Here x± = x±(θ), and the angular weights are evaluated with the fixed external q using (9.5.4). In the i0 limit, tabulating H(x±(θ)) on 0 ≤ θ ≤ π/2 gives a common one-dimensional grid on each arc for all external q in the egg interval.')
p(2, 'Keep the two boundary tables independently. At fixed physical parent continuation, Schwarz reflection of the SVFs has not been established. At θ = 0, the two values mean the separate lower and upper rim limits.')
p(2, 'The egg route is valid throughout a &lt; q &lt; b, including q &gt; q<sub>d</sub>, where a straight path is also allowed. For q<sub>c</sub> &lt; q &lt; a, the endpoints lie on opposite real-axis rims; retain the prescription of Sec. 9.3.')
p(2, 'The formulas above describe the i0 boundary contour. At finite ε, retain the real ξ grid and close the arcs with a short connector. Subscripts ε mean the same parent-mass continuation in every kinematic quantity. At real b:')
eq(2, r'x_{+,\epsilon}(b_q)-x_{-,\epsilon}(b_q)=K_{q,\epsilon}(b_q)\ne0', '9.5.11')
p(2, 'For sufficiently small ε, both points lie to the left of the crossed threshold. Join them with a straight segment:')
eq(2, r'x_\epsilon(r)=x_{-,\epsilon}(b_q)+rK_{q,\epsilon}(b_q),\qquad0\leq r\leq1', '9.5.12')
p(2, 'Add the following term to the continued two-arc expression (9.5.3):')
eq(2, r'\frac{K_{q,\epsilon}(b_q)}{K_{q,\epsilon}(q)}\int_0^1dr\,[z_\eta(x_\epsilon(r))]^nH(x_\epsilon(r))', '9.5.13')
p(2, 'Use the continued K and C in all weights and Jacobians; the sine forms (9.5.6) are i0 identities. The two arc grids and the connector are independent of the external q, so the SVF tables can be reused at each fixed ε. The connector closes the contour exactly; retain it until the regulated integrals have been performed.')
p(2, 'Validation of this proposal', 'title')
p(2, 'An independent 60-digit calculation checked 60 moments: three channel types, four positions in the egg, and n = 0,…,4. A complex polynomial-plus-logarithm test function was compared with analytic primitives, without assuming Schwarz reflection. The maximum scaled difference was 2.0 × 10⁻⁴⁸. This checks the parametrization and signs, not convergence of the full physical solver.', 'small')

(TMP / 'equations.json').write_text(json.dumps(equations))
subprocess.run(['/opt/anaconda3/bin/python', str(Path(__file__).resolve()), '--render'], check=True)
W, H = 595.276, 841.89
CW = W-100
placements = []
scales = []
class Equation(Flowable):
    def __init__(self, i, number):
        Flowable.__init__(self)
        self.i, self.number = i, number
        box = PdfReader(TMP/f'eq{i}.pdf').pages[0].mediabox
        self.ew, self.eh = float(box.width), float(box.height)
        self.scale = min(1, (CW-43)/self.ew)
        self.width, self.height = CW, self.eh*self.scale+13
        scales.append(self.scale)
    def draw(self):
        x,y = self.canv.absolutePosition(0,0)
        placements.append((self.canv.getPageNumber()-1,self.i,x+(CW-43-self.ew*self.scale)/2,y+6,self.scale))
        if self.number:
            self.canv.setFont('Body',8)
            self.canv.drawRightString(CW,6+self.eh*self.scale/2-2,'('+self.number+')')
def chrome(c,doc):
    c.setFont('Body',8)
    c.drawString(50,H-31,'Egg-contour derivation | proposed Sec. 9.5')
    c.drawRightString(W-50,H-31,'20 Nov 2026')
    c.drawCentredString(W/2,25,str(doc.page))
story = []
for j,page in enumerate(pages):
    if j:
        story.append(PageBreak())
    for kind, content, style in page:
        story.append(Equation(content,style) if kind=='eq' else Paragraph(content,styles[style]))
SimpleDocTemplate(str(TMP/'body.pdf'),pagesize=(W,H),leftMargin=50,rightMargin=50,topMargin=49,bottomMargin=44).build(story,onFirstPage=chrome,onLaterPages=chrome)
writer=PdfWriter()
for page in PdfReader(TMP/'body.pdf').pages:
    writer.add_page(page)
for page,i,x,y,scale in placements:
    writer.pages[page].merge_transformed_page(PdfReader(TMP/f'eq{i}.pdf').pages[0],Transformation().scale(scale).translate(x,y))
out=BASE.parents[3]/'output/pdf/egg_contour_parametrization_proposal.pdf'
writer.add_metadata({'/Title':'Proposed Sec. 9.5: explicit egg-contour parametrization'})
with out.open('wb') as f:
    writer.write(f)
print(json.dumps({'pdf':str(out),'pages':len(writer.pages),'minimum_equation_scale':min(scales)}))
