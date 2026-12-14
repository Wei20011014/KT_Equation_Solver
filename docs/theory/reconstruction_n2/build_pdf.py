"""Lay out body text, then place vector equation PDFs without rasterization."""
from pathlib import Path
import json,re,html
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Flowable
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader,PdfWriter,Transformation

BASE=Path(__file__).parent
OUT=BASE.resolve().parents[2]/'output/pdf/dpipi_reconstruction_n2_derivation.pdf'
OUT.parent.mkdir(parents=True, exist_ok=True)
TMP=Path('/tmp/dpipi_reconstruction')
PAGES=json.loads((BASE/'note_content.json').read_text())
fontbase=Path('/opt/anaconda3/lib/python3.13/site-packages/matplotlib/mpl-data/fonts/ttf')
for name,file in [('Body','DejaVuSerif.ttf'),('Body-Bold','DejaVuSerif-Bold.ttf'),('Body-Italic','DejaVuSerif-Italic.ttf'),('Body-BoldItalic','DejaVuSerif-BoldItalic.ttf'),('Sans','DejaVuSans.ttf'),('Sans-Bold','DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fontbase/file)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Body-Bold',italic='Body-Italic',boldItalic='Body-BoldItalic')
pdfmetrics.registerFontFamily('Sans',normal='Sans',bold='Sans-Bold',italic='Sans',boldItalic='Sans-Bold')
W,H=595.276,841.89
CW=W-104
navy=colors.HexColor('#183C54')
styles={
 'p':ParagraphStyle('p',fontName='Body',fontSize=10.2,leading=14.3,spaceAfter=8.5,textColor=colors.HexColor('#22282D')),
 'title':ParagraphStyle('title',fontName='Sans-Bold',fontSize=17.4,leading=22,spaceAfter=13,textColor=navy),
 'subtitle':ParagraphStyle('subtitle',fontName='Sans',fontSize=9,leading=13,spaceAfter=17,textColor=colors.HexColor('#526675')),
 'table':ParagraphStyle('table',fontName='Sans',fontSize=8.3,leading=11.4),
 'th':ParagraphStyle('th',fontName='Sans-Bold',fontSize=8.3,leading=11.4,textColor=colors.white),
}
placements=[];sizes=[]
class Equation(Flowable):
    def __init__(self,index):
        Flowable.__init__(self)
        self.index=index
        self.path=TMP/'equations'/f'eq_{index:03}.pdf'
        r=PdfReader(self.path); box=r.pages[0].mediabox
        self.ew=float(box.width);self.eh=float(box.height)
        self.scale=min(1,(CW-38)/self.ew)
        self.width=CW;self.height=self.eh*self.scale+15
        sizes.append((index,round(self.scale,3),round(self.ew,1)))
    def draw(self):
        x,y=self.canv.absolutePosition(0,0)
        placements.append({'page':self.canv.getPageNumber()-1,'index':self.index,'x':x+(CW-38-self.ew*self.scale)/2,'y':y+7,'scale':self.scale})
        self.canv.setFont('Sans',8)
        self.canv.setFillColor(colors.HexColor('#526675'))
        self.canv.drawRightString(CW,7+self.eh*self.scale/2-2,f'({self.index})')

def chrome(c,doc):
    c.saveState();c.setStrokeColor(colors.HexColor('#CED8DF'));c.setLineWidth(.4)
    c.line(52,H-42,W-52,H-42)
    c.setFillColor(navy);c.setFont('Sans',8)
    c.drawString(52,H-32,'D1 -> D pi pi | n = 2 reconstruction')
    c.setFont('Sans',7.5);c.drawRightString(W-52,H-32,'Derivation note | 5 Nov 2026')
    c.line(52,43,W-52,43);c.setFillColor(colors.HexColor('#526675'))
    c.drawString(52,29,'Stoffer Appendix C method adapted to the current SVF basis')
    c.drawRightString(W-52,29,str(doc.page));c.restoreState()

story=[];n=0
for pi,page in enumerate(PAGES):
    if pi:story.append(PageBreak())
    story.append(Paragraph(page['title'],styles['title']))
    if page['subtitle']:story.append(Paragraph(page['subtitle'],styles['subtitle']))
    for b in page['blocks']:
        if b['type']=='p':story.append(Paragraph(b['text'],styles['p']))
        elif b['type']=='eq':n+=1;story.append(Equation(n))
        elif b['type']=='table':
            rows=[[Paragraph(cell,styles['th'] if ri==0 else styles['table']) for cell in row] for ri,row in enumerate(b['rows'])]
            widths=b.get('widths') or [CW/len(rows[0])]*len(rows[0])
            widths=[v*CW/sum(widths) for v in widths]
            tb=Table(rows,colWidths=widths,hAlign='LEFT',repeatRows=1)
            tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F2F5F7'),colors.white]),('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#B7C6D0'))]))
            story.extend([Spacer(1,4),tb,Spacer(1,12)])
doc=SimpleDocTemplate(str(TMP/'body.pdf'),pagesize=(W,H),leftMargin=52,rightMargin=52,topMargin=62,bottomMargin=57,title='D1 to D pi pi: n=2 reconstruction and subtraction parameters',author='Derivation prepared for Jiwei Fu',pageCompression=1)
doc.build(story,onFirstPage=chrome,onLaterPages=chrome)
r=PdfReader(TMP/'body.pdf');writer=PdfWriter()
for page in r.pages:writer.add_page(page)
for place in placements:
    eqpage=PdfReader(TMP/'equations'/f"eq_{place['index']:03}.pdf").pages[0]
    trans=Transformation().scale(place['scale']).translate(place['x'],place['y'])
    writer.pages[place['page']].merge_transformed_page(eqpage,trans)
for page in writer.pages:page.compress_content_streams()
writer.add_metadata({'/Title':'D1 to D pi pi: n=2 reconstruction and subtraction parameters','/Author':'Derivation prepared for Jiwei Fu','/Subject':'Nine SVFs, six ordinary subtraction constants, twelve Omnes coefficients'})
with OUT.open('wb') as f:writer.write(f)
(TMP/'layout.json').write_text(json.dumps({'pages':len(writer.pages),'placements':placements,'sizes':sizes},indent=2))
print('PDF:',OUT,'pages:',len(writer.pages),'equations:',n)
print('Scaled equations:',[v for v in sizes if v[1]<.90])

# A conventional, editable LaTeX transcription of precisely the same content.
def textext(s):
    s=re.sub(r'<link[^>]*>(.*?)</link>',r'\1',s)
    s=s.replace('<b>',r'\textbf{').replace('</b>','}').replace('<i>',r'\emph{').replace('</i>','}')
    s=html.unescape(s)
    s=s.replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('^',r'\textasciicircum{}').replace('->',r'$\to$')
    return s
tex=[r'\documentclass[11pt,a4paper]{article}',r'\usepackage[T1]{fontenc}',r'\usepackage{amsmath,amssymb,geometry,booktabs,tabularx,hyperref}',r'\geometry{margin=22mm}',r'\setlength{\parindent}{0pt}',r'\setlength{\parskip}{6pt}',r'\begin{document}']
for pi,page in enumerate(PAGES):
    if pi:tex.append(r'\clearpage')
    tex.append(r'\section*{'+textext(page['title'])+'}')
    if page['subtitle']:tex.append(textext(page['subtitle']))
    for b in page['blocks']:
        if b['type']=='p':tex.append(textext(b['text'])+'\n')
        elif b['type']=='eq':tex.extend([r'\begin{equation}',b['tex'].replace(r'\hspace{22}',r'\quad'),r'\end{equation}'])
        elif b['type']=='table':
            tex.append(r'\begin{center}\small\begin{tabularx}{\linewidth}{'+ 'X'*len(b['rows'][0])+r'}\toprule')
            for i,row in enumerate(b['rows']):
                tex.append(' & '.join(textext(cell) for cell in row)+r'\\')
                if i==0:tex.append(r'\midrule')
            tex.append(r'\bottomrule\end{tabularx}\end{center}')
tex.append(r'\end{document}')
(BASE/'dpipi_reconstruction_n2_derivation.tex').write_text('\n'.join(tex))
