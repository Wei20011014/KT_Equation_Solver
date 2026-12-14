"""Render equations as vector PDFs using the installed scientific Python."""
import os
os.environ['MPLCONFIGDIR']='/tmp/dpipi_reconstruction/mplconfig'
import json,re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties

matplotlib.rcParams.update({'mathtext.fontset':'stix','font.family':'STIXGeneral','pdf.fonttype':42})
base=Path(__file__).parent
pages=json.loads((base/'note_content.json').read_text())
out=Path('/tmp/dpipi_reconstruction/equations');out.mkdir(parents=True,exist_ok=True)
n=0
for page in pages:
    for block in page['blocks']:
        if block['type']=='eq':
            n+=1
            formula=block['tex'].replace(r'\hspace{22}', '')
            formula=re.sub(r'\\(mathcal|widetilde|widehat)\s*([A-Za-z])',r'\\\1{\2}',formula)
            formula=re.sub(r'\\frac(\d)(\d)',r'\\frac{\1}{\2}',formula)
            formula=re.sub(r'\\sqrt(\d)',r'\\sqrt{\1}',formula)
            try:
                math_to_image('$'+formula+'$',out/f'eq_{n:03}.pdf',prop=FontProperties(size=12),format='pdf')
            except Exception:
                print('Failed equation',n,formula,flush=True)
                raise
print('Rendered',n,'equations')
