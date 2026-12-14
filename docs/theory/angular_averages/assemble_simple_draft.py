from pathlib import Path

B = Path(__file__).resolve().parent
original = (B / 'revision_before_notation_simplification/Jiwei_Draft.live.tex').read_text()
start = original.index(r'\section{Contour deformation and numerical angular integration}')
end = original.index(r'\section{Appendix A', start)
body = original[:start] + (B / 'contours_simple.tex').read_text() + '\n' + original[end:]
start = body.index(r'\subsection{Explicit $s$-channel hat functions}')
end = body.index(r'\subsection{Checks of the explicit expressions}', start)
body = body[:start] + (B / 's_hats_simple.tex').read_text() + '\n\n' + (B / 'd_hats_simple.tex').read_text() + '\n' + body[end:]
(B / 'Jiwei_Draft.tex').write_text(body)
print('Assembled', len(body.splitlines()), 'lines; preserved source outside the revised section and appendix formulas.')
