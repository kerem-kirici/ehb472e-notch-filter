"""Render the source files as images (code 'screenshots') for the Supplement.
Run from the report folder: python3 render_code.py  -> code_img/<file>_<k>.png"""
import os
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import ImageFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'code')
OUT = os.path.join(HERE, 'code_img')
os.makedirs(OUT, exist_ok=True)
MAXL = 76   # lines per page image
pages_tex = []
for fn in ('notchlib.py', 'experiments.py', 'figures.py'):
    lines = open(os.path.join(SRC, fn)).read().rstrip('\n').split('\n')
    pages = -(-len(lines) // MAXL)
    CHUNK = -(-len(lines) // pages)   # balanced chunks
    for k, s in enumerate(range(0, len(lines), CHUNK)):
        part = '\n'.join(lines[s:s + CHUNK]).ljust(1) + '\n'
        fmt = ImageFormatter(font_name='DejaVu Sans Mono', font_size=22, line_numbers=True,
                             line_number_start=s + 1, style='friendly', line_pad=4,
                             line_number_bg='#eeeeee', image_pad=10)
        with open(os.path.join(OUT, '%s_%d.png' % (fn[:-3], k + 1)), 'wb') as fh:
            fh.write(highlight(part, PythonLexer(), fmt))
        print(fn, 'lines %d-%d' % (s + 1, min(s + CHUNK, len(lines))))
        pages_tex.append((fn, k + 1, pages, '%s_%d' % (fn[:-3], k + 1)))

# LaTeX include list for the Supplement (first page follows the S3 heading directly)
with open(os.path.join(HERE, 'code_pages.tex'), 'w') as fh:
    for i, (fn, k, n, img) in enumerate(pages_tex):
        if i:
            fh.write('\\clearpage\n')
        fh.write('{\\large\\bfseries code/%s (%d/%d)}\\par\\vspace{2pt}'
                 '\\includegraphics[scale=0.352]{code_img/%s.png}\n' % (fn, k, n, img))
