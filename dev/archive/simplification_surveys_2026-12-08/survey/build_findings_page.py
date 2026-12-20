"""Build findings_by_area.html from the summary tables of the lane reports."""
import re, html, os
S = '/home/nick/repos/T3Toolbox/dev/simplification/survey'
STYLE = open(os.path.join(S, '..', 'briefing.html')).read().split('<style>')[1].split('</style>')[0]

def inline(s):
    out = []
    for i, part in enumerate(s.split('`')):
        part = html.escape(part, quote=False)
        if i % 2 == 1:
            out.append('<code>%s</code>' % part)
        else:
            part = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', part)
            part = re.sub(r'(?<![\w*])\*([^*<>]+)\*(?![\w*])', r'<em>\1</em>', part)
            out.append(part)
    return ''.join(out)

def table_after(path, heading_re, nth=0):
    """the first markdown table after the nth heading matching heading_re"""
    lines = open(path).read().split('\n')
    hits = [i for i, l in enumerate(lines) if re.match(r'^#+ ', l) and re.search(heading_re, l)]
    i = hits[nth]
    while not lines[i].startswith('|'): i += 1
    rows = []
    while i < len(lines) and lines[i].startswith('|'):
        rows.append(lines[i]); i += 1
    return rows

def cells(row):
    row = row.strip().strip('|')
    return [c.strip() for c in re.split(r'(?<!\\)\|', row)]

def to_html(rows, idfix=None, colnames=None):
    head = cells(rows[0]); body = [cells(r) for r in rows[2:]]
    if colnames: head = colnames
    out = ['<table>', '<thead><tr>' + ''.join('<th>%s</th>' % inline(h) for h in head) + '</tr></thead>', '<tbody>']
    for r in body:
        if idfix: r[0] = idfix(r[0])
        out.append('<tr>' + ''.join('<td>%s</td>' % inline(c) for c in r) + '</tr>')
    out += ['</tbody>', '</table>']
    return '\n'.join(out)

CATS = ('<p><strong>Category codes</strong> (your numbering): 1 abstraction or indirection · 2i bitwise · 2ii padding junk · '
        '2iii kept for compatibility or history · 2iv gauge or representation · 3 API surface · 4 nomenclature · III performance.</p>')

LANES = [
 ('A', 'lane_A_frontend_t3.md', 'The ragged tensor class', '<code>tucker_tensor_train.py</code> (5,186 lines, 531 of code, 111 public members) and <code>safety.py</code>.', None),
 ('B', 'lane_B_frontend_frames_tangents.md', 'Frames, variations, tangents, geometries (ragged frontend)', '<code>frame_variations_format.py</code> and <code>manifold.py</code> (177 public members, 145 with three or fewer code lines).', None),
 ('C', 'lane_C_frontend_uniform.md', 'The uniform frontend', 'The three <code>uniform_*.py</code> frontend modules (299 public members, 102 of them a single backend call).', lambda s: re.sub(r'^F', 'C', s)),
 ('D', 'lane_D_backend_algebra_ragged.md', 'Ragged algebra backend', '<code>t3_*</code>, <code>tt_*</code>, <code>tv_*</code>, <code>fv_*</code>, <code>stacking</code>, <code>ranks</code> (about 2,300 code lines).', lambda s: re.sub(r'^F', 'D', s)),
 ('E', 'lane_E_backend_algebra_uniform.md', 'Uniform algebra backend', '<code>ut3_*</code>, <code>utv_*</code>, <code>ufv_*</code> and the masking modules (about 1,600 code lines). Three facts here were checked by running code.', None),
 ('F', 'lane_F_padded_frames_sharing.md', 'Padded and aligned frames; shared Tucker factors', '<code>padded_frames.py</code>, <code>uniform_padded_frames.py</code>, <code>sharing.py</code>, <code>shared_geometry.py</code>.', None),
 ('G', 'lane_G_backend_base.md', 'Backend base utilities', '<code>common.py</code>, <code>linalg.py</code>, <code>corewise.py</code>, <code>contractions.py</code>.', None),
 ('H', 'lane_H_sampling_engine.md', 'The sampling engine and its named entries', '<code>sampling_variables.py</code>, <code>sampling_steps.py</code>, and the entry modules. "sv" is <code>sampling_variables.py</code>, "st" is <code>sampling_steps.py</code>.', None),
 ('I', 'lane_I_jets_packing_data.md', 'Jets, packing, data preparation, the dense reference', '<code>jets.py</code>, <code>packing.py</code>, <code>data_preparation.py</code>, <code>reference/sampling_definitions.py</code>.', lambda s: s.replace('I-', 'I')),
 ('J', 'lane_J_optimization_fitting.md', 'Optimization and fitting', '<code>backend/optimization/*</code> and the frontend <code>fitting.py</code>, <code>optimizers.py</code>.', None),
]
parts = []
nav = []
for letter, fn, title, scope, idfix in LANES:
    rows = table_after(os.path.join(S, fn), r'[Ff]indings')
    nav.append('<a href="#%s">%s</a>' % (letter, letter))
    parts.append('<h2 id="%s">%s. %s</h2>\n<p>%s Full report: <code>survey/%s</code>.</p>\n%s' % (letter, letter, title, scope, fn, to_html(rows, idfix)))

# lane O: the rules table
rows = table_after(os.path.join(S, 'lane_O_history_decisions.md'), r'Rules that generate code')
nav.append('<a href="#O">O (rules)</a>'); nav.append('<a href="#bugs">Found along the way</a>')
parts.append('<h2 id="O">O. Standing rules that generate code</h2>\n<p>From the decision record and the contributor pages: the rules that cause code to be written in many places, where each is stated, and what relaxing it would allow. '
             'Abbreviations in the "where stated" column are the dev notes\' own (TD = target decisions, KD = the packing arc\'s decision log, C.n and B.n = sections of <code>dev/refactor/09_DECISIONS.md</code>, VD = validator rulings). Full report: <code>survey/lane_O_history_decisions.md</code>.</p>\n' + to_html(rows))

page = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Simplification survey: findings by area</title>
<style>%s
td:first-child { white-space: nowrap; }
</style>
</head>
<body>
<main>
<h1>Simplification survey: findings by area</h1>
<p class="meta">For Nick. 2026-12-08. The second page of <a href="briefing.html">the briefing</a>: every surveyor's findings table, one section per area of the code.</p>
<p class="ask"><strong>What I need from you:</strong> nothing; this page is for looking things up. The briefing refers to rows here by id (A1, E3, J2, ...).</p>
<nav>%s</nav>
<h2>How to read this</h2>
<p>Each table is the summary table of one surveyor's report, as the surveyor wrote it. The sizes are their estimates and the confidence is theirs. I spot-checked the claims the briefing leans on; the rest I have not verified, and an agent asked to look for complication tends to find it. The detail behind a row (where, an excerpt, the options, what would be lost) is under the same id in the surveyor's markdown report.</p>
%s
<p>Lanes without a findings table of this shape: the test suite (<code>survey/lane_K_tests.md</code>), nomenclature (<code>survey/lane_L_nomenclature.md</code>, with the per-term table <code>survey/lane_L_glossary_terms.csv</code>), the usage census (<code>survey/lane_M_api_usage.md</code>, <code>survey/usage_census.csv</code>) and the bitwise and padding census (<code>survey/lane_N_bitwise_padding_census.md</code>). Their headline numbers are in the briefing.</p>
%s
</main>
</body>
</html>
''' % (STYLE, ' '.join(nav), CATS, '\n\n'.join(parts) + '\n\n' + open('/home/nick/repos/T3Toolbox/dev/simplification/survey/found_along_the_way_section.html').read())
open('/home/nick/repos/T3Toolbox/dev/simplification/findings_by_area.html', 'w').write(page)
print(len(page), page.count('<tr>'))
