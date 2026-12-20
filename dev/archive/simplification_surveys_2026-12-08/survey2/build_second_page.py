"""Build readability_by_area.html from the Operations tables of the round-2 lane reports."""
import re, html, os
HERE = os.path.dirname(os.path.abspath(__file__))
STYLE = open(os.path.join(HERE, '..', 'briefing.html')).read().split('<style>')[1].split('</style>')[0]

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

def table_after(path, heading_re):
    lines = open(path).read().split('\n')
    hits = [i for i, l in enumerate(lines) if re.match(r'^#+ ', l) and re.search(heading_re, l)]
    if not hits: return None
    i = hits[0]
    while i < len(lines) and not lines[i].startswith('|'): i += 1
    rows = []
    while i < len(lines) and lines[i].startswith('|'):
        rows.append(lines[i]); i += 1
    return rows

def cells(row):
    return [c.strip() for c in re.split(r'(?<!\\)\|', row.strip().strip('|'))]

def to_html(rows):
    head = cells(rows[0]); body = [cells(r) for r in rows[2:]]
    out = ['<table>', '<thead><tr>' + ''.join('<th>%s</th>' % inline(h) for h in head) + '</tr></thead>', '<tbody>']
    out += ['<tr>' + ''.join('<td>%s</td>' % inline(c) for c in r) + '</tr>' for r in body]
    return '\n'.join(out + ['</tbody>', '</table>'])

LANES = [
 ('R1', 'R1_optimizers.md', 'The optimizers', '<code>backend/optimization/optimizers.py</code>, <code>optimizer_display.py</code>.', r'Operations'),
 ('R2', 'R2_geometry_fitting.md', 'Geometries and the fitting layer', '<code>backend/optimization/geometry.py</code>, <code>fitting.py</code> (both tiers), the frontend <code>optimizers.py</code>.', r'Operations'),
 ('R3', 'R3_sampling_engine.md', 'The sampling engine', '<code>sampling_variables.py</code>, <code>sampling_steps.py</code>, the named entries. "sv" and "st" abbreviate the first two.', r'path of one request'),
 ('R4', 'R4_jets_packing_data.md', 'Jets, packing, data preparation', '<code>jets.py</code>, <code>packing.py</code>, <code>data_preparation.py</code>.', r'Operations'),
 ('R5', 'R5_padded_frames.md', 'Padded and aligned frames', '<code>padded_frames.py</code>, <code>uniform_padded_frames.py</code>.', r'Operations'),
 ('R6', 'R6_algebra_ragged.md', 'Ragged algebra', '<code>t3_*</code>, <code>tt_*</code>, <code>tv_*</code>, <code>fv_*</code>.', r'Operations'),
 ('R7', 'R7_algebra_uniform.md', 'Uniform algebra', '<code>ut3_*</code>, <code>utv_*</code>, <code>ufv_*</code>, the pad-safe functions of <code>linalg.py</code>.', r'Operations'),
 ('R8', 'R8_base.md', 'Base utilities', '<code>contractions.py</code>, <code>linalg.py</code>, <code>common.py</code>, <code>corewise.py</code>.', r'Operations'),
 ('R9', 'R9_sharing_ranks_stacking.md', 'Sharing, rank arithmetic, stacking', '<code>sharing.py</code>, <code>ranks.py</code>, <code>stacking.py</code>, <code>shared_geometry.py</code>.', r'Operations'),
 ('R12', 'R12_dense_reference.md', 'The dense reference', '<code>backend/reference/sampling_definitions.py</code>.', r'Operations'),
]
nav, parts = [], []
for key, fn, title, scope, hre in LANES:
    rows = table_after(os.path.join(HERE, fn), hre)
    nav.append('<a href="#%s">%s</a>' % (key, key))
    body = to_html(rows) if rows else '<p>(No table of this shape; see the report.)</p>'
    parts.append('<h2 id="%s">%s. %s</h2>\n<p>%s Full report, with every helper classified and the hardest cases quoted beside a rewrite sketch: <code>survey2/%s</code>.</p>\n%s' % (key, key, title, scope, fn, body))
rows = table_after(os.path.join(HERE, 'R10_deviations.md'), r'^## 1\. Summary')
nav.append('<a href="#R10">R10 (deviations)</a>')
parts.append('<h2 id="R10">R10. Deviations from a clean specification</h2>\n<p>A catalogue over the whole library of special cases, refusals of valid input, exceptions between the layers, flags that change a result\'s type, and objects held in more than one form. Kind (a) means the general formula would cover the case if a lower function accepted the degenerate input. Full report: <code>survey2/R10_deviations.md</code>; its section 3 quotes the twelve most notable with the clean specification beside each.</p>\n' + to_html(rows))
nav.append('<a href="#R11">R11 (inventory)</a>')
parts.append('<h2 id="R11">R11. Inventory of frames, variations, tangents and geometries</h2>\n<p>Not a table of verdicts: the facts for the design conversation. Every site where the carriers are created, read or exempted (about 110 in 24 files, with a measurement of which functions actually read each carrier); the contents of every <code>.data</code>; every member of the geometry classes with its mathematical meaning and callers; one Newton step written as typed steps; the cost and benefit of the <code>K</code> stack side by side. <code>survey2/R11_frames_tangents_geometry_inventory.md</code>.</p>')
old = open(os.path.join(HERE, '..', 'survey', 'found_along_the_way_section.html')).read().replace('<h2 id="bugs">Found along the way</h2>', '<h2 id="bugs1">Found along the way in round 1</h2>')
nav.append('<a href="#bugs1">Round-1 list</a>')
page = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Simplification survey, round 2: readability by area</title>
<style>%s</style>
</head>
<body>
<main>
<h1>Simplification survey, round 2: readability by area</h1>
<p class="meta">For Nick. 2026-12-08. The second page of <a href="briefing.html">the briefing</a>: for each area of the code, the mathematical operations a reader comes looking for, and whether each can be read as the mathematics.</p>
<p class="ask"><strong>What I need from you:</strong> nothing; this page is for looking things up.</p>
<nav>%s</nav>
<h2>How to read this</h2>
<p>Each table is one surveyor's table of operations, as written. "Openings" is the number of other function definitions a reader must open to see what is computed, leaving out the shared vocabulary (<code>contract</code>, <code>jet_contract</code>, <code>get_backend</code>, numpy); "depth" is the longest chain. The verdicts are the surveyors' and were reached by the tests in <code>survey2/BRIEF_ROUND2.md</code>, which count what a person has to do; I have read the cases the briefing quotes and not the rest.</p>
%s
%s
</main>
</body>
</html>
''' % (STYLE + '\ntd:first-child { min-width: 9rem; }', ' '.join(nav), '\n\n'.join(parts), old)
open(os.path.join(HERE, '..', 'readability_by_area.html'), 'w').write(page)
print(len(page), page.count('<tr>'), [k for k, fn, t, s, h in LANES if not table_after(os.path.join(HERE, fn), h)])
