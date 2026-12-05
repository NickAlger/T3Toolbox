#!/usr/bin/env python3
"""K4, third reviewer: part A's texts against k4/prose_edits.md, and part A's interim sentences (prose §4 preamble).

    python3 r3_texts.py BASE BUILD [-v]

1. BLOCKS. Every fenced block of prose §2, §3, §4 and §5 (```python and ```text), split at its elision lines ('...')
   into fragments; a PAIR block into OLD and NEW at '=== NEW'. Each is looked up word for word (whitespace collapsed)
   in BUILD's t3toolbox/, docs/, examples/. The verdict (FOUND / PARTIAL / ABSENT) is printed beside part A's
   expectation, by section: §2, §3, §4.5, §4.6, §4.7 and §4.3's import PAIR are part A's (NEW FOUND, OLD ABSENT);
   §4.1 to §4.4 otherwise, §4.8 and §5 are part R's (NEW ABSENT, OLD FOUND). `MISMATCH` marks a block against its
   expectation (read it: a re-wrap or a deliberate shortening shows here too; -v prints the missing fragments).
   §3's `prepare_batch` docstring describes part R's refusals: part A's interim text is expected instead (ABSENT).
2. INTERIM. Each uniform method that accepts a PackedVectors in part A must keep BASE's docstring and gain exactly one
   sentence of its kind (the prose's preamble; the builder's note §1.3 for the variants): the docstring of BUILD with
   that sentence removed equals BASE's, whitespace collapsed. The entries methods, LocalModel, the translation and
   `_check_sample` / `_as_index` / `_is_packed` keep BASE's docstrings exactly.
3. READ. Sentences of the end-state texts that part A's tree may make false, printed with their file for a reading
   (part A keeps the backend batch and a ragged batch running at the frontend's entries).
"""
import ast
import os
import re
import sys

BASE, BUILD = sys.argv[1], sys.argv[2]
VERBOSE = '-v' in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
PROSE = open(os.path.join(HERE, '..', 'prose_edits.md'), encoding='utf-8').read()
norm = lambda s: re.sub(r'\s+', ' ', s).strip()


def corpus(tree):
    out = []
    for sub in ('t3toolbox', 'docs', 'examples'):
        for dp, _, fs in os.walk(os.path.join(tree, sub)):
            if '/_build' in dp:
                continue
            for f in fs:
                if f.endswith(('.py', '.md', '.rst')):
                    out.append(norm(open(os.path.join(dp, f), encoding='utf-8', errors='replace').read()))
    return '\n'.join(out)


CORPUS = corpus(BUILD)
PART_A = ('## 2.', '## 3.', '### 4.5', '### 4.6', '### 4.7')


def verdict(block):
    frags = [norm(f) for f in re.split(r'^\s*\.\.\.\s*$', block, flags=re.M) if norm(f)]
    found = [f in CORPUS for f in frags]
    v = 'FOUND' if all(found) else ('PARTIAL' if any(found) else 'ABSENT')
    return v, [f for f, ok in zip(frags, found) if not ok]


print('== 1. BLOCKS (prose §2 to §5)')
heading, mism = '', 0
start = PROSE.index('## 2. `PackedVectors`')
stop = PROSE.index('\n## 6.', start) if '\n## 6.' in PROSE[start:] else len(PROSE)
for m in re.finditer(r'^(#+ [^\n]*)$|^```(?:python|text)\n(.*?)^```', PROSE[start:stop], re.S | re.M):
    if m.group(1):
        heading = m.group(1)
        continue
    block = m.group(2)
    line = PROSE[:start + m.start()].count('\n') + 1
    part_a = heading.startswith(PART_A)
    pieces = [('BLOCK', block)]
    if '=== NEW' in block:
        old, new = block.split('=== NEW\n', 1)
        import_pair = heading.startswith('### 4.3') and 'import LeastSquaresOracle' in old
        part_a = part_a or import_pair
        pieces = [('OLD', old), ('NEW', new)]
    for kind, text in pieces:
        v, missing = verdict(text)
        want_found = part_a if kind != 'OLD' else (not part_a or norm(text) in norm(new))
        note = ''
        if heading.startswith('## 2.') and 'Whether what the two objects REPRESENT' in text:
            want_found, note = False, '(superseded by §4.7)'
        if kind == 'OLD' and 'docs/uniform_equivalence_contract.m' in text:
            note = '(part A adds §2\'s sentence to this module docstring: part R needs a PAIR from part A\'s text)'
        if heading.startswith('## 2.') and text.startswith('@dataclass'):
            note = '(the class doctest\'s line over 120 shortened by the build: read)'
        if heading.startswith('## 3.') and 'def prepare_batch' not in text and "frontend's handling of a batch" in text:
            want_found = False                                # §3's prepare_batch text is part R's
        ok = (v == 'FOUND') == want_found
        mism += not ok
        print('%-8s %-7s %-4s prose:%-5d %-34s %s %s' % ('' if ok else 'MISMATCH', v, kind, line, heading[:34],
                                                       norm(text)[:58], note))
        if VERBOSE and not ok:
            for f in missing[:4]:
                print('             missing: %s' % f[:160])
print('blocks against part A\'s expectation: %d MISMATCH' % mism)


def docstrings(tree, rel):
    src = open(os.path.join(tree, 't3toolbox', rel), encoding='utf-8').read()
    out = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out['%s.%s' % (node.name, sub.name)] = ast.get_docstring(sub, clean=False) or ''
        elif isinstance(node, ast.FunctionDef) and node.col_offset == 0:
            out[node.name] = ast.get_docstring(node, clean=False) or ''
    return out


S_APPLY = (r"``ww`` may also be a :py:class:`[~.\w]*PackedVectors` of (this tensor's|this tangent's|the frame's) "
           r"mode sizes and ``N`` \(its mode sizes and width are then checked\)\.")
S_PROBE = S_APPLY[:-2] + r"; the result is then a ``PackedVectors`` of the same mode sizes\."
S_TRANS = (r"``ww`` and ``c`` may also be :py:class:`[~.\w]*PackedVectors` of (this tensor's|the frame's) mode sizes "
           r"and ``N`` \(each then checked\)\.")
S_SCALE = (r"``scales`` may also be a :py:class:`[~.\w]*PackedVectors` of shape ``\(d, N\)`` with (this tensor's) mode "
           r"sizes and ``N`` \(then checked by its mode sizes; the ragged form by ``check_coordinate_scales`` as "
           r"before\)\.")
U, M = 'uniform_tucker_tensor_train.py', 'uniform_manifold.py'
T, MT = 'UniformTuckerTensorTrain.', 'UT3Tangent.'
INTERIM = [(U, T + n, S_APPLY, "this tensor's") for n in ('apply', 'apply_corewise_transpose', 'apply_corewise_tangent',
                                                         'apply_corewise_hessian')]
INTERIM += [(U, T + n, S_PROBE, "this tensor's") for n in ('probe', 'probe_corewise_tangent')]
INTERIM += [(U, T + n, S_TRANS, "this tensor's") for n in ('probe_corewise_transpose', 'probe_corewise_hessian')]
INTERIM += [(U, T + 'unscale_coordinates', S_SCALE, "this tensor's"),
            (M, MT + 'apply', S_APPLY, "this tangent's"), (M, MT + 'apply_transpose', S_APPLY, "the frame's"),
            (M, MT + 'probe', S_PROBE, "this tangent's"), (M, MT + 'probe_transpose', S_TRANS, "the frame's")]
SAME = [(U, T + n) for n in ('entries', 'entries_corewise_transpose', 'entries_corewise_tangent',
                             'entries_corewise_hessian')] + [(U, '_check_sample')]
SAME += [(M, MT + 'entries'), (M, MT + 'entries_transpose')]
SAME += [('tucker_tensor_train.py', '_as_index'), ('fitting.py', '_is_packed')]
SAME += [('fitting.py', 'LocalModel.' + n) for n in ('batch', 'residual', 'jacobian')]
SAME += [('optimizers.py', n) for n in ('_old_fit', '_old_draw', '_translate')]

print('\n== 2. INTERIM sentences (one per accepting method; the rest of the docstring BASE\'s)')
cache = {}
for rel, qual, pattern, noun in INTERIM:
    for tree in (BASE, BUILD):
        cache.setdefault((tree, rel), docstrings(tree, rel))
    b, n = cache[(BASE, rel)].get(qual), cache[(BUILD, rel)].get(qual)
    if n is None:
        print('MISSING  %s' % qual)
        continue
    hits = list(re.finditer(pattern, norm(n)))
    rest = norm(re.sub(pattern, ' ', norm(n))) if len(hits) == 1 else None
    nouns = [h.group(1) for h in hits]
    state = ('ok' if len(hits) == 1 and rest == norm(b) and nouns == [noun] else
             'NOUN' if len(hits) == 1 and rest == norm(b) else
             'EXTRA' if len(hits) == 1 else 'NO-SENTENCE' if not hits else 'TWICE')
    print('%-11s %-46s %s' % (state, qual, nouns))
    if VERBOSE and state == 'EXTRA':
        import difflib
        for d in difflib.ndiff(norm(b).split('. '), rest.split('. ')):
            if d[0] in '+-':
                print('      ' + d[:150])
print('\n== 2b. Docstrings part A must leave as BASE\'s')
for rel, qual in SAME:
    for tree in (BASE, BUILD):
        cache.setdefault((tree, rel), docstrings(tree, rel))
    b, n = cache[(BASE, rel)].get(qual), cache[(BUILD, rel)].get(qual)
    print('%-11s %s' % ('same' if b == n else 'CHANGED' if n is not None else 'GONE', qual))

print('\n== 3. READ: end-state sentences part A\'s tree may make false')
for rel, phrase in (('fitting.py', "and refuses the backend's"), ('fitting.py', 'a uniform point a packed batch'),
                    (U, 'This is the form every per-mode object takes on the uniform frontend'),
                    (U, 'Every uniform method compares'), ('backend/fitting.py', 'it hands this class its'),
                    ('__init__.py', 'the frontend ``LeastSquaresBatch``')):
    src = norm(open(os.path.join(BUILD, 't3toolbox', rel), encoding='utf-8').read())
    i = src.find(phrase)
    print('%-8s %-22s %s' % ('PRESENT' if i >= 0 else 'absent', rel, src[max(0, i - 60):i + 160] if i >= 0
                             else phrase))
