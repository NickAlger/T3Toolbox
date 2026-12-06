#!/usr/bin/env python3
"""K3, fourth reviewer: the docs as built. Sphinx -W does not see a wrong name in a See Also or a :py: role
(docs/conf.py has no nitpicky: an unresolved cross-reference renders as plain code, with no warning). This reads the
built HTML.

    python3 r4_docs.py HTML [--base BASE_HTML]

1. The 18 faces (t3_*/tv_* of probing, apply, entries but the ambient transposes and dense_*): each page's See Also
   holds a RESOLVED link (an <a> around the xref) whose title is the twin `t3toolbox.backend.ut3_sampling.u<face>`
   or `...utv_sampling.u<face>`, and the linked page exists.
2. Every autoapi page: the cross-references that did not resolve (an xref `<code>` not inside an `<a>`), by page.
   With --base, only the pages whose count grew (a new broken name) are listed.
3. The rendered signatures of the index arguments (the 20 of prose §3, by page): the signature line, tags stripped,
   printed for reading (does `Sequence[Union[NDArray, numbers.Integral, Sequence]]` render, and readably?).
4. The quickstart page (getting_started.html) and the two definitional pages: the index lines of prose §6.
Exit 1 if a face's twin link is missing or a new unresolved reference appears.
"""
import html
import os
import re
import sys

HTML = sys.argv[1]
BASE = sys.argv[sys.argv.index('--base') + 1] if '--base' in sys.argv else None
API = os.path.join('autoapi', 't3toolbox')
FACES = {
    'probing': ['t3_probe', 't3_probe_corewise_tangent', 't3_probe_corewise_transpose', 't3_probe_corewise_hessian',
                'tv_probe', 'tv_probe_transpose'],
    'apply': ['t3_apply', 't3_apply_corewise_tangent', 't3_apply_corewise_transpose', 't3_apply_corewise_hessian',
              'tv_apply', 'tv_apply_transpose'],
    'entries': ['t3_entries', 't3_entries_corewise_tangent', 't3_entries_corewise_transpose',
                't3_entries_corewise_hessian', 'tv_entries', 'tv_entries_transpose'],
}
INDEX_PAGES = ['backend/entries/%s' % n for n in ('t3_entries', 't3_entries_ambient_transpose', 'tv_entries',
                                                    'tv_entries_transpose', 't3_entries_corewise_tangent',
                                                    't3_entries_corewise_transpose', 't3_entries_corewise_hessian',
                                                    'dense_entries')] + [
    'backend/jets/index_to_one_hot', 'backend/packing/pack_index', 'backend/packing/check_index',
    'backend/packing/check_entries_data', 'backend/packing/check_entries_full_weight',
    'tucker_tensor_train/TuckerTensorTrain.entries', 'tucker_tensor_train/TuckerTensorTrain.entries_ambient_transpose',
    'tucker_tensor_train/TuckerTensorTrain.entries_corewise_transpose',
    'tucker_tensor_train/TuckerTensorTrain.entries_corewise_tangent',
    'tucker_tensor_train/TuckerTensorTrain.entries_corewise_hessian', 'manifold/T3Tangent.entries',
    'manifold/T3Tangent.entries_transpose', 'backend/sampling_variables/sampling_variables',
    'backend/fitting/LeastSquaresBatch']
XREF = re.compile(r'(<a [^>]*>)?\s*<code class="xref py[^"]*"[^>]*>(.*?)</code>', re.S)
FAIL = []


def page(root, rel):
    p = os.path.join(root, API, rel + '.html')
    return open(p, encoding='utf-8').read() if os.path.exists(p) else None


def text(s):
    return html.unescape(re.sub(r'<[^>]+>', '', s))


def unresolved(root):
    out = {}
    for dp, _, fs in os.walk(os.path.join(root, 'autoapi')):
        for f in fs:
            if f.endswith('.html'):
                s = open(os.path.join(dp, f), encoding='utf-8').read()
                bad = [text(m.group(2)) for m in XREF.finditer(s) if not m.group(1)]
                if bad:
                    out[os.path.relpath(os.path.join(dp, f), root)] = bad
    return out


print('== 1. the 18 faces name their twins, as links')
for mod, faces in FACES.items():
    for face in faces:
        s = page(HTML, 'backend/%s/%s' % (mod, face))
        twin_mod = 'utv_sampling' if face.startswith('tv_') else 'ut3_sampling'
        want = 't3toolbox.backend.%s.u%s' % (twin_mod, face)
        if s is None:
            FAIL.append(face)
            print('FAIL  %-32s no page' % face)
            continue
        sa = re.search(r'<div class="admonition seealso">(.*?)</div>', s, re.S)
        links = re.findall(r'<a class="reference internal" href="([^"]+)" title="([^"]+)"', sa.group(1)) if sa else []
        hit = [h for h, t in links if t == want]
        ok = bool(hit) and os.path.exists(os.path.normpath(os.path.join(HTML, API, 'backend', mod,
                                                                         hit[0].split('#')[0])))
        if not ok:
            FAIL.append(face)
        print('%-5s %-32s See Also: %s' % ('ok' if ok else 'FAIL', face,
                                          ', '.join(t.split('.')[-1] for _, t in links) if sa else 'NONE'))

print('\n== 2. unresolved cross-references')
now = unresolved(HTML)
before = unresolved(BASE) if BASE else {}
for p in sorted(now):
    if BASE and len(now[p]) <= len(before.get(p, [])):
        continue
    print('%s%s: %s' % ('NEW ' if BASE else '', p, sorted(set(now[p]))))
    if BASE:
        FAIL.append(p)
print('pages with an unresolved reference: %d%s' % (len(now), (' (base %d)' % len(before)) if BASE else ''))

print('\n== 3. the rendered signatures of the index arguments')
for rel in INDEX_PAGES:
    s = page(HTML, rel)
    if s is None:
        print('--', rel, ': no page')
        continue
    dt = re.search(r'<dt class="sig sig-object py"[^>]*>(.*?)</dt>', s, re.S)
    sig = re.sub(r'\s+', ' ', text(dt.group(1))).replace('¶', '').strip() if dt else '(no signature)'
    m = re.search(r'index[^,)]*', sig) or re.search(r'sample[^,)]*', sig)
    print('-- %s\n   %s' % (rel, (sig if len(sig) < 400 else sig[:400] + ' ...')))

print('\n== 4. the pages')
for rel, needles in (('getting_started.html', ['x.entries((3, 1, 2))']),
                     ('entries_apply_probe.html', ['index']), ('glossary.html', ['index'])):
    p = os.path.join(HTML, rel)
    if not os.path.exists(p):
        print('   %s: no page' % rel)
        continue
    t = text(open(p, encoding='utf-8').read())
    for n in needles:
        hits = [t[max(0, m.start() - 60):m.end() + 80].replace('\n', ' ') for m in re.finditer(re.escape(n), t)]
        print('   %s: %r %d hit(s)%s' % (rel, n, len(hits), ('; first: ' + hits[0]) if hits and n != 'index' else ''))
    for m in re.finditer(r'\(d,\) ?\+ ?W', t):
        print('   %s: "(d,)+W" at: ...%s...' % (rel, t[max(0, m.start() - 80):m.end() + 40].replace('\n', ' ')))
print('\nRESULT:', 'PASS' if not FAIL else 'FAIL %s' % FAIL)
sys.exit(1 if FAIL else 0)
