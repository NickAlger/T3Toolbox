#!/usr/bin/env python3
"""K3, second reviewer: what a user of 2026.5.0 meets, row by row of the design note's §3.12, on any tree
(`git archive v2026.5.0 t3toolbox`, the base 569baaa6, the build). One line per call: the outcome class (ACCEPT, or
the exception type and the head of its message) and, for an accepted call, a hash of the result's bytes, so that two
trees can be compared (`--diff A.txt B.txt`: the classes side by side, and the hashes where both accept).

    PYTHONPATH=<tree> python -B r2_released.py > OUT.txt
    python3 r2_released.py --diff A.txt B.txt

The old optimizer call form (2026.5.0's `newton_cg(geometry, 'entries', sample, data, x0, ...)`, which the
translation keeps until P17) is run with an entries sample given as one array, as a nested list and as a tuple, on a
ragged and a uniform x0, plain and `entries_derivatives`, with validation data: its losses are part of the hash.
"""
import hashlib
import sys

if len(sys.argv) > 1 and sys.argv[1] == '--diff':
    def read(p):
        out = {}
        for line in open(p):
            if '|' in line:
                k, v = line.rstrip('\n').split('|', 1)
                out[k.strip()] = v.strip()
        return out
    a, b = read(sys.argv[2]), read(sys.argv[3])
    for k in list(a) + [k for k in b if k not in a]:
        va, vb = a.get(k, 'absent'), b.get(k, 'absent')
        mark = '  ' if va == vb else '* '
        print('%s%-52s %-48s %s' % (mark, k, va[:48], vb[:70]))
    sys.exit(0)

import numpy as np                                                  # noqa: E402
import t3toolbox as t3                                              # noqa: E402
import t3toolbox.backend.entries as be                              # noqa: E402
import t3toolbox.backend.probing as bp                              # noqa: E402
import t3toolbox.backend.apply as ba                                # noqa: E402
import t3toolbox.manifold as t3m                                    # noqa: E402
import t3toolbox.frame_variations_format as bvf                     # noqa: E402


def digest(out):
    h = hashlib.sha1()

    def walk(v):
        if isinstance(v, (tuple, list)):
            for m in v:
                walk(m)
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                walk(v[k])
        elif hasattr(v, 'data') and not hasattr(v, 'dtype'):
            walk(v.data)
        else:
            try:
                a = np.asarray(v, dtype=float)
                h.update(str(a.shape).encode() + a.tobytes())
            except Exception:                                       # noqa: BLE001
                h.update(type(v).__name__.encode())
    walk(out)
    return h.hexdigest()[:12]


def run(label, f):
    try:
        out = f()
        print('%-52s | ACCEPT %s' % (label, digest(out)))
    except Exception as e:                                          # noqa: BLE001
        msg = str(e).splitlines()[0] if str(e) else ''
        print('%-52s | %s: %s' % (label, type(e).__name__, msg[:110]))


np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
T = x.to_dense()
ux = t3.UniformTuckerTensorTrain.from_t3(x)
rows = np.array([[1, 3, 0, 2], [0, 4, 4, 1], [5, 2, 3, 0]])        # (d,)+W, W = (4,)
frame, var = bvf.t3_orthogonal_representations(x)
v = t3m.T3Tangent(frame, var)
ww = [np.random.randn(7, n) for n in x.shape]
c4 = np.random.randn(4)

run('x.entries([1, 0, 5])', lambda: x.entries([1, 0, 5]))
run('x.entries((1, 0, 5))', lambda: x.entries((1, 0, 5)))
run('x.entries(np.array([1, 0, 5]))', lambda: x.entries(np.array([1, 0, 5])))
run('x.entries(rows) (d,)+W', lambda: x.entries(rows))
run('x.entries(tuple(rows))', lambda: x.entries(tuple(rows)))
run('x.entries(rows.tolist())', lambda: x.entries(rows.tolist()))
run('x.entries([array, array, array])', lambda: x.entries(list(rows)))
run('x.entries((True, 0, 1))', lambda: x.entries((True, 0, 1)))
run('x.entries(([0, 1], [1], [2, 3])) uneven', lambda: x.entries(([0, 1], [1], [2, 3])))
run('x.probe(packed ww)', lambda: x.probe(np.stack([np.pad(w, ((0, 0), (0, 6 - w.shape[-1]))) for w in ww])))
run('x.probe(ww)', lambda: x.probe(ww))
run('x.apply(ww)', lambda: x.apply(ww))
run('v.entries(rows)', lambda: v.entries(rows))
run('v.entries(tuple(rows))', lambda: v.entries(tuple(rows)))
for name in ('entries_corewise_transpose', 'entries_ambient_transpose'):
    meth = getattr(x, name, None)
    if meth is None:
        print('%-52s | absent' % ('x.' + name))
        continue
    if name == 'entries_ambient_transpose':
        run('x.%s(rows) [either argument order]' % name,
            lambda: meth(c4, rows, x.shape) if 'c' == list(__import__('inspect').signature(meth).parameters)[0]
            else meth(rows, x.shape, c4))
        run('x.%s(tuple(rows))' % name,
            lambda: meth(c4, tuple(rows), x.shape) if 'c' == list(__import__('inspect').signature(meth).parameters)[0]
            else meth(tuple(rows), x.shape, c4))
    else:
        first = list(__import__('inspect').signature(meth).parameters)[0]
        run('x.%s(rows)' % name, lambda: meth(c4, rows) if first == 'c' else meth(rows, c4))
        run('x.%s(tuple(rows))' % name, lambda: meth(c4, tuple(rows)) if first == 'c' else meth(tuple(rows), c4))
run('be.t3_entries(x.data, rows)', lambda: be.t3_entries(x.data, rows))
run('be.t3_entries(x.data, tuple(rows))', lambda: be.t3_entries(x.data, tuple(rows)))
run('be.t3_entries(ux.data, rows) [ragged face, uniform]', lambda: be.t3_entries(ux.data, rows))
run('bp.t3_probe(ux.data, ww) [ragged face, uniform]', lambda: bp.t3_probe(ux.data, ww))
run('ba.t3_apply(ux.data, ww) [ragged face, uniform]', lambda: ba.t3_apply(ux.data, ww))
run('be.dense_entries(T, rows)', lambda: be.dense_entries(T, rows))
run('be.dense_entries(T, tuple(rows))', lambda: be.dense_entries(T, tuple(rows)))
run('ux.entries(rows)', lambda: ux.entries(rows))
run('ux.entries(tuple(rows))', lambda: ux.entries(tuple(rows)))

y = T[tuple(rows)]
rng = np.random.default_rng(0)
pp = np.random.randn(3, 4, 1)                                       # unused shape guard
for xlabel, x0 in (('ragged', x), ('uniform', ux)):
    geometry = t3.MANIFOLD if xlabel == 'ragged' else t3.UNIFORM_MANIFOLD
    z0 = x0 * 0.0 if hasattr(x0, '__mul__') else x0
    for slabel, s in (('array', rows), ('nested list', rows.tolist()), ('tuple', tuple(rows))):
        run('old newton_cg entries %s x0, %s' % (xlabel, slabel),
            lambda: t3.newton_cg(geometry, 'entries', s, y, x0, max_newton=2, val_sample=s, val_data=y)[1]
            .get('history', None) and [h.get('loss', h.get('f')) for h in
                                        t3.newton_cg(geometry, 'entries', s, y, x0, max_newton=2)[1]['history']]
            or t3.newton_cg(geometry, 'entries', s, y, x0, max_newton=2)[0])
    pps = [np.random.default_rng(i).standard_normal((4, n)) for i, n in enumerate(x.shape)]
    yd = np.stack([y, np.random.default_rng(9).standard_normal(4)])  # order 1: (2,) + W
    for slabel, s in (('array', rows), ('tuple', tuple(rows))):
        run('old newton_cg entries_derivatives %s x0, %s' % (xlabel, slabel),
            lambda: t3.newton_cg(geometry, 'entries_derivatives', (s, pps), yd, x0, order=1, max_newton=2)[0])
