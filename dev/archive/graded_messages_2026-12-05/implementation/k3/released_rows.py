#!/usr/bin/env python3
"""K3, note §3.12: what each released call does, run on a tree (`git archive v2026.5.0 t3toolbox` or a later one).

    PYTHONPATH=TREE python -B released_rows.py
Prints one line per call: ACCEPT (and whether it equals the dense value) or the exception type and message head.
"""
import inspect
import numpy as np
import t3toolbox as t3
import t3toolbox.backend.entries as be
import t3toolbox.backend.probing as bp
import t3toolbox.manifold as t3m
import t3toolbox.frame_variations_format as bvf

np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
T = x.to_dense()
ux = t3.UniformTuckerTensorTrain.from_t3(x)
rows = np.array([[1, 3], [0, 4], [5, 2]])
frame, var = bvf.t3_orthogonal_representations(x)
v = t3m.T3Tangent(frame, var)
ww = [np.random.randn(7, n) for n in x.shape]
c = np.ones(2)
ccc = np.ones(1)


def run(label, f, want=None):
    try:
        out = f()
        ok = '' if want is None else (' equal' if np.allclose(np.asarray(out), want) else ' DIFFERS')
        print('%-58s ACCEPT%s' % (label, ok))
    except Exception as e:                      # noqa: BLE001
        print('%-58s %s: %s' % (label, type(e).__name__, str(e).splitlines()[0][:90] if str(e) else ''))


run('x.entries([1, 0, 5])', lambda: x.entries([1, 0, 5]), T[1, 0, 5])
run('x.entries((1, 0, 5))', lambda: x.entries((1, 0, 5)), T[1, 0, 5])
run('x.entries(np.array([1, 0, 5]))', lambda: x.entries(np.array([1, 0, 5])), T[1, 0, 5])
run('x.entries(rows) (d,)+W', lambda: x.entries(rows), T[tuple(rows)])
run('x.entries(tuple(rows))', lambda: x.entries(tuple(rows)), T[tuple(rows)])
run('x.entries([list, list, list])', lambda: x.entries(rows.tolist()), T[tuple(rows)])
run('x.probe(packed ww)', lambda: x.probe(np.stack([np.pad(w, ((0, 0), (0, 6 - w.shape[-1]))) for w in ww])))
run('v.entries(rows)', lambda: v.entries(rows))
run('v.entries(tuple(rows))', lambda: v.entries(tuple(rows)))
run('be.t3_entries(x.data, rows)', lambda: be.t3_entries(x.data, rows), T[tuple(rows)])
run('be.t3_entries(x.data, tuple(rows))', lambda: be.t3_entries(x.data, tuple(rows)), T[tuple(rows)])
run('be.t3_entries(ux.data, rows)', lambda: be.t3_entries(ux.data, rows))
run('bp.t3_probe(ux.data, ww)', lambda: bp.t3_probe(ux.data, ww))
for name in ('tv_entries', 'tv_entries_transpose', 't3_entries_corewise_tangent', 't3_entries_corewise_transpose',
             't3_entries_ambient_transpose'):
    f = getattr(be, name, None)
    print('%-58s %s' % ('signature ' + name, inspect.signature(f) if f else 'absent'))
try:
    import t3toolbox.optimizers as topt
    import t3toolbox.manifold as m
    for label, s in (('old form, entries, array index', rows), ('old form, entries, tuple index', tuple(rows))):
        run(label, lambda s=s: t3.mc_sgd(x, s, T[tuple(rows)], kind='entries', num_steps=1)
            if 'kind' in inspect.signature(t3.mc_sgd).parameters else topt.mc_sgd(x, s, T[tuple(rows)], 'entries'))
except Exception as e:                          # noqa: BLE001
    print('old form not run:', type(e).__name__, e)
