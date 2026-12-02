#!/usr/bin/env python3
"""K3 part A, note §3.12 (revision 2): the rows decision 100 corrects and adds, run on a tree (`git archive v2026.5.0
t3toolbox`, the tree before K3, or a part-A tree). Complements released_rows.py (whose old-form rows never ran).

    PYTHONPATH=TREE python -B released_rows_A.py

One line per call: ACCEPT with what it computed (an entry's value, or the norm of the fitted tensor to 12 digits), or the
exception type and the head of its message.
"""
import numpy as np
import t3toolbox as t3
from t3toolbox.optimizers import gradient_descent

np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
T = x.to_dense()
ux = t3.UniformTuckerTensorTrain.from_t3(x)
rows = np.array([[1, 3, 0], [0, 4, 2], [5, 2, 1]])                # (d,)+W, W = (3,)
pp = [np.random.randn(3, n) for n in x.shape]
y_der = np.random.randn(2, 3)                                     # entries_derivatives, order 1: (order+1,)+W


def run(label, f):
    try:
        out = f()
        print('%-62s ACCEPT %s' % (label, out))
    except Exception as e:                          # noqa: BLE001
        print('%-62s %s: %s' % (label, type(e).__name__, str(e).splitlines()[0][:90] if str(e) else ''))


def last_f(result):
    return '|x| = %.12e' % float(np.linalg.norm(np.asarray(result[0].to_dense())))      # the fitted tensor's norm


run('x.entries((True, 0, 1))', lambda: '%.12e (T[1, 0, 1] = %.12e)' % (float(x.entries((True, 0, 1))), T[1, 0, 1]))
run('x.entries((np.True_, 0, 1))', lambda: '%.12e' % float(x.entries((np.True_, 0, 1))))
for x0, geom in ((x, t3.MANIFOLD), (ux, t3.UNIFORM_MANIFOLD)):
    for label, s in (('array (d,)+W', rows), ('nested list', rows.tolist()), ('tuple of arrays', tuple(rows)),
                     ('array (d,), W=()', rows[:, 0]), ('list of d ints', rows[:, 0].tolist())):
        y = T[tuple(np.asarray(s))] + 0.1
        run('old form %s, entries, %s' % (type(x0).__name__[:7], label),
            lambda s=s, y=y: last_f(gradient_descent(geom, 'entries', s, y, x0, n_iter=2)))
    for label, s in (('array (d,)+W', rows), ('nested list', rows.tolist()), ('tuple of arrays', tuple(rows))):
        run('old form %s, entries_derivatives, %s' % (type(x0).__name__[:7], label),
            lambda s=s: last_f(gradient_descent(geom, 'entries_derivatives', (s, pp), y_der, x0, order=1, n_iter=2)))
