#!/usr/bin/env python3
"""K2, second reviewer: what the five functions annotated `RaggedOrPacked` do with a tuple, a list, an array, mixed
forms (and jax, and the empty sides), and the TypeVar itself (defined; its constraints; the `typing` view of the five
signatures).

    PYTHONPATH=<tree> python -B r2_raggedorpacked.py

Prints one line per call: the container returned (or the exception and its message). Judged by reading; exit 1 only
if `common.RaggedOrPacked` is missing or a sequence branch returns anything but a tuple.
"""
import inspect
import sys
import typing as typ

import numpy as np

import t3toolbox.backend.common as common
import t3toolbox.backend.jets as jets

bad = []


def show(label, fn, want=None):
    try:
        out = fn()
        kind = type(out).__name__
        print('%-58s -> %s%s' % (label, kind, (' len %d' % len(out)) if isinstance(out, (tuple, list)) else
                                 ' shape %s' % (np.shape(out),)))
        if want is not None and kind != want:
            bad.append('%s: %s, expected %s' % (label, kind, want))
    except Exception as e:                          # noqa: BLE001
        print('%-58s -> %s: %s' % (label, type(e).__name__, str(e)[:120]))
        if want is not None and want != type(e).__name__:
            bad.append('%s: %s, expected %s' % (label, type(e).__name__, want))


RoP = getattr(common, 'RaggedOrPacked', None)
if RoP is None:
    print('common.RaggedOrPacked: MISSING')
    bad.append('missing')
else:
    print('RaggedOrPacked:', RoP, 'constraints', RoP.__constraints__, 'in __all__:', 'RaggedOrPacked' in common.__all__)
    print('docstring attribute (runtime):', repr(getattr(RoP, '__doc__', None))[:80])

a, b = np.ones((2, 3)), np.zeros((1, 3))
t, l = (np.ones(3), np.ones(4)), [np.ones(5)]
show('xcat(tuple, list)', lambda: common.xcat(t, l), 'tuple')
show('xcat(list, list)', lambda: common.xcat(list(t), l), 'tuple')
show('xcat([], list)  (was: the list as given)', lambda: common.xcat([], l), 'tuple')
show('xcat(list, [])  (was: the list as given)', lambda: common.xcat(l, []), 'tuple')
show('xcat((), ())', lambda: common.xcat((), ()), 'tuple')
show('xcat(array, array)', lambda: common.xcat(a, b), 'ndarray')
show('xcat(array, tuple)', lambda: common.xcat(a, t), 'TypeError')
show('xcat(tuple, array)', lambda: common.xcat(t, a), 'TypeError')
show('xcat(range, list)  (a Sequence, not a tuple or a list)', lambda: common.xcat(range(2), l))
show('xappend(list, x)', lambda: common.xappend(list(t), np.ones(2)), 'tuple')
show('xappend([], x)', lambda: common.xappend([], np.ones(2)), 'tuple')
show('xappend(array, slice)', lambda: common.xappend(a, np.ones(3)), 'ndarray')
show('xappend(array, list)', lambda: common.xappend(a, [1, 2, 3]), 'TypeError')
show('xprepend(x, list)', lambda: common.xprepend(np.ones(2), list(t)), 'tuple')
show('xprepend(slice, array)', lambda: common.xprepend(np.ones(3), a), 'ndarray')
try:
    import jax.numpy as jnp
    show('xcat(jax array, numpy array)', lambda: common.xcat(jnp.ones((2, 3)), b))
except ImportError:
    pass

ww = [np.random.randn(7, n) for n in (4, 5, 6)]
pp = [np.random.randn(7, n) for n in (4, 5, 6)]
P, Q = np.stack([np.pad(w, ((0, 0), (0, 6 - w.shape[-1]))) for w in ww]), np.zeros((3, 7, 6))
show('affine_jet(list)  (was: the list itself)', lambda: jets.affine_jet(ww), 'tuple')
show('affine_jet(tuple)', lambda: jets.affine_jet(tuple(ww)), 'tuple')
show('affine_jet(array)', lambda: jets.affine_jet(P), 'ndarray')
print('   affine_jet(array) is the array itself:', jets.affine_jet(P) is P)
print('   affine_jet(list) members are the inputs:', all(a is b for a, b in zip(jets.affine_jet(ww), ww)))
show('affine_jet(list, list)', lambda: jets.affine_jet(ww, pp), 'tuple')
show('affine_jet(array, array)', lambda: jets.affine_jet(P, Q), 'ndarray')
show('affine_jet(list, array)', lambda: jets.affine_jet(ww, Q), 'TypeError')
show('affine_jet(array, list)', lambda: jets.affine_jet(P, pp), 'TypeError')
show('affine_jet(list, list of d-1)', lambda: jets.affine_jet(ww, pp[:2]), 'ValueError')
show('affine_jet(array, array of another shape)', lambda: jets.affine_jet(P, Q[:, :2]), 'ValueError')
show('affine_jet(list, list with a list member)  (R2-2)', lambda: jets.affine_jet(ww, [p.tolist() for p in pp]))

r = [np.random.randn(2, 7, n) for n in (4, 5, 6)]
Pr = np.stack([np.pad(v, ((0, 0), (0, 0), (0, 6 - v.shape[-1]))) for v in r])
fw = [np.ones((2, 1, n)) for n in (4, 5, 6)]
show('probe_data_metric(list r, None)', lambda: jets.probe_data_metric((1,), r, None, None, None), 'tuple')
show('probe_data_metric(list r, list fw)', lambda: jets.probe_data_metric((1,), r, None, fw, None), 'tuple')
show('probe_data_metric(array r, None)', lambda: jets.probe_data_metric((1,), Pr, None, None, None), 'ndarray')
show('probe_data_metric(array r, list fw)', lambda: jets.probe_data_metric((1,), Pr, None, fw, None), 'TypeError')
show('probe_data_metric(list r, array fw)', lambda: jets.probe_data_metric((1,), r, None, np.ones((3, 2, 1, 6)),
                                                                           None), 'TypeError')

for fn in (common.xcat, common.xappend, common.xprepend, jets.affine_jet, jets.probe_data_metric):
    try:
        hints = typ.get_type_hints(fn)
        print('%-18s hints: %s' % (fn.__name__, {k: getattr(v, '__name__', str(v))[:40] for k, v in hints.items()}))
    except Exception as e:                          # noqa: BLE001
        print('%-18s get_type_hints: %s: %s' % (fn.__name__, type(e).__name__, e))
    print('%-18s signature: %s' % ('', str(inspect.signature(fn))[:150]))
print('RESULT:', 'PASS' if not bad else 'FAIL: ' + '; '.join(bad))
sys.exit(1 if bad else 0)
