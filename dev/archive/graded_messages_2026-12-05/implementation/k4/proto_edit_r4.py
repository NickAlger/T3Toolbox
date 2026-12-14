#!/usr/bin/env python3
"""K4 prototype, round 4 (after K4_DESIGN_REVIEW_r2.md): run after proto_edit.py, _r1, _r2, _r3 on the same TREE.

    python3 proto_edit_r4.py TREE

- S1: the frontend batch's ``pack`` with ``N=None`` passes ``N = max`` of the ragged per-mode members' widths, so a probe
  batch of ``y`` or a full weight only (no sample) packs; P-1's B7n: ``pack`` / ``unpack`` on a batch with no per-mode
  member raise a ``ValueError``.
- S2: ``PackedVectors.allclose`` returns a 0-d boolean array computed with numpy or jax (inferred), traceable under
  ``jax.jit``, as ``UniformTuckerTensorTrain.allclose`` (``corewise_equal`` stays a Python bool, as the tensor's).
- M4: the old call form on a ragged start given a packed sample: T2, a ``TypeError`` in the translation's words.
"""
import os
import sys

ROOT = os.path.abspath(sys.argv[1])


def sub(text, old, new):
    assert text.count(old) == 1, old[:120]
    return text.replace(old, new)


# ---- S1, B7n: the frontend batch's pack / unpack
p = os.path.join(ROOT, 't3toolbox/fitting.py')
t = open(p).read()
t = sub(t, """    def pack(self, N=None) -> 'LeastSquaresBatch':
        if self._form() == 'packed':
            raise TypeError('t3toolbox.fitting.LeastSquaresBatch.pack: this batch is packed already')
        b = ufit.pack_batch(self.data, N)
        sizes = None
        for name in _PER_MODE_OF[self.kind]:
            value = getattr(self, name)
            if isinstance(value, (tuple, list)):
                sizes = tuple(int(np.shape(a)[-1]) for a in value)
                break
""", """    def pack(self, N=None) -> 'LeastSquaresBatch':
        if self._form() is None:
            raise ValueError('t3toolbox.fitting.LeastSquaresBatch.pack: this batch has no per-mode member (no sample): '
                             'there is nothing to pack')
        if self._form() == 'packed':
            raise TypeError('t3toolbox.fitting.LeastSquaresBatch.pack: this batch is packed already')
        sizes = None
        for name in _PER_MODE_OF[self.kind]:
            value = getattr(self, name)
            if isinstance(value, (tuple, list)):
                sizes = tuple(int(np.shape(a)[-1]) for a in value)
                break
        if N is None and sizes is not None:
            N = max(max(int(np.shape(a)[-1]) for a in getattr(self, name))
                    for name in _PER_MODE_OF[self.kind] if isinstance(getattr(self, name), (tuple, list)))
        b = ufit.pack_batch(self.data, N)
""")
t = sub(t, """        if self._form() != 'packed':
            raise TypeError('t3toolbox.fitting.LeastSquaresBatch.unpack: this batch is ragged already')""",
        """        if self._form() is None:
            raise ValueError('t3toolbox.fitting.LeastSquaresBatch.unpack: this batch has no per-mode member (no '
                             'sample): there is nothing to unpack')
        if self._form() != 'packed':
            raise TypeError('t3toolbox.fitting.LeastSquaresBatch.unpack: this batch is ragged already')""")
open(p, 'w').write(t)

# ---- S2: allclose as the tensor's: a 0-d boolean array, numpy or jax, traceable
p = os.path.join(ROOT, 't3toolbox/uniform_tucker_tensor_train.py')
t = open(p).read()
t = sub(t, """        a, b = self.unpack(), other.unpack()
        if rtol is None:
            rtol = safety.comparison_rtol(tuple(a) + tuple(b))
        atol = 0.0 if atol is None else atol
        diff = float(np.sqrt(sum(float(np.sum((np.asarray(x) - np.asarray(y)) ** 2)) for x, y in zip(a, b))))
        na = float(np.sqrt(sum(float(np.sum(np.asarray(x) ** 2)) for x in a)))
        nb = float(np.sqrt(sum(float(np.sum(np.asarray(y) ** 2)) for y in b)))
        return bool(diff <= atol + rtol * max(na, nb))""",
        """        a, b = self.unpack(), other.unpack()
        if rtol is None:
            rtol = safety.comparison_rtol(tuple(a) + tuple(b))
        atol = 0.0 if atol is None else atol
        xnp, _, _ = common.get_backend(False, common.tree_contains_jax((self.array, other.array)))
        diff = xnp.sqrt(sum(xnp.sum((x - y) ** 2) for x, y in zip(a, b)))
        na = xnp.sqrt(sum(xnp.sum(x ** 2) for x in a))
        nb = xnp.sqrt(sum(xnp.sum(y ** 2) for y in b))
        return diff <= atol + rtol * xnp.maximum(na, nb)""")
open(p, 'w').write(t)

# ---- M4: T2, the old form on a ragged start given a packed sample
p = os.path.join(ROOT, 't3toolbox/optimizers.py')
t = open(p).read()
t = sub(t, """    def one(a):
        if N is None or isinstance(a, (tuple, list)):
            return a
""", """    def one(a):
        if isinstance(a, (tuple, list)):
            return a
        if N is None:
            raise TypeError('%s: the old call form takes a ragged sample on a TuckerTensorTrain, a tuple or a list of d '
                            'arrays; got one array (packed)' % who)
""")
open(p, 'w').write(t)
print('proto_edit_r4: done')
