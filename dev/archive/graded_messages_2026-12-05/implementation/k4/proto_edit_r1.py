#!/usr/bin/env python3
"""K4 prototype, round 1 (after K4_DESIGN_REVIEW_r1.md F1): run after proto_edit.py on the same TREE.

    python3 proto_edit_r1.py TREE

The translation of the 2026.5.0 call form unpacks an old packed sample (one input-jet array; each array of (ww, pp)
for a derivative kind) with the point's shape, after comparing its width with the uniform point's N (another width
was refused in 2026.5.0, by the engine, and is refused here). The same in the old draw and the validation sample.
Also D14 (a user's batch type keeps its own check): proto_batch.py.txt already carries it.
"""
import os
import sys

ROOT = os.path.abspath(sys.argv[1])
p = os.path.join(ROOT, 't3toolbox/optimizers.py')
t = open(p).read()


def sub(text, old, new):
    assert text.count(old) == 1, old[:120]
    return text.replace(old, new)


HELPER = '''def _old_sample_ragged(kind, sample, shape, N, who):
    """The old form's sample, ragged: a packed input-jet array (probe, apply; each array of (ww, pp) for a derivative
    kind) unpacked with the point's shape, after its width is compared with the uniform point's N."""
    def one(a):
        if N is None or isinstance(a, (tuple, list)):
            return a
        if int(np.shape(a)[-1]) != N:
            raise ValueError("%s: the old call form's packed sample has the width %d, where the uniform point is "
                             'padded to N = %d' % (who, int(np.shape(a)[-1]), N))
        return list(ut3_operations.unpack_vectors(a, shape))
    kind = str(kind).lower()
    if kind in ('probe', 'apply'):
        return one(sample)
    if kind in ('probe_derivatives', 'apply_derivatives'):
        return (one(sample[0]), one(sample[1]))
    if kind == 'entries_derivatives':
        return (sample[0], one(sample[1]))
    return sample


def _old_fit(
'''
t = sub(t, 'def _old_fit(\n', HELPER)
t = sub(t, "        stack_shape:  typ.Tuple[int, ...] = (),   # the point's stack C (the old data are shared by it)\n"
           ") -> typ.Tuple[LeastSquaresOracle, LeastSquaresBatch]:",
        "        stack_shape:  typ.Tuple[int, ...] = (),   # the point's stack C (the old data are shared by it)\n"
        "        N:            typ.Optional[int] = None,  # a uniform point's padded width (an old packed sample's)\n"
        ") -> typ.Tuple[LeastSquaresOracle, LeastSquaresBatch]:")
t = sub(t, "    kind = str(kind).lower()\n    d = len(shape)\n",
        "    sample = _old_sample_ragged(kind, sample, shape, N, who)\n    kind = str(kind).lower()\n    d = len(shape)\n")
t = sub(t, "        _, b = _old_fit(kind, sample_b, data_b, shape, order, weight, who, stack_shape)\n",
        "        _, b = _old_fit(kind, sample_b, data_b, shape, order, weight, who, stack_shape, N)\n")
# _translate: N before the first _old_fit, passed to both
t = sub(t, "    oracle, batch = _old_fit(a['kind'], a['sample'], a['data'], shape, a['order'], a['weight'], name, stack)\n"
           "    N = x0.N if isinstance(x0, ut3.UniformTuckerTensorTrain) else None\n",
        "    N = x0.N if isinstance(x0, ut3.UniformTuckerTensorTrain) else None\n"
        "    oracle, batch = _old_fit(a['kind'], a['sample'], a['data'], shape, a['order'], a['weight'], name, stack, N)\n")
t = sub(t, "        _, val_batch = _old_fit(a['kind'], a['val_sample'], a['val_data'], shape, a['order'], None, name, stack)\n",
        "        _, val_batch = _old_fit(a['kind'], a['val_sample'], a['val_data'], shape, a['order'], None, name, stack, N)\n")
open(p, 'w').write(t)

# F6: the array is read by its structure (shape, ndim, dtype), so jax's abstract values pass (eval_shape, lowering)
p = os.path.join(ROOT, 't3toolbox/uniform_tucker_tensor_train.py')
t = open(p).read()
t = sub(t, "        if not common.is_ndarray(self.array):\n            form = packing._form(self.array)",
        "        if not all(hasattr(self.array, a) for a in ('shape', 'ndim', 'dtype')) or packing._form(self.array) == 'ragged':\n            form = packing._form(self.array)")
open(p, 'w').write(t)
print('proto_edit_r1: done')
