"""K4 part R, step R1: the translation of the 2026.5.0 call form (note §3.10, §3.12; prose §0 T1, T2, §4.4).

The translation builds the frontend batch (``t3toolbox.fitting.LeastSquaresBatch``) and, for a uniform ``x0``, packs it
at ``x0.N`` (the batch, the validation batch, each batch an old draw returns). An old packed sample (one input-jet
array; either array of ``(ww, pp)``) is unpacked with the point's shape first, its width compared with ``x0.N`` (T1); on
a ragged start it is refused in the old form's words (T2). ``_old_sample_ragged``'s docstring is
``k4/proto_edit_r1.py``'s (prose §4.4), its body that prototype's with ``proto_edit_r4.py``'s T2. Applied before the
refusals (R2, R3), which the translation must not meet: on part A's ``prepare_batch`` a packed frontend batch on a
uniform point, and a ragged one on a ragged point, are the final paths.

    python3 -B stepR1.py TREE
"""
import sys

from _edit import Files, block, sub

F = Files(sys.argv[1])
O = 't3toolbox/optimizers.py'
t = F[O]
assert '_old_sample_ragged' not in t, 'built already'

t = sub(t, 'from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch\n',
        'from t3toolbox.backend.fitting import LeastSquaresOracle\n'
        'from t3toolbox.fitting import LeastSquaresBatch\n', 'the import: the frontend batch')

HELPER = '''def _old_sample_ragged(
        kind:    str,                       # the old kind name ('probe', 'apply_derivatives', ...), case-insensitive
        sample:  typ.Any,                   # ww / index, or (ww, pp) / (index, pp): an input-jet array may be
                                            #   packed, (d,)+F_in+W+(N,)
        shape:   typ.Tuple[int, ...],       # the point's mode sizes
        N:       typ.Optional[int],         # a uniform point's padded width; None: a ragged point
        who:     str,                       # the optimizer, for the messages
) -> typ.Any:                               # the sample, each packed input-jet array as its d modes
    """The old form's sample, ragged: a packed input-jet array (probe, apply; each array of (ww, pp) for a derivative
    kind) unpacked with the point's shape, after its width is compared with the uniform point's N."""
    def one(a):
        if isinstance(a, (tuple, list)):
            return a
        if N is None:
            raise TypeError('%s: the old call form takes a ragged sample on a TuckerTensorTrain, a tuple or a list of '
                            'd arrays; got one array (packed)' % who)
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
t = sub(t, '\n\ndef _old_fit(\n', '\n\n' + HELPER, '_old_sample_ragged, before _old_fit')
t = sub(t, """        stack_shape:  typ.Tuple[int, ...] = (),   # the point's stack C (the old data are shared by it)
) -> typ.Tuple[LeastSquaresOracle, LeastSquaresBatch]:""",
        """        stack_shape:  typ.Tuple[int, ...] = (),   # the point's stack C (the old data are shared by it)
        N:            typ.Optional[int] = None,  # a uniform point's padded width (an old packed sample's)
) -> typ.Tuple[LeastSquaresOracle, LeastSquaresBatch]:""", "_old_fit's N")
old, new = block(O, 'PAIR', 8)
assert 'is first unpacked to its modes.' in old and '_old_sample_ragged' in new, old[:80]
t = sub(t, old, new, "_old_fit's docstring (§4.4)")
t = sub(t, "    kind = str(kind).lower()\n    d = len(shape)\n",
        "    sample = _old_sample_ragged(kind, sample, shape, N, who)\n    kind = str(kind).lower()\n    d = len(shape)\n",
        "_old_fit reads the sample ragged first")

t = sub(t, '''def _old_draw(draw, kind, shape, order, weight, scale, who, stack_shape=()):
    """An old custom draw ``draw(rng) -> (sample_B, data_B)`` as a new one returning a batch: the full per-draw
    conversion (the jets, the data and the block weight), with ``minibatch_scale = n / min(batch, n)``, the
    2026.5.0 nominal factor."""
    def new_draw(rng):
        sample_b, data_b = draw(rng)
        _, b = _old_fit(kind, sample_b, data_b, shape, order, weight, who, stack_shape)
        return dc.replace(b, minibatch_scale=scale)
    return new_draw''', '''def _old_draw(draw, kind, shape, order, weight, scale, who, stack_shape=(), N=None):
    """An old custom draw ``draw(rng) -> (sample_B, data_B)`` as a new one returning a batch: the full per-draw
    conversion (the jets, the data and the block weight), with ``minibatch_scale = n / min(batch, n)``, the
    2026.5.0 nominal factor; for a uniform point (``N`` its padded width) each batch packed to ``N``."""
    def new_draw(rng):
        sample_b, data_b = draw(rng)
        _, b = _old_fit(kind, sample_b, data_b, shape, order, weight, who, stack_shape, N)
        b = dc.replace(b, minibatch_scale=scale)
        return b if N is None else b.pack(N=N)
    return new_draw''', '_old_draw packs for a uniform point')

t = sub(t, """    stack = tuple(x0.stack_shape)
    oracle, batch = _old_fit(a['kind'], a['sample'], a['data'], shape, a['order'], a['weight'], name, stack)
""", """    stack = tuple(x0.stack_shape)
    N = x0.N if isinstance(x0, ut3.UniformTuckerTensorTrain) else None   # a uniform start: the batches packed to its N
    oracle, batch = _old_fit(a['kind'], a['sample'], a['data'], shape, a['order'], a['weight'], name, stack, N)
    if N is not None:
        batch = batch.pack(N=N)
""", "_translate packs the batch at x0.N")
t = sub(t, """            draw = _old_draw(draw, a['kind'], shape, a['order'], a['weight'], n / min(int(a['batch']), n), name,
                             stack)
""", """            draw = _old_draw(draw, a['kind'], shape, a['order'], a['weight'], n / min(int(a['batch']), n), name,
                             stack, N)
""", "the old draw gets N")
t = sub(t, """        _, val_batch = _old_fit(a['kind'], a['val_sample'], a['val_data'], shape, a['order'], None, name, stack)
""", """        _, val_batch = _old_fit(a['kind'], a['val_sample'], a['val_data'], shape, a['order'], None, name, stack, N)
        if N is not None:
            val_batch = val_batch.pack(N=N)
""", 'the validation batch packed likewise')
F[O] = t
F.write()
