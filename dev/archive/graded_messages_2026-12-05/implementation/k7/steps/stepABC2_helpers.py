"""K7 part ABC, step 2: the four shared test helpers hostile by default (K7_DESIGN_NOTE.md §2 B; prose §3.3).

- ``tests/_fits.py``: ``uniform(..., junk=True)`` puts ``inf``/``nan`` in the edge padding of the packed batch's
  members that have an edge (probe: the sample, ``y``, the full weight; apply: the sample) and finite junk in the
  start's supercores; ``frontend_batch(..., junk=True)`` ``inf``/``nan`` in the packed members' padding. The module
  docstring's ``uniform`` item and ``frontend_batch``'s docstring say so.
- ``tests/_derivative_data.py``: ``_packed(..., junk=True)``, ``inf``/``nan`` in the padding of what it packs; its
  docstring and the module docstring's paragraph on packing say so.
- ``tests/test_sampling_uniform.py``: ``UniformCase``'s default ``junk`` ``'finite'`` -> ``'hostile'``;
  ``TestKpAtTTSlack``'s two negative controls build their own case with ``junk='finite'`` (review r2 m8), the class's
  ``setUp`` staying at the default; the class docstring's "(the case's default)" corrected.

The junk comes from ``tests/_hostile.py`` (step 1). Draft: ``k7/helpers_hostile.py`` (without its measuring log).

    python3 -B stepABC2_helpers.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ------------------------------------------------------------------ tests/_fits.py
P = 'tests/_fits.py'
t = F[P]
t = sub(t, '''- :func:`uniform` -- the same fit on the uniform layout: the geometry ``from_point`` of the packed start, the batch
  ``pack_batch``-ed when its sample is ragged (an entries index given as one array is the packed form already), and
  the start's bare supercore pair.
''', '''- :func:`uniform` -- the same fit on the uniform layout: the geometry ``from_point`` of the packed start, the batch
  ``pack_batch``-ed when its sample is ragged (an entries index given as one array is the packed form already), and
  the start's bare supercore pair; ``junk`` (the default): junk in the padding of what it packs, ``inf``/``nan`` in
  the packed members' edge and finite junk in the start's supercores (``tests/_hostile.py``); ``False`` for a test
  whose subject is the zeros.
''', 'the module docstring')
t = sub(t, '''from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch
''', '''from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch

import _hostile
''', 'the import')
t = sub(t, '''        sharing=None,
) -> typ.Tuple[Fit, typ.Tuple]:                      # (the uniform fit, the start's bare supercore pair)
''', '''        sharing=None,
        junk=True,                                   # junk in the padding of the packed batch and of the start
) -> typ.Tuple[Fit, typ.Tuple]:                      # (the uniform fit, the start's bare supercore pair)
''', 'uniform: the signature')
t = sub(t, '''    if isinstance(batch.sample, (tuple, list)):                  # one array (an entries index) is packed already
        batch = uf.pack_batch(batch, ux.N)
    return Fit(geom, ragged.oracle, batch, ragged.regularizer), (ux.data[0], ux.data[1])
''', '''    if isinstance(batch.sample, (tuple, list)):                  # one array (an entries index) is packed already
        batch = uf.pack_batch(batch, ux.N)
        if junk:                                                 # inf/nan in the edge of the members with one
            edged = {'probe': ('sample', 'y', 'full_weight'), 'apply': ('sample',)}.get(batch.kind, ())
            batch = dataclasses.replace(batch, **{name: _hostile.packed(getattr(batch, name), ux.shape)
                                                  for name in edged if getattr(batch, name) is not None})
    start = (ux.data[0], ux.data[1])
    if junk:                                                     # finite junk in the start's padding
        start = _hostile.point_pair(ux.data[0], ux.data[1], ux.shape, ux.data[3])
    return Fit(geom, ragged.oracle, batch, ragged.regularizer), start
''', 'uniform: the body')
t = sub(t, '''        x=None,                               # the point it goes to: a UniformTuckerTensorTrain -> packed to its N
):''', '''        x=None,                               # the point it goes to: a UniformTuckerTensorTrain -> packed to its N
        junk=True,                            # junk in the padding of the packed members
):''', 'frontend_batch: the signature')
t = sub(t, '''    uniform layer's index), so such a batch is handed over as it is. The backend calls of the harness keep the backend
    batch."""
''', '''    uniform layer's index), so such a batch is handed over as it is. The backend calls of the harness keep the backend
    batch. ``junk`` (the default): ``inf``/``nan`` in the padding of the members it packs (``tests/_hostile.py``);
    ``False`` for a test whose subject is the zeros."""
''', 'frontend_batch: the docstring')
t = sub(t, '''    if isinstance(x, ut3.UniformTuckerTensorTrain) and isinstance(batch.sample, (tuple, list)):
        return front.pack(N=x.N)
    return front
''', '''    if isinstance(x, ut3.UniformTuckerTensorTrain) and isinstance(batch.sample, (tuple, list)):
        packed = front.pack(N=x.N)
        if not junk:
            return packed
        return dataclasses.replace(packed, **{name: _hostile.packed_vectors(getattr(packed, name))
                                              for name in ('sample', 'y', 'full_weight')
                                              if isinstance(getattr(packed, name), ut3.PackedVectors)})
    return front
''', 'frontend_batch: the body')
F[P] = t

# ------------------------------------------------------------------ tests/_derivative_data.py
P = 'tests/_derivative_data.py'
t = F[P]
t = sub(t, '''object's ``N`` and a probe-type result is read back ragged; one packed array is passed on as given (the old form).
''', '''object's ``N``, with junk in its padding (``tests/_hostile.py``), and a probe-type result is read back ragged; one
packed array is passed on as given (the old form).
''', 'the module docstring')
t = sub(t, '''import t3toolbox.uniform_tucker_tensor_train as ut3
''', '''import t3toolbox.uniform_tucker_tensor_train as ut3

import _hostile
''', 'the import')
t = sub(t, '''def _packed(value, N, order=()):
    """A per-mode value for a uniform method: ragged, ``PackedVectors.pack(value, N=N, order=order)``; anything
    else (one packed array, the old form) as given."""
    if isinstance(value, (tuple, list)):
        return ut3.PackedVectors.pack(value, N=N, order=order)
    return value
''', '''def _packed(value, N, order=(), junk=True):
    """A per-mode value for a uniform method: ragged, ``PackedVectors.pack(value, N=N, order=order)``; anything
    else (one packed array, the old form) as given. ``junk`` (the default): ``inf``/``nan`` in the padding of what
    it packs (``tests/_hostile.py``); ``False`` for a test whose subject is the zeros."""
    if isinstance(value, (tuple, list)):
        packed = ut3.PackedVectors.pack(value, N=N, order=order)
        return _hostile.packed_vectors(packed) if junk else packed
    return value
''', '_packed')
F[P] = t

# ------------------------------------------------------------------ tests/test_sampling_uniform.py
P = 'tests/test_sampling_uniform.py'
t = F[P]
t = sub(t, "W=(3,), seed=0, junk='finite', junk_in=None):", "W=(3,), seed=0, junk='hostile', junk_in=None):",
        'UniformCase: the default')
t = sub(t, '''    masks the frame's padding of ``mu_dot`` is not zero; without the sample's mask on ``N``, that of ``Kp``. The
    controls keep finite junk (the case's default): with ``inf`` or ``nan`` there a missing entry selection would fail
    on the junk itself, not on the padding it leaves, so the controls would test nothing of the layering."""
''', '''    masks the frame's padding of ``mu_dot`` is not zero; without the sample's mask on ``N``, that of ``Kp``. The
    controls keep finite junk (each builds its own case with ``junk='finite'``; the check takes the hostile default):
    with ``inf`` or ``nan`` there a missing entry selection would fail on the junk itself, not on the padding it
    leaves, so the controls would test nothing of the layering."""
''', 'TestKpAtTTSlack: the docstring')
FINITE = '''        self.case = UniformCase(self.KIND, (2,), (), True, True, self.ORDER, self.F_IN, '_manifold', seed=16,
                                junk='finite')                      # a negative control: finite junk (K5 F8)
'''
t = sub(t, '''        and without the exit mask, the directions' values in the frame's padding reach the padding of ``mu_dot``."""
''', '''        and without the exit mask, the directions' values in the frame's padding reach the padding of ``mu_dot``."""
''' + FINITE, 'the first control')
t = sub(t, '''        padding reaches the padding of ``Kp``."""
''', '''        padding reaches the padding of ``Kp``."""
''' + FINITE, 'the second control')
F[P] = t
F.write()
