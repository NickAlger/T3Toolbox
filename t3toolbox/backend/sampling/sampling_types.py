# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The type patterns of the sampling layer: the input jets, an index, the value ``z`` of each kind, the data
``y``, the weights, and the boundary arguments of the sampling functions.

Each is a :py:class:`~t3toolbox.backend.base.type_patterns.TypePattern`, stated once here under a name, for use
in :py:func:`~t3toolbox.backend.base.type_patterns.match_types` calls (the language: :doc:`/type_patterns`).

The letters: ``W`` the stack of samples and ``C`` the stack of base points; ``F``, the jet axes of a value, is
``tuple(n + 1 for n in order)`` and is passed as ``given``; ``F_in[i]`` are the jet axes of the input jets of mode
``i``, as many axes as ``F``, of sizes of their own (a slot beyond ``F`` is not read, a missing one is zero); ``N`` the
mode sizes; ``r[0]`` and ``r[d]`` the boundary legs, axes of a value where the end is open (:doc:`/boundary_legs`).

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.base.type_patterns import match_types
    >>> from t3toolbox.backend.algebra.algebra_types import T3
    >>> from t3toolbox.backend.sampling.sampling_types import INPUT_JETS, PROBE_VALUE
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (2, 2, 6, 1))
    >>> ww = [np.random.randn(7, N) for N in x.shape]                           # 7 samples, no jets
    >>> z = x.probe(ww, left_boundary=None)                                     # the left leg open: an axis of z
    >>> s = match_types('my_function', x=(x.data, T3), ww=(ww, INPUT_JETS), z=(z, PROBE_VALUE),
    ...                 left_boundary=(None, "'ones' | None"), right_boundary=('ones', "'ones' | None"),
    ...                 given={'F': ()})
    >>> print(s['W'], s['C'], s['left_open'], z[1].shape)
    (7,) () True (7, 2, 11)

For a tangent, whose legs are its frame's ``rL[0]`` and ``rR[d]``, rename:
``SAMPLING_LEFT_BOUNDARY.renamed(r='rL')``.
"""
from t3toolbox.backend.base.type_patterns import type_pattern

__all__ = [
    'INPUT_JETS',
    'INDEX',
    #
    'PROBE_VALUE',
    'APPLY_VALUE',
    'ENTRIES_VALUE',
    #
    'PROBE_DATA',
    'APPLY_DATA',
    'ENTRIES_DATA',
    #
    'PROBE_BLOCK_WEIGHT',
    'APPLY_BLOCK_WEIGHT',
    'PROBE_FULL_WEIGHT',
    'APPLY_FULL_WEIGHT',
    'ENTRIES_FULL_WEIGHT',
    #
    'SAMPLING_LEFT_BOUNDARY',
    'SAMPLING_RIGHT_BOUNDARY',
]


###############################################################################
# The sample: what a T3 is contracted with.
###############################################################################

# The input jets ww of probe and apply: per mode, a jet of vectors on its own box F_in[i]. A jet axis shorter
# than the box F of the value is zero beyond it.
INPUT_JETS = type_pattern('input jets: P⊗V_i, ragged or uniform, len=d, elm_shape=F_in[i]+W+(N[i],)')

# The index of entries: per mode, an integer per sample.
INDEX = type_pattern('index^d, int, ragged or uniform, len=d, elm_shape=W')


###############################################################################
# The value z of a T3, by kind. A leg is an axis where its end is open.
###############################################################################

PROBE_VALUE = type_pattern('z: P⊗V_i*, ragged or uniform, len=d, elm_shape=F+W+C+[(r[0],)]+(N[i],)+[(r[d],)]')
APPLY_VALUE = type_pattern('z: P, shape=F+W+C+[(r[0],)]+[(r[d],)]')
ENTRIES_VALUE = type_pattern('z: ℝ, shape=W+C+[(r[0],)]+[(r[d],)]')


###############################################################################
# The data y of a fit, of the type of z of a closed chain: each C axis C's size or 1 (data shared by a stack).
###############################################################################

PROBE_DATA = type_pattern('y: Y*, ragged or uniform, len=d, elm_shape=F+W+~C+(N[i],)')
APPLY_DATA = type_pattern('y: Y*, shape=F+W+~C')
ENTRIES_DATA = type_pattern('y: Y*, shape=W+~C')


###############################################################################
# The weights of a fit. A block weight is a number per mode and jet slot (probe) or per jet slot (apply); the
# entries kind's is one number. A full weight has the shape of z, each W and C axis its size or 1.
###############################################################################

PROBE_BLOCK_WEIGHT = type_pattern('shape=(d,)+F')
APPLY_BLOCK_WEIGHT = type_pattern('shape=F')

PROBE_FULL_WEIGHT = type_pattern('ragged or uniform, len=d, elm_shape=F+~W+~C+(N[i],)')
APPLY_FULL_WEIGHT = type_pattern('shape=F+~W+~C')
ENTRIES_FULL_WEIGHT = type_pattern('shape=~W+~C')


###############################################################################
# The boundary arguments of the sampling functions: closed with ones, open, or a closing vector, one for all,
# one per stack element, or one per sample (docs/boundary_legs.md, "Sampling").
###############################################################################

SAMPLING_LEFT_BOUNDARY = type_pattern("'ones' | None | (r[0],) | C+(r[0],) | W+C+(r[0],)")
SAMPLING_RIGHT_BOUNDARY = type_pattern("'ones' | None | (r[d],) | C+(r[d],) | W+C+(r[d],)")
