# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The type patterns of the algebra's objects: a T3, a chain, a frame, centers, coordinates, the
boundary arguments, and the uniform twins.

Each is a :py:class:`~t3toolbox.backend.base.type_patterns.TypePattern`, stated once here under a name, for use
in :py:func:`~t3toolbox.backend.base.type_patterns.match_types` calls (the language: :doc:`/type_patterns`). The
ragged patterns are the ``.data`` tuples of the frontend classes; print one to read it:

    >>> from t3toolbox.backend.algebra.algebra_types import T3, FRAME
    >>> print(T3.text)
    (tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])
    >>> print(FRAME.renamed(C='S').body.patterns[1].text)                # the up cores, with the stack renamed
    len=d, elm_shape=S+(rL[i], nU[i], rR[i+1])

The letters: ``C`` the stack of base points and ``K`` the stack of tangents at one base point; ``N`` the mode
sizes; ``n`` and ``r`` the Tucker and TT ranks of a T3; ``nD``, ``nU``, ``rL``, ``rR`` the down, up, left and
right ranks of a frame (:doc:`/glossary`).

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.base.type_patterns import match_types
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (1, 2, 6, 1), stack_shape=(7,))
    >>> s = match_types('my_function', x=(x.data, T3))
    >>> print(s['d'], s['C'], s['N'], s['n'], s['r'])
    3 (7,) (10, 11, 12) (3, 4, 5) (1, 2, 6, 1)

**A uniform object** has its ragged twin's pattern with the tag ``uniform``: each part is one array whose first
axis is the modes, and an axis written with a family is padded. A match returns the padded widths under
``pads``, the true mode sizes ``N`` from the object's ``shape`` tuple, and no true ranks (they are counts of mask
values, and may differ across the stack).

    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> from t3toolbox.backend.algebra.algebra_types import UNIFORM_T3
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    >>> s = match_types('my_function', ux=(ux.data, UNIFORM_T3))
    >>> print(s['d'], s['C'], s['N'], dict(s.pads['ux']), 'r' in s.sizes)
    3 (7,) (10, 11, 12) {'n': 5, 'N': 12, 'r': 6} False
"""
from t3toolbox.backend.base.type_patterns import type_pattern, tuple_pattern

__all__ = [
    'T3',
    'TT_CHAIN',
    'FRAME',
    'CENTERS',
    'COORDINATES',
    'COREWISE_COORDINATES',
    'T3_RAGGED_OR_UNIFORM',
    'FRAME_RAGGED_OR_UNIFORM',
    'CENTERS_RAGGED_OR_UNIFORM',
    'COORDINATES_RAGGED_OR_UNIFORM',
    'COREWISE_COORDINATES_RAGGED_OR_UNIFORM',
    #
    'MODE_SIZES',
    'TUCKER_RANKS',
    'TT_RANKS',
    #
    'T3_LEFT_BOUNDARY',
    'T3_RIGHT_BOUNDARY',
    'TANGENT_LEFT_BOUNDARY',
    'TANGENT_RIGHT_BOUNDARY',
    #
    'UNIFORM_T3',
    'UNIFORM_T3_CORES',
    'UNIFORM_T3_MASKS',
    'UNIFORM_FRAME',
    'UNIFORM_FRAME_STORES',
    'UNIFORM_FRAME_MASKS',
    'UNIFORM_CENTERS',
    'UNIFORM_COORDINATES',
    'UNIFORM_COREWISE_COORDINATES',
]


###############################################################################
# The ragged objects: the .data tuples of the frontend classes.
###############################################################################

# TuckerTensorTrain.data
T3 = type_pattern('(tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])')

# The TT cores of a chain, in either form: a sequence of d cores, or one supercore.
TT_CHAIN = type_pattern('ragged or uniform, len=d, elm_shape=C+(r[i], n[i], r[i+1])')

# T3Frame.data. Each end has two legs: the tensor's own, rL[0] and rR[d], and the far ones, rR[0] and rL[d].
FRAME = type_pattern('(down, up, left, right), each len=d, elm_shapes C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]), '
                     'C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])')

# A base point's centers, and a tangent's or a cotangent's coordinates: the frame's slots, the coordinates with
# the stack K of tangents before the frame's C.
CENTERS = type_pattern('(Vc, Hc), each len=d, elm_shapes C+(nU[i], N[i]), C+(rL[i], nD[i], rR[i+1])')
COORDINATES = type_pattern('(V, H), each len=d, elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])')

# A corewise tangent's or cotangent's coordinates: arrays of the shapes of a T3's cores, K of them at each point.
COREWISE_COORDINATES = type_pattern('(dB, dG), each len=d, elm_shapes K+C+(n[i], N[i]), K+C+(r[i], n[i], r[i+1])')

# The same objects in either form, for the functions that both layers call with them: the ragged .data tuple, or a
# tuple of bare supercores (no masks, no shape), as the uniform layer passes them.
T3_RAGGED_OR_UNIFORM = type_pattern('ragged or uniform, (tucker_cores, tt_cores), each len=d, '
                                    'elm_shapes C+(n[i], N[i]), C+(r[i], n[i], r[i+1])')
FRAME_RAGGED_OR_UNIFORM = type_pattern('ragged or uniform, (down, up, left, right), each len=d, elm_shapes '
                                       'C+(nD[i], N[i]), C+(rL[i], nU[i], rR[i+1]), C+(rL[i], nD[i], rL[i+1]), '
                                       'C+(rR[i], nD[i], rR[i+1])')
CENTERS_RAGGED_OR_UNIFORM = type_pattern('ragged or uniform, (Vc, Hc), each len=d, elm_shapes C+(nU[i], N[i]), '
                                         'C+(rL[i], nD[i], rR[i+1])')
COORDINATES_RAGGED_OR_UNIFORM = type_pattern('ragged or uniform, (V, H), each len=d, elm_shapes K+C+(nU[i], N[i]), '
                                             'K+C+(rL[i], nD[i], rR[i+1])')
COREWISE_COORDINATES_RAGGED_OR_UNIFORM = type_pattern('ragged or uniform, (dB, dG), each len=d, elm_shapes '
                                                      'K+C+(n[i], N[i]), K+C+(r[i], n[i], r[i+1])')



###############################################################################
# Integer arguments that carry sizes.
###############################################################################

MODE_SIZES = type_pattern('value=(N[0],...,N[d-1])')
TUCKER_RANKS = type_pattern('value=(n[0],...,n[d-1])')
TT_RANKS = type_pattern('value=(r[0],...,r[d])')


###############################################################################
# The boundary arguments, by family of function (docs/boundary_legs.md).
###############################################################################

# T3 and chain algebra: also a closing vector, one for all or one per stack element.
T3_LEFT_BOUNDARY = type_pattern("'open' | 'ones' | (r[0],) | C+(r[0],)")
T3_RIGHT_BOUNDARY = type_pattern("'open' | 'ones' | (r[d],) | C+(r[d],)")

# A tangent's to_dense: the same, the tangents K at a point sharing its vector. A tangent's legs are its frame's rL[0] and rR[d].
TANGENT_LEFT_BOUNDARY = type_pattern("'open' | 'ones' | (rL[0],) | C+(rL[0],)")
TANGENT_RIGHT_BOUNDARY = type_pattern("'open' | 'ones' | (rR[d],) | C+(rR[d],)")


###############################################################################
# The uniform twins: the .data tuples of the uniform classes. Every supercore is one array whose first axis is
# the modes; the masks are host boolean arrays of the same layout, one axis fewer.
###############################################################################

# UniformTuckerTensorTrain.data
UNIFORM_T3 = tuple_pattern(
    tucker_supercore='shape=(d,)+C+(n, N), real=(mn[i], N[i])',
    tt_supercore='shape=(d,)+C+(r, n, r), real=(mr[i], mn[i], mr[i+1])',
    shape=MODE_SIZES,
    masks=tuple_pattern(tucker_edge_mask='HOST bool, shape=(d,)+C+(n,), value=mn',
                        tt_edge_mask='HOST bool, shape=(d+1,)+C+(r,), value=mr'),
)

# The two halves: the T3 without masks, every slot of its Tucker and TT edges real, and the masks of those edges.
UNIFORM_T3_CORES = tuple_pattern(tucker_supercore='shape=(d,)+C+(n, N)', tt_supercore='shape=(d,)+C+(r, n, r)')
UNIFORM_T3_MASKS = tuple_pattern(tucker_edge_mask='HOST bool, shape=(d,)+C+(n,), value=mn',
                                 tt_edge_mask='HOST bool, shape=(d+1,)+C+(r,), value=mr')

# UT3Frame.data
UNIFORM_FRAME = tuple_pattern(
    down_tucker_supercore='shape=(d,)+C+(nD, N), real=(mnD[i], N[i])',
    up_tt_supercore='shape=(d,)+C+(rL, nU, rR), real=(mrL[i], mnU[i], mrR[i+1])',
    left_tt_supercore='shape=(d,)+C+(rL, nD, rL), real=(mrL[i], mnD[i], mrL[i+1])',
    right_tt_supercore='shape=(d,)+C+(rR, nD, rR), real=(mrR[i], mnD[i], mrR[i+1])',
    shape=MODE_SIZES,
    masks=tuple_pattern(down_mask='HOST bool, shape=(d,)+C+(nD,), value=mnD',
                        up_mask='HOST bool, shape=(d,)+C+(nU,), value=mnU',
                        frame_left_mask='HOST bool, shape=(d+1,)+C+(rL,), value=mrL',
                        frame_right_mask='HOST bool, shape=(d+1,)+C+(rR,), value=mrR'),
)

# The two halves: the frame without masks, every slot of its edges real, and the masks of those edges.
UNIFORM_FRAME_STORES = tuple_pattern(
    down_tucker_supercore='shape=(d,)+C+(nD, N)',
    up_tt_supercore='shape=(d,)+C+(rL, nU, rR)',
    left_tt_supercore='shape=(d,)+C+(rL, nD, rL)',
    right_tt_supercore='shape=(d,)+C+(rR, nD, rR)',
)
UNIFORM_FRAME_MASKS = tuple_pattern(down_mask='HOST bool, shape=(d,)+C+(nD,), value=mnD',
                                    up_mask='HOST bool, shape=(d,)+C+(nU,), value=mnU',
                                    frame_left_mask='HOST bool, shape=(d+1,)+C+(rL,), value=mrL',
                                    frame_right_mask='HOST bool, shape=(d+1,)+C+(rR,), value=mrR')

# A uniform base point's centers and a uniform tangent's coordinates: pairs of supercores.
UNIFORM_CENTERS = tuple_pattern(Vc='shape=(d,)+C+(nU, N), real=(mnU[i], N[i])',
                                Hc='shape=(d,)+C+(rL, nD, rR), real=(mrL[i], mnD[i], mrR[i+1])')
UNIFORM_COORDINATES = tuple_pattern(V='shape=(d,)+K+C+(nU, N), real=(mnU[i], N[i])',
                                    H='shape=(d,)+K+C+(rL, nD, rR), real=(mrL[i], mnD[i], mrR[i+1])')
UNIFORM_COREWISE_COORDINATES = tuple_pattern(dB='shape=(d,)+K+C+(n, N), real=(mn[i], N[i])',
                                             dG='shape=(d,)+K+C+(r, n, r), real=(mr[i], mn[i], mr[i+1])')
