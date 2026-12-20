# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Uniform-layer fitting: packing a least-squares batch for the uniform layout, and the minimal-rank reduction of
a uniform start.

:py:func:`pack_batch` packs the loop-invariant sample and data of a ragged
:py:class:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch` ONCE (with :py:func:`~t3toolbox.backend.sampling.packing.pack_vectors`
and :py:func:`~t3toolbox.backend.sampling.packing.pack_index`), so the optimizers run fully packed -- no per-matvec
pack/unpack: ``newton_cg(geom, oracle, pack_batch(batch, N), (x_sc[0], x_sc[1]))`` with a uniform
geometry (:py:mod:`t3toolbox.backend.optimization.geometry`, ``from_point``). :py:func:`uniform_minimal` reduces a
uniform start to minimal ranks, which the uniform manifold geometry requires.
"""
import dataclasses as dc
from typing import Annotated, Any, Optional, Sequence

import numpy as np

from t3toolbox.backend.optimization import fitting as bfit
from t3toolbox.backend.sampling import packing
from t3toolbox.backend.algebra import ranks
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'uniform_minimal',
    'pack_batch',
]


# --------------------------------------------------------------------------------------------------
# Packing a batch. Packs a ragged batch's LOOP-INVARIANT sample and data ONCE (the input jets to the supercore mode
# width N; the probe y and full weight, d-lists -> packed (d,)+F+W+C+(N,) arrays; the entries index (d,)+W), so the
# backend LocalModel/optimizers run FULLY
# PACKED -- no per-matvec pack/unpack (the whole point of the uniform layer). the entries index packed with
# packing.pack_index (no edge, so no padding); apply/entries data and the block weight need none. The optimizer's state
# is the bare supercore pair (x0.data[0], x0.data[1]); the masks of x0's fixed rank are held by the geometry
# (docs/uniform_backend_jit_recipe.md).
# --------------------------------------------------------------------------------------------------
_RAGGED_MEMBERS = {   # the per-mode members of a ragged batch, by kind: what pack_batch packs (one pattern each)
    'probe': (('sample',      "None | len=d, elm_shape=F_in[i]+W+(N[i],)"),
              ('y',           "None | len=d, elm_shape=y_head+(N[i],)"),
              ('full_weight', "None | len=d, elm_shape=weight_head+(N[i],)")),
    'apply': (('sample',      "None | len=d, elm_shape=F_in[i]+W+(N[i],)"),),
    'entries': (('sample',    "None | int, len=d, elm_shape=W"),),
}
_PACKED_ONCE = ('pack_batch packs a ragged batch, once: each per-mode member a tuple or a list of d arrays; one array '
                'is packed already.')
_ONE_WIDTH = ('Packed, mode sizes that differ from the sample\'s could not be told apart from valid data; and the d '
              'arrays agree in everything but the edge (write the shared axes out with np.broadcast_to).')


def _member_note(
        name:   str,  # the member: 'sample', 'y' or 'full_weight'
        value:  Any,  # the member as given
) -> Optional[str]:   # the sentence added to its refusals
    if packing._form(value) == 'uniform' or type(value).__name__ == 'PackedVectors':
        return _PACKED_ONCE
    return None if name == 'sample' else _ONE_WIDTH


def pack_batch(
        batch:  'bfit.LeastSquaresBatch',   # ragged: every per-mode member a tuple or a list, of its kind's pattern
        N:      Optional[int] = None,       # the packed mode width; None = the largest mode size of its ragged members
) -> 'bfit.LeastSquaresBatch':              # the sample of probe and apply, a probe y and full weight packed; an
                                            #   entries index packed
    """Pack a ragged :py:class:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch` once for the uniform layout, by its kind
    and jet shape: the input jets with :py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` and ``len_P=len(order)``,
    which brings each jet axis to its largest size across the modes by writing zero coefficients (data, not padding:
    an input jet is zero beyond its slots, O-45), and a probe ``y`` and full weight with the same packer, each to
    ``(d,)+F+W+C+(N,)`` with zero padding; the entries index with :py:func:`~t3toolbox.backend.sampling.packing.pack_index`,
    ``(d,) + W`` (it has no edge: nothing is padded and ``N`` does not apply). The data and the full weight of apply
    and entries (one array, no edge), the block weight (the same array on both layouts), the scale and the drawn
    indices are not packed. ``N=None`` is the largest mode size of the batch's ragged members (the sample's, or
    ``y``'s, or the full weight's).

    **What raises**, before anything is packed: a ``TypeError`` for a member already packed (one array: the batch is
    packed once; a packed batch is not packed again), a ``ValueError`` for a batch with no per-mode member; and a
    ``ValueError`` naming the member and the mode for: a probe batch whose
    ragged members disagree in their mode sizes (the last axis of the sample's, ``y``'s and the full weight's arrays,
    mode by mode, and their number), whose widths the padding would lose; the ``d`` arrays of a probe ``y`` or full
    weight that differ in anything but the edge (write the shared axes out with ``np.broadcast_to``); an ``N`` below
    the largest mode size of a ragged member. The members are read by the patterns of their kind, chosen before the
    parse: the sample ``len=d, elm_shape=F_in[i]+W+(N[i],)`` (an index ``len=d, elm_shape=W``, integers), a probe
    ``y`` and full weight each ``len=d`` arrays of one shape but for the edge ``N[i]``.

    >>> import numpy as np
    >>> from t3toolbox.backend.optimization.fitting import LeastSquaresBatch
    >>> from t3toolbox.backend.optimization.uniform_fitting import pack_batch
    >>> ww = [np.ones((2, 3, 4)), np.ones((1, 3, 5))]                 # jet sizes 2 and 1, W = (3,)
    >>> y = [np.zeros((3, 3, 4)), np.zeros((3, 3, 5))]                # F = (3,): order (2,)
    >>> full = [np.ones((3, 1, 4)), np.ones((3, 1, 5))]               # one per coordinate, the same for every sample
    >>> packed = pack_batch(LeastSquaresBatch('probe', (2,), ww, y, full_weight=full), 6)
    >>> print(packed.sample.shape, packed.y.shape, packed.full_weight.shape)
    (2, 2, 3, 6) (2, 3, 3, 6) (2, 3, 1, 6)

    Data whose mode sizes are not the sample's are refused (packed, they could not be told apart from valid data):

    >>> pack_batch(LeastSquaresBatch('probe', (2,), ww, [np.zeros((3, 3, 4)), np.zeros((3, 3, 6))]))
    ... # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: pack_batch: y[1] and sample[1] disagree on N[1]. ...

    An entries index is packed, ``(d,) + W``:

    >>> index = tuple(np.array([[0, 3], [1, 4], [2, 5]]))             # d = 3 members, W = (2,)
    >>> print(pack_batch(LeastSquaresBatch('entries', (), index, np.zeros(2))).sample.tolist())     # packed: (d,) + W
    [[0, 3], [1, 4], [2, 5]]

    A batch is packed once; a packed one is refused:

    >>> import t3toolbox.backend.sampling.packing as packing
    >>> pack_batch(LeastSquaresBatch('probe', (), packing.pack_vectors(ww, len_P=1), None))
    ... # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: pack_batch: sample must be a tuple or a list (one member per mode); got one array ...
    """
    s = match_types('pack_batch', given={'F': (0,) * len(batch.order)},
                    notes={name: note for name, note in ((name, _member_note(name, getattr(batch, name)))
                                                         for name, _ in _RAGGED_MEMBERS[batch.kind]) if note},
                    **{name: (getattr(batch, name), pattern) for name, pattern in _RAGGED_MEMBERS[batch.kind]})
    if all(getattr(batch, name) is None for name, _ in _RAGGED_MEMBERS[batch.kind]):
        raise ValueError('pack_batch: this batch has no per-mode member (%s): there is nothing to pack'
                         % ('no sample, no y and no full weight' if batch.kind == 'probe' else 'no sample'))
    if batch.kind == 'entries':                             # nothing to pad: pack_index
        return dc.replace(batch, sample=packing.pack_index(batch.sample))
    if N is None:                                           # the largest mode size of the ragged members
        N = max(s['N'])
    if max(s['N']) > N:                                     # N is no smaller than any ragged member's mode size
        first = next(name for name, _ in _RAGGED_MEMBERS[batch.kind] if getattr(batch, name) is not None)
        raise ValueError('pack_batch: N = %d is below the largest mode size of %s, %d'
                         % (N, {'sample': 'the sample', 'y': 'y', 'full_weight': 'the full weight'}[first], max(s['N'])))
    sample = None if batch.sample is None else packing.pack_vectors(batch.sample, N, len_P=len(batch.order))
    if batch.kind != 'probe':
        return dc.replace(batch, sample=sample)
    y = None if batch.y is None else packing.pack_vectors(batch.y, N)
    full = None if batch.full_weight is None else packing.pack_vectors(batch.full_weight, N)
    return dc.replace(batch, sample=sample, y=y, full_weight=full)


def uniform_minimal(
        x0:       Any,                                                   # a UniformTuckerTensorTrain (the backend
                                                                         #   does not import the frontend's class)
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,   # static; one hashable group label per mode;
                                                                         #   None = unshared
) -> Any:                                                                # a UniformTuckerTensorTrain: the same tensor
                                                                         #   with structurally-minimal ranks
    """Reduce ``x0`` to its **structurally-minimal ranks** -- the SAME tensor, with any unrealizable nominal
    rank dropped (e.g. a TT bond rank exceeding what the Tucker ranks can realize). A no-op (returns ``x0``
    unchanged) when it is already minimal, which is the common case.

    **Uniform fitting requires a minimal frame**
    (:py:meth:`~t3toolbox.backend.optimization.geometry.UniformManifoldGeometryOps.from_point` raises otherwise). The reason is
    structural: from a *non*-minimal frame the manifold retraction truncates to the realizable (minimal)
    rank, which no longer matches the fixed masks the optimizer holds loop-invariant -- so the next step's
    masking desyncs and crashes. The ragged layer tolerates non-minimal ranks (per-core shapes adapt); the
    uniform layer cannot (its masks are fixed), so it must start minimal and stay minimal (from a minimal
    frame the retraction provably preserves the ranks). Reduction: ``t3svd`` (-> left-orthogonal) then a
    ``'right_to_left'`` :py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.rank_adjustment_sweep`
    (-> minimal, right-orthogonal). Same-tensor, done once at setup (eager).

    With ``sharing``, minimality is the SHARED notion and the reduction is the grouped one -- REQUIRED
    for a shared start: the per-mode reduction can clip a group rank the group ceiling admits (untying
    the group), and even at shared-minimal ranks its per-mode SVDs rotate each factor independently
    (untying the values). The grouped path keeps the factors tied and the group rank shared."""
    match_types(uniform_minimal, locals(), given={'d': len(x0.shape)})
    tucker_ranks = np.asarray(x0.tucker_ranks)
    tt_ranks = np.asarray(x0.tt_ranks)
    min_tucker, min_tt = ranks.compute_minimal_ranks(x0.shape, tucker_ranks, tt_ranks, sharing=sharing)
    if bool(np.all(tucker_ranks == np.asarray(min_tucker)) and np.all(tt_ranks == np.asarray(min_tt))):
        return x0
    left_orthogonal, _ss_tk, _ss_tt = x0.t3svd(sharing=sharing)
    return left_orthogonal.rank_adjustment_sweep('right_to_left', sharing=sharing)
