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
import typing as typ

import numpy as np

from t3toolbox.backend.optimization import fitting as bfit
from t3toolbox.backend.sampling import packing
from t3toolbox.backend.algebra import ranks
from t3toolbox.backend.base.common import *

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
def pack_batch(
        batch:  'bfit.LeastSquaresBatch',           # ragged: every per-mode member a tuple or a list
        N:      typ.Optional[int] = None,           # the packed mode width; None = the largest mode size of its
                                                    #   ragged members
) -> 'bfit.LeastSquaresBatch':                      # the sample of probe and apply, a probe y and full weight packed;
                                                    #   an entries index packed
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
    ``ValueError`` naming the object and the mode for: a probe batch whose
    ragged members disagree in their mode sizes (the last axis of the sample's, ``y``'s and the full weight's arrays,
    mode by mode, and their number), whose widths the padding would lose; the ``d`` arrays of a probe ``y`` or full
    weight that differ in anything but the edge (write the shared axes out with ``np.broadcast_to``); an ``N`` below
    the largest mode size of a ragged member.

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
    ValueError: pack_batch: y (mode 1) has the mode size 6, where the sample has 5; packed, the widths ...

    An entries index is packed, ``(d,) + W``:

    >>> index = ([0, 3], [1, 4], [2, 5])                              # d = 3 members, W = (2,)
    >>> print(pack_batch(LeastSquaresBatch('entries', (), index, np.zeros(2))).sample.tolist())     # packed: (d,) + W
    [[0, 3], [1, 4], [2, 5]]

    A batch is packed once; a packed one is refused:

    >>> import t3toolbox.backend.sampling.packing as packing
    >>> pack_batch(LeastSquaresBatch('probe', (), packing.pack_vectors(ww, len_P=1), None))
    ... # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: pack_batch: packs a ragged batch, once: ...
    """
    kind, order = batch.kind, batch.order
    members = [('the sample', batch.sample)]
    if kind == 'probe':
        members += [('y', batch.y), ('the full weight', batch.full_weight)]
    ragged = [(name, value) for name, value in members if value is not None]
    for name, value in ragged:                              # a ragged batch, packed once
        if packing._form(value) != 'ragged':
            raise TypeError('pack_batch: packs a ragged batch, once: each per-mode member a tuple or a list of d '
                            'arrays; %s is %s' % (name, 'one array (packed already)' if is_ndarray(value)
                                                  else packing._given(value)))
    if not ragged:
        raise ValueError('pack_batch: this batch has no per-mode member (%s): there is nothing to pack'
                         % ('no sample, no y and no full weight' if kind == 'probe' else 'no sample'))
    if kind == 'entries':                                   # nothing to pad: pack_index
        return dc.replace(batch, sample=packing.pack_index(batch.sample))
    sizes = {name: tuple(int(np.shape(a)[-1]) for a in value) for name, value in ragged}
    if kind == 'probe' and ragged:                          # 1. the members' mode sizes agree, mode by mode
        first, reference = ragged[0][0], sizes[ragged[0][0]]
        for name, value in ragged[1:]:
            if len(sizes[name]) != len(reference):
                raise ValueError('pack_batch: %s has %d modes, where %s has %d; packed, the mode sizes could not be '
                                 'told apart from valid data' % (name, len(sizes[name]), first, len(reference)))
            for i, (a, b) in enumerate(zip(sizes[name], reference)):
                if a != b:
                    raise ValueError('pack_batch: %s (mode %d) has the mode size %d, where %s has %d; packed, the '
                                     'widths could not be told apart from valid data' % (name, i, a, first, b))
        for name, value in ragged:                          # 2. a probe y or full weight: its modes agree but the edge
            if name == 'the sample':
                continue
            heads = [tuple(np.shape(a)[:-1]) for a in value]
            for i, head in enumerate(heads):
                if head != heads[0]:
                    raise ValueError('pack_batch: the d arrays of %s agree in everything but the edge: mode 0 has the '
                                     'shape %s before its edge, mode %d %s; write the shared axes out with '
                                     'np.broadcast_to' % (name, heads[0], i, head))
    if N is None:                                           # the largest mode size of the ragged members
        N = max(max(mode_sizes) for mode_sizes in sizes.values())
    for name in sizes:                                      # 3. N is no smaller than any ragged member's mode size
        if max(sizes[name]) > N:
            raise ValueError('pack_batch: N = %d is below the largest mode size of %s, %d'
                             % (N, name, max(sizes[name])))
    sample = None if batch.sample is None else packing.pack_vectors(batch.sample, N, len_P=len(order))
    if kind != 'probe':
        return dc.replace(batch, sample=sample)
    y = None if batch.y is None else packing.pack_vectors(batch.y, N)
    full = None if batch.full_weight is None else packing.pack_vectors(batch.full_weight, N)
    return dc.replace(batch, sample=sample, y=y, full_weight=full)


def uniform_minimal(
        x0:  typ.Any,   # UniformTuckerTensorTrain
        sharing: typ.Optional[typ.Sequence] = None,  # len=d, static; one hashable group label per mode (None = unshared)
) -> typ.Any:           # the same tensor with structurally-minimal ranks (x0 itself if already minimal)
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
    tucker_ranks = np.asarray(x0.tucker_ranks)
    tt_ranks = np.asarray(x0.tt_ranks)
    min_tucker, min_tt = ranks.compute_minimal_ranks(x0.shape, tucker_ranks, tt_ranks, sharing=sharing)
    if bool(np.all(tucker_ranks == np.asarray(min_tucker)) and np.all(tt_ranks == np.asarray(min_tt))):
        return x0
    left_orthogonal, _ss_tk, _ss_tt = x0.t3svd(sharing=sharing)
    return left_orthogonal.rank_adjustment_sweep('right_to_left', sharing=sharing)
