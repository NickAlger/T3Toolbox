# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Uniform-layer fitting: packing a least-squares batch for the uniform layout, and the minimal-rank reduction of
a uniform start.

:py:func:`pack_batch` (with :py:func:`pack_sample` and :py:func:`~t3toolbox.backend.packing.pack_vectors`) packs
the loop-invariant sample and data
of a :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` ONCE, so the optimizers run fully packed -- no
per-matvec pack/unpack: ``newton_cg(geom, oracle, pack_batch(batch, N), (x_sc[0], x_sc[1]))`` with a uniform
geometry (:py:mod:`t3toolbox.backend.geometry`, ``from_point``). :py:func:`uniform_minimal` reduces a
uniform start to minimal ranks, which the uniform manifold geometry requires.
"""
import dataclasses as dc
import typing as typ

import numpy as np

from t3toolbox.backend import fitting as bfit
from t3toolbox.backend import packing
from t3toolbox.backend import ut3_operations
from t3toolbox.backend import ranks
from t3toolbox.backend.common import *

__all__ = [
    'uniform_minimal',
    'pack_sample',
    'pack_batch',
]


# --------------------------------------------------------------------------------------------------
# Packing a batch. Packs the LOOP-INVARIANT sample + data ONCE (the input jets to the supercore mode width N; the
# probe y and full weight, d-lists -> packed (d,)+F+W+C+(N,) arrays), so the backend LocalModel/optimizers run FULLY
# PACKED -- no per-matvec pack/unpack (the whole point of the uniform layer). the entries index packed with
# packing.pack_index (no edge, so no padding); apply/entries data and the block weight need none. The optimizer's state
# is the bare supercore pair (x0.data[0], x0.data[1]); the masks of x0's fixed rank are held by the geometry
# (docs/uniform_backend_jit_recipe.md).
# --------------------------------------------------------------------------------------------------
def pack_sample(
        kind:    str,                       # 'probe' | 'apply' | 'entries'
        order:   typ.Tuple[int, ...],       # the jet shape: the number of leading jet axes of each input jet
        sample:  typ.Any,                   # P_in_i⊗V_i (the input jets ww, len=d, elm_shape=F_in_i+W+(Ni,)) | index^d
                                            #   (ragged len=d, or packed (d,)+W)
        N:       int,                       # the packed mode width
) -> typ.Any:                               # P_in_i⊗V_i packed (d,)+F_in+W+(N,) | index^d packed (d,)+W
    """Pack the loop-invariant sample once for the uniform layout: the input jets with
    :py:func:`~t3toolbox.backend.ut3_operations.pack_if_ragged` and ``len_P=len(order)`` (each jet axis brought to its
    largest size across the modes by zero coefficients, which are data: an input jet is zero beyond its slots, O-45;
    the modes padded to ``N`` with zeros). The entries index is packed with
    :py:func:`~t3toolbox.backend.packing.pack_index` (it has no edge: ``N`` does not apply). A packed sample is kept as
    it is.

    >>> import numpy as np
    >>> from t3toolbox.backend.uniform_fitting import pack_sample
    >>> ww = [np.ones((2, 3, 4)), np.ones((1, 3, 5))]                 # jet sizes 2 and 1, W = (3,)
    >>> print(pack_sample('apply', (1,), ww, 6).shape)
    (2, 2, 3, 6)
    """
    if kind == 'entries':
        return packing.pack_index(sample) if isinstance(sample, (tuple, list)) else sample
    return ut3_operations.pack_if_ragged(sample, N, len_P=len(order))


def pack_batch(
        batch:  'bfit.LeastSquaresBatch',           # ragged (or already packed: kept)
        N:      typ.Optional[int] = None,           # the packed mode width; None = the largest mode size of the sample
) -> 'bfit.LeastSquaresBatch':                      # the sample of probe and apply, a probe y and full weight packed
    """Pack a :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` once for the uniform layout, by its kind and
    jet shape: the input jets with ``pack_if_ragged(sample, N, len_P=len(order))``, which brings each jet axis to its
    largest size across the modes by writing zero coefficients (data, not padding: an input jet is zero beyond its
    slots, O-45), and a probe ``y`` and full weight with :py:func:`~t3toolbox.backend.packing.pack_vectors`,
    the one packer (the ``d`` arrays of a probe object agree in everything but the edge), each to
    ``(d,)+F+W+C+(N,)`` with zero padding. The entries index is packed with
    :py:func:`~t3toolbox.backend.packing.pack_index`, ``(d,) + W`` (it has no edge, so nothing is padded and ``N`` does
    not apply). The data and the full weight of apply and entries (one array, no edge), the block weight (the same array
    on both layouts), the scale and the drawn indices are not packed. A packed sample, ``y`` or full weight is kept as
    it is. ``N=None`` is the largest mode size of a ragged sample (an entries batch is not padded, and a packed sample
    keeps its own width).

    **What raises**, a ``ValueError`` before anything is packed, naming the object and the mode: a probe batch whose
    ragged members disagree in their mode sizes (the last axis of the sample's, ``y``'s and the full weight's arrays,
    mode by mode, and their number), whose widths the padding would lose; the ``d`` arrays of a probe ``y`` or full
    weight that differ in anything but the edge (write the shared axes out with ``np.broadcast_to``); an ``N`` below
    the largest mode size of a ragged member.

    >>> import numpy as np
    >>> from t3toolbox.backend.fitting import LeastSquaresBatch
    >>> from t3toolbox.backend.uniform_fitting import pack_batch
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
    """
    kind, order = batch.kind, batch.order
    if kind == 'entries':                                   # nothing to pad: pack_index
        return dc.replace(batch, sample=pack_sample(kind, order, batch.sample, N))
    members = [('the sample', batch.sample)]
    if kind == 'probe':
        members += [('y', batch.y), ('the full weight', batch.full_weight)]
    ragged = [(name, value) for name, value in members if isinstance(value, (tuple, list))]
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
    if N is None:
        N = (max(sizes['the sample']) if 'the sample' in sizes else int(np.shape(batch.sample)[-1]))
    for name in sizes:                                      # 3. N is no smaller than any ragged member's mode size
        if max(sizes[name]) > N:
            raise ValueError('pack_batch: N = %d is below the largest mode size of %s, %d'
                             % (N, name, max(sizes[name])))
    sample = pack_sample(kind, order, batch.sample, N)
    if kind != 'probe':
        return dc.replace(batch, sample=sample)
    y = None if batch.y is None else ut3_operations.pack_if_ragged(batch.y, N)
    full = None if batch.full_weight is None else ut3_operations.pack_if_ragged(batch.full_weight, N)
    return dc.replace(batch, sample=sample, y=y, full_weight=full)


def uniform_minimal(
        x0:  typ.Any,   # UniformTuckerTensorTrain
        sharing: typ.Optional[typ.Sequence] = None,  # len=d, static; one hashable group label per mode (None = unshared)
) -> typ.Any:           # the same tensor with structurally-minimal ranks (x0 itself if already minimal)
    """Reduce ``x0`` to its **structurally-minimal ranks** -- the SAME tensor, with any unrealizable nominal
    rank dropped (e.g. a TT bond rank exceeding what the Tucker ranks can realize). A no-op (returns ``x0``
    unchanged) when it is already minimal, which is the common case.

    **Uniform fitting requires a minimal frame**
    (:py:meth:`~t3toolbox.backend.geometry.UniformManifoldGeometryOps.from_point` raises otherwise). The reason is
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
