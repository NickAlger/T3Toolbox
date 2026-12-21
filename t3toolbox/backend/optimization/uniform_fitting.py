# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Uniform-layer fitting: packing a least-squares batch for the uniform layout, and the minimal-rank reduction of
a uniform start.

:py:func:`pack_batch` packs the loop-invariant sample and data of a ragged
batch (:py:class:`~t3toolbox.backend.optimization.fitting.ProbeBatch` and its siblings) ONCE (with :py:func:`~t3toolbox.backend.sampling.packing.pack_vectors`
and :py:func:`~t3toolbox.backend.sampling.packing.pack_index`), so the optimizers run fully packed -- no per-matvec
pack/unpack: ``newton_cg(geom, pack_batch(batch, N), (x_sc[0], x_sc[1]))`` with a uniform
geometry (:py:mod:`t3toolbox.backend.optimization.geometry`, ``from_point``). :py:func:`uniform_minimal` reduces a
uniform start to minimal ranks, which the uniform manifold geometry requires.
"""
import dataclasses as dc
from typing import Optional, Union

import numpy as np

from t3toolbox.backend.optimization import fitting as bfit
from t3toolbox.backend.sampling import packing
from t3toolbox.backend.algebra import ranks
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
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
        batch:  Union[bfit.ProbeBatch, bfit.ApplyBatch, bfit.EntriesBatch],   # ragged
        N:      Optional[int] = None,                                         # the packed mode width; None = max(N[i])
) -> Union[bfit.ProbeBatch, bfit.ApplyBatch, bfit.EntriesBatch]:              # the same batch, its per-mode members packed
    """Pack a ragged batch once for the uniform layout: the input jets with
    :py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` and ``len_P=len(order)``,
    which brings each jet axis to its largest size across the modes by writing zero coefficients (data, not padding:
    an input jet is zero beyond its slots), and a probe ``y`` and full weight with the same packer, each to
    ``(d,)+F+W+C+(N,)`` with zero padding; the entries index with :py:func:`~t3toolbox.backend.sampling.packing.pack_index`,
    ``(d,) + W`` (it has no edge: nothing is padded and ``N`` does not apply). The data and the full weight of apply
    and entries (one array, no edge) and the block weight are the same in both forms.

    Raises a ``TypeError`` for a batch packed already; a ``ValueError`` for an ``N`` below the largest mode size, and
    for a probe ``y`` or full weight whose ``d`` arrays differ in anything but the edge (write the shared axes out with
    ``np.broadcast_to``).

    >>> import numpy as np
    >>> from t3toolbox.backend.optimization.fitting import ProbeBatch, EntriesBatch
    >>> from t3toolbox.backend.optimization.uniform_fitting import pack_batch
    >>> ww = [np.ones((2, 3, 4)), np.ones((1, 3, 5))]                 # jet sizes 2 and 1, W = (3,)
    >>> y = [np.zeros((3, 3, 4)), np.zeros((3, 3, 5))]                # F = (3,): order (2,)
    >>> full = [np.ones((3, 1, 4)), np.ones((3, 1, 5))]               # one per coordinate, the same for every sample
    >>> packed = pack_batch(ProbeBatch((2,), ww, y, full_weight=full), 6)
    >>> print(packed.sample.shape, packed.y.shape, packed.full_weight.shape)
    (2, 2, 3, 6) (2, 3, 3, 6) (2, 3, 1, 6)

    An entries index is packed, ``(d,) + W``:

    >>> index = tuple(np.array([[0, 3], [1, 4], [2, 5]]))             # d = 3 members, W = (2,)
    >>> print(pack_batch(EntriesBatch(index, np.zeros(2))).sample.tolist())     # packed: (d,) + W
    [[0, 3], [1, 4], [2, 5]]
    """
    if packing._form(batch.sample) == 'uniform':
        raise TypeError('pack_batch: this batch is packed already')
    if batch.kind == 'entries':                             # nothing to pad
        return dc.replace(batch, sample=packing.pack_index(batch.sample))
    sizes = batch.validate()['N']
    N = max(sizes) if N is None else N
    if max(sizes) > N:
        raise ValueError('pack_batch: N = %d is below the largest mode size, %d' % (N, max(sizes)))
    packed = dict(sample=packing.pack_vectors(batch.sample, N, len_P=len(batch.order)))
    if batch.kind == 'probe':
        packed.update({name: packing.pack_vectors(getattr(batch, name), N) for name in ('y', 'full_weight')
                       if getattr(batch, name) is not None})
    return dc.replace(batch, **packed)
