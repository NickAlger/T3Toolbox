# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform Tucker tensor trains: the cores padded to common sizes and stacked into two arrays, so that jax can run through the modes with one compiled
step. A tensor is held in two parts, and the caller keeps both:

- ``x``, a :py:class:`~t3toolbox.uniform.tucker_tensor_train.UT3Supercores`: the padded arrays, and the tensor's ``shape``;
- ``masks``, a :py:class:`~t3toolbox.uniform.masks.UT3Masks`: which slots of the padded rank edges are *real*. Those hold the tensor
  train, the others are padding. The rank of an edge is the number of its real slots.

The layer is defined on its own: each function says what it computes of the tensor that the arrays and the masks define.
:py:func:`~t3toolbox.uniform.tucker_tensor_train.from_t3` and :py:func:`~t3toolbox.uniform.tucker_tensor_train.to_t3` convert to and from the ragged
:py:class:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain` (which is faster: :doc:`/howdoi/ragged_uniform`).

**What a mask says.** Below is Tucker core ``i`` of a supercore, of rank 2 in a mode of size 4, padded to ``n = 3`` and ``N = 6``; and one slice of TT
core ``i``, between bonds of ranks 1 and 2, padded to ``r = 3``. A ``*`` is an entry of the tensor train, a ``.`` is padding::

    x.tucker_supercore[i]     masks.tucker_edge_mask[i]        x.tt_supercore[i][:, j, :]     masks.tt_edge_mask[i]
      * * * * . .               True                             * * .                          True
      * * * * . .               True                             . . .                          False
      . . . . . .               False                            . . .                          False

      x.shape[i] = 4                                             True True False                masks.tt_edge_mask[i+1]

What is stored in the padding is arbitrary, in the arrays that a function returns too, and as long as it is finite no result depends on it. Read raw
arrays through the masks, or set the padding to zero with :py:func:`~t3toolbox.uniform.tucker_tensor_train.apply_masks`. The real slots need not be the
first ones: after a direct sum there can be gaps between them.

**Two limitations.** An object of this layer has at least one mode; the classes refuse anything else, and the backend's functions on raw arrays ask for the same
and do not check it. A stored width of 0 is allowed and not promised: some functions work at it, and others refuse it. For results that are promised, store an
edge of rank 0 at a width of 1 or more with no real slot.

**Functions and methods.** What has to know the real slots is a function here, with the masks as a required argument: ``ut3.norm(x, masks)``. What
can be done to each part alone is a method of both, under one name: ``x.segment(1, 3)`` and ``masks.segment(1, 3)``. A function that returns a new
tensor train returns both parts.

- ``None`` for the masks says that every rank slot is real.
- **Give the masks that belong to the arrays.** Other masks of the same widths give a wrong number and no error. Masks of other widths raise ``ValueError``.

>>> import numpy as np
>>> import t3toolbox as t3t
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> a = t3t.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
>>> b = t3t.TuckerTensorTrain.randn((5, 6, 7), (3, 2, 2), (1, 2, 2, 1))
>>> x, x_masks = ut3.from_t3(a)
>>> y, y_masks = ut3.from_t3(b)
>>> print(np.isclose(ut3.inner(x, y, x_masks, y_masks), a.inner(b)))
True
>>> z, z_masks = x.direct_sum(2.0 * y), x_masks.direct_sum(y_masks)            # a + 2 b
>>> print(np.allclose(ut3.to_dense(z, z_masks), a.to_dense() + 2.0 * b.to_dense()))
True
>>> print(np.isclose(ut3.norm(y, y_masks), b.norm()), np.isclose(ut3.norm(y, x_masks), b.norm()))    # the second: WRONG masks
True False

**What else is here**, in the same two parts:

- :py:mod:`~t3toolbox.uniform.tangent_vectors`: orthogonal frames, base points, tangent vectors and covectors of the manifold of fixed ranks;
- :py:mod:`~t3toolbox.uniform.tangent_sampling`: entries, applies and probes of a tangent vector, and their transposes;
- :py:mod:`~t3toolbox.uniform.corewise_vectors`: vectors and covectors of the space of cores, and the derivatives with respect to the cores;
- :py:mod:`~t3toolbox.uniform.manifold`: the geometries ``MANIFOLD``, ``COREWISE`` and ``shared(...)``: metric, projections, retraction;
- :py:mod:`~t3toolbox.uniform.augmented_frames`: frames at larger ranks, for a fit that goes on there.

:py:func:`~t3toolbox.uniform.saving.save` and :py:func:`~t3toolbox.uniform.saving.load` write any of these with its masks to a file, and read it.
:py:func:`~t3toolbox.tucker_tensor_train.map_over_stack` calls a function on each element of a stack, where there is no result for the stack as a whole.

Fits are made by the functions of :py:mod:`t3toolbox.optimizers` and :py:mod:`t3toolbox.fitting`, with a geometry of this package and the pair ``(x, masks)`` as the point:
``(x, masks), stats = newton_cg(ut3.MANIFOLD, batch, (x, masks))``.

Vectors to sample with, one for each mode, are packed into one array too, a :py:class:`~t3toolbox.uniform.packed_vectors.PackedVectors`. What a neighbouring
piece of a chain contributes at a cut, for ``incoming_left=`` and ``incoming_right=``, is a
:py:class:`~t3toolbox.backend.sampling.sampling_variables.BoundaryMessage`, also here as ``ut3.BoundaryMessage``.
"""
from t3toolbox.uniform.augmented_frames import *
from t3toolbox.uniform.augmented_frames import __all__ as _augmented_frames
from t3toolbox.uniform.corewise_vectors import *
from t3toolbox.uniform.corewise_vectors import __all__ as _corewise_vectors
from t3toolbox.uniform.manifold import *
from t3toolbox.uniform.manifold import __all__ as _manifold
from t3toolbox.uniform.saving import *
from t3toolbox.uniform.saving import __all__ as _saving
from t3toolbox.uniform.tangent_sampling import *
from t3toolbox.uniform.tangent_sampling import __all__ as _tangent_sampling
from t3toolbox.uniform.tangent_vectors import *
from t3toolbox.uniform.tangent_vectors import __all__ as _tangent_vectors
from t3toolbox.uniform.tucker_tensor_train import *
from t3toolbox.uniform.tucker_tensor_train import __all__ as _tucker_tensor_train
from t3toolbox.tucker_tensor_train import map_over_stack
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

__all__ = (_tucker_tensor_train + _corewise_vectors + _tangent_vectors + _tangent_sampling + _manifold + _augmented_frames + _saving
           + ['map_over_stack', 'BoundaryMessage'])
