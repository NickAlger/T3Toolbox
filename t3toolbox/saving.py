# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""One pair of functions, :py:func:`save` and :py:func:`load`, for every object of the library: ``t3toolbox.save(file, x)`` and ``t3toolbox.load(file)``."""
import os
from typing import Any, BinaryIO, Union

import t3toolbox.backend.base.common as common
import t3toolbox.uniform.saving as uniform_saving
from t3toolbox.corewise_vectors import T3CorewiseCotangent, T3CorewiseTangent
from t3toolbox.tangent_vectors import T3BasePoint, T3Cotangent, T3Frame, T3Tangent
from t3toolbox.tucker_tensor_train import TuckerTensorTrain

__all__ = ['save', 'load']

_RAGGED = {cls.__name__: cls for cls in (TuckerTensorTrain, T3Frame, T3BasePoint, T3Tangent, T3Cotangent, T3CorewiseTangent, T3CorewiseCotangent)}


def save(
        file:    Union[str, os.PathLike, BinaryIO],  # path or open file object to write the .npz to
        x:       Any,                                # a T3, a frame, a base point, a vector or a covector, ragged or uniform
        *masks:  Any,                                # of a uniform object, its masks: save(file, x, masks); None: every slot is real
) -> None:
    """Save an object of the library to a ``.npz`` file, which :py:func:`load` reads. A name gets ``.npz`` added unless it ends in it.
    A uniform object of :py:mod:`t3toolbox.uniform` is given with its masks, ``save(file, x, masks)``. What stands at a frame is saved with the frame.

    The ragged classes have a method ``save`` that writes the same file.

    A file holds one object: a second one saved into the same open file hides the first from ``load``.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> file = os.path.join(tempfile.mkdtemp(), 'saved.npz')
    >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> v = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame)
    >>> t3t.save(file, v)
    >>> w = t3t.load(file)
    >>> print(type(w).__name__, v.allclose(w))
    T3Tangent True

    A uniform object, with its masks:

    >>> ux, masks = ut3.from_t3(x)
    >>> t3t.save(file, ux, masks)
    >>> uy, y_masks = t3t.load(file)
    >>> print(ut3.to_t3(uy, y_masks).corewise_equal(x))
    True
    """
    if type(x) in _RAGGED.values() or not type(x).__module__.startswith('t3toolbox.uniform.'):
        if masks:
            raise TypeError('save: masks go with an object of t3toolbox.uniform, and x is a %s' % type(x).__name__)
        if not hasattr(x, 'save'):
            raise TypeError('save: x is a T3, a frame, a base point, a vector or a covector of the library; got a %s' % type(x).__name__)
        x.save(file)
        return
    if len(masks) != 1:
        raise TypeError('save: a %s is saved with its masks, save(file, x, masks); masks=None says that every slot is real' % type(x).__name__)
    uniform_saving.save(file, x, *masks)


def load(
        file:     Union[str, os.PathLike, BinaryIO],  # path or open file object to read the .npz from
        use_jax:  bool = False,                       # the type of the cores
) -> Any:  # what was saved; a uniform object as the pair (x, masks)
    """The object that :py:func:`save`, or the ``save`` of a class, wrote to a file; the file says what kind it is. A uniform object comes back as the pair of itself and its masks,
    as the classes of :py:mod:`t3toolbox.uniform`, also from a file of a class that holds its masks.

    A name gets ``.npz`` added unless it ends in it, as in :py:func:`save`. A file that does not say what it holds raises ``ValueError``: one from an early version of the
    library, or one that the library did not write."""
    kind = common.saved_kind(file)
    if kind in _RAGGED:
        return _RAGGED[kind].load(file, use_jax=use_jax)
    if kind in uniform_saving._LOADERS:
        return uniform_saving.load(file, use_jax=use_jax)
    raise ValueError('load: the file %s' % (
        'does not say what it holds: no kind of object is recorded, so it is not one that save writes' if kind is None else
        'holds a saved %s, which this version does not know' % kind))
