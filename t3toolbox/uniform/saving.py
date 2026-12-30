# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform objects to a file and back, each with its masks. :py:func:`t3toolbox.save <t3toolbox.saving.save>` and
:py:func:`t3toolbox.load <t3toolbox.saving.load>` do the same for the ragged objects too. The public names are in :py:mod:`t3toolbox.uniform`."""
import os
from typing import BinaryIO, Tuple, Union

import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
import t3toolbox.backend.base.common as common
from t3toolbox.backend.base.type_patterns import match_types
from t3toolbox.uniform.corewise_vectors import UT3CorewiseCotangentSupercores, UT3CorewiseTangentSupercores
from t3toolbox.uniform.tangent_vectors import (UT3BasePointSupercores, UT3CotangentSupercores, UT3FrameMasks, UT3FrameSupercores, UT3TangentSupercores,
                                           _given as _given_of_frame)
from t3toolbox.uniform.tucker_tensor_train import UT3Masks, UT3Supercores, _given

__all__ = ['save', 'load']


# Each object with its masks, matched to one another: what the backend's function for it takes after the file.
def _t3(x: UT3Supercores, masks: Union[UT3Masks, None]):
    match_types(_t3, locals(), who='save')
    return x.supercores, x.shape, _given(x, masks).data


def _corewise(x: Union[UT3CorewiseTangentSupercores, UT3CorewiseCotangentSupercores], masks: UT3Masks):
    match_types(_corewise, locals(), who='save')
    return x.coordinates, x.shape, masks.data


def _frame(x: UT3FrameSupercores, masks: Union[UT3FrameMasks, None]):
    match_types(_frame, locals(), who='save')
    return x.supercores, x.shape, _given_of_frame(x, masks).data


def _base_point(x: UT3BasePointSupercores, masks: Union[UT3FrameMasks, None]):
    match_types(_base_point, locals(), who='save')
    return x.frame.supercores, x.centers, x.shape, _given_of_frame(x.frame, masks).data


def _coordinates(x: Union[UT3TangentSupercores, UT3CotangentSupercores], masks: Union[UT3FrameMasks, None]):
    match_types(_coordinates, locals(), who='save')
    return x.frame.supercores, x.coordinates, x.shape, _given_of_frame(x.frame, masks).data


def save(
        file: Union[str, os.PathLike, BinaryIO],  # path or open file object to write the .npz to
        x: Union[
            UT3Supercores, UT3FrameSupercores, UT3BasePointSupercores, UT3TangentSupercores, UT3CotangentSupercores,
            UT3CorewiseTangentSupercores, UT3CorewiseCotangentSupercores
        ],
        masks: Union[UT3Masks, UT3FrameMasks, None],  # those that x is read through; required; None: every slot is real
) -> None:
    """Save a uniform object of any kind and its masks to one ``.npz`` file, which :py:func:`load` reads. A name gets ``.npz`` added unless it ends in it.
    What stands at a frame is saved with the frame.

    A file holds one object: a second one saved into the same open file hides the first from ``load``.

    A vector or covector of the core space needs its masks, not ``None``: they are those of its point.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> file = os.path.join(tempfile.mkdtemp(), 'x.npz')
    >>> ut3.save(file, x, x_masks)
    >>> y, y_masks = ut3.load(file)
    >>> print(y, ut3.corewise_equal(x, y, x_masks, y_masks))
    UT3Supercores(shape=(4, 5, 6), N=6, n=3, r=2) True

    A tangent vector, with its frame:

    >>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> ut3.save(file, v, masks)
    >>> w, w_masks = ut3.load(file)
    >>> print(type(w).__name__, ut3.tangent_allclose(v, w, masks))
    UT3TangentSupercores True
    """
    if isinstance(x, UT3Supercores):
        ut3_constructors.ut3_save(file, *_t3(x, masks))
    elif isinstance(x, UT3FrameSupercores):
        ufv_operations.ufv_frame_save(file, *_frame(x, masks))
    elif isinstance(x, UT3BasePointSupercores):
        ufv_operations.ufv_base_point_save(file, *_base_point(x, masks))
    elif isinstance(x, (UT3TangentSupercores, UT3CotangentSupercores)):
        ufv_operations.ufv_coordinates_save(file, *_coordinates(x, masks), covector=isinstance(x, UT3CotangentSupercores))
    elif isinstance(x, (UT3CorewiseTangentSupercores, UT3CorewiseCotangentSupercores)):
        ut3_constructors.ut3_corewise_save(file, *_corewise(x, masks), covector=isinstance(x, UT3CorewiseCotangentSupercores))
    else:
        raise TypeError('ut3.save: x is an object of t3toolbox.uniform; got a %s. t3toolbox.save takes the ragged objects too' % type(x).__name__)


def _load_t3(file, use_jax):
    cores, shape, masks = ut3_constructors.ut3_load(file, use_jax=use_jax)
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


def _load_frame(file, use_jax):
    frame, shape, masks = ufv_operations.ufv_frame_load(file, use_jax=use_jax)
    return UT3FrameSupercores(*frame, shape), UT3FrameMasks(*masks)


def _load_base_point(file, use_jax):
    frame, centers, shape, masks = ufv_operations.ufv_base_point_load(file, use_jax=use_jax)
    return UT3BasePointSupercores(UT3FrameSupercores(*frame, shape), centers), UT3FrameMasks(*masks)


def _load_coordinates(file, use_jax, covector=False):
    frame, coordinates, shape, masks = ufv_operations.ufv_coordinates_load(file, use_jax=use_jax, covector=covector)
    return (UT3CotangentSupercores if covector else UT3TangentSupercores)(UT3FrameSupercores(*frame, shape), coordinates), UT3FrameMasks(*masks)


def _load_corewise(file, use_jax, covector=False):
    coordinates, shape, masks = ut3_constructors.ut3_corewise_load(file, use_jax=use_jax, covector=covector)
    return (UT3CorewiseCotangentSupercores if covector else UT3CorewiseTangentSupercores)(coordinates, shape), UT3Masks(*masks)


_LOADERS = {  # by what the file says it holds, the names of the classes that hold their masks
    'UniformTuckerTensorTrain': _load_t3,
    'UT3Frame': _load_frame,
    'UT3BasePoint': _load_base_point,
    'UT3Tangent': _load_coordinates,
    'UT3Cotangent': lambda file, use_jax: _load_coordinates(file, use_jax, covector=True),
    'UT3CorewiseTangent': _load_corewise,
    'UT3CorewiseCotangent': lambda file, use_jax: _load_corewise(file, use_jax, covector=True),
}


def load(
        file:     Union[str, os.PathLike, BinaryIO],  # path or open file object to read the .npz from
        use_jax:  bool = False,                       # the supercores' type
) -> Tuple[
    Union[
        UT3Supercores, UT3FrameSupercores, UT3BasePointSupercores, UT3TangentSupercores, UT3CotangentSupercores,
        UT3CorewiseTangentSupercores, UT3CorewiseCotangentSupercores
    ],
    Union[UT3Masks, UT3FrameMasks],
]:
    """The object and the masks from a file that :py:func:`save` wrote; the file says what kind of object it is. ``use_jax`` makes the supercores jax arrays; the
    masks are numpy arrays either way.

    It also reads the files of the uniform classes that hold their masks, such as ``UniformTuckerTensorTrain.save``. A file of a ragged object raises ``ValueError``:
    :py:func:`t3toolbox.load <t3toolbox.saving.load>` reads both. A file that does not say what it holds, from an early version of the library or not written by it,
    raises ``ValueError`` too. A name gets ``.npz`` added unless it ends in it, as in :py:func:`save`."""
    kind = common.saved_kind(file)
    if kind is None:
        raise ValueError('ut3.load: the file does not say what it holds: no kind of object is recorded, so it is not one that save writes')
    if kind not in _LOADERS:
        then = ', then convert it with from_t3' if kind == 'TuckerTensorTrain' else ''
        raise ValueError('ut3.load: the file holds a saved %s, which is not a uniform object; load it with t3toolbox.load, or %s.load%s' % (kind, kind, then))
    return _LOADERS[kind](file, use_jax)
