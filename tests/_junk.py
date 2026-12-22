# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Junk in the uniform padding, for the shared test helpers.

The helpers that build uniform objects or packed data for many tests put finite junk in the padding by default
(the padding is don't-care: a real value must not depend on it). A test whose subject is the zeros passes
``junk=False`` to the helper. The real slots are read off each object's own masks and mode sizes by this module's
table, never the engine's. The junk is drawn from a private generator keyed to the current test (``rng``), never
from the global stream the tests seed."""
import dataclasses
import os
import zlib

import numpy as np

_DRAWS = ['', 0]                                             # the test the draws belong to, and its draw counter


def rng():
    """The next generator of the current test: keyed to the test's id (``PYTEST_CURRENT_TEST``, its phase stripped)
    and a counter reset when the test changes, so the junk a test sees is the same alone, in any order, and under
    xdist. Never the global ``np.random`` stream (that would shift what the tests draw after it)."""
    test = os.environ.get('PYTEST_CURRENT_TEST', '').rsplit(' (', 1)[0]
    if test != _DRAWS[0]:
        _DRAWS[0], _DRAWS[1] = test, 0
    _DRAWS[1] += 1
    return np.random.default_rng([20261205, zlib.crc32(test.encode()), _DRAWS[1]])


def junk_like(shape, dtype, generator=None):
    """Finite junk of ``shape`` and ``dtype``: a normal draw times ``1e3``, never zero."""
    z = (generator or rng()).standard_normal(shape)
    return (1e3 * np.where(np.abs(z) < 1e-3, 1.0, z)).astype(dtype)


def dirty(x, real, generator=None):
    """``x`` with finite junk where ``real`` is False (a new array of ``x``'s dtype and module)."""
    if x is None or not np.issubdtype(np.dtype(x.dtype), np.inexact):
        return x
    real = np.broadcast_to(real, x.shape)
    if real.all():
        return x
    junk = junk_like(x.shape, np.dtype(x.dtype), generator)
    if type(x).__module__.split('.')[0] in ('jax', 'jaxlib'):
        import jax.numpy as jnp
        return jnp.where(real, x, junk)
    out = np.array(x, copy=True)                          # x's own layout
    out[~real] = junk[~real]
    return out


def edge(xshape, sizes):
    """The real slots of a packed array: the mode axis first, the edge last."""
    m = np.arange(xshape[-1]) < np.asarray(sizes).reshape(-1, 1)
    return np.broadcast_to(m.reshape(m.shape[:1] + (1,) * (len(xshape) - 2) + m.shape[-1:]), xshape)


def packed(array, sizes):
    """A packed per-mode array with finite junk in its edge's padding."""
    return dirty(array, edge(np.shape(array), sizes))


def packed_vectors(pv):
    """A ``PackedVectors`` with finite junk in its edge's padding."""
    return dataclasses.replace(pv, array=packed(pv.array, pv.mode_sizes))


def point_pair(B, G, shape, masks):
    """A uniform point's two supercores with finite junk in their padding (masks: ``(tucker_edge, tt_edge)``)."""
    down, left = np.asarray(masks[0], bool), np.asarray(masks[1], bool)    # (d,)+C+(n,), (d+1,)+C+(r,)
    nC = np.ndim(B) - 3                                    # the stack axes C between d and the core axes
    N = (np.arange(np.shape(B)[-1]) < np.asarray(shape).reshape(-1, 1)).reshape((len(shape),) + (1,) * nC
                                                                                 + (1, np.shape(B)[-1]))
    realB = down[..., :, None] & N
    realG = left[:-1][..., :, None, None] & down[..., None, :, None] & left[1:][..., None, None, :]
    return dirty(B, realB), dirty(G, realG)
