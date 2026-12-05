# K7 DESIGN PROTOTYPE, revision 1 (lean; dev/ only): design B's shared junk, as the build would write it in
# tests/_hostile.py, used by the shared helpers (tests/_fits.py, tests/_derivative_data.py) and by UniformCase.
"""Junk in the uniform padding, for the shared test helpers (design B of K7).

The helpers that build uniform objects or packed data for many tests put junk in the padding by default:
``+inf``, ``-inf`` and ``nan`` in packed data (its padding may hold anything), finite junk in the supercores of a
point (the users' contract: the padding of cores is finite). A test whose subject is the zeros passes ``junk=False``
to the helper. The real slots are read off each object's own masks and mode sizes by this module's table, never the
engine's. The junk is drawn from a private generator (never the global stream the tests seed): each call of
``rng()`` gives the next of a fixed sequence, so a run is reproducible."""
import itertools

import numpy as np

_COUNTER = itertools.count()


def rng():
    return np.random.default_rng([20261205, next(_COUNTER)])


def junk_like(shape, kind, dtype):
    z = rng().standard_normal(shape)
    if kind == 'hostile':
        out = np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))
    else:
        out = 1e3 * np.where(np.abs(z) < 1e-3, 1.0, z)
    return out.astype(dtype)


def dirty(x, real, kind):
    """``x`` with junk where ``real`` is False (a new array of ``x``'s dtype and module)."""
    if x is None or not np.issubdtype(np.dtype(x.dtype), np.inexact):
        return x
    real = np.broadcast_to(real, x.shape)
    if real.all():
        return x
    junk = junk_like(x.shape, kind, np.dtype(x.dtype))
    if type(x).__module__.split('.')[0] in ('jax', 'jaxlib'):
        import jax.numpy as jnp
        return jnp.where(real, x, junk)
    return np.where(real, np.asarray(x), junk)


def edge(xshape, sizes):
    """The real slots of a packed array: the mode axis first, the edge last."""
    m = np.arange(xshape[-1]) < np.asarray(sizes).reshape(-1, 1)
    return np.broadcast_to(m.reshape(m.shape[:1] + (1,) * (len(xshape) - 2) + m.shape[-1:]), xshape)


def packed(array, sizes):
    """A packed per-mode array with ``inf``/``nan`` in its edge's padding."""
    return dirty(array, edge(np.shape(array), sizes), 'hostile')


def packed_vectors(pv):
    import dataclasses
    return dataclasses.replace(pv, array=packed(pv.array, pv.mode_sizes))


def point_pair(B, G, shape, masks):
    """A uniform point's two supercores with finite junk in their padding (masks: ``(tucker_edge, tt_edge)``)."""
    down, left = np.asarray(masks[0], bool), np.asarray(masks[1], bool)    # (d,)+C+(n,), (d+1,)+C+(r,)
    nC = np.ndim(B) - 3                                    # the stack axes C between d and the core axes
    N = (np.arange(np.shape(B)[-1]) < np.asarray(shape).reshape(-1, 1)).reshape((len(shape),) + (1,) * nC
                                                                                 + (1, np.shape(B)[-1]))
    realB = down[..., :, None] & N
    realG = left[:-1][..., :, None, None] & down[..., None, :, None] & left[1:][..., None, None, :]
    return dirty(B, realB, 'finite'), dirty(G, realG, 'finite')
