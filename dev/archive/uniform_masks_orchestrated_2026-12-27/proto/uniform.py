"""PROTOTYPE of the unbundled uniform T3 (../STATEMENT.md). Stack shape C = () only.

A UniformT3 is two arrays and is a T3 with every slot in use. A Masks is passed beside it where it is needed.
A function of the chain as it is runs on today's library by handing it ALL-TRUE masks of shape (N,)*d: the same
constants for every rank pattern, so nothing recompiles when the ranks change.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

import t3toolbox.uniform_tucker_tensor_train as ut3


def _xnp(*arrays):
    return jnp if any(isinstance(a, jax.Array) for a in arrays) else np


def _is(boundary, word):
    return isinstance(boundary, str) and boundary == word


@dataclass(frozen=True)
class UniformT3:
    """A T3 whose Tucker cores are all (n, N) and whose TT cores are all (r, n, r), legs included."""
    tucker_supercore: object   # (d, n, N)
    tt_supercore:     object   # (d, r, n, r)

    d = property(lambda self: self.tt_supercore.shape[0])
    N = property(lambda self: self.tucker_supercore.shape[-1])
    n = property(lambda self: self.tucker_supercore.shape[-2])
    r = property(lambda self: self.tt_supercore.shape[-1])

    def _lib(self):
        """The same arrays as today's library object with every slot in use."""
        full = ut3.UT3Masks(np.ones((self.d, self.n), bool), np.ones((self.d + 1, self.r), bool))
        return ut3.UniformTuckerTensorTrain(self.tucker_supercore, self.tt_supercore, (self.N,) * self.d, full)

    @staticmethod
    def _of(x):
        return UniformT3(x.tucker_supercore, x.tt_supercore)

    def to_dense(self, left_boundary='ones', right_boundary='ones', shape=None):
        """The dense tensor, (N,)*d, plus an axis of length r for each open leg. With `shape`, the corner
        block of those mode sizes."""
        T = self._lib().to_dense(left_boundary, right_boundary)
        if shape is None:
            return T
        lead = (slice(None),) if _is(left_boundary, 'open') else ()
        return T[lead + tuple(slice(0, Ni) for Ni in shape)]

    def squash_tails(self, left_boundary='ones', right_boundary='ones'):
        """Close each leg with a vector of length r; the closed leg is one slot, slot 0, at the same width."""
        xnp = _xnp(self.tt_supercore, left_boundary, right_boundary)
        e0 = np.eye(self.r)[0]
        cores = list(self.tt_supercore)
        if not _is(left_boundary, 'open'):
            a = np.ones(self.r) if _is(left_boundary, 'ones') else left_boundary
            cores[0] = xnp.einsum('x,a,aib->xib', e0, a, cores[0])
        if not _is(right_boundary, 'open'):
            b = np.ones(self.r) if _is(right_boundary, 'ones') else right_boundary
            cores[-1] = xnp.einsum('aib,b,x->aix', cores[-1], b, e0)
        return UniformT3(self.tucker_supercore, xnp.stack(cores))

    def segment(self, i, j):
        """The sites i, ..., j-1."""
        return UniformT3(self.tucker_supercore[i:j], self.tt_supercore[i:j])

    def concatenate(self, other):
        """The chain self followed by other; the widths must agree."""
        xnp = _xnp(self.tucker_supercore, self.tt_supercore, other.tucker_supercore, other.tt_supercore)
        return UniformT3(xnp.concatenate([self.tucker_supercore, other.tucker_supercore]),
                         xnp.concatenate([self.tt_supercore, other.tt_supercore]))

    def inner(self, other):
        """Hilbert-Schmidt inner product, legs closed with ones."""
        return self._lib().inner(other._lib())

    def norm(self):
        """Hilbert-Schmidt norm, legs closed with ones."""
        return self._lib().norm()

    def apply(self, ww):
        """Contract every mode with vectors, ww of shape (d, W, N)."""
        return self._lib().apply(ut3.PackedVectors(ww, (self.N,) * self.d))

    def direct_sum(self, other):
        """The direct sum of the two chains: every width adds, the legs' too."""
        return UniformT3._of(self._lib().direct_sum(other._lib()))

    def __mul__(self, s):
        """Scale by a number."""
        return UniformT3._of(self._lib() * s)

    __rmul__ = __mul__
    __array_ufunc__ = None

    def __neg__(self):
        """Negate."""
        return self * -1.0

    def reverse(self):
        """Reverse the mode order."""
        return UniformT3._of(self._lib().reverse())

    def masked(self, m):
        """Zeros outside the marked slots."""
        tk, tt, tkm, ttm = self.tucker_supercore, self.tt_supercore, m.tucker_edge_mask, m.tt_edge_mask
        xnp = _xnp(tk, tt, tkm, ttm)
        mode_mask = np.arange(self.N) < np.asarray(m.shape)[:, None]                    # (d, N), static
        return UniformT3(
            xnp.einsum('dnN,dn,dN->dnN', tk, tkm, mode_mask),
            xnp.einsum('dlnr,dl,dn,dr->dlnr', tt, ttm[:-1], tkm, ttm[1:]),
        )


@dataclass(frozen=True)
class Masks:
    """The slots in use on every edge. `shape` (the real mode sizes) is static; the two masks may be traced."""
    shape:            Tuple[int, ...]
    tucker_edge_mask: object   # (d, n) bool
    tt_edge_mask:     object   # (d+1, r) bool

    def tucker_ranks(self):
        """Marked slots per Tucker edge, (d,)."""
        return self.tucker_edge_mask.sum(axis=-1)

    def tt_ranks(self):
        """Marked slots per TT edge, (d+1,)."""
        return self.tt_edge_mask.sum(axis=-1)

    def left_end(self):
        """The mask of the left boundary leg."""
        return self.tt_edge_mask[0]

    def right_end(self):
        """The mask of the right boundary leg."""
        return self.tt_edge_mask[-1]

    def direct_sum(self, other):
        """The masks of the direct sum: joined edge by edge."""
        if self.shape != other.shape:
            raise ValueError('mode sizes differ: %s, %s' % (self.shape, other.shape))
        xnp = _xnp(self.tucker_edge_mask, self.tt_edge_mask, other.tucker_edge_mask, other.tt_edge_mask)
        return Masks(self.shape,
                     xnp.concatenate([self.tucker_edge_mask, other.tucker_edge_mask], axis=-1),
                     xnp.concatenate([self.tt_edge_mask, other.tt_edge_mask], axis=-1))

    def squash_tails(self, left_boundary='ones', right_boundary='ones'):
        """The masks of squash_tails: a closed leg is slot 0, an open one is as it was."""
        xnp = _xnp(self.tt_edge_mask)
        ttm = self.tt_edge_mask
        one = np.arange(ttm.shape[-1])[None] == 0
        left = ttm[:1] if _is(left_boundary, 'open') else one
        right = ttm[-1:] if _is(right_boundary, 'open') else one
        return Masks(self.shape, self.tucker_edge_mask, xnp.concatenate([left, ttm[1:-1], right]))

    def segment(self, i, j):
        """The masks of the sites i, ..., j-1."""
        return Masks(self.shape[i:j], self.tucker_edge_mask[i:j], self.tt_edge_mask[i:j + 1])

    def concatenate(self, other):
        """The masks of the joined chain: at the seam, the slots marked in both."""
        xnp = _xnp(self.tucker_edge_mask, self.tt_edge_mask, other.tucker_edge_mask, other.tt_edge_mask)
        seam = self.tt_edge_mask[-1:] & other.tt_edge_mask[:1]
        return Masks(self.shape + other.shape,
                     xnp.concatenate([self.tucker_edge_mask, other.tucker_edge_mask]),
                     xnp.concatenate([self.tt_edge_mask[:-1], seam, other.tt_edge_mask[1:]]))

    def reverse(self):
        """The masks of the reversed chain."""
        return Masks(self.shape[::-1], self.tucker_edge_mask[::-1], self.tt_edge_mask[::-1])

    @staticmethod
    def prefix(shape, tucker_ranks, tt_ranks, n, r):
        """The first `rank` slots of every edge (host)."""
        return Masks(tuple(int(s) for s in shape),
                     np.arange(n) < np.asarray(tucker_ranks)[:, None],
                     np.arange(r) < np.asarray(tt_ranks)[:, None])

    @staticmethod
    def full(d, N, n, r):
        """Every slot in use (host)."""
        return Masks((N,) * d, np.ones((d, n), bool), np.ones((d + 1, r), bool))


jax.tree_util.register_dataclass(UniformT3, data_fields=['tucker_supercore', 'tt_supercore'], meta_fields=[])
jax.tree_util.register_dataclass(Masks, data_fields=['tucker_edge_mask', 'tt_edge_mask'], meta_fields=['shape'])
