"""PROTOTYPE: rank continuation over the unbundled uniform T3 (../STATEMENT.md). Stack shape C = () only.

    choose new ranks      continuation_ranks(u, m, ...)        the library's rule on the spectra of the edges
    wider arrays          widened(u, n=, r=),  widened_masks(m, n=, r=)
    higher ranks          with_ranks(m, tucker_ranks, tt_ranks)
    the same T3 there     u.masked(m), used with the new masks                (no function of its own)

A rank increase is  u = u.masked(m); m = with_ranks(m, ...): the newly marked slots hold zeros.
"""
import numpy as np
import jax
import jax.numpy as jnp

import t3toolbox.backend.algebra.ranks as ranks

from uniform import UniformT3, Masks
from functions import t3svd


@jax.jit
def _spectra(u, m):
    """The spectra of every edge at the input widths, and how many values of each are real: the T3-SVD, no caps."""
    _, m2, ss_tucker, ss_tt = t3svd(u, m, u.n, u.r)
    return ss_tucker, ss_tt, m2.tucker_ranks(), m2.tt_ranks()


def edge_singular_values(u, m):
    """The singular values of every edge of (u, m), descending: (ss_tucker (d, n), ss_tt (d+1, r)), zeros after the
    last. The masks may be traced."""
    ss_tucker, ss_tt, n_count, r_count = _spectra(u, m)
    return (ss_tucker * (jnp.arange(u.n) < n_count[:, None]),
            ss_tt * (jnp.arange(u.r) < r_count[:, None]))


def cut_spectra(u, m):
    """Host: the spectra as the library's ragged t3svd gives them, d and d+1 arrays of the lengths of the ranks."""
    ss_tucker, ss_tt, n_count, r_count = (np.asarray(a) for a in _spectra(u, m))
    return ([s[:k] for s, k in zip(ss_tucker, n_count)],
            [s[:k] for s, k in zip(ss_tt, r_count)])


def continuation_ranks(u, m, tau=10.0, n_chunk=1, max_grow=None, kappa_guard=1e12):
    """The ranks to grow to next, (tucker_ranks, tt_ranks): TuckerTensorTrain.continuation_ranks of (u, m). Host.

    The rule is the library's, and so are its conventions: ranks returned unchanged mean stop."""
    return ranks.compute_continuation_ranks(
        m.shape, *cut_spectra(u, m), tau=tau, n_chunk=n_chunk, max_grow=max_grow, kappa_guard=kappa_guard)


def _traced(*things):
    return any(isinstance(a, jax.core.Tracer) for a in jax.tree.leaves(things))


def widened(u, n=None, r=None):
    """u with zero slots appended up to widths n, r on every edge, the legs included."""
    n, r = u.n if n is None else n, u.r if r is None else r
    if n < u.n or r < u.r:
        raise ValueError('widened: widths (%d, %d) cannot shrink to (%d, %d)' % (u.n, u.r, n, r))
    dn, dr = n - u.n, r - u.r
    return UniformT3(jnp.pad(jnp.asarray(u.tucker_supercore), ((0, 0), (0, dn), (0, 0))),
                     jnp.pad(jnp.asarray(u.tt_supercore), ((0, 0), (0, dr), (0, dn), (0, dr))))


def widened_masks(m, n=None, r=None):
    """The masks of widened: the new slots are unmarked."""
    xnp = jnp if _traced(m) else np
    tk, tt = xnp.asarray(m.tucker_edge_mask), xnp.asarray(m.tt_edge_mask)
    n, r = tk.shape[-1] if n is None else n, tt.shape[-1] if r is None else r
    if n < tk.shape[-1] or r < tt.shape[-1]:
        raise ValueError('widened_masks: widths cannot shrink')
    return Masks(m.shape,
                 xnp.pad(tk, ((0, 0), (0, n - tk.shape[-1]))),
                 xnp.pad(tt, ((0, 0), (0, r - tt.shape[-1]))))


def with_ranks(m, tucker_ranks, tt_ranks):
    """m with more slots marked, up to the given ranks, on the Tucker edges and the interior TT edges.

    An edge gains its lowest unmarked slots: prefix masks stay prefixes, and a gap is filled first. No slot is ever
    unmarked: an edge asked for fewer than it has keeps them. The two legs are left as they are, so tt_ranks[0] and
    tt_ranks[d] are not read. Masks and ranks may be traced; where concrete, a rank above its width raises."""
    traced = _traced(m, tucker_ranks, tt_ranks)
    xnp = jnp if traced else np
    tk, tt = xnp.asarray(m.tucker_edge_mask), xnp.asarray(m.tt_edge_mask)
    want_n, want_r = xnp.asarray(tucker_ranks), xnp.asarray(tt_ranks)[1:-1]
    if not traced and (want_n.max() > tk.shape[-1] or want_r.max(initial=0) > tt.shape[-1]):
        raise ValueError('with_ranks: ranks %s / %s do not fit the widths n = %d, r = %d; first make the T3 and the '
                         'masks wider (widened, widened_masks)' % (tuple(tucker_ranks), tuple(tt_ranks),
                                                                   tk.shape[-1], tt.shape[-1]))

    def mark(mask, rank):
        free = ~mask
        return mask | (free & (xnp.cumsum(free, axis=-1) <= (rank - mask.sum(axis=-1))[:, None]))

    return Masks(m.shape, mark(tk, want_n), xnp.concatenate([tt[:1], mark(tt[1:-1], want_r), tt[-1:]]))
