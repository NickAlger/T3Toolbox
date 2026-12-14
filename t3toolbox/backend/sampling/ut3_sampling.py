# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform plain-layer sampling: probe/apply/entries on ut3 data, their corewise derivative, transpose and
Hessian, and the full sum.

Grouped by OBJECT type, deliberately asymmetric with the ragged by-sampling-type modules
(``docs/naming_conventions.md``). The twins of the ragged sampling functions (``ut3_probe``, ``ut3_apply``,
``ut3_entries`` and their ``*_corewise_tangent``, ``*_corewise_transpose``, ``*_corewise_hessian``) take the
ragged functions' signatures, with ``x`` the uniform point's ``.data`` and every per-mode argument packed: the input
jets one array ``(d,)+F_in+W+(N,)``, the entries index one integer array ``(d,)+W``, a probe ``c`` one array
``(d,)+F+W+[K]+C+(N,)``, ``N`` the supercores' padded width
(:py:func:`~t3toolbox.backend.sampling.sampling_variables.frame_padded_width`). Each is one call of the engine
(:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`) and returns the packed form: a probe result is
one array. A ragged point is refused, naming the ragged twin; a ragged per-mode argument is
refused by the engine, naming the packer. The workflow of a backend user: check the ragged data
(:py:mod:`~t3toolbox.backend.sampling.packing`'s checkers), pack once (:py:func:`~t3toolbox.backend.sampling.packing.pack_vectors`,
:py:func:`~t3toolbox.backend.sampling.packing.pack_index`), sample here, unpack a probe result with
:py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors` and the mode sizes ``x[2]``. **A
packed array carries no mode sizes:** one packed for other mode sizes at the same ``N`` is accepted with no error and
read wrongly (its slots beyond a mode's size are dropped, a missing one is read as zero). Keep that precondition:
check the ragged data first (:py:mod:`~t3toolbox.backend.sampling.packing`'s checkers, against
:py:func:`~t3toolbox.backend.sampling.sampling_variables.frame_shape`), or use the frontend's ``PackedVectors``, which carries
them and is checked.

Every function here that calls the engine takes ``left_boundary=`` and ``right_boundary=``, the environment's data at
the two end bonds of the chain (:doc:`/boundary_legs`, "Sampling"): ``'ones'`` (the default), a vector of the leg's
size (one for all, one per base point ``C + (r,)``, or one per sample ``W + C + (r,)``), or ``None``, the leg open.
In the shapes, ``[(r0,)]`` and ``[(rd,)]`` are the open legs, present only where that leg is open: the left one before
a value's own axes, the right one after. A transpose's ``c`` carries them, and its blocks contract them.
"""
import typing as typ

import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
from t3toolbox.backend.base.common import *

__all__ = [
    'ut3_entries',
    'ut3_apply',
    'ut3_probe',
    'ut3_full_sum',
    'ut3_apply_corewise_tangent',
    'ut3_apply_corewise_transpose',
    'ut3_entries_corewise_tangent',
    'ut3_entries_corewise_transpose',
    'ut3_probe_corewise_tangent',
    'ut3_probe_corewise_transpose',
    'ut3_probe_corewise_hessian',
    'ut3_apply_corewise_hessian',
    'ut3_entries_corewise_hessian',
]

# .data[2] is the static int-tuple shape; .data[3] = (tucker_edge_mask, tt_edge_mask) are HOST bool,
# static structure (numpy, never traced); the supercores are xnp.
UT3Data = typ.Tuple[NDArray, NDArray, typ.Tuple[int, ...], typ.Tuple[NDArray, NDArray]]


def ut3_entries(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        index:             NDArray,                      # index^d, packed (d,)+W, an integer dtype (not bool)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # z: ℝ, shape=W+C+[(r0,)]+[(rd,)]
    """Entries of a uniform Tucker tensor train at ``index``: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.entries.t3_entries`, one call of the engine on ``x`` wanting ``z``. ``index`` is one
    integer array ``(d,) + W`` (numpy's multi-index packed: :py:func:`~t3toolbox.backend.sampling.packing.pack_index`)."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_entries', 'entries.t3_entries')
    (z,) = sampling_variables.sampling_variables('entries', x, index, ('z',),
                                                 left_boundary=left_boundary, right_boundary=right_boundary)
    return z


def ut3_apply(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # z: P, shape=F+W+C+[(r0,)]+[(rd,)]
    """Contract a uniform Tucker tensor train with the input jets in all modes: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.apply.t3_apply`, one call of the engine on ``x`` wanting ``z`` (``ww`` packed; one
    array per sample comes out)."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_apply', 'apply.t3_apply')
    (z,) = sampling_variables.sampling_variables('apply', x, ww, ('z',), order=order,
                                                 left_boundary=left_boundary, right_boundary=right_boundary)
    return z


def ut3_probe(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # z: P⊗V_i*, packed (d,)+F+W+C+[(r0,)]+(N,)+[(rd,)]
    """Probe a uniform Tucker tensor train (all modes but one contracted, for each mode in turn): the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.probing.t3_probe`, one call of the engine on ``x`` wanting ``z``. ``ww`` is packed,
    and so is the result: :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors` with
    ``x[2]`` gives the ragged twin's ``d`` arrays."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_probe', 'probing.t3_probe')
    (z,) = sampling_variables.sampling_variables('probe', x, ww, ('z',), order=order,
                                                 left_boundary=left_boundary, right_boundary=right_boundary)
    return z


def ut3_full_sum(
        data:              UT3Data,                      # the point: its .data (B, G, shape, masks), stack C
) -> NDArray:                               # shape=C (a numpy scalar unstacked): the sum over ALL physical modes
    """Sum the represented dense tensor over all physical modes: ``apply`` with all-ones vectors (the engine selects
    the ones' padding away, so ones over ``N`` sum only the real ``Ni``)."""
    sampling_variables._require_layout(data, 'uniform', 'ut3_full_sum', 't3_operations.t3_sum')
    use_jax = tree_contains_jax(data[:2])
    xnp, _, _ = get_backend(True, use_jax)
    d, N = data[0].shape[0], data[0].shape[-1]
    (z,) = sampling_variables.sampling_variables('apply', data, xnp.ones((d, N)), ('z',))   # the mode padding masked
    return z


# ----------------------------------------------------------------- corewise (non-manifold) tangents and transposes
# The forward derivative of a sampling op along raw directions in the point's own supercores, and its gradient
# w.r.t. them (for a uniform core-wise optimizer: Adam, L-BFGS). The transposes return the RAW gradient
# supercores (dB, dG) -- the uniform mirror of the ragged TuckerTensorTrain.*_corewise_transpose raw-tuple
# return.
# The equivalence contract still declares the padding don't-care (every consumer masks on entry --
# ut3_squash_tails included, since 2026-08-22), and the masks, not the values, govern rank.


def ut3_apply_corewise_tangent(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        core_directions:   typ.Tuple[NDArray, NDArray],  # X, (B_dot, G_dot): supercores (d,)+K+C+(...), the point's
                                                         #   sizes
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # J x_dot: P, shape=F+W+K+C+[(r0,)]+[(rd,)]
    """The corewise forward derivative on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.apply.t3_apply_corewise_tangent`, ``J x_dot`` along ``core_directions``. One call
    of the engine on ``x`` wanting ``Jp`` (its raw route); the engine masks the directions with the point's masks."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_apply_corewise_tangent', 'apply.t3_apply_corewise_tangent')
    (Jp,) = sampling_variables.sampling_variables('apply', x, ww, ('Jp',), order=order,
                                                   core_directions=core_directions,
                                                   left_boundary=left_boundary, right_boundary=right_boundary)
    return Jp


def ut3_apply_corewise_transpose(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        c:                 NDArray,                      # P*, shape=F+W+[K]+C+[(r0,)]+[(rd,)]
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        NDArray,                                         # Tucker block: X*, (d,)+[W]+[K]+C+(n,N)
        NDArray,                                         # TT block:     X*, (d,)+[W]+[K]+C+(r,n,r)
]:
    """The corewise transpose on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.apply.t3_apply_corewise_transpose`, the gradient of ``<c, z(x)>`` in the cores (``c``
    an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with the flip of ``c``
    (:py:func:`~t3toolbox.backend.sampling.jets.apply_flip_jet_axes`) held as its seed, ``JtJp_seed``; the output is
    masked by the point's masks."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_apply_corewise_transpose',
                                       'apply.t3_apply_corewise_transpose')
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 0))
    (blocks,) = sampling_variables.sampling_variables('apply', x, ww, ('JtJp',), order=order, held=held,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
    return blocks


def ut3_entries_corewise_tangent(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        index:             NDArray,                      # index^d, packed (d,)+W, an integer dtype (not bool)
        core_directions:   typ.Tuple[NDArray, NDArray],  # X, (B_dot, G_dot): supercores (d,)+K+C+(...), the point's
                                                         #   sizes

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # J x_dot: ℝ, shape=W+K+C+[(r0,)]+[(rd,)]
    """The corewise forward derivative on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.entries.t3_entries_corewise_tangent`, ``J x_dot`` along ``core_directions``. One
    call of the engine on ``x`` wanting ``Jp`` (its raw route); the engine masks the directions with the point's
    masks."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_entries_corewise_tangent',
                                       'entries.t3_entries_corewise_tangent')
    (Jp,) = sampling_variables.sampling_variables('entries', x, index, ('Jp',),
                                                   core_directions=core_directions,
                                                   left_boundary=left_boundary, right_boundary=right_boundary)
    return Jp


def ut3_entries_corewise_transpose(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        index:             NDArray,                      # index^d, packed (d,)+W, an integer dtype (not bool)
        c:                 NDArray,                      # ℝ, shape=W+[K]+C+[(r0,)]+[(rd,)]
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        NDArray,                                         # Tucker block: X*, (d,)+[W]+[K]+C+(n,N)
        NDArray,                                         # TT block:     X*, (d,)+[W]+[K]+C+(r,n,r)
]:
    """The corewise transpose on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.entries.t3_entries_corewise_transpose`, the gradient of ``<c, z(x)>`` in the cores
    (``c`` an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with ``c`` held as its seed,
    ``JtJp_seed`` (no jet axes: ``c`` is its own flip); the output is masked by the point's masks."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_entries_corewise_transpose',
                                       'entries.t3_entries_corewise_transpose')
    held = sampling_variables.HeldVariables(JtJp_seed=c)     # no jet axes: c is its own flip
    (blocks,) = sampling_variables.sampling_variables('entries', x, index, ('JtJp',), held=held,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
    return blocks


def ut3_probe_corewise_tangent(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        core_directions:   typ.Tuple[NDArray, NDArray],  # X, (B_dot, G_dot): supercores (d,)+K+C+(...), the point's
                                                         #   sizes
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> NDArray:                               # J x_dot: P⊗V_i*, packed (d,)+F+W+K+C+[(r0,)]+(N,)+[(rd,)]
    """The corewise forward derivative on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.probing.t3_probe_corewise_tangent`, ``J x_dot`` along ``core_directions``. One call
    of the engine on ``x`` wanting ``Jp`` (its raw route); the engine masks the directions with the point's masks.
    Packed in, packed out, as :py:func:`ut3_probe`."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_probe_corewise_tangent', 'probing.t3_probe_corewise_tangent')
    (Jp,) = sampling_variables.sampling_variables('probe', x, ww, ('Jp',), order=order,
                                                   core_directions=core_directions,
                                                   left_boundary=left_boundary, right_boundary=right_boundary)
    return Jp


def ut3_probe_corewise_transpose(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        c:                 NDArray,                      # P*⊗V_i, packed (d,)+F+W+[K]+C+[(r0,)]+(N,)+[(rd,)]
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        NDArray,                                         # Tucker block: X*, (d,)+[W]+[K]+C+(n,N)
        NDArray,                                         # TT block:     X*, (d,)+[W]+[K]+C+(r,n,r)
]:
    """The corewise transpose on supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.sampling.probing.t3_probe_corewise_transpose`, the gradient of ``<c, z(x)>`` in the cores (``c``
    an element of ``Y``, with no metric, as there). The engine's ``JtJp`` with the flip of ``c``
    (:py:func:`~t3toolbox.backend.sampling.jets.probe_flip_jet_axes`) held as its seed, ``JtJp_seed`` (``ww`` and
    ``c`` packed); the output is masked by the point's masks."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_probe_corewise_transpose',
                                       'probing.t3_probe_corewise_transpose')
    held = sampling_variables.HeldVariables(JtJp_seed=jets._flipped_held(c, order, 1))
    (blocks,) = sampling_variables.sampling_variables('probe', x, ww, ('JtJp',), order=order, held=held,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
    return blocks


# ----------------------------------------------------------- corewise two-holes: the plain kinds' Hessians
# The derivatives of ut3_*_corewise_transpose along raw core directions, one engine call each (Kp): theta and
# theta_hat masked with theta's masks on entry, the output masked on exit.


def ut3_probe_corewise_hessian(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        c:                 NDArray,                      # P*⊗V_i, packed (d,)+F+W+C+[(r0,)]+(N,)+[(rd,)]
        core_directions:   typ.Tuple[NDArray, NDArray],  # X, (B_dot, G_dot): supercores (d,)+K+C+(...), the point's
                                                         #   sizes
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        NDArray,                                         # Tucker block: X*, (d,)+[W]+K+C+(n,N)
        NDArray,                                         # TT block:     X*, (d,)+[W]+K+C+(r,n,r)
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.probing.t3_probe_corewise_hessian`: the core-coordinate Hessian
    of ``theta -> <c, probe(Phi(theta))>`` applied to ``theta_hat``, on supercores (``c`` an element of ``Y``, with no
    metric, as there; it is the Hessian of ``phi_c``, not of a fit, and at ``c = M r`` the term the exact Hessian adds
    to Gauss-Newton). The flip of ``c`` (:py:func:`~t3toolbox.backend.sampling.jets.probe_flip_jet_axes`) is held as
    the engine's seed ``w_tilde``. ``theta`` is masked with its masks, ``theta_hat`` with the SAME masks, ``c`` and
    ``ww`` packed, and the output re-masked; per stack element the real block is the ragged two-hole of the real blocks,
    whatever the padding holds.

    Examples
    --------
    With garbage in every padded slot of the direction, the real block is the ragged two-hole's:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.sampling.packing as packing
    >>> import t3toolbox.backend.sampling.probing as t3p
    >>> import t3toolbox.backend.algebra.ut3_masking as ut3m
    >>> import t3toolbox.backend.sampling.ut3_sampling as ut3s
    >>> np.random.seed(0)
    >>> rng = np.random.default_rng(0)
    >>> shape, W = (4, 5, 3), 6
    >>> theta, direction = (t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> ww, c = ([rng.standard_normal((W, N)) for N in shape] for _ in range(2))
    >>> u = ut3.UniformTuckerTensorTrain.from_t3(theta, N=6, n=4, r=4).data
    >>> ud = ut3.UniformTuckerTensorTrain.from_t3(direction, N=6, n=4, r=4).data
    >>> pad = [1.0 - m for m in ut3m.ut3_apply_masks((np.ones_like(ud[0]), np.ones_like(ud[1]), ud[2], ud[3]))]
    >>> dirty = (ud[0] + 1e3 * pad[0], ud[1] + 1e3 * pad[1])               # garbage in the direction's padding
    >>> KB, KG = ut3s.ut3_probe_corewise_hessian(u, packing.pack_vectors(ww, N=6), packing.pack_vectors(c, N=6), dirty)
    >>> ref = t3p.t3_probe_corewise_hessian(theta.data, ww, c, direction.data)
    >>> all(np.allclose(KG[i][:G.shape[0], :G.shape[1], :G.shape[2]], G) for i, G in enumerate(ref[1]))
    True
    """
    sampling_variables._require_layout(x, 'uniform', 'ut3_probe_corewise_hessian', 'probing.t3_probe_corewise_hessian')
    held = sampling_variables.HeldVariables(w_tilde=jets._flipped_held(c, order, 1))
    (blocks,) = sampling_variables.sampling_variables('probe', x, ww, ('Kp',), order=order, held=held,
                                                       core_directions=core_directions,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
    return blocks


def ut3_apply_corewise_hessian(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        c:                 NDArray,                      # P*, shape=F+W+C+[(r0,)]+[(rd,)]
        core_directions:   typ.Tuple[NDArray, NDArray],  # X, (B_dot, G_dot): supercores (d,)+K+C+(...), the point's
                                                         #   sizes
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        NDArray,                                         # Tucker block: X*, (d,)+[W]+K+C+(n,N)
        NDArray,                                         # TT block:     X*, (d,)+[W]+K+C+(r,n,r)
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.apply.t3_apply_corewise_hessian` (``theta`` and ``theta_hat``
    masked with ``theta``'s masks, ``ww`` packed, the flip of ``c`` held as ``w_tilde``, the output re-masked), as
    :py:func:`ut3_probe_corewise_hessian`: the Hessian of ``phi_c``, not of a fit."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_apply_corewise_hessian', 'apply.t3_apply_corewise_hessian')
    held = sampling_variables.HeldVariables(w_tilde=jets._flipped_held(c, order, 0))
    (blocks,) = sampling_variables.sampling_variables('apply', x, ww, ('Kp',), order=order, held=held,
                                                       core_directions=core_directions,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
    return blocks


def ut3_entries_corewise_hessian(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        index:             NDArray,                      # index^d, packed (d,)+W, an integer dtype (not bool)
        c:                 NDArray,                      # ℝ, shape=W+C+[(r0,)]+[(rd,)]
        core_directions:   typ.Tuple[NDArray, NDArray],  # X, (B_dot, G_dot): supercores (d,)+K+C+(...), the point's
                                                         #   sizes
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        NDArray,                                         # Tucker block: X*, (d,)+[W]+K+C+(n,N)
        NDArray,                                         # TT block:     X*, (d,)+[W]+K+C+(r,n,r)
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.sampling.entries.t3_entries_corewise_hessian` (``index`` one integer
    array ``(d,) + W``; the one-hot vectors are never formed: the kernel gathers and scatters columns; ``c`` held as
    ``w_tilde``, its own flip), as :py:func:`ut3_apply_corewise_hessian`: the Hessian of ``phi_c``, not of a fit."""
    sampling_variables._require_layout(x, 'uniform', 'ut3_entries_corewise_hessian',
                                       'entries.t3_entries_corewise_hessian')
    held = sampling_variables.HeldVariables(w_tilde=c)       # no jet axes: c is its own flip
    (blocks,) = sampling_variables.sampling_variables('entries', x, index, ('Kp',), held=held,
                                                       core_directions=core_directions,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
    return blocks

