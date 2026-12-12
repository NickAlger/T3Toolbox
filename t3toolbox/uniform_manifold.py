# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform tangent + manifold layer.

Mirrors the ragged :py:mod:`t3toolbox.manifold` on the uniform (stacked-supercore + boolean-mask)
representation. Holds:

- :py:class:`UT3Tangent` -- the structural bundle ``(UT3Frame, UT3Variations)`` (the ``K``/``C`` stack
  inferred from the pair), the vector-space ops, the raw coordinate inner/norm, the (delegating) validity
  checkers, the constructors, ``reverse``, the doubled-rank ``to_ut3``/``to_dense``, ``gauge_residual`` /
  ``is_gauged``, the cross-layer converters, and the stack/unstack tree conversions;
- :py:class:`UniformManifoldGeometry` / :py:class:`UniformCorewiseGeometry` -- the stateless
  geometry bundles (``frame`` / ``randn`` / ``project`` / ``inner`` / ``norm`` / ``retract`` ...) mirroring
  the ragged ``MANIFOLD`` / ``COREWISE``, behind the per-element safe-mode preconditions, with the module
  singletons :py:data:`UNIFORM_MANIFOLD` / :py:data:`UNIFORM_COREWISE`.

"""
from __future__ import annotations

import numpy as np
import typing as typ
import t3toolbox.backend.base.common as common
import functools as ft
from dataclasses import dataclass

import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.frame_variations_format as bvf
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.algebra.uniform_padded_frames as uniform_padded_frames
import t3toolbox.backend.sampling.utv_sampling as utv_sampling
from t3toolbox.backend.base.common import *

__all__ = [
    'UT3Tangent',
    'UniformManifoldGeometry',
    'UniformCorewiseGeometry',
    'UNIFORM_MANIFOLD',
    'UNIFORM_COREWISE',
]


def _broadcast_variation_masks_over_K(
        masks:  ubv.UT3VariationsMasks,  # gauge-shifted variation masks, each (d,)  +C+(size,)
        K:      typ.Tuple[int, ...],     # tangent stack to prepend (outer)
) -> ubv.UT3VariationsMasks:             # masks broadcast constant along K, each (d,)+K+C+(size,)
    """Broadcast variation rank masks over an outer tangent stack ``K`` (constant along it).

    A ``K``-stacked zero tangent is a bundle of ``K`` tangent vectors at one frame, so each tangent
    carries the *same* gauge masks -- the frame's masks replicated (constant) along ``K``. Masks are host
    numpy (static aux), so this stays on ``np`` (see CLAUDE.md: supercores -> ``xnp``, masks -> ``np``).
    """
    K = tuple(K)

    def b(m):  # insert |K| size-1 axes after the leading mode (d) axis, then broadcast to (d,)+K+C+(size,)
        return np.broadcast_to(m.reshape(m.shape[:1] + (1,) * len(K) + m.shape[1:]),
                               m.shape[:1] + K + m.shape[1:])

    return ubv.UT3VariationsMasks(b(masks.variations_down_mask), b(masks.variations_up_mask),
                                  b(masks.variations_left_mask), b(masks.variations_right_mask))


def _ut3frame_from_data(bd) -> ubv.UT3Frame:        # bd = (down, up, left, right, shape, masks_tuple)
    return ubv.UT3Frame(bd[0], bd[1], bd[2], bd[3], bd[4], ubv.UT3FrameMasks(*bd[5]))


def _ut3variations_from_data(vd) -> ubv.UT3Variations:  # vd = (tkv, ttv, shape, masks_tuple)
    return ubv.UT3Variations(vd[0], vd[1], vd[2], ubv.UT3VariationsMasks(*vd[3]))


def _flatten_tangents(tree) -> typ.List['UT3Tangent']:
    """Flatten an array-like tree of UT3Tangents (nested tuples) into a flat list of leaves."""
    if isinstance(tree, UT3Tangent):
        return [tree]
    out = []
    for sub in tree:
        out.extend(_flatten_tangents(sub))
    return out


# ---- The operand scale of the safe-mode gauge check. The uniform tangent (UT3Tangent) exposes `_gauge_scale` (the cached-property slot, None = a leaf), `corewise_norm()` (per K+C element;
# masked for uniform) and `.variations.data[:2]` (the variation arrays). The scale is RECORDED into the result's
# instance __dict__ -- the slot functools.cached_property itself fills, which a frozen dataclass permits -- so the
# dataclass stays cores-only and the scale is neither a pytree leaf nor aux (a jax round-trip drops it: the
# rebuilt tangent is a leaf, measured self-relative -- conservative). Recorded only with checks active (safe
# mode, eager): it serves the safe-mode check alone, so unsafe()/a trace pays nothing.

def _operand_gauge_scale(t) -> NDArray:  # shape = t.stack_shape (K+C)
    """The scale ``t`` contributes as an operand: its recorded operand scale, or (a leaf) its own norm."""
    s = t._gauge_scale
    return t.corewise_norm() if s is None else s


def _record_gauge_scale(t, scale):
    """Write ``scale`` into ``t``'s (fresh, still unread) ``_gauge_scale`` cached-property slot; return ``t``."""
    vars(t)['_gauge_scale'] = scale
    return t


def _record_sum_gauge_scale(out, a, b):
    """``out = a +- b``: record ``max(scale(a), scale(b))`` per ``K+C`` element on ``out``."""
    if safety.checks_active(a.variations.data[:2], b.variations.data[:2]):
        sa, sb = _operand_gauge_scale(a), _operand_gauge_scale(b)
        xnp, _, _ = get_backend(False, tree_contains_jax((sa, sb)))
        _record_gauge_scale(out, xnp.maximum(sa, sb))
    return out


def _record_scaled_gauge_scale(out, a, c):
    """``out = c a``: record ``|c| scale(a)`` -- only when ``a`` carries an operand scale (a scaled leaf is a leaf:
    its own norm is exactly ``|c| ||a||``) and ``c`` is a scalar."""
    s = a._gauge_scale
    if s is not None and np.ndim(c) == 0 and safety.checks_active(a.variations.data[:2], c):
        _record_gauge_scale(out, abs(c) * s)
    return out


def _record_stacked_gauge_scale(out, leaves):
    """``out = stack_tangents(leaves)``: stack the leaves' operand scales into ``out``'s ``K+C`` (row-major, the
    leaves' flatten order) -- only when some leaf carries one (an all-leaf stack stays self-relative per element,
    exactly as before)."""
    if (any(t._gauge_scale is not None for t in leaves)
            and safety.checks_active(*(t.variations.data[:2] for t in leaves))):
        scales = [_operand_gauge_scale(t) for t in leaves]
        xnp, _, _ = get_backend(False, tree_contains_jax(scales))
        _record_gauge_scale(out, xnp.reshape(xnp.stack(scales), out.stack_shape))
    return out



@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3Tangent(common.ExplicitEquality):
    """Tangent vector to the uniform manifold of fixed-rank Tucker tensor trains (uniform analog of
    :py:class:`~t3toolbox.frame_variations_format.T3Tangent`).

    A ``UT3Tangent`` bundles a :py:class:`~t3toolbox.uniform_frame_variations_format.UT3Frame` (the frame
    at the base point where the tangent space is attached) with a
    :py:class:`~t3toolbox.uniform_frame_variations_format.UT3Variations` (the tangent direction in that
    frame). The ``K``/``C`` stack split (extra tangent stack ``K`` over the shared frame stack ``C``) is
    **inferred** from the pair -- the variation stack is ``K + C`` and the frame stack is ``C`` -- never
    stored (split-agnostic stacking).

    Like the ragged class, the metric lives on the *geometry*, not here; this exposes only the **raw
    coordinate** :py:meth:`corewise_inner` / :py:meth:`corewise_norm` (no Hilbert-Schmidt claim), computed
    on the **real (masked)** content of the variations.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_frame_variations_format as ubv
    >>> import t3toolbox.uniform_manifold as ut3m
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
    >>> frame, variations = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))
    >>> v = ut3m.UT3Tangent(frame, variations)
    >>> print(v.shape, v.stack_shape)
    (10, 11, 12) ()
    >>> print(bool(v.is_orthogonal()))   # frame from ut3_orthogonal_representations is orthogonal
    True
    >>> w = 2.0 * v - v                  # linear algebra stays in the same tangent space
    >>> print(bool(w.allclose(v)))       # (2v - v) == v
    True
    """
    frame:      ubv.UT3Frame
    variations: ubv.UT3Variations

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Validate this tangent: both components well-formed and a compatible (frame, variations) pair.

        Runs ``frame.validate()`` + ``variations.validate()`` + the bv-pair compatibility check
        (:py:func:`~t3toolbox.uniform_frame_variations_format.check_ufv_pair`, which permits an extra
        tangent stack ``K``). Structural only (shapes / ranks / masks; masks are host numpy), so it is
        safe in ``__post_init__`` and under jit/pytree tracing.
        """
        self.frame.validate()
        self.variations.validate()
        ubv.check_ufv_pair(self.frame, self.variations)

    def align_padded(
            self,
            split:         typ.Tuple[int, int],                                       # (Na, Rb), from UT3Frame.padded

            tucker_ranks:  typ.Optional[typ.Union[typ.Sequence[int], NDArray]] = None,   # len=d or HOST int (d,)+C, output; None = the frame's own
            tt_ranks:      typ.Optional[typ.Union[typ.Sequence[int], NDArray]] = None,   # len=d+1 or HOST int (d+1,)+C; None = the frame's own

            sharing:       typ.Optional[typ.Sequence] = None,                         # len=d group labels; None = unshared
            update:        typ.Collection[str] = ('D', 'U', 'L', 'R'),                # as T3Tangent.align_padded
    ) -> typ.Tuple[
        'ubv.UT3Frame',   # the aligned frame, block layout, new blocks real-first
        NDArray,          # movement, shape = frame stack C
    ]:
        """One alignment step of this tangent's block-layout padded frame: the uniform twin of
        :py:meth:`~t3toolbox.frame_variations_format.T3Tangent.align_padded`. The old blocks are the leading ``split = (Na, Rb)``
        slots (:py:meth:`~t3toolbox.uniform_frame_variations_format.UT3Frame.padded` returns it); the new blocks come
        out real-first at the output counts' widths. It works on block-layout frames only, where the old blocks are
        the leading slots; a compacted frame (the loop twin's output) has no split. See :doc:`/aligned_padded_frame`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_frame_variations_format as ubv
        >>> import t3toolbox.uniform_manifold as ut3m
        >>> np.random.seed(0)
        >>> x_old = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1)))
        >>> F, split = ubv.UT3Frame.padded(x_old, (3, 4, 3), (1, 3, 3, 1))
        >>> hint = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 5), (5, 6, 5), (1, 5, 5, 1)))
        >>> v = ut3m.UNIFORM_MANIFOLD.project_ambient(F, hint)
        >>> F1, movement = v.align_padded(split)
        >>> bool(F1.is_orthogonal()), float(movement) > 0
        (True, True)
        """
        frame, movement = uniform_padded_frames.utv_align_padded_frame(
            self.frame.data, self.variations.data, split, tucker_ranks, tt_ranks, sharing=sharing, update=update)
        return ubv._frame_of(frame), movement

    def __repr__(self) -> str:
        return (f"UT3Tangent(shape={self.shape}, tucker_ranks={self.frame.down_ranks}, "
                f"tt_ranks={self.frame.left_ranks}, tangent_stack={self.tangent_stack_shape}, "
                f"frame_stack={self.frame_stack_shape})")

    # ------------------------------------------------------------- structure (K/C inferred from the pair)
    @ft.cached_property
    def d(self) -> int:
        return self.frame.d

    @ft.cached_property
    def shape(self) -> typ.Tuple[int, ...]:
        return self.frame.shape

    @ft.cached_property
    def frame_stack_shape(self) -> typ.Tuple[int, ...]:
        """Frame stack ``C``: the batch of base points, shared with the frame (``frame.stack_shape``)."""
        return self.frame.stack_shape

    @ft.cached_property
    def tangent_stack_shape(self) -> typ.Tuple[int, ...]:
        """Tangent stack ``K``: the extra *outer* batch of tangent vectors sharing this frame.

        The part of the variation stack that exceeds the frame stack (often empty). The variation
        supercores are stacked ``(d,) + K + C + (core,)`` -- extra axes outermost, frame stack inner.
        """
        full = self.variations.stack_shape
        return full[:len(full) - len(self.frame_stack_shape)]

    @ft.cached_property
    def stack_shape(self) -> typ.Tuple[int, ...]:
        """Full stack ``K + C`` (``tangent_stack_shape + frame_stack_shape``), outer-to-inner."""
        return self.variations.stack_shape

    @ft.cached_property
    def structure(self):
        """The frame's per-element structure tuple (ranks are arrays over the frame stack ``C``).

        ``(shape, down_ranks, up_ranks, left_ranks, right_ranks, stack_shape)``."""
        return self.frame.structure

    @ft.cached_property
    def data(self) -> typ.Tuple[ubv.UT3Frame, ubv.UT3Variations]:
        return self.frame, self.variations

    def to_jax(self) -> 'UT3Tangent':
        """Copy with frame and variation supercores converted to jax arrays (masks stay host numpy)."""
        return UT3Tangent(self.frame.to_jax(), self.variations.to_jax())

    def to_numpy(self) -> 'UT3Tangent':
        """Copy with frame and variation supercores converted to numpy arrays."""
        return UT3Tangent(self.frame.to_numpy(), self.variations.to_numpy())

    def copy(self) -> 'UT3Tangent':
        """Deep copy (copies the frame and variation supercores)."""
        return UT3Tangent(self.frame.copy(), self.variations.copy())

    @ft.cached_property
    def contains_jax(self) -> bool:
        """True if any frame or variation supercore is a jax array."""
        return self.frame.contains_jax or self.variations.contains_jax

    # ------------------------------------------------------------- linear algebra (fixed-rank vector space)
    def _check_same_tangent_space(self, other: 'UT3Tangent') -> None:
        # STRUCTURAL (always): matching stack (K+C) and rank masks (the uniform stratum / variety point).
        # Masks are host numpy, so these are cheap and valid under jit.
        if self.stack_shape != other.stack_shape:
            raise ValueError(
                'Tangent vectors have different stack shapes; elementwise linear algebra requires '
                'matching stacks (same tangent stack K over the shared frame stack C).\n'
                + str(self.stack_shape) + ' = self.stack_shape != other.stack_shape = ' + str(other.stack_shape))
        if self.variations.masks != other.variations.masks:
            raise ValueError(
                'Tangent vectors have different rank masks (different strata of the determinantal '
                'variety, i.e. different tangent spaces).')
        # NUMERICAL (skippable): are these the same frame? The `is` fast-path keeps the common eager case
        # O(1); the value compare runs only when the objects differ, e.g. a jit round-trip reconstructs a
        # value-equal frame. Skips under safety.unsafe() and under a jax trace. The supercores are MASKED
        # first: the tangent space depends only on real content, so frames identical up to
        # don't-care padding are the SAME frame -- safety.frames_equal only ever sees real content.
        if not (self.frame is other.frame
                or safety.frames_equal_or_skip(ufv_masking.ufv_apply_frame_masks(self.frame.data),
                                               ufv_masking.ufv_apply_frame_masks(other.frame.data))):
            raise ValueError(
                'Tangent vectors are in different tangent spaces (their frames are not the same frame).\n'
                'Linear algebra between tangent vectors requires the same frame; run inside '
                'safety.unsafe() to skip this numerical check.')

    def __add__(self, other: 'UT3Tangent') -> 'UT3Tangent':
        """Add tangent vectors. Requires the same frame + matching stack/masks (same tangent space). The sum
        records its operands' scale for the safe-mode gauge check (:py:attr:`gauge_residual`)."""
        self._check_same_tangent_space(other)
        return _record_sum_gauge_scale(UT3Tangent(self.frame, self.variations + other.variations), self, other)

    def __sub__(self, other: 'UT3Tangent') -> 'UT3Tangent':
        """Subtract tangent vectors. Requires the same frame + matching stack/masks. The difference records its
        operands' scale for the safe-mode gauge check (:py:attr:`gauge_residual`)."""
        self._check_same_tangent_space(other)
        return _record_sum_gauge_scale(UT3Tangent(self.frame, self.variations - other.variations), self, other)


    def corewise_equal(
            self,
            other: 'UT3Tangent',
    ) -> bool:
        """Bitwise equality of the stored representation -- frame and variations, each on its real
        slots (the padding is not compared; ``False`` on any mismatch, never raises)."""
        return (type(other) is type(self) and self.frame.corewise_equal(other.frame)
                and self.variations.corewise_equal(other.variations))

    def __mul__(self, scalar) -> 'UT3Tangent':
        """Scale a tangent vector by a scalar (the base point is unchanged; a recorded operand scale is carried
        along, times ``|scalar|``)."""
        return _record_scaled_gauge_scale(UT3Tangent(self.frame, self.variations * scalar), self, scalar)

    __rmul__ = __mul__

    def __neg__(self) -> 'UT3Tangent':
        return _record_scaled_gauge_scale(UT3Tangent(self.frame, -self.variations), self, -1.0)

    def corewise_inner(self, other: 'UT3Tangent') -> NDArray:  # shape = stack_shape (K+C); scalar unstacked
        """The raw corewise (coordinate) dot of two tangents' variations -- **not** the HS inner product.

        Computed on the **real (masked)** content, vectorized over the stack: returns an array of shape
        :py:attr:`stack_shape` (``K + C``), one dot per stacked tangent (a scalar when unstacked). The
        same-tangent-space precondition is checked. It equals Hilbert-Schmidt only on an orthonormal,
        gauged frame; for that semantic use the (forthcoming) manifold geometry's ``inner``.
        """
        self._check_same_tangent_space(other)
        return utv_operations.utv_corewise_inner(
            self.variations.data, other.variations.data, len(self.stack_shape))

    def corewise_norm(self) -> NDArray:  # shape = stack_shape (K+C); scalar unstacked
        """The raw corewise (coordinate) norm of the variations (masked content) -- **not** the HS norm.

        Vectorized over the stack: an array of shape :py:attr:`stack_shape` (``K + C``), one norm per
        stacked tangent (scalar when unstacked)."""
        xnp, _, _ = get_backend(True, self.contains_jax)
        return xnp.sqrt(self.corewise_inner(self))

    def absorb_weights(self, weights: 'ubv.UT3FrameWeights') -> 'UT3Tangent':
        """Absorb the metric ``weights`` into this tangent's **variation** supercores (``up``->V,
        ``down``/``left``/``right``->H), returning the weighted tangent **at the same frame**. Its
        :py:meth:`corewise_norm` equals :py:meth:`weighted_norm`.

        **Warning -- the result is not gauged.** Scaling the variation coordinates breaks the gauge
        conditions (the frame's orthogonality is untouched), so the returned tangent is a *coordinate*
        reweighting: :py:meth:`corewise_norm` / :py:meth:`corewise_inner` are correct on it, but the
        Hilbert-Schmidt geometry needs a gauged tangent. Re-gauge with ``project_oblique`` if you need HS
        semantics. Uniform twin of :py:meth:`~t3toolbox.frame_variations_format.T3Tangent.absorb_weights`.
        """
        ubv.check_ufw_pair(self.frame, weights)
        return UT3Tangent(self.frame, ubv.ufv_absorb_weights(self.variations, weights))

    def weighted_norm(self, weights: 'ubv.UT3FrameWeights') -> NDArray:  # shape = stack_shape (K+C)
        """The **weighted** (Grasedyck-Kramer) coordinate norm: absorb the metric into the variation
        supercores and take the coordinate norm. The frame stays orthonormal (untouched), so this is
        ``O(ranks)``. Vectorized over the stack (returns shape ``K + C``).

        The inserted diagonal is **squared** by the norm, so ``weights = 1/sigma`` penalises by
        ``1/sigma^2``. As with :py:meth:`corewise_norm` this is the coordinate metric (= HS on an
        orthonormal, gauged frame). ``weights`` is frame-like: its stack must equal the frame's ``C``
        (checked -- :py:func:`~t3toolbox.uniform_frame_variations_format.check_ufw_pair`), and it
        broadcasts over ``K``. Backend twin:
        :py:func:`~t3toolbox.backend.algebra.utv_operations.ufv_weighted_norm`.
        """
        ubv.check_ufw_pair(self.frame, weights)
        return utv_operations.ufv_weighted_norm(self.variations.data, weights.data,
                                                len(self.stack_shape))

    def weighted_inner(self, other: 'UT3Tangent',
                       weights: 'ubv.UT3FrameWeights') -> NDArray:  # shape = stack_shape (K+C)
        """The **weighted** coordinate inner product ``<absorb(W, self), absorb(W, other)>`` w.r.t. one
        metric ``weights``. The same-tangent-space precondition is checked, as is the frame-like stack of
        ``weights``; vectorized over the stack (returns shape ``K + C``). Backend twin:
        :py:func:`~t3toolbox.backend.algebra.utv_operations.ufv_weighted_inner`."""
        self._check_same_tangent_space(other)
        ubv.check_ufw_pair(self.frame, weights)
        return utv_operations.ufv_weighted_inner(self.variations.data, other.variations.data,
                                                 weights.data, len(self.stack_shape))

    def normalized(self) -> 'UT3Tangent':
        """Unit-norm rescaling ``self / self.corewise_norm()``, vectorized over the stack (each stacked
        tangent scaled by its own norm; the base point unchanged)."""
        inv = 1.0 / self.corewise_norm()                     # shape = stack_shape (K+C)
        n_stack = len(self.stack_shape)

        def scale(sc):  # align inv (shape = stack) to the supercore stack axes 1 .. 1+n_stack
            s = inv.reshape((1,) + self.stack_shape + (1,) * (sc.ndim - 1 - n_stack))
            return sc * s

        tkv, ttv = self.variations.supercores
        scaled = ubv.UT3Variations(scale(tkv), scale(ttv), self.variations.shape, self.variations.masks)
        return UT3Tangent(self.frame, scaled)

    def allclose(
            self,
            other:  'UT3Tangent',  # at the SAME frame (checked, like __sub__)

            rtol:   typ.Optional[float] = None,  # None: the ambient jax-aware default (safety.comparison_rtol)
            atol:   float = 0.0,
    ) -> NDArray:  # bool array, shape = stack_shape (K+C); scalar when unstacked
        """``True`` (per stack element) if ``other`` is the same tangent vector as ``self`` at the same frame.

        Checks ``||self - other|| <= atol + rtol * max(||self||, ||other||)`` via
        :py:meth:`corewise_norm` (masked; padding don't-care), **per stacked element** (reduce with
        ``.all()``). The same-frame precondition is checked (by ``-``, as for arithmetic). Bitwise
        (frame AND variations, on the real slots): :py:meth:`corewise_equal`; ``==`` is intentionally
        not defined -- say which you mean."""
        if rtol is None:
            rtol = safety.comparison_rtol(self.variations.supercores + other.variations.supercores)
        use_jax = common.tree_contains_jax(self.variations.supercores + other.variations.supercores)
        xnp, _, _ = common.get_backend(True, use_jax)
        dn = (self - other).corewise_norm()
        rn = xnp.maximum(self.corewise_norm(), other.corewise_norm())   # xnp: jit-safe
        return dn <= atol + rtol * rn

    # ------------------------------------------------------------- validity checkers (delegate to UT3Frame)
    @ft.cached_property
    def minimal_ranks(self):
        """Structural minimal ranks of this tangent's base point, **per frame-stack element** (the ranks
        vary across the stack). See :py:meth:`UT3Frame.minimal_ranks`."""
        return self.frame.minimal_ranks

    @ft.cached_property
    def tangent_space_dimension(self):  # int (unstacked) or int array of shape = frame stack C
        """Dimension of the tangent space at this base point (= the fixed-rank manifold dimension),
        **per frame-stack element** ``C`` (the ``K`` vectors share the frame, hence the same tangent space).

        An ``int`` when unstacked (``C == ()``), else an int array of shape ``C``. Computed from the
        structurally-minimal ranks (gauge already quotiented); see
        :py:func:`~t3toolbox.backend.algebra.ranks.compute_manifold_dim`. Masks are host numpy, so the ranks --
        and this dimension -- are host quantities (a small loop over the frame stack, computed once)."""
        down = np.asarray(self.frame.down_ranks)    # (d,)   + C
        left = np.asarray(self.frame.left_ranks)    # (d+1,) + C
        C = self.frame_stack_shape

        def dim_at(idx):  # idx: an index tuple into C
            sel = (slice(None),) + idx
            tucker_ranks = tuple(int(n) for n in down[sel])
            tt_ranks = tuple(int(r) for r in left[sel])
            return ranks.compute_manifold_dim(self.shape, tucker_ranks, tt_ranks)

        if C == ():
            return dim_at(())
        out = np.empty(C, dtype=int)
        for idx in np.ndindex(*C):
            out[idx] = dim_at(idx)
        return out

    @ft.cached_property
    def has_minimal_ranks(self) -> NDArray:  # bool array, shape = frame stack C (scalar unstacked)
        """True (per frame-stack element) if this tangent's frame has **structurally** minimal ranks. See
        :py:meth:`UT3Frame.has_minimal_ranks`. Minimal rank is *not* a correctness precondition for the
        tangent ops (see the contract catalog); for the numerical check see
        :py:meth:`has_numerically_minimal_ranks`. Not enforced at construction."""
        return self.frame.has_minimal_ranks

    def has_numerically_minimal_ranks(self, atol: float = 1e-9) -> NDArray:  # bool array, shape = frame stack C
        """True (per frame-stack element) if this tangent's frame is **numerically** minimal. See
        :py:meth:`UT3Frame.has_numerically_minimal_ranks` (orthogonal + structurally-minimal, no SVD)."""
        return self.frame.has_numerically_minimal_ranks(atol=atol)

    def is_orthogonal(self, atol: float = 1e-9) -> NDArray:  # bool array, shape = frame stack C (scalar unstacked)
        """True (per frame-stack element) if this tangent's frame is orthogonal. See
        :py:meth:`UT3Frame.is_orthogonal`. Reduce with ``.all()`` for a single verdict."""
        return self.frame.is_orthogonal(atol=atol)

    @ft.cached_property
    def _gauge_scale(self) -> typ.Optional[NDArray]:  # shape = variation stack K+C; None = a leaf (self-relative)
        """The **operand scale** :py:attr:`gauge_residual` is measured against, or ``None`` for a leaf -- the
        uniform twin of ``T3Tangent._gauge_scale`` (:py:mod:`t3toolbox.manifold`): not a field;
        ``+``/``-``/scalar ``*``/:py:meth:`stack_tangents` write it into the result's cached-property slot
        (checks active only), the scales being MASKED coordinate norms."""
        return None

    @ft.cached_property
    def gauge_residual(self) -> NDArray:  # shape = variation stack K+C (scalar/0-d when unstacked); cached
        """Max gauge-condition violation **relative to the tangent's scale**, per stack element (shape =
        variation stack ``K+C``; atol-independent; **cached**). The expensive part of :py:meth:`is_gauged` -- a
        fixed tangent reused across an inner loop (e.g. the safe-mode GAUGE precondition of the manifold inner
        product) is contracted once. See :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_gauge_residual`.

        The scale is the ragged twin's (:py:attr:`T3Tangent.gauge_residual
        <t3toolbox.frame_variations_format.T3Tangent.gauge_residual>`): a tangent built by ``+``/``-``/scalar ``*`` /
        :py:meth:`stack_tangents` is measured against its operands' scale (``max(||a||, ||b||)``,
        ``|c| ||a||``, per stack element, as a floor under its own norm), so a near-cancelling difference of
        gauged tangents passes the safe-mode check; any other tangent -- and one rebuilt by a jax pytree
        round-trip, or built under ``safety.unsafe()``/a trace -- is measured against its own norm."""
        return utv_operations.utv_gauge_residual(self.frame.data, self.variations.data, scale=self._gauge_scale)

    def is_gauged(self, atol: float = 1e-9) -> NDArray:  # bool array, shape = variation stack K+C (scalar unstacked)
        """True (per stack element) if the variations are gauged w.r.t. the frame.

        Gauge conditions (needed for the manifold Hilbert-Schmidt inner product / norm to equal the
        coordinate ones; not enforced at construction): ``D_i V_i^T = 0`` (all i) and
        ``(L_i^L)^T H_i^L = 0`` (i = 0..d-2).
        **Per-stack-element bool array** (reduce with ``.all()`` for a single verdict)."""
        return self.gauge_residual <= atol

    # ------------------------------------------------------------- conversions
    def to_ut3(
            self,
            include_shift:  bool = False,  # False: tangent vector v. True: base point + v.
    ) -> ut3.UniformTuckerTensorTrain:  # doubled-rank uniform Tucker tensor train
        """Doubled-rank :py:class:`UniformTuckerTensorTrain` representation of this tangent vector.

        The Tucker and TT ranks are (roughly) doubled (masks double via concatenation). With
        ``include_shift=True`` the result represents ``base point + v`` (used by retraction). The uniform
        mirror of :py:meth:`T3Tangent.to_t3`; see
        :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_to_ut3`."""
        variations = self.variations.data
        if include_shift:   # x + v; the centers from the frame's carriers (temporary)
            centers = ufv_operations.ufv_centers_from_carrier_frame(self.frame.data)
            variations = utv_operations._add_point_coordinates(centers, variations)
        tk, tt, shape, (tucker_mask, tt_mask) = utv_operations.utv_to_ut3(self.frame.data, variations)
        return ut3.UniformTuckerTensorTrain(tk, tt, shape, ut3.UT3Masks(tucker_mask, tt_mask))

    def to_dense(
            self,
            include_shift:  bool = False,  # False: tangent vector v. True: base point + v.
    ) -> NDArray:  # dense tangent vector, shape = stack_shape (K+C) + (N0,...,N(d-1))
        """Form the dense tensor represented by this tangent vector (``= to_ut3(...).to_dense()``).

        The tangent vector is the sum of the 2d single-core-replacement terms; with ``include_shift=True``
        the base point is added. Stack-aware (the result is stacked ``K + C``). Inspection/tests only."""
        return self.to_ut3(include_shift).to_dense()

    def to_t3tangent(self):  # -> T3Tangent (unstacked) or a nested tree (shaped K+C) of unstacked T3Tangents
        """Convert to a ragged :py:class:`~t3toolbox.frame_variations_format.T3Tangent` (the cross-layer converter; uniform
        analog of pairing :py:meth:`UT3Frame.to_t3frame` with :py:meth:`UT3Variations.to_t3variations`).

        Unstacked: one :py:class:`T3Tangent`. Stacked: a nested tree (shaped ``K + C``) of *unstacked*
        :py:class:`T3Tangent` s -- a single ragged stacked tangent cannot carry varying-``C`` ranks, so the
        truthful answer is one ragged tangent per element."""
        if not self.stack_shape:
            return t3m.T3Tangent(self.frame.to_t3frame(), self.variations.to_t3variations())
        sub = self.unstack_tangents() if self.tangent_stack_shape else self.unstack_frame()
        return stacking.apply_func_to_leaf_subtrees(sub, lambda leaf: leaf.to_t3tangent(), None)

    @staticmethod
    def from_t3tangent(
            tangent:  't3m.T3Tangent',
            N:   typ.Optional[int] = None,   # padded mode dim   (default max(shape))
            nD:  typ.Optional[int] = None,   # padded down rank  (default max(down_ranks))
            nU:  typ.Optional[int] = None,   # padded up rank    (default max(up_ranks))
            rL:  typ.Optional[int] = None,   # padded left rank  (default max(left_ranks))
            rR:  typ.Optional[int] = None,   # padded right rank (default max(right_ranks))
    ) -> 'UT3Tangent':
        """Pack a ragged :py:class:`~t3toolbox.frame_variations_format.T3Tangent` into a uniform one (inverse of
        :py:meth:`to_t3tangent` on a single tangent). The frame and variations are padded to the **same**
        dims (derived from the frame if not given) so the masks come out consistent.

        Raises
        ------
        ValueError
            If a padded size is too small for the tangent: ``N`` below a mode size, or a padded rank below a rank.
        """
        b = tangent.frame
        N  = max(b.shape)            if N  is None else N
        nD = int(max(b.down_ranks))  if nD is None else nD
        nU = int(max(b.up_ranks))    if nU is None else nU
        rL = int(max(b.left_ranks))  if rL is None else rL
        rR = int(max(b.right_ranks)) if rR is None else rR
        pad = dict(N=N, nD=nD, nU=nU, rL=rL, rR=rR)
        return UT3Tangent(ubv.UT3Frame.from_t3frame(b, **pad),
                          ubv.UT3Variations.from_t3variations(tangent.coordinates, **pad))

    def reverse(self) -> 'UT3Tangent':
        """Reverse the mode order of this tangent (reverses both the frame and the variations).

        Will commute with :py:meth:`to_dense` (the dense tangent's mode axes are reversed) once the
        doubled-rank conversion lands -- lets you reverse a T3 and its derived tangent without
        recomputing the orthogonal representation."""
        return UT3Tangent(self.frame.reverse(), self.variations.reverse())

    # ------------------------------------------------------------- sampling (the bare Jacobian 𝒥)
    def probe(
            self,
            ww:                ut3.PackedVectors,          # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
    ) -> ut3.PackedVectors:                                # Jp: P⊗V_i*, (d,)+F+W+K+C+(N,), mode_sizes = self.shape
        """Probe this tangent vector: the single-sample bare Jacobian ``𝒥`` (contract all-but-one mode, for each mode).
        Uniform twin of :py:meth:`~t3toolbox.frame_variations_format.T3Tangent.probe`. ``ww`` is a
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of this tangent's mode sizes and its frame's
        ``N``; the result is a ``PackedVectors``
        of the same mode sizes, ``(d,) + F + W + K + C + (N,)``. The bare ``𝒥`` (no gauge
        projector ``Π``). ``ww`` is refused as in
        :py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.probe`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_manifold as ut3m
        >>> import t3toolbox.backend.sampling.probing as t3p
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
        >>> ww = (np.random.randn(2, 10), np.random.randn(2, 11), np.random.randn(2, 12))   # probe stack W=(2,)
        >>> zz = v.probe(ut3.PackedVectors.pack(ww))
        >>> print(zz.array.shape, zz.unpack()[0].shape)            # (d,) + W + (N,); mode 0: W + K + C + (N0,)
        (3, 2, 12) (2, 10)
        >>> print(bool(max(float(np.linalg.norm(a - b))
        ...                for a, b in zip(zz.unpack(), t3p.dense_probe(v.to_dense(), ww))) < 1e-9))   # dense reference
        True
        """
        ww = ut3._require_packed(ww, 'ww', 'UT3Tangent.probe', 'this tangent', self.shape, self.frame.N, order)
        z = utv_sampling.utv_probe(self.frame.data, self.variations.data, ww, order=order)
        return ut3.PackedVectors(z, self.shape)

    def apply(
            self,
            ww:                ut3.PackedVectors,          # input jets: as in probe
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
    ) -> NDArray:                                          # Jp: P, shape=F+W+K+C
        """Apply this tangent vector in all modes (the all-modes special case of :py:meth:`probe`; a scalar per stack
        element, stacked ``W+K+C``). The bare ``𝒥``. Uniform twin of :py:meth:`~t3toolbox.frame_variations_format.T3Tangent.apply`;
        ``ww`` a :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors`, as for :py:meth:`probe`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_manifold as ut3m
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
        >>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
        >>> Jv = v.apply(ut3.PackedVectors.pack(ww))
        >>> print(bool(abs(float(Jv) - float(np.einsum('ijk,i,j,k->', v.to_dense(), *ww))) < 1e-9))
        True
        """
        ww = ut3._require_packed(ww, 'ww', 'UT3Tangent.apply', 'this tangent', self.shape, self.frame.N, order)
        return utv_sampling.utv_apply(self.frame.data, self.variations.data, ww, order=order)

    def entries(
            self,
            index:             NDArray,                    # index^d, shape=(d,)+W, an integer dtype (not bool):
                                                           #   one array
    ) -> NDArray:                                          # Jp: ℝ, shape=W+K+C
        """Entries of the dense tangent at ``index`` (= :py:meth:`apply` with unit vectors, by fiber slicing). The bare
        ``𝒥``. Uniform twin of :py:meth:`~t3toolbox.frame_variations_format.T3Tangent.entries`. ``index`` is one integer array ``(d,) +
        W``, as for :py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.entries` (a tuple or a
        list is refused, naming ``packing.pack_index``).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_manifold as ut3m
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
        >>> print(bool(abs(float(v.entries(np.array([3, 5, 7]))) - float(v.to_dense()[3, 5, 7])) < 1e-9))
        True
        """
        index = ut3._require_index_array(index, 'UT3Tangent.entries')
        return utv_sampling.utv_entries(self.frame.data, self.variations.data, index)

    @staticmethod
    def probe_transpose(
            frame:             ubv.UT3Frame,               # the orthogonal frame the tangent attaches at
            ww:                ut3.PackedVectors,          # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   frame.shape
            c:                 ut3.PackedVectors,          # P*⊗V_i, (d,)+F+W+[K]+C+(N,), mode_sizes = frame.shape
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,                # False: keep the sample stack W (W+K tangents)
    ) -> 'UT3Tangent':                                     # X*, in a UT3Tangent at frame (before the projection);
                                                           #   tangent stack [W]+[K], frame stack C
        """Apply the transpose ``𝒥ᵀ`` of the probe map to ``c``; returns a :py:class:`UT3Tangent` at ``frame``. The
        adjoint of :py:meth:`probe`. Uniform twin of :py:meth:`~t3toolbox.frame_variations_format.T3Frame.probe_transpose`: ``ww``
        and ``c`` are :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the frame's mode sizes and
        ``N``, ``c`` (an element of ``Y``, with no metric, as there) of the forward probe shape (``W+K+C``).
        ``sum_over_samples=True`` (default) sums the
        probe stack ``W`` (``K``; ``𝒥ᵀc``, the Gauss-Newton gradient when ``c = M r``), ``False`` keeps it as the
        result's tangent stack (``W+K``). The bare ``𝒥ᵀ`` (no gauge projector ``Π``): ``X*`` in a ``UT3Tangent``, before
        the projection. Each of ``ww`` and ``c`` is refused as in
        :py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.probe`, against the frame.

        See Also
        --------
        probe apply_transpose

        Examples
        --------
        The defining property -- the adjoint identity ``<c, 𝒥v> = <𝒥ᵀc, v>`` (summed over probes):

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_manifold as ut3m
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
        >>> ww = ut3.PackedVectors.pack([np.random.randn(2, N) for N in (10, 11, 12)])   # probe stack W=(2,)
        >>> zz = v.probe(ww)
        >>> c = ut3.PackedVectors.pack([np.random.randn(*z.shape) for z in zz.unpack()])
        >>> JTc = ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=c)
        >>> lhs = sum(float(np.sum(ci * zi)) for ci, zi in zip(c.unpack(), zz.unpack()))
        >>> print(bool(abs(lhs - float(JTc.corewise_inner(v))) < 1e-9))
        True
        >>> keep = ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=c, sum_over_samples=False)
        >>> print(keep.tangent_stack_shape, JTc.tangent_stack_shape)        # keep W (=W+K) vs sum W (=K)
        (2,) ()
        """
        ww = ut3._require_packed(ww, 'ww', 'UT3Tangent.probe_transpose', 'the frame', frame.shape, frame.N, order)
        c = ut3._require_packed(c, 'c', 'UT3Tangent.probe_transpose', 'the frame', frame.shape, frame.N)
        vd = utv_sampling.utv_probe_transpose(frame.data, ww, c, order=order, sum_over_samples=sum_over_samples)
        return UT3Tangent(frame, _ut3variations_from_data(vd))

    @staticmethod
    def apply_transpose(
            frame:             ubv.UT3Frame,               # the orthogonal frame the tangent attaches at
            ww:                ut3.PackedVectors,          # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   frame.shape
            c:                 NDArray,                    # P*, shape=F+W+[K]+C
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,                # False: keep the sample stack W (W+K tangents)
    ) -> 'UT3Tangent':                                     # X*, in a UT3Tangent at frame (before the projection);
                                                           #   tangent stack [W]+[K], frame stack C
        """Apply the transpose ``𝒥ᵀ`` of :py:meth:`apply` -- back-project ``c`` into a tangent at ``frame``. The adjoint
        of :py:meth:`apply`. Uniform twin of :py:meth:`~t3toolbox.frame_variations_format.T3Frame.apply_transpose` (``c`` an element
        of ``Y``, one array, with no metric, as there); ``ww`` a
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the frame's mode sizes and ``N``, as in
        :py:meth:`probe_transpose`; ``sum_over_samples`` as there. The bare ``𝒥ᵀ`` (no gauge projector ``Π``): ``X*`` in
        a ``UT3Tangent``, before the projection."""
        ww = ut3._require_packed(ww, 'ww', 'UT3Tangent.apply_transpose', 'the frame', frame.shape, frame.N, order)
        c = ut3._require_no_edge(c, 'c', 'UT3Tangent.apply_transpose')                     # U7
        vd = utv_sampling.utv_apply_transpose(frame.data, ww, c, order=order, sum_over_samples=sum_over_samples)
        return UT3Tangent(frame, _ut3variations_from_data(vd))

    @staticmethod
    def entries_transpose(
            frame:             ubv.UT3Frame,               # the orthogonal frame the tangent attaches at
            index:             NDArray,                    # index^d, shape=(d,)+W, an integer dtype (not bool):
                                                           #   one array
            c:                 NDArray,                    # ℝ, shape=W+[K]+C
            sum_over_samples:  bool = True,                # False: keep the sample stack W (W+K tangents)
    ) -> 'UT3Tangent':                                     # X*, in a UT3Tangent at frame (before the projection);
                                                           #   tangent stack [W]+[K], frame stack C
        """Apply the transpose ``𝒥ᵀ`` of :py:meth:`entries` -- scatter ``c`` at ``index`` into a tangent at ``frame``.
        The adjoint of :py:meth:`entries` (= :py:meth:`apply_transpose` with one-hot vectors). Uniform twin of
        :py:meth:`~t3toolbox.frame_variations_format.T3Frame.entries_transpose`; ``index`` one integer array ``(d,) + W``, as for
        :py:meth:`entries`. The bare ``𝒥ᵀ``: ``X*`` in a ``UT3Tangent``, before the projection."""
        index = ut3._require_index_array(index, 'UT3Tangent.entries_transpose')
        c = ut3._require_no_edge(c, 'c', 'UT3Tangent.entries_transpose')                   # U7
        vd = utv_sampling.utv_entries_transpose(frame.data, index, c, sum_over_samples=sum_over_samples)
        return UT3Tangent(frame, _ut3variations_from_data(vd))

    def sum_tangents(self, axis=None) -> 'UT3Tangent':
        """Sum over the tangent stack ``K`` (a batch of tangents at the shared frame) into one tangent.

        Corewise (= the tensor sum, by linearity); the frame stack ``C`` is preserved. ``axis`` indexes
        within ``K`` (default: the whole tangent stack). The masks OR over the summed axes -- a no-op for
        a single-frame ``K`` stack (constant masks), but the correct reduction in general."""
        vd = utv_operations.utv_sum_tangent_stack(
            self.variations.data, len(self.tangent_stack_shape), axis)
        return UT3Tangent(self.frame, _ut3variations_from_data(vd))

    # ------------------------------------------------------------- constructors
    @staticmethod
    def zeros(
            frame:        ubv.UT3Frame,
            stack_shape:  typ.Tuple[int, ...] = (),  # extra tangent stack K (a batch of tangents)
    ) -> 'UT3Tangent':
        """Zero tangent vector at a given frame (numpy/jax matching the frame).

        ``stack_shape`` is the extra *outer* tangent stack ``K`` (a batch of tangents sharing this frame);
        the variation supercores are stacked ``(d,) + K + C + (core,)``, and the variation masks are the
        frame's gauge masks replicated (constant) along ``K``. Default ``K = ()``."""
        K = tuple(stack_shape)
        gauge_masks = ubv.UT3Variations._variation_masks_of(frame)         # gauge-shifted masks, stack C
        masks = _broadcast_variation_masks_over_K(gauge_masks, K)          # -> stack K + C
        variations = ubv.UT3Variations.zeros(
            frame.uniform_variation_shapes, frame.shape, stack_shape=K + frame.stack_shape,
            masks=masks, use_jax=frame.contains_jax)
        return UT3Tangent(frame, variations)

    @staticmethod
    def unit(
            frame:  ubv.UT3Frame,
            index:  typ.Tuple[bool, int, typ.Sequence[int]],  # (use_tt_coordinate, i, within_index)
    ) -> 'UT3Tangent':
        """Canonical unit tangent at ``frame``: variations zero except a single core entry.

        ``index = (use_tt_coordinate, i, within_index)`` (see :py:meth:`UT3Variations.unit`). These units
        are the standard basis of the variation supercores -- an overcomplete, non-ambient-orthogonal
        generating set of the tangent space, not an orthonormal basis (gauge it yourself if needed)."""
        gauge_masks = ubv.UT3Variations._variation_masks_of(frame)         # gauge masks at C (no K)
        variations = ubv.UT3Variations.unit(
            frame.uniform_variation_shapes, frame.shape, index,
            stack_shape=frame.stack_shape, masks=gauge_masks, use_jax=frame.contains_jax)
        return UT3Tangent(frame, variations)

    @staticmethod
    def zeros_like(tangent: 'UT3Tangent') -> 'UT3Tangent':
        """Zero tangent at ``tangent``'s frame, with ``tangent``'s tangent stack ``K``."""
        return UT3Tangent.zeros(tangent.frame, stack_shape=tangent.tangent_stack_shape)

    # ------------------------------------------------------------- stack/unstack (tree <-> stacked tangent)
    def unstack_tangents(self):
        """Unstack over the tangent stack ``K``: a ``K``-shaped tree of tangents sharing this frame.

        Decomposes the batch of tangent *directions*. Each leaf is a :py:class:`UT3Tangent` with
        ``tangent_stack_shape == ()`` and this tangent's ``frame_stack_shape`` -- and, because the frame is
        shared across ``K``, every leaf holds the **same** :py:class:`UT3Frame` object, so the leaves live
        in one tangent space. Inverse of :py:meth:`stack_tangents`."""
        variations_tree = utv_operations.utv_unstack_tangent_stack(self.frame.data, self.variations.data)
        return stacking.apply_func_to_leaf_subtrees(
            variations_tree,
            lambda vd: UT3Tangent(self.frame, _ut3variations_from_data(vd)),   # SAME frame object (shared)
            ufv_operations.ufv_leaf_structure(self.d, 2))

    def unstack_frame(self):
        """Unstack over the frame stack ``C``: a ``C``-shaped tree of single-base-point tangents.

        Decomposes over frame *points*. Each leaf is a :py:class:`UT3Tangent` with ``frame_stack_shape == ()``
        and this tangent's ``tangent_stack_shape``; the leaves sit at **different** base points (different
        tangent spaces, not mutually linear-algebra compatible) and may have **different ranks** (the
        varying-``C`` rank-sweep case). Inverse of :py:meth:`stack_frame`."""
        paired_tree = utv_operations.utv_unstack_frame_stack(self.frame.data, self.variations.data)
        leaf_structure = (ufv_operations.ufv_leaf_structure(self.d, 4),    # a frame_data leaf
                          ufv_operations.ufv_leaf_structure(self.d, 2))    # a variations_data leaf
        return stacking.apply_func_to_leaf_subtrees(
            paired_tree,
            lambda bv: UT3Tangent(_ut3frame_from_data(bv[0]), _ut3variations_from_data(bv[1])),
            leaf_structure)

    @staticmethod
    def stack_tangents(tree) -> 'UT3Tangent':
        """Stack a ``K``-shaped tree of tangents (sharing one frame) into a tangent-stacked UT3Tangent.

        Inverse of :py:meth:`unstack_tangents`. Requires every leaf to be at the **same frame** (the
        numerical same-frame check, as in :py:meth:`__add__`): the tangents being stacked must live in the
        same tangent space. The first leaf's frame is reused; the variations stack over the new outer
        tangent stack ``K``. Leaves built by arithmetic keep their operand scales per element
        (:py:attr:`gauge_residual`)."""
        leaves = _flatten_tangents(tree)
        frame = leaves[0].frame
        for t in leaves[1:]:
            if not (t.frame is frame or safety.frames_equal_or_skip(       # masked: padding is don't-care
                    ufv_masking.ufv_apply_frame_masks(t.frame.data), ufv_masking.ufv_apply_frame_masks(frame.data))):
                raise ValueError(
                    'stack_tangents requires every tangent to be at the same frame -- they must live in the '
                    'same tangent space. To stack tangents at *different* base points, use stack_frame. '
                    '(Run inside safety.unsafe() to skip this numerical check.)')
        variations_tree = stacking.apply_func_to_leaf_subtrees(tree, lambda t: t.variations.data, None)
        vd = utv_operations.utv_stack_tangent_stack(variations_tree)
        return _record_stacked_gauge_scale(UT3Tangent(frame, _ut3variations_from_data(vd)), leaves)

    @staticmethod
    def stack_frame(tree) -> 'UT3Tangent':
        """Stack a ``C``-shaped tree of single-base-point tangents into a frame-stacked UT3Tangent.

        Inverse of :py:meth:`unstack_frame`. The leaves sit at **different** base points, so no shared-frame
        identity is required; they must share the padded dims ``(d, N, nD, nU, rL, rR)``, the real mode
        ``shape``, and the tangent stack ``K`` -- but the **ranks/masks MAY differ across the frame stack
        ``C``** (varying-rank stacks are supported). The bases stack over the inner frame stack ``C`` (so the
        variation stack becomes ``K + C``)."""
        leaves = _flatten_tangents(tree)
        key = lambda t: (t.frame.uniform_structure[:6], t.tangent_stack_shape, t.shape)
        k0 = key(leaves[0])
        for t in leaves[1:]:
            if key(t) != k0:
                raise ValueError(
                    'stack_frame requires all tangents to share the padded dims (d, N, nD, nU, rL, rR), the '
                    'mode shape, and the tangent stack K (only the base point -- and its ranks/masks -- may '
                    'differ across the frame stack C).')
        paired_tree = stacking.apply_func_to_leaf_subtrees(
            tree, lambda t: (t.frame.data, t.variations.data), None)
        frame_data, variations_data = utv_operations.utv_stack_frame_stack(paired_tree)
        return UT3Tangent(_ut3frame_from_data(frame_data), _ut3variations_from_data(variations_data))


if jax_available:
    import jax

    # Register UT3Tangent as a jax pytree with the frame as a LEAF: both the frame and the variations are
    # children (no aux_data at this level -- each carries its own static masks aux internally). Mirrors the
    # ragged T3Tangent: the frame flows as ordinary traced data, so a tangent crossing a jit boundary does
    # NOT recompile when the frame changes; the same-tangent-space guard is the NUMERICAL same-frame check
    # (safety.frames_equal_or_skip, safe-mode + eager-only), which survives a jit round-trip and skips
    # under a trace. (The masks ride inside UT3Frame / UT3Variations as value-hashed aux.) The cached properties --
    # incl. the gauge check's recorded operand scale (`_gauge_scale`) -- are neither children nor aux: a
    # round-tripped tangent is rebuilt with empty caches (a leaf of the gauge check: self-relative).
    jax.tree_util.register_pytree_node(
        UT3Tangent,
        lambda x: ((x.frame, x.variations), None),
        lambda aux, children: UT3Tangent(children[0], children[1]),
    )


# ============================================================================================== geometries
# The uniform mirror of t3m.ManifoldGeometry / CorewiseGeometry (manifold.py). Stateless bundles of the
# chart-level choices (frame / gauge projection / retraction + metric); the point lives in the caller. Each
# method delegates to the 3b backend (utv_operations) and the 2c UT3Frame / UT3Variations, behind
# the per-element safe-mode preconditions (.all() over the per-stack-element checkers, from 2c-G). See the
# ragged docstrings for the math.

def _ut3_from_data(data) -> ut3.UniformTuckerTensorTrain:  # data = (tk_sc, tt_sc, shape, (tucker_mask, tt_mask))
    return ut3.UniformTuckerTensorTrain(data[0], data[1], data[2], ut3.UT3Masks(*data[3]))


def _require_orthogonal_frame(frame: ubv.UT3Frame, who: str) -> None:
    """Safe-mode ORTH precondition (uniform mirror of :py:func:`t3toolbox.manifold._require_orthogonal_frame`).

    ``who`` (a manifold geometry op) requires an orthonormal frame **on every frame-stack element**; in safe
    mode a non-orthogonal element raises. Skipped under ``safety.unsafe()`` / a jax trace. The gating helpers
    are fed the four supercores (``frame.data[:4]``) -- not the full ``.data``, whose trailing ``shape`` int
    tuple and mask holder carry no float content -- and the orthogonality check itself is mask-aware (it
    tests the real, masked content; the contract is ``to_t3frame(frame).is_orthogonal()``). ORTH (not
    minimal rank) is the only numerical precondition for the manifold projections / retraction (see
    ``docs/numerical_contracts.md``)."""
    if safety.checks_active(frame.data[:4]):
        atol = safety.effective_rtol(frame.data[:4])
        safety.require(
            frame.is_orthogonal(atol=atol).all(),     # per-element check -> require ALL frame-stack elements orthogonal
            '{} requires an orthogonal frame (the manifold geometry needs an orthonormal frame to be the '
            'Hilbert-Schmidt-orthogonal projection). Build the frame with UniformManifoldGeometry.frame / '
            'UT3Frame.random_orthogonal, or run in unsafe mode (safety.unsafe()).'.format(who))


def _randn_variations_at(
        frame:  ubv.UT3Frame,
        K:      typ.Tuple[int, ...],   # extra tangent stack K (a batch of directions)
) -> ubv.UT3Variations:  # raw N(0,1) variations at frame (ungauged), gauge masks broadcast over K
    """Raw i.i.d. ``N(0, 1)`` variations at ``frame`` with the frame's gauge-shifted rank masks replicated
    (constant) along the tangent stack ``K`` -- the natural (corewise) Gaussian on the variation supercores,
    before any gauge projection. Mirrors :py:meth:`UT3Tangent.zeros`'s mask derivation with a randn fill (the
    masks are the rank structure, identical for both geometries; only whether you gauge afterwards differs)."""
    K = tuple(K)
    gauge_masks = ubv.UT3Variations._variation_masks_of(frame)        # gauge-shifted masks, stack C
    masks = _broadcast_variation_masks_over_K(gauge_masks, K)         # -> stack K + C
    return ubv.UT3Variations.randn(
        frame.uniform_variation_shapes, frame.shape, stack_shape=K + frame.stack_shape,
        masks=masks, use_jax=frame.contains_jax, zero_padding=False)


def _keep_raw_padding(
        projected:  UT3Tangent,   # gives the real slots
        raw:        UT3Tangent,   # gives the padding (same frame and masks)
) -> UT3Tangent:  # at projected's frame (the same object)
    """``projected``'s real slots with ``raw``'s padding put back (``zero_padding=False``)."""
    pd, rd = projected.variations.data, raw.variations.data
    xnp, _, _ = common.get_backend(True, common.tree_contains_jax(tuple(pd[:2]) + tuple(rd[:2])))
    real = common._supercore_real_slots(ufv_masking.ufv_apply_variations_masks, pd[:2], pd[2:])
    selected = tuple(xnp.where(m, p, r) for m, p, r in zip(real, pd[:2], rd[:2]))
    return UT3Tangent(projected.frame, _ut3variations_from_data(selected + tuple(pd[2:])))


class UniformManifoldGeometry:
    """The Riemannian geometry of the uniform fixed-rank Tucker tensor train manifold (uniform mirror of
    :py:class:`~t3toolbox.manifold.ManifoldGeometry`).

    A stateless bundle of the chart-level choices that distinguish the manifold from the over-parametrized
    corewise geometry -- the orthonormal frame (:py:meth:`frame`), the gauge projection ``Pi``
    (:py:meth:`project`), and the manifold retraction (:py:meth:`retract`) -- plus the ambient projection and
    transport. Tangents live in ``T_xM`` with an orthonormal, gauged frame; the metric is Hilbert-Schmidt.
    All methods are **per-element-mask-aware** (varying ranks across the frame stack ``C`` are supported) and
    carry the per-element safe-mode preconditions (orthogonal frame, gauged variations; ``.all()`` over the
    stack). Use the module singleton :py:data:`UNIFORM_MANIFOLD`. The corewise counterpart is
    :py:class:`UniformCorewiseGeometry`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_manifold as ut3m
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
    >>> frame = ut3m.UNIFORM_MANIFOLD.frame(x)            # orthonormal frame at x
    >>> print(bool(frame.is_orthogonal().all()))
    True
    >>> v = ut3m.UNIFORM_MANIFOLD.randn(frame)            # a standard Gaussian on T_xM (gauged)
    >>> print(bool(v.is_gauged().all()))
    True
    >>> y = ut3m.UNIFORM_MANIFOLD.retract(ut3m.UT3Tangent.zeros(frame))   # retract the zero tangent == the base point
    >>> print(bool(np.allclose(y.to_dense(), x.to_dense())))
    True
    """

    def frame(
            self,
            x:  ut3.UniformTuckerTensorTrain,
    ) -> ubv.UT3Frame:  # orthonormal frame at x
        """The orthonormal frame at ``x`` (the frame part of ``ut3_orthogonal_representations``)."""
        return ubv.UT3Frame.from_ut3(x)

    def randn(
            self,
            frame:         ubv.UT3Frame,
            stack_shape:   typ.Tuple[int, ...] = (),   # extra tangent stack K (a batch of tangents)
            zero_padding:  bool = True,                # False: the padding keeps the raw N(0, 1) draw
    ) -> UT3Tangent:  # gauged random tangent at frame
        """Random tangent at ``frame``: a standard Gaussian on the tangent space ``T_xM``.

        Raw i.i.d. ``N(0, 1)`` variation supercores, then the gauge projection :py:meth:`project` (``Pi``).
        For an orthogonal ``frame`` this is the standard Gaussian on ``T_xM`` (minimal rank is not
        required -- the tangent space is whatever the orthonormal frame spans). ``stack_shape``
        is the extra outer tangent stack ``K`` (default ``()``). ``zero_padding=False`` keeps the raw draw in
        the padding (the real slots are unchanged). Inherits :py:meth:`project`'s safe-mode ORTH
        precondition (a non-orthogonal ``frame`` raises; skipped under ``safety.unsafe()`` / a jax trace)."""
        raw = UT3Tangent(frame, _randn_variations_at(frame, stack_shape))
        return self.project(raw) if zero_padding else _keep_raw_padding(self.project(raw), raw)

    def random_orthogonal(
            self,
            shape:                  typ.Sequence[int],         # (N0,...,N(d-1))
            tucker_ranks,                                      # int | len-d seq | (d,)+C array (the variety)
            tt_ranks,                                          # int | len-(d+1) seq | (d+1,)+C array
            stack_shape:            typ.Tuple[int, ...] = (),  # frame stack C (random base points)
            tangent_stack_shape:    typ.Tuple[int, ...] = (),  # tangent stack K
            use_jax:                bool = False,
    ) -> UT3Tangent:  # gauged random tangent at a random orthogonal base point
        """A gauged random tangent at a random orthogonal base point (random direction, random frame)."""
        frame = ubv.UT3Frame.random_orthogonal(shape, tucker_ranks, tt_ranks,
                                              stack_shape=stack_shape, use_jax=use_jax)
        return self.randn(frame, stack_shape=tangent_stack_shape)

    def randn_like(
            self,
            tangent:       UT3Tangent,   # reuse its frame + tangent stack K
            zero_padding:  bool = True,  # False: the padding keeps the raw N(0, 1) draw
    ) -> UT3Tangent:  # gauged random tangent at tangent's frame
        """A gauged random tangent at ``tangent``'s frame, with ``tangent``'s tangent stack ``K``
        (``zero_padding=False``: the padding keeps the raw draw)."""
        return self.randn(tangent.frame, stack_shape=tangent.tangent_stack_shape, zero_padding=zero_padding)

    def project(
            self,
            v:  UT3Tangent,
    ) -> UT3Tangent:  # gauged tangent at v's frame (a DIFFERENT vector)
        """The gauge projection ``Pi``: raw cotangent -> Riemannian gradient (orthogonal gauge).

        Orthogonally projects ``v``'s variations onto the gauged tangent space.
        Represents a DIFFERENT tangent vector than ``v`` -- the map that turns a bare adjoint ``J^T c`` (with
        ``c = M r``: the misfit's raw gradient) into the Riemannian gradient. For the vector-preserving fix see
        :py:meth:`project_oblique`. **Safe mode** requires ``v``'s frame orthogonal (raises otherwise; skipped under
        ``safety.unsafe()`` / a jax trace)."""
        _require_orthogonal_frame(v.frame, 'UniformManifoldGeometry.project')
        vd = utv_operations.utv_orthogonal_gauge_projection(v.frame.data, v.variations.data)
        return UT3Tangent(v.frame, _ut3variations_from_data(vd))

    def project_oblique(
            self,
            v:  UT3Tangent,
    ) -> UT3Tangent:  # gauged tangent at v's frame (the SAME vector)
        """Gauge ``v``'s variations while preserving the represented tangent vector (oblique projection).

        Returns a tangent at the same frame representing the SAME vector as ``v`` but gauged, so that on an
        orthogonal frame :py:meth:`inner` / :py:meth:`norm` give the true Hilbert-Schmidt values (minimal
        rank is not required).
        **Safe mode** requires ``v``'s frame orthogonal (raises otherwise); skipped under ``safety.unsafe()``
        / a jax trace."""
        _require_orthogonal_frame(v.frame, 'UniformManifoldGeometry.project_oblique')
        vd = utv_operations.utv_oblique_gauge_projection(v.frame.data, v.variations.data)
        return UT3Tangent(v.frame, _ut3variations_from_data(vd))

    def inner(
            self,
            t1: UT3Tangent,
            t2: UT3Tangent,
    ) -> NDArray:  # the Hilbert-Schmidt inner product, shape = stack_shape (K + C)
        """The **Hilbert-Schmidt** inner product of two tangents -- the Riemannian metric on the manifold.

        The corewise (coordinate) dot, which equals HS on this geometry's orthonormal, gauged frame
        (vectorized over the stack -> shape ``K + C``). In **safe mode** it checks the preconditions for that
        equality: the two tangents share a frame, the frame is orthogonal, and **both** variations are gauged
        (per stack element, reduced with ``.all()``; minimal rank is a documented caveat -- see
        ``docs/numerical_contracts.md``). For the raw coordinate dot with no HS claim and no
        orthogonal/gauge check, use :py:meth:`UT3Tangent.corewise_inner`."""
        t1._check_same_tangent_space(t2)
        if safety.checks_active(t1.frame.data[:4], t1.variations.data[:2], t2.variations.data[:2]):
            atol = safety.effective_rtol(t1.frame.data[:4], t1.variations.data[:2], t2.variations.data[:2])
            safety.require(t1.frame.is_orthogonal(atol=atol).all(),
                           'UniformManifoldGeometry.inner is the Hilbert-Schmidt metric and requires an '
                           'orthogonal frame. Use UT3Tangent.corewise_inner for the raw coordinate dot, or '
                           'run in unsafe mode (safety.unsafe()).')
            safety.require(t1.is_gauged(atol=atol).all() and t2.is_gauged(atol=atol).all(),
                           'UniformManifoldGeometry.inner requires both tangents gauged. Gauge them via '
                           'UniformManifoldGeometry.project / project_oblique, use UT3Tangent.corewise_inner, '
                           'or run in unsafe mode.')
        return t1.corewise_inner(t2)

    def norm(
            self,
            t:  UT3Tangent,
    ) -> NDArray:  # the Hilbert-Schmidt norm, shape = stack_shape (K + C)
        """The **Hilbert-Schmidt** norm of a tangent. Safe mode checks the frame orthogonal + variations
        gauged, per stack element (the preconditions for the coordinate norm to equal HS; minimal rank a
        documented caveat). For the raw coordinate norm use :py:meth:`UT3Tangent.corewise_norm`."""
        if safety.checks_active(t.frame.data[:4], t.variations.data[:2]):
            atol = safety.effective_rtol(t.frame.data[:4], t.variations.data[:2])
            safety.require(t.frame.is_orthogonal(atol=atol).all(),
                           'UniformManifoldGeometry.norm is the Hilbert-Schmidt metric and requires an '
                           'orthogonal frame. Use UT3Tangent.corewise_norm, or run in unsafe mode.')
            safety.require(t.is_gauged(atol=atol).all(),
                           'UniformManifoldGeometry.norm requires gauged variations. Gauge via '
                           'UniformManifoldGeometry.project / project_oblique, use UT3Tangent.corewise_norm, '
                           'or run in unsafe mode.')
        return t.corewise_norm()

    def retract(
            self,
            p:  UT3Tangent,   # step (a tangent at the current point's frame)
    ) -> ut3.UniformTuckerTensorTrain:  # retracted point on M, at p's frame ranks
        """Retract the step ``p`` to the manifold: shifted doubled-rank embedding, truncated to frame ranks.

        Forms ``base point + p`` and truncates back to ``p``'s frame ranks via the implicit uniform T3-SVD.
        The current point is carried by ``p.frame``, so no separate point argument is needed.
        **Safe mode** requires ``p``'s frame orthogonal (raises otherwise; skipped under ``safety.unsafe()`` /
        a jax trace). ORTH only -- retract is gauge-invariant; minimal rank is a documented caveat."""
        _require_orthogonal_frame(p.frame, 'UniformManifoldGeometry.retract')
        centers = ufv_operations.ufv_centers_from_carrier_frame(p.frame.data)
        return _ut3_from_data(utv_operations.utv_retract(p.frame.data, centers, p.variations.data))

    def project_ambient(
            self,
            frame:  ubv.UT3Frame,                     # orthogonal base point of the tangent space
            grad:   ut3.UniformTuckerTensorTrain,     # ambient gradient as a uniform Tucker tensor train
    ) -> UT3Tangent:  # the Riemannian gradient (gauged projection of grad) at frame
        """Project an ambient gradient onto ``T_xM`` -- the Riemannian gradient.

        ``grad`` is the Euclidean/ambient gradient as a :py:class:`UniformTuckerTensorTrain`. Returns the
        gauged tangent ``P_T(grad)`` (the residual ``grad - P_T(grad)`` is orthogonal to the tangent space).
        Requires an **orthogonal** ``frame`` (minimal rank not required); enforced in safe mode (skipped under
        ``safety.unsafe()`` / a jax trace).

        Unlike the ragged :py:meth:`~t3toolbox.manifold.ManifoldGeometry.project_ambient`, the uniform layer
        has **no native dense-array path** (the uniform layer is a performance layer; working dense here
        defeats its purpose). For a dense gradient, go via the ragged geometry and the cross-layer converters
        (:py:meth:`UT3Frame.to_t3frame` -> ``MANIFOLD.project_ambient`` -> :py:meth:`UT3Tangent.from_t3tangent`)."""
        if not isinstance(grad, ut3.UniformTuckerTensorTrain):
            raise TypeError(
                'UniformManifoldGeometry.project_ambient accepts a UniformTuckerTensorTrain gradient only; '
                'the uniform layer has no native dense-array projection. For a dense gradient, project via '
                'the ragged ManifoldGeometry.project_ambient and the cross-layer converters '
                '(UT3Frame.to_t3frame / UT3Tangent.from_t3tangent). Got %r.' % (type(grad).__name__,))
        _require_orthogonal_frame(frame, 'UniformManifoldGeometry.project_ambient')
        vd = utv_operations.utv_project_ut3_onto_tangent_space(frame.data, grad.data)
        return UT3Tangent(frame, _ut3variations_from_data(vd))

    def transport(
            self,
            v:          UT3Tangent,
            new_frame:  ubv.UT3Frame,
    ) -> UT3Tangent:  # v transported to the tangent space at new_frame
        """Projective vector transport of ``v`` to the tangent space at ``new_frame``.

        Re-projects ``v`` (as an ambient tensor via its doubled-rank :py:meth:`UT3Tangent.to_ut3`)
        orthogonally onto the tangent space at ``new_frame`` -- the cheap, standard choice for fixed-rank
        Riemannian optimization (not parallel transport). Inherits :py:meth:`project_ambient`'s safe-mode ORTH
        precondition on ``new_frame``."""
        return self.project_ambient(new_frame, v.to_ut3())


class UniformCorewiseGeometry:
    """The Euclidean geometry of the uniform core parameter space (uniform mirror of
    :py:class:`~t3toolbox.manifold.CorewiseGeometry`).

    Optimization happens *on* the raw supercores: tangents are perturbations of the cores ``(B, G, G, G)``
    (the non-orthonormal frame whose up/left/right cores are all the TT supercore ``G`` -- the Section 6.3
    ``(U, L, R) -> G`` substitution), the metric is the plain Euclidean (corewise) inner product, the
    "projection" is the identity (no gauge), and the retraction is vector addition in the supercores. Use the
    module singleton :py:data:`UNIFORM_COREWISE`. The manifold counterpart is
    :py:class:`UniformManifoldGeometry`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_manifold as ut3m
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
    >>> frame = ut3m.UNIFORM_COREWISE.frame(x)            # the (B, G, G, G) frame
    >>> v = ut3m.UNIFORM_COREWISE.randn(frame)            # raw randn cores (no gauge)
    >>> print(bool(v.is_gauged().all()))
    False
    >>> y = ut3m.UNIFORM_COREWISE.retract(ut3m.UT3Tangent.zeros(frame))   # additive: cores += step (zero -> the point)
    >>> print(bool(np.allclose(y.to_dense(), x.to_dense())))
    True
    """

    def frame(
            self,
            x:  ut3.UniformTuckerTensorTrain,
    ) -> ubv.UT3Frame:  # the (B, G, G, G) non-orthonormal frame at x
        """The core-parameter frame at ``x``: ``(B, G, G, G)`` (up/left/right all the TT supercore ``G``).

        The mask analog of the cores: ``down = up = tucker_edge_mask`` (the B-G Tucker edges) and
        ``left = right = tt_edge_mask`` (the G-G TT bonds, full length ``d+1``) -- the Section 6.3
        substitution ``(U, L, R) -> G`` gives the three TT-shaped slots the single core ``G``'s rank structure,
        with no boundary slicing (the ``[:-1]`` / ``[1:]`` gauge shift is a *variations*, not a frame,
        thing)."""
        down, up, left, right, shape, mask_tuple = ufv_conversions.ut3_corewise_frame(x.data)
        return ubv.UT3Frame(down, up, left, right, shape, ubv.UT3FrameMasks(*mask_tuple))

    def randn(
            self,
            frame:         ubv.UT3Frame,
            stack_shape:   typ.Tuple[int, ...] = (),   # extra tangent stack K
            zero_padding:  bool = True,                # False: the padding keeps the raw N(0, 1) draw
    ) -> UT3Tangent:  # raw random tangent at frame (ungauged)
        """Random tangent at ``frame``: raw i.i.d. ``N(0, 1)`` variation supercores (the natural corewise
        Gaussian; no gauge projection), at ``frame`` (the same object), with the padding zero (through
        :py:meth:`project`; ``zero_padding=False`` keeps the raw draw there). ``stack_shape`` is the extra outer
        tangent stack ``K``."""
        raw = UT3Tangent(frame, _randn_variations_at(frame, stack_shape))
        return self.project(raw) if zero_padding else raw

    def randn_like(
            self,
            tangent:       UT3Tangent,
            zero_padding:  bool = True,  # False: the padding keeps the raw N(0, 1) draw
    ) -> UT3Tangent:  # raw random tangent at tangent's frame
        """A raw random tangent at ``tangent``'s frame, with ``tangent``'s tangent stack ``K``
        (``zero_padding=False``: the padding keeps the raw draw)."""
        return self.randn(tangent.frame, stack_shape=tangent.tangent_stack_shape, zero_padding=zero_padding)

    def project(
            self,
            v:  UT3Tangent,
    ) -> UT3Tangent:  # at v's frame (the same object), v's variations, masked
        """The identity: the core parameter space is Euclidean, with no gauge projection. The returned tangent
        carries ``v``'s frame (the same object, so it stays in ``v``'s tangent space) and new variations: ``v``'s
        real slots, masked."""
        vd = v.variations.data
        selected = common._select_real_slots(ufv_masking.ufv_apply_variations_masks, vd[:2], vd[2:])
        return UT3Tangent(v.frame, _ut3variations_from_data(selected + tuple(vd[2:])))

    def inner(
            self,
            t1: UT3Tangent,
            t2: UT3Tangent,
    ) -> NDArray:  # the Euclidean (coordinate) inner product, shape = stack_shape (K + C)
        """The **Euclidean** (coordinate) inner product of two tangents on the core parameter space.

        The corewise dot of the variations -- *no* orthogonal/gauge requirement (the ``(B, G, G, G)`` frame is
        non-orthonormal by design). Safe mode checks only that the two tangents share a frame. This is exactly
        :py:meth:`UT3Tangent.corewise_inner`."""
        return t1.corewise_inner(t2)

    def norm(
            self,
            t:  UT3Tangent,
    ) -> NDArray:  # the Euclidean (coordinate) norm, shape = stack_shape (K + C)
        """The **Euclidean** (coordinate) norm of a tangent (= :py:meth:`UT3Tangent.corewise_norm`); no
        precondition."""
        return t.corewise_norm()

    def retract(
            self,
            p:  UT3Tangent,   # step (a corewise tangent at frame = (B, G, G, G))
    ) -> ut3.UniformTuckerTensorTrain:  # additive retraction: cores += p
        """Additive retraction: add the variation supercores to the point's cores (``cores += p``).

        Recovers the point ``(B, G)`` from ``p.frame`` (which :py:meth:`frame` built as ``(B, G, G, G)``) and
        adds the variations. ``p`` must be a corewise tangent (a frame from :py:meth:`frame`). See
        :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_corewise_retract`."""
        return _ut3_from_data(utv_operations.utv_corewise_retract(p.frame.data, p.variations.data))


UNIFORM_MANIFOLD = UniformManifoldGeometry()   # the uniform fixed-rank Riemannian geometry (gauge Pi, manifold retraction)
UNIFORM_COREWISE = UniformCorewiseGeometry()   # the uniform core-parameter Euclidean geometry (no gauge, additive retraction)
