# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Rank continuation on the uniform layer: fit, propose larger ranks, fit again, with the compiled programs kept while the ranks grow.

:py:func:`fit_with_rank_continuation` is the loop of :doc:`/rank_continuation` for the uniform T3s of :py:mod:`t3toolbox.uniform`. The masks are data there, so as long as the ranks fit
the padded widths no level compiles anything new.

This is experimental: the loop is settled, and its settings are not. How many alignment passes a level is worth, and when to raise the widths and by how much, depend on the problem
and the machine. Each is an argument, and the records say what each level cost."""
import functools as ft
import time
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.base.common as common
import t3toolbox.backend.optimization.fitting as backend_fitting
import t3toolbox.backend.optimization.optimizers as backend_optimizers
import t3toolbox.fitting as fitting
import t3toolbox.optimizers as optimizers
import t3toolbox.uniform as ut3
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.manifold import manifold_dim
from t3toolbox.uniform.packed_vectors import PackedVectors

__all__ = ['fit_with_rank_continuation']


def _objective(geometry, plan, batch, x, masks):
    """The misfit of ``(x, masks)`` on the batch, ``½‖ω⊙(S(x) − y)‖²``."""
    point = (x, masks)
    return backend_fitting.point_objective(fitting.backend_geometry(geometry, point), batch.data, fitting.backend_point(point), plan=plan)


def _gradient_norm(geometry, plan, batch, p, masks):
    """The norm of the misfit's Riemannian gradient at the base point ``p``."""
    model = fitting.local_model(geometry, batch, ut3.base_point_to_ut3(p, masks), base_point=(p, masks), plan=plan)
    at = (p,) if isinstance(geometry, ut3.UT3SharedManifoldGeometry) else ()
    return geometry.norm(geometry.riesz(*at, model.gradient, masks), masks)


@ft.lru_cache(maxsize=None)
def _compiled(function: Callable) -> Callable:  # its geometry and plan static
    import jax
    return jax.jit(function, static_argnums=(0, 1))


def _n_data(
        batch: Union[fitting.ProbeBatch, fitting.ApplyBatch, fitting.EntriesBatch],
) -> int:  # the measured numbers, those in the padding of a probe batch left out
    y = batch.y
    if isinstance(y, PackedVectors):
        return int(np.prod(np.shape(y.array)[1:-1])) * sum(y.mode_sizes)
    return int(np.prod(np.shape(y)))


def fit_with_rank_continuation(
        geometry:   Union[ut3.UT3ManifoldGeometry, ut3.UT3SharedManifoldGeometry],                         # ut3.MANIFOLD, or ut3.shared of it
        batch:      Union[fitting.ProbeBatch, fitting.ApplyBatch, fitting.EntriesBatch],                   # packed
        x0:         Annotated[ut3.UT3Supercores, Spec(limitations='C=()')],                                # the start with its masks, (x, masks); the zero tensor of ranks 1 is fine
        val_batch:  Optional[Union[fitting.ProbeBatch, fitting.ApplyBatch, fitting.EntriesBatch]] = None,  # packed: chooses the level that is returned

        tau:                 float = 10.0,          # which edges grow, and by how much:
        n_chunk:             int = 1,               #   ut3.continuation_ranks
        kappa_guard:         float = 1e12,
        max_grow:            Optional[int] = None,
        max_rank:            Optional[int] = None,  # no rank grows beyond it
        max_levels:          int = 30,
        data_per_parameter:  float = 2.0,           # stop before a level with fewer data than this for each dimension of its manifold

        width_step: Union[
            int, Callable[[int, int, List[Dict[str, Any]]], Tuple[int, int]]
        ] = 8,  # the padded widths are multiples of it, or width_step(n, r, records), at least the ranks n, r

        max_passes:    int = fitting.ALIGN_MAX_PASSES,       # alignment passes at the start of a level; 0: the Haar frame as it is
        tol:           float = fitting.ALIGN_TOL,            # they stop when a pass moves less
        g0_reference:  Literal['zero', 'aligned'] = 'zero',  # |g0|: at the zero tensor, on the Haar frame or on an aligned one
        gtol_rel:      float = 1e-3,                         # a level stops at |g| <= gtol_rel |g0|

        newton: Union[
            Dict[str, Any], Callable[[Dict[str, Any]], Dict[str, Any]]
        ] = {},  # more options of newton_cg, or newton(record so far), which gives them level by level

        use_jit:  bool = True,
        plan:     Optional[fitting.Plan] = None,  # how the engine runs, for memory and time; None = Plan()

        callback: Optional[
            Callable[[Dict[str, Any], ut3.UT3Supercores, ut3.UT3Masks], None]
        ] = None,  # callback(record, x, masks) after each level
) -> Tuple[
    Tuple[ut3.UT3Supercores, ut3.UT3Masks],  # the fit: of the level with the least validation misfit, or without val_batch of the last
    List[Dict[str, Any]],                    # a record for each level
    str,                                     # why it stopped
]:
    """Fit a uniform T3 whose ranks are not known, by rank continuation: fit at small ranks, let the ranks grow that the fit can use, and go on from there.

    Each level

    1. proposes ranks from the condition numbers of the last fit's edges (:py:func:`ut3.continuation_ranks <t3toolbox.uniform.tucker_tensor_train.continuation_ranks>`);
    2. raises the padded widths if the ranks need it, by steps of ``width_step``;
    3. puts the last fit at the new ranks, at a frame whose new directions are drawn at random (Haar) and then aligned with the gradient of the misfit in at most ``max_passes`` passes
       (:py:func:`~t3toolbox.fitting.augmented_start`);
    4. runs :py:func:`~t3toolbox.optimizers.newton_cg` from there, until the gradient is ``gtol_rel`` times the reference ``|g0|`` of this level: the gradient at the zero tensor of
       these ranks. It is not that of the start, which is small already, nor that of a lower level, whose frame captures less.

    It stops when the ranks no longer grow, when they reach ``max_rank``, before the next level would have fewer than ``data_per_parameter`` data for each parameter, or
    after ``max_levels``.

    **The reference.** On the Haar frame, ``'zero'``, it is what :py:func:`~t3toolbox.optimizers.newton_cg` takes by default. ``'aligned'`` turns that frame towards the gradient first, with the same
    ``max_passes``. It is then many times larger, so it needs a smaller ``gtol_rel``.

    **The widths.** With ``use_jit``, levels of the same widths run the same compiled programs, and wider arrays than the ranks need cost time in every step. So wide steps pay
    where compiling is slow beside the fit, and narrow ones where the fit is large. ``width_step`` may be a function of the ranks a level needs, the largest Tucker and
    the largest TT one, and of the records so far.

    A record has the ``level``, its ``tucker_ranks``, ``tt_ranks``, ``widths`` ``(n, r)`` and ``dimension`` (of its manifold); ``newton_steps``, ``cg_steps``, ``stop_reason``, ``g0norm`` and
    ``gradient`` (``|g|`` at the end); the relative errors ``train`` and ``val``, ``‖ω⊙(S(x) − y)‖ / ‖ω⊙y‖``; the ``movements`` of the alignment passes; and ``start_seconds`` and ``seconds``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.uniform as ut3
    >>> from t3toolbox.experimental.rank_continuation import fit_with_rank_continuation
    >>> from t3toolbox.fitting import ApplyBatch
    >>> np.random.seed(0)
    >>> shape = (8, 7, 6)
    >>> target = t3t.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))             # the ranks to find
    >>> def measured(n):
    ...     ww = [np.random.randn(n, N) for N in shape]
    ...     ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]
    ...     return ApplyBatch((), ww, target.apply(ww)).pack()
    >>> x0 = ut3.zeros(shape, (1, 1, 1), (1, 1, 1, 1))
    >>> (x, masks), records, why = fit_with_rank_continuation(ut3.MANIFOLD, measured(400), x0, measured(100), width_step=4, use_jit=False, max_rank=3)
    >>> print([record['tucker_ranks'] for record in records])
    [(1, 1, 1), (2, 2, 2), (3, 3, 3)]
    >>> print(records[-1]['val'] < 1e-3, np.allclose(ut3.to_dense(x, masks), target.to_dense(), atol=1e-2))
    True True
    """
    # the validation batch has a sample stack W of its own, and is matched where it is read
    match_types(fit_with_rank_continuation, {**locals(), 'x0': fitting._arrays_of(x0), 'val_batch': None}, given=backend_fitting._jets_given(batch), first=('x0',),
                notes={**fitting._width_note(batch, x0), **backend_optimizers._NO_STACK})
    who = 'fit_with_rank_continuation'
    if not isinstance(geometry, (ut3.UT3ManifoldGeometry, ut3.UT3SharedManifoldGeometry)):
        raise TypeError('%s: the geometry is ut3.MANIFOLD or ut3.shared(ut3.MANIFOLD, ...), got %r' % (who, geometry))
    if g0_reference not in ('zero', 'aligned'):
        raise ValueError("%s: g0_reference is 'zero' or 'aligned', got %r" % (who, g0_reference))
    fitting.prepare_batch(batch, x0, who)
    x, masks = fitting._with_masks(x0, who + ': x0')
    if val_batch is not None:
        fitting.prepare_batch(val_batch, x0, who + ', the validation batch')
        optimizers._same_kind_and_order(batch, val_batch, who + ': the validation batch')
    sharing, shape = getattr(geometry, 'sharing', None), x.shape
    jitted = bool(use_jit) and common.jax_or_warn(who)
    if jitted:                                                             # once, and not at every level
        import jax
        batch, val_batch, x = jax.tree_util.tree_map(jax.numpy.asarray, (batch, val_batch, x))
    plan = fitting.Plan() if plan is None else plan
    evaluate = lambda function, *args: float((_compiled(function) if jitted else function)(geometry, plan, *args))
    options = dict(max_passes=max_passes, oversampled_passes=min(fitting.ALIGN_OVERSAMPLED_PASSES, max(max_passes - 1, 0)), tol=tol, use_jit=jitted, plan=plan)   # one pass is the cut
    n_data = _n_data(batch)

    def widths(tucker_ranks, tt_ranks, n0, r0):                            # they never shrink
        n, r = max(tucker_ranks), max(tt_ranks)
        n1, r1 = width_step(n, r, records) if callable(width_step) else (width_step * -(-k // width_step) for k in (n, r))
        if n1 < n or r1 < r:
            raise ValueError('%s: width_step gives the widths %s for ranks up to %s' % (who, (n1, r1), (n, r)))
        return max(n0, min(int(n1), max(shape))), max(r0, int(r1))         # no Tucker rank exceeds the mode sizes

    records, best, why = [], (np.inf, None), 'max_levels'
    tucker_ranks, tt_ranks = ranks.manifold_ranks(shape, *(tuple(int(k) for k in rank) for rank in (masks.tucker_ranks, masks.tt_ranks)), sharing, who)
    size = None
    for level in range(max_levels):
        began = time.perf_counter()
        n, r = widths(tucker_ranks, tt_ranks, x.n, x.r)
        x, masks = x.widened(n=n, r=r), masks.widened(n=n, r=r)
        record = dict(level=level, tucker_ranks=tucker_ranks, tt_ranks=tt_ranks, widths=(n, r), dimension=int(manifold_dim((shape, tucker_ranks, tt_ranks), sharing=sharing)))
        if size != (n, r):                                                 # what every error is relative to
            size, z = (n, r), 0.0 * x                                      # the zero tensor, at ranks 0
            z_masks = ut3.zeros(shape, (0,) * x.d, (1,) + (0,) * (x.d - 1) + (1,))[1].widened(n=n, r=r)
            scales = [None if b is None else evaluate(_objective, b, z, z_masks) for b in (batch, val_batch)]

        given, x_start = {}, (x, masks)
        if level:
            start, movements, seconds = fitting.augmented_start(geometry, batch, (x, masks), tucker_ranks, tt_ranks, **options)
            given, x_start = {'start_base_point': start}, ut3.base_point_to_ut3(*start)
            record.update(movements=movements, start_seconds=seconds)
        if g0_reference == 'aligned':
            at_zero, _, _ = fitting.augmented_start(geometry, batch, (z, z_masks), tucker_ranks, tt_ranks, **options)
            given['g0norm_newton'] = evaluate(_gradient_norm, batch, *at_zero)
        more = dict(gtol_rel=gtol_rel, plan=plan, use_jit=jitted, **given)
        more.update(newton(dict(record)) if callable(newton) else newton)
        (x, masks), stats = optimizers.newton_cg(geometry, batch, x_start, **more)

        last = stats['history'][-1]
        errors = [None if b is None else (evaluate(_objective, b, x, masks) / scale) ** 0.5 if scale > 0 else 0.0 for b, scale in zip((batch, val_batch), scales)]
        record.update(newton_steps=stats['newton_steps'], cg_steps=sum(row['cg_iters'] for row in stats['history'] if row['cg_iters']), stop_reason=stats['stop_reason'],
                      g0norm=last['g0norm'], gradient=last['gnorm'], train=errors[0], val=errors[1], seconds=time.perf_counter() - began)
        records.append(record)
        if callback is not None:
            callback(record, x, masks)
        if val_batch is None or errors[1] < best[0]:
            best = errors[1], (x, masks)

        now = tuple(tuple(int(k) for k in rank) for rank in (masks.tucker_ranks, masks.tt_ranks))
        new = ut3.continuation_ranks(x, masks, tau=tau, n_chunk=n_chunk, kappa_guard=kappa_guard, max_grow=max_grow, sharing=sharing)
        if max_rank is not None:                                           # a rank that is larger already stays
            new = tuple(tuple(max(min(k, max_rank), k0) for k, k0 in zip(rank, rank0)) for rank, rank0 in zip(new, now))
            new = ranks.compute_minimal_ranks(shape, *new, sharing=sharing)
        if new == now:
            why = 'max_rank' if max_rank is not None and max(*now[0], *now[1]) >= max_rank else 'the ranks no longer grow'
            break
        if n_data < data_per_parameter * manifold_dim((shape, *new), sharing=sharing):
            why = 'data_per_parameter'
            break
        tucker_ranks, tt_ranks = new
    return best[1], records, why
