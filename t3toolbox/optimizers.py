# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Frontend adapter for the geometry-agnostic optimizers.

A thin wrapper over :py:mod:`t3toolbox.backend.optimization.optimizers` (where the algorithms live -- check-free, so a
raw-``.data`` user can call them directly). Each optimizer takes ``(geometry, batch, x0, ...)``: the
frontend geometry, the **batch** of data of the least-squares fit (a :py:class:`~t3toolbox.fitting.ProbeBatch`, ``ApplyBatch`` or ``EntriesBatch``)
and the start. This layer (1) takes the batch in
``x0``'s form (ragged for a ``TuckerTensorTrain``, packed once with ``batch.pack()``
for a ``UniformTuckerTensorTrain``, of its mode sizes and ``N``) and checks it against ``x0`` (structural, before any
work), (2) maps the geometry to the backend one, ties ``x0``'s factors on a shared geometry (the geometry's base
point) and, on a manifold geometry, reduces ``x0`` to minimal ranks (the same tensor; a corewise geometry keeps
the cores it was given), (3) hands the backend the batch's ``.data``, (4) calls the backend optimizer on the raw cores, and (5)
re-wraps the result. Design: ``docs/contributor/fitting_internals.md`` §"Backend-first".

**The representations, inferred from** ``x0`` (the library-wide ragged/uniform dispatch):

* a **ragged** ``TuckerTensorTrain`` x0 -- the optimizer runs on the raw cores; on a manifold geometry the frame is
  re-orthogonalized internally each step.
* a **uniform** ``UniformTuckerTensorTrain`` x0 -- the optimizer runs on the packed supercore pair (``lax.scan`` over
  the mode axis; the speed path). On a manifold geometry the uniform path requires a **minimal-rank** start; it calls
  :py:func:`~t3toolbox.backend.optimization.fitting.uniform_minimal` transparently so a frontend user
  never meets that requirement.
* a uniform T3 of :py:mod:`t3toolbox.uniform` with its masks, the **pair** ``(x, masks)``, with a geometry of that package: the masks are handed to the
  backend beside the supercores, and with ``use_jit=True`` one set of compiled programs serves every set of ranks at the same padded widths.

Every geometry (``MANIFOLD``, ``COREWISE``, ``shared(...)`` of one) serves both representations. The result is
returned in the same representation as ``x0``.

**``use_jit=True``** (an explicit kwarg on ``mc_sgd`` / ``adam`` / ``newton_cg``) opts into jax: the
optimizer **auto-converts** ``x0`` and the batch onto jax and jit-compiles, so the result comes
back **jax-backed** in jax's default float32 (enable jax x64 for float64); if jax is not installed it
runs eager on numpy with a one-time warning (the jax-absent policy, ``backend.base.common.jax_or_warn``). See
:py:func:`t3toolbox.backend.optimization.optimizers.newton_cg`. On some GPUs jax's default runs float32 matrix products
in a reduced precision; a float32 fit on a GPU warns while that default is in place
(:doc:`How do I run on a GPU? </howdoi/gpu>`).

    >>> # x_opt, stats = optimizers.newton_cg(MANIFOLD, batch, x0)       # ragged
    >>> # x_opt, stats = optimizers.newton_cg(MANIFOLD, batch, ux0)          # uniform
"""
import warnings
from typing import Annotated, Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.manifold as t3m
import t3toolbox.uniform as ut3_apart  # what a user imports as ut3: the masks apart from the supercores
import t3toolbox.fitting as _fitting
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.optimizer_display as bdisp
import t3toolbox.backend.base.common as common
from t3toolbox.backend.base.common import RaggedOrUniform
from t3toolbox.backend.base.type_patterns import Spec

# Regularizers live in the backend (check-free; a raw-.data user constructs them directly) and are
# re-exported here for frontend convenience -- neither user is privileged (``docs/contributor/fitting_internals.md`` §Regularization).
from t3toolbox.backend.optimization.regularization import Regularizer, IdentityRegularizer

__all__ = [
    'gradient_descent',
    'mc_sgd',
    'adam',
    'newton_cg',
    'Regularizer',
    'IdentityRegularizer',
]


def _rewrap(
        x0: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the reduced start: its class, shape and masks; the last with its masks, (x, masks)
        cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
        ],  # the backend's result; uniform: the bare supercore pair, at x0's padded widths
) -> Union[
    Annotated[
        t3.TuckerTensorTrain,
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
    ],
    Annotated[
        ut3.UniformTuckerTensorTrain,
        Spec(name='tucker_supercore',       shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ],
    ut3_apart.UT3Supercores,  # with its masks: a pair
]:  # the frontend point, in x0's representation
    if isinstance(x0, tuple):
        (supercores, masks), shape = cores, x0[0].shape
        return ut3_apart.UT3Supercores(*supercores, shape), ut3_apart.UT3Masks(*masks)
    if isinstance(x0, ut3.UniformTuckerTensorTrain):
        return ut3.UniformTuckerTensorTrain(cores[0], cores[1], x0.shape, x0.masks)
    return t3.TuckerTensorTrain(*cores)


def _same_kind_and_order(
        batch:  Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch],
        other:  Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch],  # a drawn or validation one, of its own W
        who:    str,                                                                     # for the message
) -> None:
    """One kind and one jet shape per fit: each batch is read under its own, so a second batch of another kind or
    order would fit another objective with no error. Structural (two static tuples); a ``ValueError`` naming both."""
    full = (batch.kind, tuple(batch.order))
    given = (other.kind, tuple(other.order))
    if given != full:
        raise ValueError('%s is of kind %r and order %r, the batch of kind %r and order %r: a fit has one kind and one '
                         'jet shape' % ((who,) + given + full))


def _frontend_draw(
        draw: Optional[
            Callable[[np.random.Generator], Tuple[Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch], float]]
        ],  # the user's draw(rng) -> (batch, gamma), or None

        batch: Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch],  # the full batch
        x0: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the reduced start; the last with its masks, (x, masks)
        who: str,
) -> Optional[
    Callable[[np.random.Generator], Tuple[Union[bfit.ProbeBatch, bfit.ApplyBatch, bfit.EntriesBatch], float]]
]:  # draw, each batch handed over as its .data
    """A user's draw returns the pair ``(batch, gamma)``, the drawn batch and the scale of its estimate of the full
    misfit (a ``TypeError`` otherwise). Each batch is handed over as its ``.data``, after its types and form against
    x0 (:py:func:`~t3toolbox.fitting.prepare_batch`) and its kind and jet shape against the full batch's (a draw of another kind or order would fit another
    objective). Nothing is packed: a draw returns batches in x0's form (``batch.take(...)`` of a packed batch is
    one)."""
    if draw is None:
        return draw

    def checked(rng):
        pair = draw(rng)
        if not (isinstance(pair, tuple) and len(pair) == 2):
            raise TypeError('%s: a draw returns the pair (batch, gamma), the drawn batch and the scale of its estimate '
                            'of the full misfit (n / b for a uniform draw of b of n samples); got a %s'
                            % (who, type(pair).__name__))
        drawn, gamma = pair
        handed = _fitting.prepare_batch(drawn, x0, who + ', the batch a draw returned')  # the type first
        _same_kind_and_order(batch, drawn, 'the batch a draw returned')                             # then the kind
        return handed, gamma
    return checked


# --------------------------------------------------------------------------------------------------
# The optimizers
# --------------------------------------------------------------------------------------------------
def _require_no_stack(
        x0:   object,  # the start as given; another class is refused later
        who:  str,     # the optimizer, for the message
) -> None:
    """The refusal of a stacked start, before the batch is compared with it (which would blame the data)."""
    stack = getattr(_fitting._arrays_of(x0), 'stack_shape', ())
    if stack != ():
        raise ValueError('%s: x0 has the stack %s. %s' % (who, stack, bopt._NO_STACK['x0']))


def _float32_is_reduced(
        dtype:             Any,            # the dtype the fit runs in
        platform:          str,            # of the device it runs on: 'cpu', 'gpu', 'tpu'
        matmul_precision:  Optional[str],  # jax.config.jax_default_matmul_precision; None = jax's default
) -> bool:
    """Whether jax may run this dtype's matrix products in a reduced precision: float32, on a GPU, by default."""
    return dtype == np.float32 and platform == 'gpu' and matmul_precision is None


def _warn_if_float32_is_reduced(
        x0_cores:  Any,   # the start's cores, as handed to the backend
        batch:     Any,   # the batch, likewise
        use_jit:   bool,
        who:       str,   # the optimizer, for the message
) -> None:
    """Warn if :py:func:`_float32_is_reduced` for the fit about to run. The setting is process-wide, so it is the
    user's to change. A fit on numpy arrays without ``use_jit`` returns at once."""
    leaves = bopt._array_leaves((x0_cores, batch))
    if not common.jax_available or not (use_jit or any(common.is_jax_ndarray(a) for a in leaves)):
        return
    import jax
    import jax.numpy as jnp
    dtype = jnp.result_type(*leaves)                          # as jax will compute: float32 without x64
    device = next(iter(jnp.asarray(leaves[0]).devices()))     # where jax puts, or already holds, the first core
    if _float32_is_reduced(dtype, device.platform, jax.config.jax_default_matmul_precision):
        warnings.warn("%s: this fit runs in float32 on a GPU, and on some GPUs jax's default computes float32 matrix "
                      "products in a reduced-precision format, to about three digits. For true float32: "
                      "jax.config.update('jax_default_matmul_precision', 'highest'). For float64: "
                      "jax.config.update('jax_enable_x64', True). Put the line at the start of the program; it applies "
                      "to the whole process." % who, RuntimeWarning, stacklevel=3)


def gradient_descent(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],

        batch: Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch],

        x0: Union[
            Annotated[
                t3.TuckerTensorTrain,
                Spec(name='tucker_cores', len='d', elm_shape='(n[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='(r[i], n[i], r[i+1])')
            ],
            Annotated[
                ut3.UniformTuckerTensorTrain,
                Spec(name='tucker_supercore',       shape='(d,)+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+(r,)', value='mr')
            ],
            ut3_apart.UT3Supercores,  # with its masks: a pair
        ],  # initial point; no stack, squashed: limitations

        regularizer: Optional[Regularizer] = None,  # e.g. optimizers.IdentityRegularizer(λ)

        g0_reference:  Optional[str] = None,    # the stop's ‖g0‖: None = the geometry's own ('zero' on manifolds); 'zero'
                                                #   | 'warm_start'
        g0norm:        Optional[float] = None,  # explicit ‖g0‖ for the stop (wins; > 0)

        plan: Optional[bfit.Plan] = None,  # how the engine runs, for memory and time; None = fitting.Plan()

        **kwargs,                               # forwarded to backend.optimization.optimizers.gradient_descent (n_iter,
                                                #   gtol_rel, ...)
) -> Tuple[
    Union[
        Annotated[
            t3.TuckerTensorTrain,
            Spec(name='tucker_cores', len='d', elm_shape='(n_opt[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='(r_opt[i], n_opt[i], r_opt[i+1])')
        ],
        Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(name='tucker_supercore',       shape='(d,)+(n_opt, N)',            real='(mn_opt[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+(r_opt, n_opt, r_opt)', real='(mr_opt[i], mn_opt[i], mr_opt[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+(n_opt,)',   value='mn_opt'),
            Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+(r_opt,)', value='mr_opt')
        ],
        ut3_apart.UT3Supercores,  # with its masks: a pair
    ],  # x_opt, in x0's representation; its ranks are x0's on a corewise geometry, and on a manifold one the minimal ranks x0 is
        #   reduced to (squashed, prefix masks); tied if the geometry is shared
    Dict[str, Any],  # stats
]:
    """Fit by steepest descent (Cauchy step + Armijo line search) on ``geometry``: minimize the least-squares objective on
    ``batch`` (plus ``regularizer``'s ``ρ(x)``).

    Accepts a ragged ``TuckerTensorTrain`` or a uniform ``UniformTuckerTensorTrain`` with any geometry (``MANIFOLD``,
    ``COREWISE``, ``shared(...)`` of one); the representation is inferred from ``x0`` and returned in kind. **Eager
    only**: there is no ``use_jit`` here (that kwarg lives on :py:func:`mc_sgd` / :py:func:`adam` /
    :py:func:`newton_cg`); this is the reference/pedagogical optimizer, ``newton_cg`` the performance path. ``on_line_search_failure`` ('stop' default / 'accept') controls
    Armijo-exhaustion behavior as in :py:func:`newton_cg`, and ``g0_reference`` picks the reference ``‖g0‖`` of the
    relative stop as there (by default the zero tensor of ``x0``'s ranks on a manifold geometry); ``g0norm``, a
    number, is that reference itself, as ``g0norm_newton`` is :py:func:`newton_cg`'s. See
    :py:func:`t3toolbox.backend.optimization.optimizers.gradient_descent`.

    A uniform T3 of :py:mod:`t3toolbox.uniform` is given as the pair ``(x, masks)`` with a geometry of that package, and comes back as one:
    ``(x, masks), stats = gradient_descent(ut3.MANIFOLD, batch.pack(), (x, masks))``.

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.optimizers as optimizers
    >>> from t3toolbox.fitting import ApplyBatch
    >>> np.random.seed(0)
    >>> A = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(60, N) for N in (4, 5, 6)]
    >>> x0 = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
    >>> x, stats = optimizers.gradient_descent(t3m.MANIFOLD, 
    ...                                        ApplyBatch((), ww, A.apply(ww)), x0, n_iter=20)
    >>> stats['losses'][-1] < 0.1 * stats['losses'][0]
    True
    """
    _require_no_stack(x0, 'gradient_descent')
    geom, x0, bbatch, _ = _fitting.prepare_fit(geometry, batch, x0, 'gradient_descent')
    _warn_if_float32_is_reduced(_fitting.backend_point(x0), bbatch, False, 'gradient_descent')
    x_cores, stats = bopt.gradient_descent(geom, bbatch, _fitting.backend_point(x0), regularizer,
                                           g0_reference=g0_reference, g0norm=g0norm, plan=plan, **kwargs)
    return _rewrap(x0, x_cores), stats


def mc_sgd(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],  # MANIFOLD intended

        batch: Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch],  # its full data

        x0: Union[
            Annotated[
                t3.TuckerTensorTrain,
                Spec(name='tucker_cores', len='d', elm_shape='(n[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='(r[i], n[i], r[i+1])')
            ],
            Annotated[
                ut3.UniformTuckerTensorTrain,
                Spec(name='tucker_supercore',       shape='(d,)+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+(r,)', value='mr')
            ],
            ut3_apart.UT3Supercores,  # with its masks: a pair
        ],  # initial point; no stack, squashed: limitations

        rng:          np.random.Generator,           # passed to the draw
        batch_size:   int,                           # samples per minibatch (the default flat draw's; unread with a draw)
        regularizer:  Optional[Regularizer] = None,  # e.g. optimizers.IdentityRegularizer(λ); not scaled
        draw: Optional[
            Callable[[np.random.Generator], Tuple[Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch], float]]
        ] = None,  # draw(rng) -> (a batch, its scale); None = the flat draw

        use_jit: bool = False,  # jit the per-step kernel: auto-converts x0 and the batch to jax -> a jax-backed float32 result;
                                #   warns + runs eager if jax absent; warns if a GPU may reduce float32

        plan: Optional[bfit.Plan] = None,  # how the engine runs, for memory and time; None = fitting.Plan()

        **kwargs,               # forwarded to backend.optimization.optimizers.mc_sgd (max_iter, check_every, ...)
) -> Tuple[
    Union[
        Annotated[
            t3.TuckerTensorTrain,
            Spec(name='tucker_cores', len='d', elm_shape='(n_opt[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='(r_opt[i], n_opt[i], r_opt[i+1])')
        ],
        Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(name='tucker_supercore',       shape='(d,)+(n_opt, N)',            real='(mn_opt[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+(r_opt, n_opt, r_opt)', real='(mr_opt[i], mn_opt[i], mr_opt[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+(n_opt,)',   value='mn_opt'),
            Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+(r_opt,)', value='mr_opt')
        ],
        ut3_apart.UT3Supercores,  # with its masks: a pair
    ],  # x_opt, in x0's representation; its ranks are x0's on a corewise geometry, and on a manifold one the minimal ranks x0 is
        #   reduced to (squashed, prefix masks); tied if the geometry is shared
    Dict[str, Any],  # stats
]:
    """Manifold Cauchy SGD -- minibatched, tuning-free Cauchy step. Ragged or uniform ``x0`` (see
    :py:func:`gradient_descent`). Each step builds a model afresh on a drawn batch: its misfit times the draw's
    ``gamma`` estimates the full one, and the ``regularizer`` is not scaled. A custom ``draw(rng)`` returns the pair
    ``(batch, gamma)``: a batch of the full batch's kind and jet shape and in ``x0``'s form (packed for a uniform ``x0``: ``batch.take(...)`` of the packed
    batch), checked on each draw (another kind or order raises a ``ValueError``, another form a ``TypeError``). See
    :py:func:`t3toolbox.backend.optimization.optimizers.mc_sgd`.

    A uniform T3 of :py:mod:`t3toolbox.uniform` is given as the pair ``(x, masks)`` with a geometry of that package, and comes back as one:
    ``(x, masks), stats = mc_sgd(ut3.MANIFOLD, batch.pack(), (x, masks), rng, batch_size)``."""
    _require_no_stack(x0, 'mc_sgd')
    geom, x0, bbatch, _ = _fitting.prepare_fit(geometry, batch, x0, 'mc_sgd')
    _warn_if_float32_is_reduced(_fitting.backend_point(x0), bbatch, use_jit, 'mc_sgd')
    x_cores, stats = bopt.mc_sgd(geom, bbatch, _fitting.backend_point(x0), rng, batch_size, regularizer,
                                 draw=_frontend_draw(draw, batch, x0, 'mc_sgd'), use_jit=use_jit, plan=plan, **kwargs)
    return _rewrap(x0, x_cores), stats


def adam(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],  # COREWISE intended

        batch: Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch],  # its full data

        x0: Union[
            Annotated[
                t3.TuckerTensorTrain,
                Spec(name='tucker_cores', len='d', elm_shape='(n[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='(r[i], n[i], r[i+1])')
            ],
            Annotated[
                ut3.UniformTuckerTensorTrain,
                Spec(name='tucker_supercore',       shape='(d,)+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+(r,)', value='mr')
            ],
            ut3_apart.UT3Supercores,  # with its masks: a pair
        ],  # initial point; no stack, squashed: limitations

        rng:          np.random.Generator,           # passed to the draw
        batch_size:   int,                           # samples per minibatch (the default flat draw's; unread with a draw)
        regularizer:  Optional[Regularizer] = None,  # e.g. optimizers.IdentityRegularizer(λ); not scaled
        draw: Optional[
            Callable[[np.random.Generator], Tuple[Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch], float]]
        ] = None,  # draw(rng) -> (a batch, its scale); None = the flat draw

        use_jit: bool = False,  # jit the per-step kernel: auto-converts x0 and the batch to jax -> a jax-backed float32 result;
                                #   warns + runs eager if jax absent; warns if a GPU may reduce float32

        plan: Optional[bfit.Plan] = None,  # how the engine runs, for memory and time; None = fitting.Plan()

        **kwargs,               # forwarded to backend.optimization.optimizers.adam (lr, max_iter, ...)
) -> Tuple[
    Union[
        Annotated[
            t3.TuckerTensorTrain,
            Spec(name='tucker_cores', len='d', elm_shape='(n_opt[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='(r_opt[i], n_opt[i], r_opt[i+1])')
        ],
        Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(name='tucker_supercore',       shape='(d,)+(n_opt, N)',            real='(mn_opt[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+(r_opt, n_opt, r_opt)', real='(mr_opt[i], mn_opt[i], mr_opt[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+(n_opt,)',   value='mn_opt'),
            Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+(r_opt,)', value='mr_opt')
        ],
        ut3_apart.UT3Supercores,  # with its masks: a pair
    ],  # x_opt, in x0's representation; its ranks are x0's on a corewise geometry, and on a manifold one the minimal ranks x0 is
        #   reduced to (squashed, prefix masks); tied if the geometry is shared
    Dict[str, Any],  # stats
]:
    """Adam over the cores -- the dependency-free first-order method for the corewise geometry, the one it is
    supported on. On a manifold geometry it runs with a ``RuntimeWarning``: ill-advised and unsupported (its moments
    are taken over the core entries, which depend on the gauge). Ragged or uniform ``x0`` (see
    :py:func:`gradient_descent`); the minibatch rule as in :py:func:`mc_sgd`. See
    :py:func:`t3toolbox.backend.optimization.optimizers.adam`."""
    if isinstance(geometry, (t3m.ManifoldGeometry, t3m.SharedManifoldGeometry)):
        warnings.warn("adam on a manifold geometry is ill-advised and unsupported. Adam's per-coordinate moments "
                      "are taken over the entries of the core representation, which have no meaning on the "
                      "manifold: they depend on the gauge, and the moments are carried from one tangent space to the "
                      "next without transport. So its iterates depend on the backend, the representation and "
                      "rounding, and are not reproducible (from the second step the frame is fixed only up to a "
                      "rotation that rounding chooses). It runs, for experimentation; use COREWISE for adam, and "
                      "mc_sgd or newton_cg on a manifold geometry.", RuntimeWarning, stacklevel=3)
    _require_no_stack(x0, 'adam')
    geom, x0, bbatch, _ = _fitting.prepare_fit(geometry, batch, x0, 'adam')
    _warn_if_float32_is_reduced(_fitting.backend_point(x0), bbatch, use_jit, 'adam')
    x_cores, stats = bopt.adam(geom, bbatch, _fitting.backend_point(x0), rng, batch_size, regularizer,
                               draw=_frontend_draw(draw, batch, x0, 'adam'), use_jit=use_jit, plan=plan, **kwargs)
    return _rewrap(x0, x_cores), stats


def newton_cg(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],  # MANIFOLD intended

        batch: Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch],

        x0: Union[
            Annotated[
                t3.TuckerTensorTrain,
                Spec(name='tucker_cores', len='d', elm_shape='(n[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='(r[i], n[i], r[i+1])')
            ],
            Annotated[
                ut3.UniformTuckerTensorTrain,
                Spec(name='tucker_supercore',       shape='(d,)+(n, N)',    real='(mn[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+(n,)',   value='mn'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+(r,)', value='mr')
            ],
            ut3_apart.UT3Supercores,  # with its masks: a pair
        ],  # initial point (zero is fine on a manifold); no stack, squashed: limitations

        regularizer: Optional[Regularizer] = None,  # e.g. optimizers.IdentityRegularizer(λ)

        verbose:      bool = False,  # print per-iteration diagnostics (a relative-error table + more)
        error_table:  bool = True,   # with verbose: False prints each row's header lines, no table
        val_batch: Optional[
            Union[_fitting.ProbeBatch, _fitting.ApplyBatch, _fitting.EntriesBatch]
        ] = None,  # a validation batch, of batch's kind and order and its own W -> a train|val table

        callback: Optional[Callable[[bopt.NewtonInfo], None]] = None,  # called each iteration (overrides `verbose`)

        use_jit: bool = False,  # compile the steps: auto-converts x0 and the batch to jax -> a jax-backed float32 result;
                                #   warns + runs eager if jax absent; warns if a GPU may reduce float32

        g0_reference:   Optional[str] = None,    # which ‖g0‖: None = the geometry's own ('zero' on manifolds, 'warm_start'
                                                 #   on corewise); 'zero' | 'warm_start'
        g0norm_newton:  Optional[float] = None,  # explicit ‖g0‖ for the Newton stop (wins; > 0); also feeds CG unless
                                                 #   g0norm_cg is given
        g0norm_cg:      Optional[float] = None,  # explicit ‖g0‖ for the CG forcing term (wins for CG; > 0); default = the
                                                 #   Newton reference

        cg_forcing_power:        float = 0.5,   # η = min(0.5, (‖g‖/‖g0‖)**power); larger => tighter CG, fewer Newton steps
        max_newton:              int = 30,      # Newton-iteration cap (rejected trust-region trials included)
        gtol_rel:                float = 1e-8,  # stop when ‖g‖ <= gtol_rel * ‖g0‖
        cg_maxiter:              int = 200,     # inner CG iteration cap per Newton step
        c_armijo:                float = 1e-4,  # Armijo sufficient-decrease constant (line search only)
        on_line_search_failure:  str = 'stop',  # Armijo exhausted: 'stop' = reject the step and terminate; 'accept' =
                                                #   take the last trial

        hessian:            str = 'gauss_newton',    # or 'exact' | 'switch' (GN, then exact); case-insensitive
        curvature_damping:  Optional[float] = None,  # exact, switch: lift damping, relative to ‖X‖; None = the default
        step_control:       Optional[str] = None,    # None = 'line_search' (GN) / 'trust_region' (exact, switch)
        tr_radius0:         Optional[float] = None,  # trust region only: Δ0 > 0; None = 1.1 x the GN Cauchy length
        *,
        plan: Optional[bfit.Plan] = None,  # how the engine runs, for memory and time; None = fitting.Plan()

        start_base_point: Optional[
            Union[
                Annotated[Union[bvf.T3BasePoint, ubv.UT3BasePoint], Spec(limitations='squashed')],
                ut3_apart.UT3BasePointSupercores,  # with the frame's masks: a pair
            ]
        ] = None,  # x0 (after its reduction) as a base point of its layer, for iteration 0: its frame orthonormal, tied if the
                   #   geometry is shared

        timing: bool = False,  # True: stats['timing'], the seconds by phase (changes no number)

        switch_tau:               Optional[float] = None,  # None = 0.25; in [0, 1); 0 = never switch; 'switch' only
        switch_k:                 Optional[int] = None,    # None = 2; an int >= 0; 0 = exact from iteration 0
        switch_cg_forcing_power:  Optional[float] = None,  # None = 1.0: the forcing power from the switch on
        switch_track:             Optional[str] = None,    # None = 'countable'; or 'all': the rows that track
) -> Tuple[
    Union[
        Annotated[
            t3.TuckerTensorTrain,
            Spec(name='tucker_cores', len='d', elm_shape='(n_opt[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='(r_opt[i], n_opt[i], r_opt[i+1])')
        ],
        Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(name='tucker_supercore',       shape='(d,)+(n_opt, N)',            real='(mn_opt[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+(r_opt, n_opt, r_opt)', real='(mr_opt[i], mn_opt[i], mr_opt[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+(n_opt,)',   value='mn_opt'),
            Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+(r_opt,)', value='mr_opt')
        ],
        ut3_apart.UT3Supercores,  # with its masks: a pair
    ],  # x_opt, in x0's representation; its ranks are x0's on a corewise geometry, and on a manifold one the minimal ranks x0 is
        #   reduced to (squashed, prefix masks); tied if the geometry is shared
    Dict[str, Any],  # stats
]:
    """Inexact Riemannian Newton-CG with a line search or a trust region -- the manifold workhorse. Ragged or
    uniform ``x0`` (see :py:func:`gradient_descent`). See :py:func:`t3toolbox.backend.optimization.optimizers.newton_cg`.

    ``hessian`` picks the local model's Hessian: ``'gauss_newton'`` (the default) or ``'exact'``, the exact
    Riemannian Hessian -- the Gauss-Newton term plus the curvature term the Gauss-Newton model drops, which
    gives the superlinear Newton tail on a nonzero-residual fit (q-quadratic with ``cg_forcing_power=1.0``)
    at a few times the cost of a Gauss-Newton Hessian-apply. Its default step control is a trust region
    (``step_control='trust_region'``: Steihaug-Toint CG, one trial retraction per step, accepted on the
    model's predicted decrease), the Gauss-Newton one the Armijo line search; either combines with either.
    ``'switch'`` starts with Gauss-Newton and switches to the exact Hessian inside the run, once the exact model
    predicts the objective clearly better (below; its default step control is the trust region too).
    ``tr_radius0`` is the initial trust radius and ``curvature_damping`` the exact Hessian's lift damping
    (relative to ``‖X‖``; ``None`` = the geometry's default); each raises where it would have no effect. The
    exact Hessian is implemented for every sampling kind, on every geometry (``MANIFOLD``, ``COREWISE`` and
    ``shared(...)`` of each, on both layers); Details,
    stop reasons and the trust-region rules: the backend :py:func:`t3toolbox.backend.optimization.optimizers.newton_cg`.

    Both stopping tests are relative to a reference ‖g0‖. By default (``g0_reference=None``) a manifold
    geometry uses the gradient norm at the **zero tensor of x0's ranks** -- the right scale after a
    warm start, whose own initial gradient is deflated -- and a corewise geometry the warm-start ‖g(x0)‖;
    ``g0_reference='warm_start'`` takes ‖g(x0)‖ on either. The explicit overrides ``g0norm_newton`` /
    ``g0norm_cg`` win, and ``cg_forcing_power`` trades more CG iterations per Newton step for fewer Newton
    steps (all detailed on the backend; ``docs/fitting_and_optimization.md`` §5).

    The solver options -- ``max_newton``, ``gtol_rel``, ``cg_maxiter``, ``c_armijo``,
    ``on_line_search_failure``, the references above, ``cg_forcing_power``, ``hessian``,
    ``curvature_damping``, ``step_control`` and ``tr_radius0`` -- are the backend's, with the backend's
    defaults, passed straight through. They are explicit keywords (there is no ``**kwargs`` pass-through),
    so a misspelt option raises ``TypeError`` at the call, before the problem is built. The ``switch_*`` options
    (below) are the backend's too, checked at the call before the problem is built and forwarded only when set.

    ``verbose=True`` prints a per-iteration diagnostic block (objective / gradient, CG stats, line search,
    and the per-block relative-error table ``‖ω⊙r_b‖ / ‖ω⊙y_b‖``, in the block shape); pass ``val_batch`` (a batch of
    the same kind and jet shape as ``batch``; another raises a ``ValueError`` at entry) to add a validation column, and
    ``error_table=False`` to print the header lines only (the records are unchanged). Each table is under its own
    batch's weights; the block weight, one number per block, cancels in each ratio, as does a full weight constant
    within a block: give ``val_batch`` a full weight of the form of ``batch``'s, or the training and validation cells
    are different quantities. With a ``regularizer`` attached the objective is shown split as ``obj = misfit + reg``
    (the ``½‖ω⊙r‖²`` data misfit vs ``ρ(x)``); both parts are on every record as ``misfit`` / ``regularization`` (the
    latter ``None`` when unregularized), in ``stats['history']`` (always) and ``stats['diagnostics']`` (when verbose).
    This is a thin convenience over the **backend** display -- a raw-``.data`` user builds the same callback with
    :py:func:`t3toolbox.backend.optimization.optimizer_display.make_newton_display` and passes it as ``callback=`` to
    :py:func:`t3toolbox.backend.optimization.optimizers.newton_cg`; this one hands the display the very batch the run uses (under
    ``use_jit`` the converted one), so each row reads the residual the model's build computed. A custom ``callback``
    overrides ``verbose``. Works on both the ragged and uniform layers (``batch`` and ``val_batch`` in ``x0``'s form:
    packed with ``batch.pack`` for a uniform ``x0``).

    **Many samples in little memory** (``plan``). ``newton_cg(geometry, batch.chunked(1000), x0, plan=fitting.Plan(chunk_ndim=1))``
    is the same fit, contracting 1000 samples at a time (:doc:`/fitting_and_optimization` §2.5). A
    :py:class:`~t3toolbox.fitting.Plan` says how the engine runs every query of the fit, the display's included; it changes
    memory and time, and the numbers only by rounding. A model is freed before the next is built; a ``callback`` that keeps the
    ``info`` it is given keeps that model in memory.

    **After a rank increase** (``start_base_point``). Rank continuation restarts Newton from ``x0`` = the previous
    level's ``x_old`` zero-padded to the new ranks. The orthonormal frame of such a point is arbitrary on the new slots,
    so the first Gauss-Newton step can miss the directions the fit needs.
    :py:func:`~t3toolbox.fitting.augmented_start` builds a start whose new slots are aligned with the misfit gradient, and ``start_base_point`` gives it to Newton (``x0`` after its
    reduction as a base point of its layer, a ``T3BasePoint`` or a ``UT3BasePoint``; checked structurally, and in safe
    mode orthonormal, consistent, tied on a shared geometry and representing ``x0``). It needs a manifold geometry.

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.optimizers as optimizers
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> shape = (5, 6, 5)
    >>> ww = [np.random.randn(80, n) for n in shape]
    >>> data = t3.TuckerTensorTrain.randn(shape, (3, 4, 3), (1, 3, 3, 1)).probe(ww)
    >>> batch = fitting.ProbeBatch((), ww, data)
    >>> x_old, _ = optimizers.newton_cg(t3m.MANIFOLD, batch,
    ...                                 t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)), max_newton=5)
    >>> start, movements, seconds = fitting.augmented_start(t3m.MANIFOLD, batch, x_old, (3, 4, 3), (1, 3, 3, 1))
    >>> x, stats = optimizers.newton_cg(t3m.MANIFOLD, batch, start.to_t3(), max_newton=5, start_base_point=start)
    >>> bool(stats['losses'][-1] < 1e-3 * stats['losses'][0])
    True

    **Switching from Gauss-Newton to the exact Hessian** (``hessian='switch'``). Gauss-Newton converges linearly on
    a nonzero-residual fit, at a rate set by the curvature term it drops; the exact Hessian gives the superlinear tail
    but costs a few Gauss-Newton Hessian-applies per apply and is indefinite far from a minimizer. ``'switch'`` makes
    the choice inside one call: it starts with Gauss-Newton, measures after each step whether the exact model would
    have predicted the actual change of the objective better, and switches to the exact Hessian for good once it
    clearly would have. With ``s`` the step taken (``αp`` on the line search, ``p`` in the trust region), ``Δf`` the
    objective's actual change, ``m_GN(s)`` the Gauss-Newton model's predicted change (``α·slope + ½α²·pHp`` in the
    row's fields) and ``⟨s, K s⟩`` the curvature term (the exact Hessian's quadratic form minus Gauss-Newton's;
    :py:func:`t3toolbox.backend.optimization.optimizers.newton_cg` has it in full)::

        m_N(s) = m_GN(s) + ½⟨s, K s⟩                      the exact model's predicted change: one curvature product
        e_GN   = |Δf − m_GN(s)|,   e_N = |Δf − m_N(s)|    how far each model missed
        hit    : e_N < switch_tau · e_GN                  on a countable step (below)
        switch : switch_k consecutive hits                for good, from the next point on

    With the defaults (``switch_tau=0.25``, ``switch_k=2``): **the exact model must have predicted the objective at
    least four times better than Gauss-Newton, on two clean steps in a row.** Near a minimizer ``e_GN`` is the
    dropped curvature term, second order in the step, while ``e_N`` is third order, so ``e_N / e_GN`` falls toward 0;
    in the transient far from it the ratio is about 1 or more, so a threshold well below 1, required twice running,
    rarely fires early.

    *What counts, what resets.* A step is countable iff the full model step was taken: an accepted trust-region
    trial, or an Armijo step with ``α = 1``. Everything else resets the count to 0: a miss, a rejected trust-region
    trial, a line-search backtrack, the ``−g`` fallback (CG's step was not a descent direction), a step forced by
    ``on_line_search_failure='accept'``, and a step whose two errors are both at the objective's rounding level. A CG
    step stopped on the trust region's boundary, truncated or at its iteration cap counts like any other (both models
    are evaluated at the step actually taken). The rounding gate: ``Δf`` is a difference of two objective values, so
    below ``1000·ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)`` (``ε`` the residual dtype's machine epsilon: the trust region's
    ``objective_floor`` scale times 100) neither error can be measured. In jax's default float32 (``use_jit=True``
    without x64) only large early steps clear it and the switch rarely fires: enable jax x64 with ``'switch'``.

    *The options*, each with ``hessian='switch'`` only (elsewhere a structural error):

    * ``switch_tau`` (``None`` = ``0.25``; in ``[0, 1)``) -- the hit threshold. ``0`` tracks and never switches: the
      run is the Gauss-Newton run with the same step control, bit for bit, plus the tracking.
    * ``switch_k`` (``None`` = ``2``; an int ``>= 0``) -- the consecutive hits that switch. ``0`` is exact from
      iteration 0: the exact run with ``cg_forcing_power=switch_cg_forcing_power``.
    * ``switch_cg_forcing_power`` (``None`` = ``1.0``) -- the CG forcing power from the switch on (``1.0`` gives the
      exact Hessian's q-quadratic tail); ``cg_forcing_power`` (default ``0.5``) stays the Gauss-Newton phase's.
    * ``switch_track`` (``None`` = ``'countable'``; or ``'all'``, case-insensitive) -- the steps the curvature
      product runs on: the countable ones (any other step resets the count whatever ``e_N`` is), or every
      Gauss-Newton-phase step, which reports ``e_N`` there too, at one product each, and switches at the same row.

    An option the run would not read raises too: ``switch_tau`` or ``switch_track`` with ``switch_k=0`` (nothing is
    tracked), ``switch_k`` or ``switch_cg_forcing_power`` with ``switch_tau=0`` (nothing switches). The default step
    control is the trust region, whose radius carries across the switch; the line search works too.
    ``curvature_damping`` applies to every exact build, the tracking ones included. Each call starts in Gauss-Newton
    with a count of 0 -- nothing carries across calls, so each level of a rank continuation decides afresh (after a
    rank increase the run may have left the basin). The switch may never fire, at no cost beyond the tracking: the
    curvature term vanishes (the manifold at ``d = 1``), the residual is zero, or the retraction is only first order
    at the point (near small singular values; at a zero-padded start).

    *What it costs.* Each Gauss-Newton-phase point is linearized once, in exact mode: one misfit transpose, as in
    either pure mode, plus the geometry's curvature data. CG, the step control and the row use its Gauss-Newton view,
    so the steps are a Gauss-Newton run's; each tracked step adds one curvature product, about two or three
    Gauss-Newton Hessian-applies. Under ``use_jit`` CG compiles at most two programs per call: the Gauss-Newton one
    (which a Gauss-Newton run at the same structure has already compiled) and the exact one.

    *What it reports.* Each history row's ``hessian`` is the model that solved its step (``'gauss_newton'`` before the
    switch, ``'exact'`` from it on), and every row of a switch run carries five more fields
    (:py:class:`t3toolbox.backend.optimization.optimizers.NewtonInfo`): ``switch_e_gn`` (each Gauss-Newton-phase step),
    ``switch_pKp`` and ``switch_e_n`` (each tracked step: the curvature product ``⟨p, K p⟩`` and ``e_N``),
    ``switch_count`` (the count after the row, in the Gauss-Newton phase) and ``switch_fired`` (``True`` on the row
    whose count reached ``switch_k``). ``stats`` gains ``'hessian'`` (``'switch'``), ``'switch_track'`` (the resolved
    value; ``None`` with ``switch_k=0``) and ``'switched_at'``, the index of the first row whose model is exact
    (``len(history)`` when the switch fired on the last row; ``0`` with ``switch_k=0``; ``None`` if it never fired).
    With ``verbose=True`` each Gauss-Newton-phase step row's header carries ``sw`` and the ratio ``e_N / e_GN``
    (``—`` where no product ran), then ``×`` the count, the switching row adds ``⇒ exact`` (all before a last row's
    stop reason), and the exact rows after it show their ``κ σ ε`` cells::

        iter  1 | obj 2.537e+05 ... | Δf -2.03e+02 ρ 0.85 | 0.03s | sw 3.0e-03 ×2 ⇒ exact
        iter  2 | obj 2.535e+05 ... | Δf -9.75e+01 ρ 1.00 | 0.05s | κ -3.5e-01 σ 5.8e+01 ε 1.3e-04

    The rule, the options, the cost, when to use it and a worked run: :doc:`/fitting_and_optimization` §4.14.

    **Timing a run** (``timing=True``). Where does a Newton run's time go -- CG or the model build, the retraction or
    the line search's extra trials, the compiler? ``timing=True`` splits each history
    row's ``wall_time`` window into phases and adds ``stats['timing']``. It changes no number: ``x`` and every other
    ``stats`` field are bitwise the untimed run's, the ``wall_time`` clock readings aside. A row's phases, in the
    order the ``time`` line shows them (``None`` when one did not run on that row;
    :py:class:`t3toolbox.backend.optimization.optimizers.PhaseSeconds`):

    * ``frame``, ``fit_variables``, ``companion``, ``curvature`` -- the local model's build: the orthonormal frame at the
      point, the build's one query of the engine there (its sweep and residual), the geometry's per-frame data, and with
      ``hessian='exact'`` or ``'switch'`` the curvature data. ``None`` on a row that reuses the model (after a rejected
      trust-region trial).
    * ``gradient`` -- the misfit transpose ``𝒥ᵀ r`` and its Riesz image (in every mode) and what reads them: the
      objective's parts, the gradient and its norm.
    * ``reference`` -- row 0 only: the reference ``‖g0‖`` of ``g0_reference``.
    * ``cg`` -- the CG solve (under ``use_jit``, one compiled call). ``forms`` -- the step's scalars (the slope,
      ``pᵀHp``, ``‖p‖``, the first trust radius).
    * ``trial_retraction``, ``trial_objective`` -- every trial's retraction and objective (``trials`` counts them).
    * ``tracking`` -- ``hessian='switch'``: a tracked Gauss-Newton-phase row's curvature product (``switch_pKp``);
      ``None`` on every other row.
    * ``previous_callback`` -- the previous row's ``callback`` (a display) and bookkeeping, so a heavy display appears
      a row late; ``remainder`` -- what no phase covers.

    ``stats['timing']`` carries the run's ``total``, its one-offs (``setup``, ``last_callback``), each phase summed over
    the rows (``phases``), the compile wait likewise (``compile``), CG's seconds per iteration (``cg_per_iteration``)
    and every row's record (``rows``). ``total`` is the setup, the rows' windows and the last callback, end to end. The
    seconds of an augmented start are :py:func:`~t3toolbox.fitting.augmented_start`'s own. With ``verbose=True`` each row
    also prints a ``time`` line, and the run ends with a closing table; a custom ``callback`` reads the row's record as
    ``NewtonInfo.timing``.

    *What it costs.* Every phase ends by waiting for its results, because jax dispatches asynchronously: without the
    wait, one phase's work would be charged to whichever later phase first needed it. On numpy the waits are free.
    On jax they serialize the run (the host no longer queues the next phase while the device works), so a timed jax
    run is slower, and its times describe the serialized run. On the maintainer's laptop CPU, timing on against off
    differed by -4 % to +2 % on numpy, eager jax and ``use_jit``, ragged and uniform, at d = 3 and d = 6: within the
    run-to-run noise. On an A100 GPU the same cases and a downstream level differed by -1.4 % to +3.1 %, also within
    the noise.

    *The compile column.* On a jax run each phase also carries jax's compile wait (``compile_seconds``: tracing, lowering
    and backend compilation, from ``jax.monitoring``). With ``use_jit=True`` CG is one program, compiled on its first
    call (row 0's ``cg``), each other part of a step is one too (operation by operation with ``Plan(compiled=False)``), and a
    second run at the same structure compiles nothing. Eager jax compiles every operation of a new structure on first use. The
    column is ``None`` on numpy and on a jax whose ``jax.monitoring`` cannot unregister a listener (jax 0.4.30). The
    listener is process-global: compiles in other threads, or in a timed run inside a callback, are counted too.

    *What is not timed.* This function's own setup -- checking and packing the batch, reducing ``x0`` to minimal ranks,
    building the display -- runs before the backend's clock starts, so ``stats['timing']`` describes the backend call,
    the same for a raw-``.data`` user. The phases, the costs and the display in full: :doc:`/fitting_and_optimization`
    §4.13.

    Examples
    --------
    Recover a low-rank tensor from noiseless ``apply`` measurements on the **uniform** layer -- a uniform
    ``x0`` returns a ``UniformTuckerTensorTrain`` (a zero start is fine on the
    manifold; unit-norm probe rows keep the least-squares well-conditioned):

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.optimizers as optimizers
    >>> from t3toolbox.fitting import ProbeBatch, ApplyBatch
    >>> np.random.seed(0)
    >>> A = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(120, N) for N in (6, 7, 8)]
    >>> ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]   # unit-norm rows
    >>> b = A.apply(ww)
    >>> x0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.zeros((6, 7, 8), (2, 2, 2), (1, 2, 2, 1)))
    >>> x_opt, stats = optimizers.newton_cg(t3m.MANIFOLD, 
    ...                                     ApplyBatch((), ww, b).pack(), x0, max_newton=30)
    >>> type(x_opt).__name__                              # returned in the same (uniform) representation
    'UniformTuckerTensorTrain'
    >>> bool(np.linalg.norm(x_opt.to_dense() - A.to_dense()) / np.linalg.norm(A.to_dense()) < 1e-6)
    True

    For a **ragged** fit pass a ``TuckerTensorTrain`` ``x0`` instead; the call is otherwise identical.

    **A uniform T3 with its masks apart** (:py:mod:`t3toolbox.uniform`) goes in and comes out as the pair ``(x, masks)``, with a geometry of that
    package. The padded widths stay, on a manifold geometry also where ``x0`` is reduced to minimal ranks, but a Tucker width above the padded mode size drops to it. With
    ``use_jit=True`` the masks are data of the compiled programs, so a second fit at other ranks in arrays of the same widths compiles nothing. The result is then on jax, the
    masks too: ``x.to_numpy(), masks.to_numpy()`` to go on in numpy's float64.

    >>> import t3toolbox.uniform as ut3_apart                          # usually: as ut3
    >>> batch = ApplyBatch((), ww, b).pack()
    >>> start = ut3_apart.zeros((6, 7, 8), (2, 2, 2), (1, 2, 2, 1))
    >>> (x_opt, masks), stats = optimizers.newton_cg(ut3_apart.MANIFOLD, batch, start)
    >>> print(np.allclose(ut3_apart.to_dense(x_opt, masks), A.to_dense()))
    True

    **The exact Hessian.** On a noisy ``probe_derivatives`` fit warm-started near the solution, the exact
    Hessian (with its default trust region, and ``cg_forcing_power=1.0`` for the q-quadratic tail) converges
    in a fraction of the steps Gauss-Newton takes (Gauss-Newton is linear there, about halving ``‖g‖`` per
    step; where its tail ends -- the gradient test or a failed line search -- depends on the BLAS's rounding):

    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> shape, rng = (5, 5, 5), np.random.default_rng(0)
    >>> ww, pp = ([rng.standard_normal((40, n)) for n in shape] for _ in range(2))
    >>> target = t3.TuckerTensorTrain.randn(shape, (3, 3, 3), (1, 3, 3, 1))
    >>> from t3toolbox.fitting import affine_jet
    >>> jet = affine_jet(ww, pp)                                   # the lines ww + s pp
    >>> data = [z + 0.01 * rng.standard_normal(z.shape) for z in target.probe(jet, (1,))]   # noisy, along lines
    >>> batch = ProbeBatch((1,), jet, data)
    >>> x0, _ = optimizers.newton_cg(t3m.MANIFOLD, batch,
    ...                              t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)), max_newton=5)
    >>> opts = dict(max_newton=40, g0_reference='warm_start')
    >>> _, gn = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, **opts)
    >>> _, ex = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, hessian='exact',
    ...                              cg_forcing_power=1.0, **opts)
    >>> ex['history'][0]['step_control'], ex['stop_reason'] in ('gradient', 'objective_floor')
    ('trust_region', True)
    >>> gn['newton_steps'] > 2 * ex['newton_steps']
    True

    **Switching from Gauss-Newton to the exact Hessian.** The same problem with ``hessian='switch'``: Gauss-Newton
    steps until the exact model has twice running predicted the objective four times better, then the exact Hessian,
    in a fraction of Gauss-Newton's steps:

    >>> _, sw = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, hessian='switch', **opts)
    >>> sw['hessian'], sw['switch_track'], sw['stop_reason'] in ('gradient', 'objective_floor')
    ('switch', 'countable', True)
    >>> j = sw['switched_at']                                   # the first row whose model is exact
    >>> fired = sw['history'][j - 1]                            # the row that switched
    >>> [row['hessian'] for row in sw['history'][j - 1:j + 1]], fired['switch_fired'], fired['switch_count']
    (['gauss_newton', 'exact'], True, 2)
    >>> fired['switch_e_n'] < 0.25 * fired['switch_e_gn']
    True
    >>> sw['newton_steps'] < gn['newton_steps'] / 2             # gn: Gauss-Newton with its line search
    True

    **Timing a run.** The same problem one level up: the rank-2 fit ``x0`` continued at rank 3 from its augmented start.
    ``timing=True`` adds ``stats['timing']``; the phases tile each row's window, and the run is the untimed run:

    >>> import t3toolbox.fitting as fitting
    >>> start, _, _ = fitting.augmented_start(t3m.MANIFOLD, batch, x0, (3, 3, 3), (1, 3, 3, 1))
    >>> x_new = start.to_t3()                                                   # x0 zero-padded to rank 3
    >>> level = dict(max_newton=40, hessian='exact', cg_forcing_power=1.0, start_base_point=start)
    >>> _, timed = optimizers.newton_cg(t3m.MANIFOLD, batch, x_new, timing=True, **level)
    >>> T = timed['timing']
    >>> rows = T['rows']                                                        # one record per history row
    >>> len(rows) == len(timed['history'])
    True
    >>> all(abs(sum(s for s in row['seconds'].values() if s is not None) - row['window']) < 1e-9
    ...     for row in rows)                                                     # the phases tile each window
    True
    >>> rows[0]['seconds']['reference'] is not None, rows[1]['seconds']['reference']     # row 0 only
    (True, None)
    >>> T['compile'] is None                                                    # numpy: no compiler
    True
    >>> _, plain = optimizers.newton_cg(t3m.MANIFOLD, batch, x_new, **level)
    >>> 'timing' in plain, plain['losses'] == timed['losses']                   # the same run, untimed
    (False, True)

    **Precision — jit runs in jax's default float32.** ``use_jit=True`` opts into jax world, whose default
    dtype is float32 (on some GPUs reduced further, with a warning: :doc:`How do I run on a GPU? </howdoi/gpu>`).
    Fit a small exact-rank tensor three ways; the giveaway throughout is the returned
    core's dtype. First set up the problem:

    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> A = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(60, N) for N in (4, 5, 6)]
    >>> ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]
    >>> b = A.probe(ww)
    >>> batch = ProbeBatch((), ww, b)
    >>> x0 = t3.TuckerTensorTrain.zeros((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
    >>> def rel_err(x): return float(np.linalg.norm(np.asarray(x.to_dense()) - A.to_dense()) / np.linalg.norm(A.to_dense()))

    (1) The numpy path is float64 and recovers to near machine precision (~1e-10):

    >>> x_np, _ = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=20)
    >>> str(x_np.data[0][0].dtype), bool(rel_err(x_np) < 1e-8)
    ('float64', True)

    (2) ``use_jit=True`` runs the SAME code in jax's default float32 and stalls ~1000x coarser (~1e-7):

    >>> x_jit, _ = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=20, use_jit=True)
    >>> str(x_jit.data[0][0].dtype), bool(rel_err(x_jit) > 1e-8)
    ('float32', True)

    (3) Enabling jax x64 restores float64 under jit -- full accuracy again (~1e-10). ``jax_enable_x64`` is
    a **global, process-wide** flag, so restore it right after the fit; the check reads values captured
    while it was on:

    >>> import jax
    >>> jax.config.update("jax_enable_x64", True)
    >>> x_x64, _ = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=20, use_jit=True)
    >>> dtype_x64, ok_x64 = str(x_x64.data[0][0].dtype), bool(rel_err(x_x64) < 1e-8)
    >>> jax.config.update("jax_enable_x64", False)          # restore the default before asserting (no leak)
    >>> dtype_x64, ok_x64
    ('float64', True)
    """
    mode = bfit._check_hessian(hessian, 'newton_cg', bopt._NEWTON_HESSIAN_MODES)   # structural, before the setup work
    bopt._check_switch_options(mode, switch_tau, switch_k, switch_cg_forcing_power, switch_track)   # likewise
    if not isinstance(timing, (bool, np.bool_)):
        raise TypeError('newton_cg: timing must be a bool, got %r' % (timing,))
    _require_no_stack(x0, 'newton_cg')
    if val_batch is not None:                        # in x0's form and checked (structural, before any work)
        handed = _fitting.prepare_batch(val_batch, x0, 'newton_cg, the validation batch')   # the type first
        _same_kind_and_order(batch, val_batch, 'newton_cg: the validation batch')               # then the kind
        val_batch = handed
    geom, x0_reduced, run_batch, given = _fitting.prepare_fit(geometry, batch, x0, 'newton_cg', start_base_point)
    x0_cores = _fitting.backend_point(x0_reduced)
    _warn_if_float32_is_reduced(x0_cores, run_batch, use_jit, 'newton_cg')
    to_jax = bool(use_jit) and common.jax_available
    if to_jax:                                       # convert here, so the display holds the very batch the run uses
        x0_cores, run_batch = bopt._prepare_jit_inputs(True, x0_cores, run_batch)
    records = None
    if callback is None and verbose:
        callback, records = bdisp.make_newton_display(run_batch, val_batch, error_table=error_table)
    start = {}                                       # start_base_point: checked, its data handed over
    if given is not None:
        frame, centers = given
        data = _fitting.frame_data_of(frame)
        if to_jax:                                   # the masks of a pair too: they are data of the programs
            if isinstance(x0, tuple):
                data = (*common.tree_to_jax(data[:4]), data[4], common.tree_to_jax(data[5]))
            elif isinstance(x0, ut3.UniformTuckerTensorTrain):
                data = tuple(common.to_jax(a) for a in data[:4]) + tuple(data[4:])
            else:
                data = common.tree_to_jax(data)
            centers = common.tree_to_jax(centers)
        start['start_base_point'] = (data, centers)
    timed = {'timing': True} if timing else {}           # forwarded only when set, like the start
    switching = {name: value for name, value in (('switch_tau', switch_tau), ('switch_k', switch_k),
                                                 ('switch_cg_forcing_power', switch_cg_forcing_power),
                                                 ('switch_track', switch_track)) if value is not None}   # likewise
    x_cores, stats = bopt.newton_cg(geom, run_batch, x0_cores, regularizer,
                                    max_newton=max_newton, gtol_rel=gtol_rel, cg_maxiter=cg_maxiter,
                                    c_armijo=c_armijo, on_line_search_failure=on_line_search_failure,
                                    g0_reference=g0_reference, g0norm_newton=g0norm_newton, g0norm_cg=g0norm_cg,
                                    cg_forcing_power=cg_forcing_power, use_jit=use_jit, callback=callback,
                                    hessian=hessian, curvature_damping=curvature_damping,
                                    step_control=step_control, tr_radius0=tr_radius0, plan=plan, **start, **timed,
                                    **switching)
    if records is not None:
        stats['diagnostics'] = records
    return _rewrap(x0_reduced, x_cores), stats
