# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Test-only: a fit for the backend optimizers, built from plain specs (graded messages, P16).

A backend fit is a geometry, its batch and an optional regularizer. :class:`Fit` holds the three and
forwards each call to the backend function of the same name, every argument by keyword after the four, so a test reads
``fit.newton_cg(x0, max_newton=8)`` for ``newton_cg(geom, batch, x0, regularizer=..., max_newton=8)``. It is
a convenience of the tests only: the library has no such object (the optimizers take the three), and the real call
forms are pinned by the module doctests, by ``tests/backend/test_optimizers.py``'s own tests of the head, and by
``tests/test_dispatch.py``.

The builders:
- :func:`fit` -- a plain fit (or a fit of Taylor data at a jet shape ``order``):
  ``batch_of(bfit, kind, order, sample, y, block_weight=block_weight, full_weight=full_weight)``;
- :func:`derivative_fit` -- a fit of derivative data along the line ``w + s p`` (what the old derivative kinds fitted):
  the sample ``affine_jet(ww, pp)`` (entries: the apply kind at ``affine_jet(index_to_one_hot(index, shape), pp)``),
  the data and the block weight through ``prepare_probe_derivative_data`` or ``prepare_apply_derivative_data``, so
  the objective is the old kinds' exactly (``1/2 sum_t |omega_t (d_t(x) - y_t)|^2`` on the derivatives);

  both take the two weights by name (K1): ``block_weight``, **one value per block** (probe ``(d,)+F``, apply ``F``,
  entries ``()``: the form the tests were written in, a weight per mode and slot), passed straight in (``fit``) or
  converted with the data, ``k!`` times it, the ``k!`` table itself with none (``derivative_fit``); ``full_weight``
  (``fit`` only), one value per measured number of one sample, ``z``'s shape without ``W``, each ``C`` axis 1 or full;
- :func:`shared_over` -- the same fit for a model stacked over ``C`` whose data are shared by every element: ``y`` and
  the full weight with size-1 ``C`` axes (a stacked model's data carry ``C``; the elements' models use the fit as
  built; a block weight has no ``C`` and is left as it is); :func:`at_element` the inverse, a stacked fit's data at one
  element of ``C``;
- :func:`uniform` -- the same fit on the uniform layout: the geometry ``from_point`` of the packed start, the batch
  ``pack_batch``-ed when its sample is ragged (an entries index given as one array is the packed form already), and
  the start's bare supercore pair; ``junk`` (the default): finite junk in the padding of what it packs, the packed
  members' edge and the start's supercores (``tests/_junk.py``); ``False`` for a test
  whose subject is the zeros.
"""
import dataclasses
import typing as typ

import numpy as np

import t3toolbox.backend.optimization.optimizers as opt

import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.optimization.uniform_fitting as uf

import _junk


class Fit(typ.NamedTuple):
    geom:         typ.Any
    batch:        typ.Any
    regularizer:  typ.Any = None

    def local_model(self, x, **kw):
        return bfit.local_model(self.geom, self.batch, x, regularizer=self.regularizer, **kw)

    def objective(self, x, batch=None):
        return bfit.point_objective(self.geom, self.batch if batch is None else batch, x,
                                   regularizer=self.regularizer)

    def newton_cg(self, x0, **kw):
        return opt.newton_cg(self.geom, self.batch, x0, regularizer=self.regularizer, **kw)

    def gradient_descent(self, x0, **kw):
        return opt.gradient_descent(self.geom, self.batch, x0, regularizer=self.regularizer, **kw)

    def mc_sgd(self, x0, rng, batch_size, **kw):
        return opt.mc_sgd(self.geom, self.batch, x0, rng, batch_size, regularizer=self.regularizer, **kw)

    def adam(self, x0, rng, batch_size, **kw):
        return opt.adam(self.geom, self.batch, x0, rng, batch_size, regularizer=self.regularizer, **kw)

    def augmented_start(self, x_old, tucker_ranks, tt_ranks, **kw):   # with the geometry's sharing
        sharing = sharing_module.groups_to_labels(self.geom.groups) if self.geom.groups else None
        return bfit.augmented_start(self.batch, x_old, tucker_ranks, tt_ranks, sharing=sharing, **kw)

    def with_(self, **fields):                       # a copy with fields replaced (a regularizer, a batch)
        return self._replace(**fields)


def batch_of(
        layer,                                       # the module of the batch classes: bfit, or t3toolbox.fitting
        kind:    str,                                # 'probe' | 'apply' | 'entries'
        order:   typ.Tuple[int, ...],                # entries: ()
        sample,
        y=None,
        **weights,                                   # block_weight, full_weight
):                                                   # the batch of that kind, for a test that loops over the kinds
    if kind == 'entries':
        assert tuple(order) == ()
        return layer.EntriesBatch(sample, y, **weights)
    return {'probe': layer.ProbeBatch, 'apply': layer.ApplyBatch}[kind](order, sample, y, **weights)


def check_batch(
        kind:         str,                           # 'probe' | 'apply' | 'entries'
        order:        typ.Tuple[int, ...],
        sample,
        y,                                           # or None
        shape:        typ.Tuple[int, ...],           # the point's mode sizes
        stack_shape:  typ.Tuple[int, ...] = (),      # and its stack C
        **weights,
) -> None:
    """Make a frontend batch and bring it to a point of ``shape`` and ``stack_shape``: everything that is checked of a
    batch, on its own and against the point. Its refusal is raised with the paths ``self.`` and ``batch.`` taken off
    the names of the fields, so that one table serves both."""
    import t3toolbox.fitting as fitting
    import t3toolbox.tucker_tensor_train as t3
    d = len(shape)
    try:
        batch = batch_of(fitting, kind, order, sample, y, **weights)
        fitting.prepare_batch(batch, t3.TuckerTensorTrain.zeros(shape, (1,) * d, (1,) * (d + 1), stack_shape=stack_shape),
                              'check_batch')
    except (TypeError, ValueError) as e:
        raise type(e)(str(e).replace('self.', '').replace('batch.', '')) from None


def fit(
        geom,
        kind:         str,                           # 'probe' | 'apply' | 'entries'
        sample,                                      # ww (input jets at `order`) | index
        y,                                           # of the type of z
        regularizer=None,
        block_weight=None,                           # one value per block: probe (d,)+F, apply F, entries ();
                                                     #   None = ones
        full_weight=None,                            # z's shape without W, each C axis 1 or full; None = ones
        order:        typ.Tuple[int, ...] = (),
) -> Fit:
    order = tuple(order)
    block = None if block_weight is None else np.asarray(block_weight)
    return Fit(geom, batch_of(bfit, kind, order, sample, y, block_weight=block,
                                                             full_weight=full_weight), regularizer)


def derivative_fit(
        geom,
        kind:         str,                           # 'probe' | 'apply' | 'entries' (entries: the apply kind at one-hots)
        order:        int,                           # the derivative order n: the jet shape (n,)
        sample,                                      # ww | index
        pp,                                          # the line's direction
        derivatives,                                 # derivative data: slot t the t-th derivative along the line
        regularizer=None,
        block_weight=None,                           # one value per block on the derivative residuals: probe (d, n+1),
                                                     #   else (n+1,); None = ones
        shape=None,                                  # entries: the mode sizes (for the one-hot vectors)
) -> Fit:
    o = (int(order),)
    if kind == 'entries':
        kind, sample = 'apply', jets.index_to_one_hot(sample, shape)
    prepare = jets.prepare_probe_derivative_data if kind == 'probe' else jets.prepare_apply_derivative_data
    y, block, _ = prepare(o, derivatives, None if block_weight is None else np.asarray(block_weight))
    return Fit(geom, batch_of(bfit, kind, o, jets.affine_jet(sample, pp), y,
                                                             block_weight=block), regularizer)


def shared_over(
        fit:  Fit,                                   # a fit whose y (and full weight) have no stack C
        C:    typ.Tuple[int, ...],                   # the model's stack of base points
) -> Fit:                                            # the same fit for a model stacked over C, its data shared
    """The fit for a model stacked over ``C`` whose data are shared by every element: ``y`` and the full weight with
    ``len(C)`` axes of size 1 in the place of ``C`` (data-metric plan §2: data shared by a stack have size-1 ``C``
    axes). ``C`` is the last group before the probe kind's mode edge, and the last of apply's and entries' arrays,
    whatever the form (a ragged tuple, one mode-leading array, packed). ``C = ()`` returns the fit unchanged."""
    if not C:
        return fit
    probe = fit.batch.kind == 'probe'

    def placed(a):
        a = np.asarray(a) if not hasattr(a, 'shape') else a
        at = a.ndim - 1 if probe else a.ndim
        return a.reshape(a.shape[:at] + (1,) * len(C) + a.shape[at:])

    def each(value):
        if value is None:
            return None
        if isinstance(value, (tuple, list)):
            return [placed(a) for a in value]
        return placed(value)
    return fit._replace(batch=dataclasses.replace(fit.batch, y=each(fit.batch.y),
                                                  full_weight=each(fit.batch.full_weight)))


def at_element(
        fit:  Fit,                                   # a fit for a model stacked over C (y and the full weight carry C)
        cc:   typ.Tuple[int, ...],                   # an index into C
) -> Fit:                                            # the fit of element cc: y and the full weight at cc, C dropped
    """The fit of one element of a stacked model: ``y`` and the full weight at the element ``cc`` of their ``C`` axes
    (an axis of size 1 is the same for every element, read at 0), ``C`` dropped. The inverse of :func:`shared_over`, and
    the per-element fit of data that differ by element. ``C`` is located as there."""
    probe = fit.batch.kind == 'probe'
    n = len(cc)

    def picked(a):
        a = np.asarray(a) if not hasattr(a, 'shape') else a
        start = (a.ndim - 1 if probe else a.ndim) - n
        at = tuple(c if a.shape[start + k] > 1 else 0 for k, c in enumerate(cc))
        return a[(slice(None),) * start + at]

    def each(value):
        if value is None:
            return None
        if isinstance(value, (tuple, list)):
            return [picked(a) for a in value]
        return picked(value)
    return fit._replace(batch=dataclasses.replace(fit.batch, y=each(fit.batch.y),
                                                  full_weight=each(fit.batch.full_weight)))


def uniform(
        ragged:      Fit,                            # the fit on the ragged layout (its geometry names the uniform one)
        ux,                                          # the UniformTuckerTensorTrain start (minimal ranks)
        sharing=None,
        junk=True,                                   # junk in the padding of the packed batch and of the start
) -> typ.Tuple[Fit, typ.Tuple]:                      # (the uniform fit, the start's bare supercore pair)
    manifold = isinstance(ragged.geom, bgeo.ManifoldGeometryOps)
    cls = bgeo.UniformManifoldGeometryOps if manifold else bgeo.UniformCorewiseGeometryOps
    geom = cls.from_point(ux.data, sharing)
    batch = ragged.batch
    if isinstance(batch.sample, (tuple, list)):                  # one array (an entries index) is packed already
        batch = uf.pack_batch(batch, ux.N)
        if junk:                                                 # junk in the edge of the members with one
            edged = {'probe': ('sample', 'y', 'full_weight'), 'apply': ('sample',)}.get(batch.kind, ())
            batch = dataclasses.replace(batch, **{name: _junk.packed(getattr(batch, name), ux.shape)
                                                  for name in edged if getattr(batch, name) is not None})
    start = (ux.data[0], ux.data[1])
    if junk:                                                     # finite junk in the start's padding
        start = _junk.point_pair(ux.data[0], ux.data[1], ux.shape, ux.data[3])
    return Fit(geom, batch, ragged.regularizer), start


def old_vocabulary(
        kind:    str,                 # a 2026.5.0 kind name: 'probe', ..., 'probe_derivatives', ...
        sample,                       # ww / index, or (ww, pp) / (index, pp)
        data,                         # the data (derivatives for a derivative kind)
        shape,                        # the mode sizes
        order=None,                   # derivative kinds: the highest order
        weight=None,                  # plain probe (d,); a derivative kind: (n+1,) per order, or probe (d, n+1)
):                                    # the batch
    """The batch of a fit stated in the 2026.5.0 vocabulary, built with the public helpers: a plain kind at the
    jet shape ``()``; a derivative kind along the lines ``affine_jet(ww, pp)`` (entries: the apply kind at the one-hot
    jet) with ``prepare_probe_derivative_data`` / ``prepare_apply_derivative_data``; a 1-D per-order weight of a probe
    fit broadcast over the modes. (Test-only; independent of ``optimizers``' translation of the old call form.)"""
    if kind.endswith('_derivatives'):
        base, (first, pp) = kind[:-len('_derivatives')], sample
        w = None if weight is None else np.asarray(weight, dtype=float)
        if w is not None and base == 'probe' and w.ndim == 1:
            w = np.broadcast_to(w, (len(shape), order + 1)).copy()
        fit = derivative_fit(None, base, order, first, pp, data, block_weight=w, shape=shape)
    else:
        fit = globals()['fit'](None, kind, sample, data,
                               block_weight=None if weight is None else np.asarray(weight, dtype=float))
    return fit.batch


def frontend_batch(
        batch,                                # a backend batch (ragged), as the harness makes them
        x=None,                               # the point it goes to: a UniformTuckerTensorTrain -> packed to its N
        junk=True,                            # junk in the padding of the packed members
):                                            # the frontend batch of the same members
    """The frontend batch of a backend batch, for a frontend entry (``fitting.local_model``, the frontend optimizers):
    the same members (K4: the frontend takes its own batch and hands the backend its ``.data``), packed with
    ``pack(N=x.N)`` for a uniform point when its sample is ragged (what the frontend did with a ragged backend batch:
    ``pack_batch(batch, x.N)``); an entries index given as one array ``(d,) + W`` is the packed form already (the
    uniform layer's index), so such a batch is handed over as it is. The backend calls of the harness keep the backend
    batch. ``junk`` (the default): finite junk in the padding of the members it packs (``tests/_junk.py``);
    ``False`` for a test whose subject is the zeros."""
    import t3toolbox.fitting as fitting
    import t3toolbox.uniform_tucker_tensor_train as ut3
    front = batch_of(fitting, batch.kind, batch.order, batch.sample, batch.y, block_weight=batch.block_weight,
                                      full_weight=batch.full_weight)
    if isinstance(x, ut3.UniformTuckerTensorTrain) and isinstance(batch.sample, (tuple, list)):
        packed = front.pack(N=x.N)
        if not junk:
            return packed
        return dataclasses.replace(packed, **{name: _junk.packed_vectors(getattr(packed, name))
                                              for name in ('sample', 'y', 'full_weight')
                                              if isinstance(getattr(packed, name), ut3.PackedVectors)})
    return front


def old_model(
        kind:      str,               # the 2026.5.0 factory's kind: 'apply' -> apply_model, ...
        geometry,                     # the frontend geometry
        x,                            # the point (ragged or uniform; unstacked, or data shared over its stack)
        sample,
        residual,                     # the residual r = z(x) - y in the old form (derivative kinds: derivatives)
        order=None,
        weight=None,
        **kwargs,                     # regularizer, hessian, curvature_damping, frame
):                                    # the frontend LocalModel whose residual is `residual`
    """The 2026.5.0 factory ``<kind>_model(geometry, x, sample, residual, ...)`` in the new form: the data
    ``y = z(x) - residual`` (``z`` from the ragged point; derivative kinds through the derivative data), then
    ``fitting.local_model``. The model's residual is ``residual`` to rounding. The old factories took one ``y`` for a
    stacked model, so for a stacked ``x`` the residual must be ``z(x) - y`` with one ``y`` for every element; another
    raises (it would fit another residual than the one stated). That one ``y`` (and the full weight) is then given
    size-1 ``C`` axes (:func:`shared_over`), the new form of data shared by the stack."""
    import t3toolbox.fitting as fitting
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import _derivative_data as dd
    rx = x.to_t3() if isinstance(x, ut3.UniformTuckerTensorTrain) else x
    if kind.endswith('_derivatives'):
        base, (first, pp) = kind[:-len('_derivatives')], sample
        z = dd.forward(rx, base, first, pp, order)
    else:
        z = rx.entries(sample) if kind == 'entries' else (rx.probe(sample) if kind == 'probe' else rx.apply(sample))
    stack = len(rx.stack_shape)
    if isinstance(z, (list, tuple)):
        y = [np.asarray(zi) - np.asarray(ri) for zi, ri in zip(z, residual)]
        if stack:
            y = [_one_over_the_stack(yi, (slice(None),) * (yi.ndim - 1 - stack), stack) for yi in y]
    else:
        y = np.asarray(z) - np.asarray(residual)
        if stack:
            y = _one_over_the_stack(y, (Ellipsis,), stack)
    batch = old_vocabulary(kind, sample, y, tuple(rx.shape), order, weight)
    shared = shared_over(Fit(None, batch), tuple(rx.stack_shape))
    return fitting.local_model(geometry, frontend_batch(shared.batch, x), x, **kwargs)


def _one_over_the_stack(y, lead, stack):
    """``y``'s element 0 over the stack axes (the last ``stack`` axes after ``lead``), after checking every element
    has the same ``y`` (to rounding)."""
    first = y[lead + (0,) * stack]
    if not np.allclose(y, first[lead + (None,) * stack], rtol=1e-9, atol=1e-9 * max(1.0, float(np.max(np.abs(y))))):
        raise ValueError('old_model: a stacked point needs one y for every element (the residual z(x_c) - y); this '
                         'residual gives a different y per element')
    return first


def old_factory(kind: str):
    """The 2026.5.0 factory ``fitting.<kind>_model`` with its exact signature, in the new form (:py:func:`old_model`):
    ``apply_model`` / ``entries_model(geometry, x, sample, residual, regularizer, hessian, curvature_damping)``,
    ``probe_model(geometry, x, ww, residual, weight, ...)``, ``<kind>_derivatives_model(geometry, x, first, pp,
    order, residual, weight, ...)``."""
    if kind.endswith('_derivatives'):
        def factory(geometry, x, first, pp, order, residual, weight=None, regularizer=None, hessian='gauss_newton',
                    curvature_damping=None):
            return old_model(kind, geometry, x, (first, pp), residual, order, weight, regularizer=regularizer,
                             hessian=hessian, curvature_damping=curvature_damping)
    elif kind == 'probe':
        def factory(geometry, x, ww, residual, weight=None, regularizer=None, hessian='gauss_newton',
                    curvature_damping=None):
            return old_model(kind, geometry, x, ww, residual, None, weight, regularizer=regularizer, hessian=hessian,
                             curvature_damping=curvature_damping)
    else:
        def factory(geometry, x, sample, residual, regularizer=None, hessian='gauss_newton', curvature_damping=None):
            return old_model(kind, geometry, x, sample, residual, regularizer=regularizer, hessian=hessian,
                             curvature_damping=curvature_damping)
    return factory
