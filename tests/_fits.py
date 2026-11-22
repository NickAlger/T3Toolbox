# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Test-only: a fit for the backend optimizers, built from plain specs (graded messages, P16).

A backend fit is a geometry, an oracle, its batch and an optional regularizer. :class:`Fit` holds the four and
forwards each call to the backend function of the same name, every argument by keyword after the four, so a test reads
``fit.newton_cg(x0, max_newton=8)`` for ``newton_cg(geom, oracle, batch, x0, regularizer=..., max_newton=8)``. It is
a convenience of the tests only: the library has no such object (the optimizers take the four), and the real call
forms are pinned by the module doctests, by ``tests/backend/test_optimizers.py``'s own tests of the head, and by
``tests/test_dispatch.py``.

The builders:
- :func:`fit` -- a plain fit (or a fit of Taylor data at a jet shape ``order``): ``LeastSquaresOracle(kind, order)``
  and ``LeastSquaresBatch(sample, y, weight)``;
- :func:`derivative_fit` -- a fit of derivative data along the line ``w + s p`` (what the old derivative kinds fitted):
  the sample ``affine_jet(ww, pp)`` (entries: the apply kind at ``affine_jet(index_to_one_hot(index, shape), pp)``),
  the data and the weight through ``prepare_derivative_data``, so the objective is the old kinds' exactly
  (``1/2 sum_t |omega_t (d_t(x) - y_t)|^2`` on the derivatives);
- :func:`uniform` -- the same fit on the uniform layout: the geometry ``from_point`` of the packed start, the batch
  ``pack_batch``-ed, and the start's bare supercore pair.
"""
import typing as typ

import numpy as np

import t3toolbox.backend.optimizers as opt
import t3toolbox.backend.geometry as bgeo
import t3toolbox.backend.jets as jets
import t3toolbox.backend.uniform_fitting as uf
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch


class Fit(typ.NamedTuple):
    geom:         typ.Any
    oracle:       typ.Any
    batch:        typ.Any
    regularizer:  typ.Any = None

    def local_model(self, x, **kw):
        return opt.local_model(self.geom, self.oracle, self.batch, x, regularizer=self.regularizer, **kw)

    def objective(self, x, batch=None):
        return opt.point_objective(self.geom, self.oracle, self.batch if batch is None else batch, x,
                                   regularizer=self.regularizer)

    def newton_cg(self, x0, **kw):
        return opt.newton_cg(self.geom, self.oracle, self.batch, x0, regularizer=self.regularizer, **kw)

    def gradient_descent(self, x0, **kw):
        return opt.gradient_descent(self.geom, self.oracle, self.batch, x0, regularizer=self.regularizer, **kw)

    def mc_sgd(self, x0, rng, batch_size, **kw):
        return opt.mc_sgd(self.geom, self.oracle, self.batch, x0, rng, batch_size, regularizer=self.regularizer, **kw)

    def adam(self, x0, rng, batch_size, **kw):
        return opt.adam(self.geom, self.oracle, self.batch, x0, rng, batch_size, regularizer=self.regularizer, **kw)

    def padded_start(self, x0, x_old, **kw):
        return opt.padded_start(self.geom, self.oracle, self.batch, x0, x_old, **kw)

    def with_(self, **fields):                       # a copy with fields replaced (a regularizer, a batch)
        return self._replace(**fields)


def fit(
        geom,
        kind:         str,                           # 'probe' | 'apply' | 'entries'
        sample,                                      # ww (input jets at `order`) | index
        y,                                           # of the type of z
        regularizer=None,
        weight=None,                                 # probe (d,)+F, apply F, entries (); None = ones
        order:        typ.Tuple[int, ...] = (),
) -> Fit:
    return Fit(geom, LeastSquaresOracle(kind, tuple(order)), LeastSquaresBatch(sample, y, weight), regularizer)


def derivative_fit(
        geom,
        kind:         str,                           # 'probe' | 'apply' | 'entries' (entries: the apply kind at one-hots)
        order:        int,                           # the derivative order n: the jet shape (n,)
        sample,                                      # ww | index
        pp,                                          # the line's direction
        derivatives,                                 # derivative data: slot t the t-th derivative along the line
        regularizer=None,
        weight=None,                                 # on the derivative residuals: probe (d, n+1), else (n+1,); None = ones
        shape=None,                                  # entries: the mode sizes (for the one-hot vectors)
) -> Fit:
    o = (int(order),)
    if kind == 'entries':
        kind, sample = 'apply', jets.index_to_one_hot(sample, shape)
    y, w, _ = jets.prepare_derivative_data(kind, o, derivatives, None if weight is None else np.asarray(weight))
    return Fit(geom, LeastSquaresOracle(kind, o), LeastSquaresBatch(jets.affine_jet(sample, pp), y, w), regularizer)


def uniform(
        ragged:      Fit,                            # the fit on the ragged layout (its geometry names the uniform one)
        ux,                                          # the UniformTuckerTensorTrain start (minimal ranks)
        sharing=None,
) -> typ.Tuple[Fit, typ.Tuple]:                      # (the uniform fit, the start's bare supercore pair)
    manifold = isinstance(ragged.geom, bgeo.ManifoldGeometryOps)
    cls = bgeo.UniformManifoldGeometryOps if manifold else bgeo.UniformCorewiseGeometryOps
    geom = cls.from_point(ux.data, sharing)
    batch = uf.pack_batch(ragged.oracle.kind, ragged.oracle.order, ragged.batch, ux.N)
    return Fit(geom, ragged.oracle, batch, ragged.regularizer), (ux.data[0], ux.data[1])
