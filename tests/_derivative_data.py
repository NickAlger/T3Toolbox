# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Test-only: derivative data from the merged sampling methods (graded messages, P13b).

The ``*_derivatives*`` methods are gone. Their values are made here from the merged methods along the line
``w + s p``:
- ``probe(affine_jet(ww, pp), (n,))`` gives the Taylor coefficients;
- ``probe_taylor_to_derivatives`` or ``apply_taylor_to_derivatives`` gives the derivatives (slot ``t`` times ``t!``).

The entries kind is the apply kind at the one-hot jet. The old transposes took their residual in the derivatives'
convention, ``sum_t D_t^T c_t`` with ``D_t = t! T_t``, so they are the merged transposes of the residual with slot
``t`` multiplied by ``t!``: the same converters again. A packed (uniform) vector keeps its form.

This serves the tests that still fit with the old call form of the frontend optimizers and the tests written in
derivative coordinates. The plan's prescription, section 5.3, P13.

On a uniform object the merged method takes a ``PackedVectors`` (K4): a ragged sample or residual is packed to the
object's ``N``, with junk in its padding (``tests/_junk.py``), and a probe-type result is read back ragged; one
packed array is passed on as given (the old form).
"""
import math

import numpy as np

import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.uniform_tucker_tensor_train as ut3

import _junk


def _factorials(n):
    return np.array([math.factorial(t) for t in range(n + 1)], dtype=float)


def _scale(kind, n, value):
    """Slot ``t`` of the leading jet axis multiplied by ``t!``. A ragged probe vector keeps the form of a tuple; a
    packed one, ``(d,) + (n+1,) + ...``, keeps the form of an array."""
    if kind == 'probe' and packing.form_of(value) == 'packed':
        f = _factorials(n).reshape((1, n + 1) + (1,) * (np.ndim(value) - 2))
        return value * f
    return {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}[kind]((n,), value)


def _jet(kind, sample, pp, shape):
    """The input jet of the line, and the kind the merged method is called with (entries: apply at the one-hot)."""
    if kind == 'entries':
        return 'apply', jets.affine_jet(jets.index_to_one_hot(tuple(sample), shape), pp)
    return kind, jets.affine_jet(sample, pp)


def _packed(value, N, order=(), junk=True):
    """A per-mode value for a uniform method: ragged, ``PackedVectors.pack(value, N=N, order=order)``; anything
    else (one packed array, the old form) as given. ``junk`` (the default): finite junk in the padding of what
    it packs (``tests/_junk.py``); ``False`` for a test whose subject is the zeros."""
    if isinstance(value, (tuple, list)):
        packed = ut3.PackedVectors.pack(value, N=N, order=order)
        return _junk.packed_vectors(packed) if junk else packed
    return value


def _ragged(z):
    """A uniform method's probe-type result for a ragged sample read back ragged (``.unpack()``); anything else as
    it is."""
    return z.unpack() if isinstance(z, ut3.PackedVectors) else z


def forward(obj, kind, sample, pp, order):
    """``obj.<kind>_derivatives(sample, pp, order)``, for any of the four classes."""
    method, jet = _jet(kind, sample, pp, obj.shape)
    if isinstance(obj, ut3.UniformTuckerTensorTrain) or isinstance(obj, ubv.UT3Tangent):
        N = obj.N if isinstance(obj, ut3.UniformTuckerTensorTrain) else obj.frame.N
        return _scale(method, order, _ragged(getattr(obj, method)(_packed(jet, N, (order,)), (order,))))
    return _scale(method, order, getattr(obj, method)(jet, (order,)))


def tangent_transpose(cls, kind, residual, sample, pp, frame, order, sum_over_probes=False):
    """``cls.<kind>_derivatives_transpose(residual, sample, pp, frame, order, sum_over_probes)``,
    ``cls`` the ``T3Frame`` or the ``UT3Frame`` class (the transposes are its methods)."""
    method, jet = _jet(kind, sample, pp, frame.shape)
    c = _scale(method, order, residual)
    if cls is ubv.UT3Frame:
        jet, c = _packed(jet, frame.N, (order,)), _packed(c, frame.N)
    return getattr(cls, method + '_transpose')(frame, jet, c, (order,), sum_over_samples=sum_over_probes)


def corewise_transpose(x, kind, residual, sample, pp, order, sum_over_probes=False):
    """``x.<kind>_corewise_derivatives_transpose(residual, sample, pp, order, sum_over_probes)``."""
    method, jet = _jet(kind, sample, pp, x.shape)
    c = _scale(method, order, residual)
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        jet, c = _packed(jet, x.N, (order,)), _packed(c, x.N)
    return getattr(x, method + '_corewise_transpose')(jet, c, (order,), sum_over_samples=sum_over_probes).coordinates
