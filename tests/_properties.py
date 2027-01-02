# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the words of ``Spec(properties=)`` mean, written out for the tests: each a plain contraction on the ragged cores of one
stack element, sharing nothing with the library's own checkers. A test helper (not a test file).

:py:func:`holds` says whether an object has a property. ``tests/_comment_test_mode.py`` asks it of every stated return."""
import dataclasses
import re
import typing as typ

import numpy as np

import t3toolbox.tangent_vectors as bvf
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ranks import compute_minimal_ranks
from t3toolbox.backend.base.type_patterns import Parts, Whole, real_masks


FRAME = ('down_tucker_supercore', 'up_tt_supercore', 'left_tt_supercore', 'right_tt_supercore')


@dataclasses.dataclass(frozen=True, eq=False)
class Uniform:
    """An object of ``t3toolbox.uniform`` and its masks."""
    x:      typ.Any
    masks:  typ.Any

    @property
    def frame(self):                                 # AttributeError for what has none
        return Uniform(self.x.frame, self.masks)


def as_object(data, frame=None):
    """The object that raw data is, told by its layout: ``(tucker_cores, tt_cores)``; ``(tucker_supercore, tt_supercore, shape)``, every other slot real;
    ``(tucker_supercore, tt_supercore, shape, masks)``; a T3's two masks alone, the zero T3 on them, or a frame's four, the zero frame, with modes as large as the Tucker width; a frame's four stores, if uniform with ``shape`` and masks, or alone, every slot real; or, given the ``frame``'s data, coordinates at it. An
    object as it is; a uniform one is a :py:class:`Uniform`."""
    if not isinstance(data, (tuple, list)):
        return data
    if len(data) == 2 and frame is not None:
        frame = as_object(frame)
        return bvf.T3Tangent(frame, tuple(data)) if isinstance(frame, bvf.T3Frame) else Uniform(ut3.UT3TangentSupercores(frame.x, tuple(data)), frame.masks)
    masks = getattr(data[0], 'dtype', None) == bool
    if len(data) == 2 and masks:
        (tkm, ttm), n, r = data, data[0].shape[-1], data[1].shape[-1]
        return Uniform(ut3.UT3Supercores(np.zeros(tkm.shape + (n,)), np.zeros(tkm.shape[:-1] + (r, n, r)), (n,) * len(tkm)), ut3.UT3Masks(tkm, ttm))
    if len(data) == 2:
        return t3.TuckerTensorTrain(*map(tuple, data))
    if len(data) == 3:
        return t3.TuckerTensorTrain(tuple(B[..., :N] for B, N in zip(data[0], data[2])), tuple(data[1]))
    if len(data) == 4 and isinstance(data[0], (tuple, list)):
        return bvf.T3Frame(*data)
    if len(data) == 4 and masks:
        (nD, nU, rL, rR), C = (m.shape[-1] for m in data), data[0].shape[:-1]
        stores = [np.zeros(C + core) for core in ((nD, nD), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR))]
        return Uniform(ut3.UT3FrameSupercores(*stores, (nD,) * len(data[0])), ut3.UT3FrameMasks(*data))
    if len(data) == 4 and getattr(data[3], 'dtype', None) is not None:         # a uniform frame without masks: every slot is real
        (nD, N), (rL, nU, rR), C, d = data[0].shape[-2:], data[1].shape[-3:], data[0].shape[1:-2], len(data[0])
        return Uniform(ut3.UT3FrameSupercores(*data, (N,) * d), ut3.UT3FrameMasks(*(np.ones((n_edges,) + C + (n,), dtype=bool) for n_edges, n in (
            (d, nD), (d, nU), (d + 1, rL), (d + 1, rR)))))
    if len(data) == 4:
        return Uniform(ut3.UT3Supercores(*data[:3]), ut3.UT3Masks(*data[3]))
    if len(data) == 6:
        return Uniform(ut3.UT3FrameSupercores(*data[:5]), ut3.UT3FrameMasks(*data[5]))
    raise LookupError('data of %d parts: which object it is, is not known here' % len(data))


def taken_apart(x, patterns=(), call=()):
    """A ``UT3Masks`` or ``UT3FrameMasks`` as its arrays, and a ``UT3Supercores`` as ``(tucker_supercore, tt_supercore, shape)``, followed by its masks where its
    type, one of ``patterns``, names masks that are in the ``call``: without them every slot is real. A frame, and what stands at one, and a vector of the core
    space are a :py:class:`Uniform` with those masks. Anything else as it is."""
    kind = type(x).__name__
    if kind in ('UT3Masks', 'UT3FrameMasks'):
        return x.data
    if kind in ('UT3FrameSupercores', 'UT3BasePointSupercores', 'UT3TangentSupercores', 'UT3CotangentSupercores'):
        frame, path = (x, '') if kind == 'UT3FrameSupercores' else (x.frame, 'frame.')
        masks = as_object(frame.supercores).masks.data
        for pattern in patterns:
            try:
                found = real_masks(pattern, call)
            except LookupError:                      # None was given for them
                continue
            if found:
                masks = [found[path + name][axis] for name, axis in zip(FRAME, (0, 1, 0, 0))]
        return Uniform(x, ut3.UT3FrameMasks(*masks))
    over = lambda m, stack: np.broadcast_to(m.reshape(m.shape[:1] + (1,) * (1 + len(stack) - (m.ndim - 1)) + m.shape[1:]), m.shape[:1] + stack + m.shape[-1:])
    if kind == 'UT3CorewiseTangentSupercores':
        (dB, dG), stack = x.coordinates, x.stack_shape
        masks = np.ones((x.d, dB.shape[-2]), dtype=bool), np.ones((x.d + 1, dG.shape[-1]), dtype=bool)
        for pattern in patterns:
            try:
                found = real_masks(pattern, call)
            except LookupError:                      # None was given for them
                continue
            if found:
                masks = found['coordinates.dB'][0], found['coordinates.dG'][0]
        return Uniform(x, ut3.UT3Masks(*(over(m, stack) for m in masks)))
    if kind != 'UT3Supercores':
        return x
    data = (*x.supercores, x.shape)
    for pattern in patterns:
        try:
            masks = real_masks(pattern, call)
        except LookupError:                          # None was given for them
            continue
        if masks:
            return (*data, tuple(over(masks[name][0], x.stack_shape) for name in ('tucker_supercore', 'tt_supercore')))     # a mask over C serves K + C
    return data


def shape_named(sizes, call):
    """The shape whose ``value=`` names the mode sizes ``sizes``, found in the ``call``, the pairs of a pattern and a value."""
    def search(pattern, value):
        body = pattern.body
        if isinstance(body, Parts) and isinstance(value, (tuple, list)) and len(value) == len(body.patterns):
            return next((found for p, v in zip(body.patterns, value) for found in [search(p, v)] if found is not None), None)
        return tuple(value) if getattr(body, 'keyword', None) == 'value' and getattr(body.expr, '__len__', None) and any(
            isinstance(term, Whole) and term.name == sizes for term in body.expr) else None
    found = next((shape for p, v in call for shape in [search(p, v)] if shape is not None), None)
    if found is None:
        raise LookupError('no shape of the call has the mode sizes %s' % sizes)
    return found


def masks_at_shape(masks, shape):
    """The zero T3 of mode sizes ``shape`` on the two masks, or the zero frame on the four: what ``minimal ranks(N[i])`` of masks is
    asked of. Anything else as it is: an object that has a shape."""
    if not isinstance(masks, (tuple, list)) or getattr(masks[0], 'dtype', None) != bool:
        return masks
    if len(masks) == 4:
        (nD, nU, rL, rR), C = (m.shape[-1] for m in masks), masks[0].shape[:-1]
        return tuple(np.zeros(C + core) for core in ((nD, max(shape)), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR))) + (tuple(shape), tuple(masks))
    (tkm, ttm), r = masks, masks[1].shape[-1]
    return np.zeros(tkm.shape + (max(shape),)), np.zeros(tkm.shape[:-1] + (r, tkm.shape[-1], r)), tuple(shape), (tkm, ttm)


def with_its_masks(x, pattern, call, shape=None):
    """The raw T3 ``(tucker_supercore, tt_supercore)``, or the raw uniform frame, as the property of its signature means it: with the masks that ``real=`` in its ``pattern``
    names, found in the ``call``, the pairs of a pattern and a value (``type_patterns.real_masks``). ``x`` as it is where ``real=`` names none,
    or where it is neither. Without ``shape`` every mode has the padded width."""
    names = getattr(pattern and pattern.body, 'names', None)
    if names not in (('tucker_supercore', 'tt_supercore'), FRAME):
        return x
    masks = real_masks(pattern, call)
    if not masks:
        return x
    shape = (x[0].shape[-1],) * len(x[0]) if shape is None else tuple(shape)
    if names == FRAME:
        down, up, left, right = (masks[name] for name in FRAME)
        return (*x, shape, (down[0], up[1], left[0], right[0]))
    return (*x, shape, (masks['tucker_supercore'][0], masks['tt_supercore'][0]))


def elements(x) -> typ.List:
    """The stack elements of an object, each a ragged one; of a uniform object by its real slots."""
    kind = type(x).__name__
    if isinstance(x, Uniform):                       # UT3FrameSupercores: ut3.to_t3frame
        ragged = getattr(ut3, 'to_' + type(x.x).__name__[1:-len('Supercores')].lower())(x.x, x.masks)
    else:                                            # the older uniform classes and the uniform weights hold their masks
        ragged = x.to_t3() if kind == 'UniformTuckerTensorTrain' else getattr(x, 'to_' + kind[1:].lower())() if kind[:3] == 'UT3' else x
    out = []

    def walk(node):
        if isinstance(node, (tuple, list)):
            for child in node:
                walk(child)
        elif getattr(node, 'stack_shape', ()):
            walk(node.unstack())
        else:
            out.append(node)
    walk(ragged)
    return out


def same_frame(a, b) -> bool:
    """Whether two frames are equal up to rounding, element by element of their stack."""
    a, b = elements(a), elements(b)
    return len(a) == len(b) and all(bool(np.all(f.allclose(g))) for f, g in zip(a, b))


def _deviation(M) -> float:
    return float(np.max(np.abs(M - np.eye(len(M))), initial=0.0))


def _rows(B):         return _deviation(np.einsum('no,mo->nm', B, B))         # noqa: E704  a Tucker core
def _left(G):         return _deviation(np.einsum('anb,anc->bc', G, G))       # noqa: E704  left-orthogonal
def _right(G):        return _deviation(np.einsum('anb,cnb->ac', G, G))       # noqa: E704  right-orthogonal
def _up(G):           return _deviation(np.einsum('anb,amb->nm', G, G))       # noqa: E704  towards its Tucker core


def _orthogonal_towards(x, family: str, k: int) -> float:
    """The largest deviation from: every core of the T3 ``x`` but this one is orthogonal towards it."""
    B, G = ([np.asarray(c, float) for c in cores] for cores in x.data)
    d = len(B)
    k = k % d
    return max([0.0] + [_rows(B[i]) for i in range(d) if (family, i) != ('tucker', k)]
               + [_left(G[i]) for i in range(k)] + [_right(G[i]) for i in range(k + 1, d)]
               + ([_up(G[k])] if family == 'tucker' else []))


def _orthonormal_frame(frame) -> float:
    down, up, left, right = ([np.asarray(c, float) for c in cores] for cores in frame.data)
    return max(map(max, ([_rows(D) for D in down], [_up(U) for U in up], [_left(L) for L in left], [_right(R) for R in right])))


def _groups(sharing) -> typ.List[typ.List[int]]:
    return [[i for i, other in enumerate(sharing) if other == label] for label in dict.fromkeys(sharing)]


def _untied(factors, sharing) -> float:
    """The largest relative difference between the factors of one group."""
    out = [0.0]
    for first, *others in _groups(sharing):
        a = np.asarray(factors[first], float)
        for i in others:
            b = np.asarray(factors[i], float)
            if a.shape != b.shape:
                return np.inf
            out.append(float(np.linalg.norm(a - b) / (np.linalg.norm(a) or 1.0)))
    return max(out)


def _with_gaps(x) -> bool:
    """Whether an interior edge has padding before a real slot. The boundary legs are the first row of a T3's TT masks and the
    last; of a frame's masks (or a frame weight's), the first row of the left ones and the last of the right ones."""
    masks = [np.asarray(m) for m in (getattr(x, 'masks', None) or x.frame.masks).data]
    legs = {(1, 0), (1, len(masks[1]) - 1)} if len(masks) == 2 else {(2, 0), (3, len(masks[3]) - 1)}
    return any(np.any(np.diff(row.astype(int), axis=-1) > 0) for k, m in enumerate(masks) for i, row in enumerate(m) if (k, i) not in legs)


def holds(word: str, x, sharing=None, tolerance: float = 1e-8, i_d: typ.Optional[int] = None) -> bool:
    """Whether the object ``x`` has the property. ``sharing``: the group label of each mode, for ``tied`` and for the minimal ranks
    of a shared point. In ``orthogonal(tt[e-1])`` the letter, ``d`` or ``e``, is the length of ``x`` itself."""
    x = as_object(x)
    if word == 'prefix masks':
        return not _with_gaps(x) if type(x).__name__[0] == 'U' else True      # a ragged object has no masks
    if word == 'gauged':
        vectors = elements(x) if isinstance(x, Uniform) else [x]
        norms = [np.asarray(v.coordinate_norm()) for v in vectors]
        atol = tolerance * (1.0 + max([0.0] + [float(np.max(norm, initial=0.0)) for norm in norms]))
        return all(bool(np.all(np.asarray(v.is_gauged(atol)) | (norm <= tolerance)))       # is_gauged is relative to the norm: rounding error for a zero is gauged
                   for v, norm in zip(vectors, norms))
    if word == 'tied' and type(getattr(x, 'x', x)).__name__ in ('T3Tangent', 'UT3Tangent', 'UT3TangentSupercores'):
        raise LookupError('a tied tangent is one its shared geometry leaves alone: ask with its base point')
    out = []
    for e in elements(getattr(x, 'frame', x) if word in ('orthonormal frame', 'squashed') else x):
        point = e.to_t3() if type(e).__name__ == 'T3BasePoint' else e
        if word == 'orthonormal frame':
            out.append(_orthonormal_frame(e) <= tolerance)
        elif word.startswith('orthogonal('):
            family, index = re.fullmatch(r'orthogonal\((tt|tucker)\[(.*)\]\)', word).groups()
            out.append(_orthogonal_towards(e, family, eval(index, {'d': len(e.shape), 'e': len(e.shape), 'i': i_d, 'ii': i_d})) <= tolerance)
        elif word == 'tied':
            factors = e.coordinates[0] if hasattr(e, 'coordinates') else point.data[0]
            out.append(_untied(factors, sharing) <= tolerance)
        elif word == 'minimal ranks':
            if hasattr(e, 'left_ranks'):             # a frame: the two bases of an edge have one size, and those are minimal
                n, r = tuple(e.down_ranks), tuple(e.left_ranks[:-1]) + (e.right_ranks[-1],)
                out.append(n == tuple(e.up_ranks) and r[1:-1] == tuple(e.right_ranks[1:-1]) and compute_minimal_ranks(
                    e.shape, n, r, sharing=sharing) == (n, r))
                continue
            r = (point.tucker_ranks, point.tt_ranks)
            out.append(compute_minimal_ranks(point.shape, *r, sharing=sharing) == r)
        elif word == 'squashed':
            e = getattr(e, 'frame', e)
            r = (e.data[1] if len(e.data) == 2 else e.data[2])[0].shape[0], (e.data[1] if len(e.data) == 2 else e.data[3])[-1].shape[-1]
            out.append(max(r) <= 1)
        else:
            raise LookupError(word)
    return all(out)
