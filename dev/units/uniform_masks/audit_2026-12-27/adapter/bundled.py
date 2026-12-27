"""The interface of the OLD uniform classes, over t3toolbox.uniform: each object here is the new arrays ``a`` and the new masks ``masks``, and each method one
call of a new function. No mathematics here. Names that are not uniform classes (ragged classes, helpers) come from the library."""
import numpy as np, importlib, functools, types, sys
import t3toolbox as _t3t
import t3toolbox.uniform as N
import t3toolbox.manifold as _m, t3toolbox.corewise_vectors as _cv, t3toolbox.uniform_tangent_vectors as _otv, t3toolbox.uniform_tucker_tensor_train as _ottt
from t3toolbox.backend.base import common as _common
UT3Masks, UT3FrameMasks, PackedVectors = N.UT3Masks, N.UT3FrameMasks, N.PackedVectors

def _np(tree): return tree
def _a(x): return x.a if isinstance(x, _Bundle) else x
def _map(tree, f): return f(tree) if not isinstance(tree, (tuple, list)) else tuple(_map(t, f) for t in tree)
def _zip(ta, tm, cls): return cls._of(ta, tm) if not isinstance(ta, (tuple, list)) else tuple(_zip(x, y, cls) for x, y in zip(ta, tm))
def _const(ta, m, cls): return cls._of(ta, m) if not isinstance(ta, (tuple, list)) else tuple(_const(x, m, cls) for x in ta)
def _need(x, cls, name):
    if not isinstance(x, cls): raise TypeError('%s must be a %s; got a %s: one layer per call, convert with to_t3/from_t3' % (name, cls.__name__, type(x).__name__))
import os
def _samemasks(a, b):                                    # NOT in the new package: a vector there holds no masks to compare
    if not os.environ.get('NOMASKCHECK') and a.masks != b.masks: raise ValueError('ADAPTER: the masks disagree')

class _Bundle:
    __array_ufunc__ = None
    @classmethod
    def _of(cls, a, masks):
        x = object.__new__(cls); x.a, x.masks = a, masks; return x
    def __getattr__(self, name):
        if name in ('a', 'masks') or name.startswith('__'): raise AttributeError(name)
        try: return getattr(self.a, name)
        except AttributeError: raise AttributeError("ADAPTER: '%s' has no '%s'" % (type(self).__name__, name)) from None
    def validate(self): self.a.validate()
    def reverse(self): return self._of(self.a.reverse(), self.masks.reverse())
    def segment(self, start=None, stop=None): return self._of(self.a.segment(start, stop), self.masks.segment(start, stop))
    def to_jax(self): return self._of(self.a.to_jax(), self.masks)
    def to_numpy(self): return self._of(self.a.to_numpy(), self.masks)
    def copy(self): return self._of(self.a.copy(), self.masks)
    @property
    def contains_jax(self): return self.a.contains_jax
    def __repr__(self): return repr(self.a)
    def __eq__(self, o): return self is o or self.a == _a(o)
    def __hash__(self): return hash(self.a)
    def __neg__(self): return self._of(-self.a, self.masks)
    def __mul__(self, s): return self._of(self.a * _a(s), self.masks)
    def __rmul__(self, s): return self._of(_a(s) * self.a, self.masks)
    def __truediv__(self, s): return self._of(self.a / _a(s), self.masks)

def _f(name, out=None, two=False):
    """A method from the new function ``name(x, ..., masks, ...)``; ``out``: the class of a returned (arrays, masks)."""
    def method(self, *args, **kw):
        y = getattr(N, name)(self.a, self.masks, *args, **kw)
        return y if out is None else globals()[out]._of(*y[:2])
    return method

class UniformTuckerTensorTrain(_Bundle):
    def __init__(self, tk, tt, shape, masks): self.a, self.masks = N.UT3Supercores(tk, tt, shape), masks
    data = property(lambda s: (*s.a.supercores, s.a.shape, s.masks.data))
    tucker_ranks = property(lambda s: s.masks.tucker_ranks); tt_ranks = property(lambda s: s.masks.tt_ranks)
    structure = property(lambda s: (s.shape, s.tucker_ranks, s.tt_ranks, s.stack_shape))
    data_size = property(lambda s: N.data_size(s.a, s.masks))
    @staticmethod
    def from_t3(x, *a, **k): return UniformTuckerTensorTrain._of(*N.from_t3(x, *a, **k))
    zeros = staticmethod(lambda *a, **k: UniformTuckerTensorTrain._of(*N.zeros(*a, **k)))
    ones = staticmethod(lambda *a, **k: UniformTuckerTensorTrain._of(*N.ones(*a, **k)))
    randn = staticmethod(lambda *a, **k: UniformTuckerTensorTrain._of(*N.randn(*a, **k)))
    load = staticmethod(lambda *a, **k: UniformTuckerTensorTrain._of(*N.load(*a, **k)))
    def save(self, f): N.save(f, self.a, self.masks)
    def apply_masks(self): return self._of(N.apply_masks(self.a, self.masks), self.masks)
    to_dense, to_t3, norm = _f('to_dense'), _f('to_t3'), _f('norm')
    is_left_orthogonal, is_right_orthogonal = _f('is_left_orthogonal'), _f('is_right_orthogonal')
    minimal_ranks, has_minimal_ranks, oversampled_ranks = _f('minimal_ranks'), _f('has_minimal_ranks'), _f('oversampled_ranks')
    has_shared_tucker_factors = _f('has_shared_tucker_factors')
    for _n in ('squash_tails', 'down_orthogonalize_tucker_cores', 'up_orthogonalize_tt_cores', 'left_orthogonalize_tt_cores', 'right_orthogonalize_tt_cores', 'rank_adjustment_sweep'):
        locals()[_n] = _f(_n, 'UniformTuckerTensorTrain')
    def t3svd(self, *a, **k):
        x, m, s, t = N.t3svd(self.a, self.masks, *a, **k); return self._of(x, m), s, t
    def sum(self, axis=None):
        if axis is not None: raise NotImplementedError
        return N.sum(self.a, self.masks)
    def inner(self, o, *a, **k): return N.inner(self.a, _a(o), self.masks, getattr(o, 'masks', self.masks), *a, **k)
    def allclose(self, o, *a, **k): return N.allclose(self.a, _a(o), self.masks, getattr(o, 'masks', self.masks), *a, **k)
    def corewise_equal(self, o): return N.corewise_equal(self.a, _a(o), self.masks, getattr(o, 'masks', None))
    def direct_sum(self, o): return self._of(self.a.direct_sum(_a(o)), self.masks.direct_sum(getattr(o, 'masks', self.masks)))
    def direct_sum_stack(self, axis=None): return self._of(self.a.direct_sum_stack(axis), self.masks.direct_sum_stack(axis))
    def unscale_modes(self, s): return self._of(self.a.unscale_modes(s), self.masks)
    def widened(self, **k): return self._of(self.a.widened(**k), self.masks.widened(**k))
    def narrowed(self, **k): return self._of(self.a.narrowed(**k), self.masks.narrowed(**k))
    def unstack(self): return _zip(self.a.unstack(), self.masks.unstack(), type(self))
    @staticmethod
    def stack(tree): return UniformTuckerTensorTrain._of(N.UT3Supercores.stack(_map(tree, _a)), UT3Masks.stack(_map(tree, lambda x: x.masks)))
    @staticmethod
    def concatenate(p): return UniformTuckerTensorTrain._of(N.UT3Supercores.concatenate([_a(q) for q in p]), UT3Masks.concatenate([q.masks for q in p]))
    def __add__(self, o): return self.a + _a(o)
    def __radd__(self, o): return _a(o) + self.a
    def __sub__(self, o): return self.a - _a(o)
    def __rsub__(self, o): return _a(o) - self.a
    def entries(self, i, *b, **k): return N.entries(self.a, i, self.masks, *b, **k)
    def apply(self, w, *b, **k): return N.apply(self.a, w, self.masks, *b, **k)
    def probe(self, w, *b, **k): return N.probe(self.a, w, self.masks, *b, **k)
    def pushforward(self, v): return self._of(*N.pushforward(self.a, _a(v), self.masks))
    def pushforward_boundaries(self, v, *a, **k): return N.pushforward_boundaries(self.a, _a(v), *a, **k)
for _k in ('entries', 'apply', 'probe'):
    def _mk(k):
        def tangent(self, w, v, *b, **kw): return getattr(N, k + '_corewise_tangent')(self.a, w, _a(v), self.masks, *b, **kw)
        def transpose(self, w, c, *b, **kw): return UT3CorewiseCotangent._of(getattr(N, k + '_corewise_transpose')(self.a, w, c, self.masks, *b, **kw), self.masks)
        def hessian(self, w, c, v, *b, **kw): return UT3CorewiseCotangent._of(getattr(N, k + '_corewise_hessian')(self.a, w, c, _a(v), self.masks, *b, **kw), self.masks)
        def ftranspose(self, w, c, *b, **kw): return UT3Cotangent._of(getattr(N, 'tangent_' + k + '_transpose')(self.a, w, c, self.masks, *b, **kw), self.masks)
        return tangent, transpose, hessian, ftranspose
    _t, _tr, _h, _ft = _mk(_k)
    for _s, _g in (('tangent', _t), ('transpose', _tr), ('hessian', _h)): setattr(UniformTuckerTensorTrain, _k + '_corewise_' + _s, _g)
    globals()['_ft_' + _k] = _ft

class UT3Frame(_Bundle):
    def __init__(self, D, U, L, R, shape, masks): self.a, self.masks = N.UT3FrameSupercores(D, U, L, R, shape), masks
    data = property(lambda s: (*s.a.supercores, s.a.shape, s.masks.data))
    down_ranks = property(lambda s: s.masks.down_ranks); up_ranks = property(lambda s: s.masks.up_ranks)
    left_ranks = property(lambda s: s.masks.left_ranks); right_ranks = property(lambda s: s.masks.right_ranks)
    uniform_structure = property(lambda f: (f.d, f.N, f.nD, f.nU, f.rL, f.rR, f.stack_shape))
    coordinate_shapes = property(lambda f: ((f.d, f.nU, f.N), (f.d, f.rL, f.nD, f.rR)))
    structure = property(lambda f: (f.shape, f.down_ranks, f.up_ranks, f.left_ranks, f.right_ranks, f.stack_shape))
    orthogonality_residual = property(lambda s: N.frame_orthogonality_residual(s.a, s.masks))
    def apply_masks(self): return self._of(N.frame_apply_masks(self.a, self.masks), self.masks)
    is_orthogonal, minimal_ranks, has_minimal_ranks, tangent_space_dimension = _f('frame_is_orthogonal'), _f('frame_minimal_ranks'), _f('frame_has_minimal_ranks'), _f('tangent_space_dimension')
    def has_numerically_minimal_ranks(self, **k): return self.is_orthogonal() & self.has_minimal_ranks()
    def allclose(self, o, *a, **k): _samemasks(self, o); return N.frame_allclose(self.a, o.a, self.masks, *a, **k)
    from_t3frame = staticmethod(lambda *a, **k: UT3Frame._of(*N.from_t3frame(*a, **k)))
    to_t3frame, squash_tails = _f('to_t3frame'), _f('frame_squash_tails', 'UT3Frame')
    random_orthogonal = staticmethod(lambda *a, **k: UT3Frame._of(*N.random_orthogonal_frame(*a, **k)))
    @staticmethod
    def random_orthogonal_like(f):
        m = f.masks; return UT3Frame.random_orthogonal(f.shape, m.down_ranks, np.concatenate([m.left_ranks[:-1], m.right_ranks[-1:]]), f.stack_shape, use_jax=f.contains_jax)
    def unstack(self): return _zip(self.a.unstack(), self.masks.unstack(), type(self))
    @staticmethod
    def stack(tree): return UT3Frame._of(N.UT3FrameSupercores.stack(_map(tree, _a)), UT3FrameMasks.stack(_map(tree, lambda x: x.masks)))
    @staticmethod
    def concatenate(p): return UT3Frame._of(N.UT3FrameSupercores.concatenate([_a(q) for q in p]), UT3FrameMasks.concatenate([q.masks for q in p]))
    entries_transpose, apply_transpose, probe_transpose = _ft_entries, _ft_apply, _ft_probe

class _AtFrame(_Bundle):
    @property
    def frame(self):
        f = self.__dict__.get('_frame')
        if f is None or f.a is not self.a.frame: f = _FRAMES.get((id(self.a.frame), id(self.masks))) or UT3Frame._of(self.a.frame, self.masks); self.__dict__['_frame'] = f
        return f
    @classmethod
    def _of(cls, a, masks, frame=None):
        x = object.__new__(cls); x.a, x.masks = a, masks
        if frame is not None: x._frame = frame
        return x
    def __init__(self, frame, arrays):
        if not isinstance(frame, UT3Frame): raise TypeError('frame must be a UT3Frame; got a ' + type(frame).__name__)
        self.a, self.masks, self._frame = self._new(frame.a, tuple(arrays) if isinstance(arrays, list) else arrays), frame.masks, frame
    def unstack(self): return _zip(self.a.unstack(), self.masks.unstack(), type(self))
    @classmethod
    def stack(cls, tree): return cls._of(cls._new.stack(_map(tree, _a)), UT3FrameMasks.stack(_map(tree, lambda x: x.masks)))
    @classmethod
    def concatenate(cls, p): return cls._of(cls._new.concatenate([_a(q) for q in p]), UT3FrameMasks.concatenate([q.masks for q in p]))
_FRAMES = {}

class UT3BasePoint(_AtFrame):
    _new = N.UT3BasePointSupercores
    data = property(lambda s: (s.frame.data, s.a.centers))
    tucker_centers = property(lambda s: s.a.centers[0]); tt_centers = property(lambda s: s.a.centers[1])
    consistency_residual = property(lambda s: N.base_point_consistency_residual(s.a, s.masks))
    is_consistent, to_ut3, to_t3basepoint = _f('base_point_is_consistent'), _f('base_point_to_ut3', 'UniformTuckerTensorTrain'), _f('to_t3basepoint')
    squash_tails = _f('base_point_squash_tails', 'UT3BasePoint')
    def as_tangent(self): return UT3Tangent._of(self.a.as_tangent(), self.masks, self.frame)
    def allclose(self, o, *a, **k): _samemasks(self, o); return N.base_point_allclose(self.a, o.a, self.masks, *a, **k)
    from_t3basepoint = staticmethod(lambda *a, **k: UT3BasePoint._of(*N.from_t3basepoint(*a, **k)))

class _Coords(_AtFrame):
    data = property(lambda s: (s.frame.data, s.a.coordinates))
    tucker_coordinates = property(lambda s: s.a.coordinates[0]); tt_coordinates = property(lambda s: s.a.coordinates[1])
    frame_stack_shape = property(lambda s: s.a.frame.stack_shape)
    _coordinate_masks = property(lambda s: _otv._coordinate_masks(s.frame, s.a.coordinates))
    @classmethod
    def zeros(cls, frame, tangent_stack_shape=()): return cls._of(cls._new.zeros(frame.a, tangent_stack_shape), frame.masks, frame)
    @classmethod
    def zeros_like(cls, v): return cls.zeros(v.frame, v.tangent_stack_shape)
    @classmethod
    def unit(cls, frame, index): return cls(frame, N.tangent_unit(frame.a, index, frame.masks).coordinates)
    def _k(self, a): return self._of(a, self.masks, self.frame)
    def __neg__(self): return self._k(-self.a)
    def __mul__(self, s): return self._k(self.a * _a(s))
    def __rmul__(self, s): return self._k(_a(s) * self.a)
    def __truediv__(self, s): return self._k(self.a / _a(s))
    def __add__(self, o):
        if not isinstance(o, _Coords): return self.a + _a(o)
        _samemasks(self, o); return self._k(self._add(self.a, o.a, self.masks))
    __radd__ = lambda self, o: _a(o) + self.a
    __rsub__ = lambda self, o: _a(o) - self.a
    def __sub__(self, o):
        if not isinstance(o, _Coords): return self.a - _a(o)
        return self + (-o)
    def sum_tangents(self, axis=None): return self._k(self.a.sum_tangents(axis))
    def unstack_tangents(self): return _map(self.a.unstack_tangents(), self._k)
    @classmethod
    def stack_tangents(cls, tree):
        leaf = tree
        while isinstance(leaf, (tuple, list)): leaf = leaf[0]
        a = N.stack_tangents(_map(tree, _a), leaf.masks); return cls._of(a, leaf.masks, leaf.frame)
    def unstack_frame(self): return self.unstack()
    @classmethod
    def stack_frame(cls, tree): return cls.stack(tree)
    @classmethod
    def _from(cls, name, v, a, k): return cls._of(*getattr(N, name)(v, *a, **k))

class UT3Tangent(_Coords):
    _new, _add = N.UT3TangentSupercores, staticmethod(N.tangent_add)
    to_dense, to_ut3, to_t3tangent = _f('tangent_to_dense'), _f('tangent_to_ut3', 'UniformTuckerTensorTrain'), _f('to_t3tangent')
    def to_ut3_boundaries(self, *a, **k): return N.tangent_to_ut3_boundaries(self.a, *a, **k)
    squash_tails = _f('tangent_squash_tails', 'UT3Tangent')
    def gauged(self): return self._k(N.gauged(self.a, self.masks))
    def normalized(self): return self._k(N.normalized(self.a, self.masks))
    gauge_residual, is_gauged, coordinate_norm = _f('gauge_residual'), _f('is_gauged'), _f('tangent_coordinate_norm')
    def coordinate_dot(self, o): _need(o, UT3Tangent, 'other'); return N.tangent_coordinate_dot(self.a, o.a, self.masks)
    def allclose(self, o, *a, **k): _need(o, UT3Tangent, 'other'); return N.tangent_allclose(self.a, o.a, self.masks, *a, **k)
    def entries(self, i, *b, **k): return N.tangent_entries(self.a, i, self.masks, *b, **k)
    def apply(self, w, *b, **k): return N.tangent_apply(self.a, w, self.masks, *b, **k)
    def probe(self, w, *b, **k): return N.tangent_probe(self.a, w, self.masks, *b, **k)
    from_t3tangent = staticmethod(lambda v, *a, **k: UT3Tangent._from('from_t3tangent', v, a, k))

class UT3Cotangent(_Coords):
    _new, _add = N.UT3CotangentSupercores, staticmethod(N.cotangent_add)
    to_t3cotangent = _f('to_t3cotangent')
    def pair(self, v): return N.tangent_pair(self.a, _a(v), self.masks)
    def coordinate_dot(self, v): return N.cotangent_coordinate_dot(self.a, _a(v), self.masks)
    def allclose(self, o, *a, **k): _need(o, UT3Cotangent, 'other'); return N.cotangent_allclose(self.a, o.a, self.masks, *a, **k)
    from_t3cotangent = staticmethod(lambda v, *a, **k: UT3Cotangent._from('from_t3cotangent', v, a, k))

class _Core(_Bundle):
    def __init__(self, coordinates, shape, masks): self.a, self.masks = self._new(coordinates, shape), masks
    data = property(lambda s: (*s.a.coordinates, s.a.shape, s.masks.data))
    tucker_coordinates = property(lambda s: s.a.coordinates[0]); tt_coordinates = property(lambda s: s.a.coordinates[1])
    @property
    def _full_masks(self):
        from t3toolbox.backend.algebra import ufv_masking as fm
        return fm._masks_over_stack(self.masks.data, self.masks.stack_shape, self.a.stack_shape[:len(self.a.stack_shape) - len(self.masks.stack_shape)]) if False else _cv.UT3CorewiseTangent(self.a.coordinates, self.a.shape, self.masks)._full_masks
    _coordinate_masks = property(lambda s: _cv.UT3CorewiseTangent(s.a.coordinates, s.a.shape, s.masks)._coordinate_masks)
    def __add__(self, o): return self._of(self.a + _a(o), self.masks) if isinstance(o, _Core) else self.a + _a(o)
    def __sub__(self, o): return self._of(self.a - _a(o), self.masks) if isinstance(o, _Core) else self.a - _a(o)
    __radd__ = lambda self, o: _a(o) + self.a
    __rsub__ = lambda self, o: _a(o) - self.a
    @classmethod
    def zeros(cls, x, stack=()): return cls._of(cls._new.zeros(x.a, stack), x.masks)
    # COMPOSED BY THE ADAPTER: the new package has no function for these
    def _as_t3(self):
        K = self.a.stack_shape[:len(self.a.stack_shape) - len(self.masks.stack_shape)]
        m = self.masks
        for k in reversed(K): m = UT3Masks.stack((m,) * k)
        return N.UT3Supercores(*self.a.coordinates, self.a.shape), m
    def unstack(self):
        a, m = self._as_t3(); return _zip(_map(a.unstack(), lambda x: self._new(x.supercores, x.shape)), m.unstack(), type(self))
    @classmethod
    def stack(cls, tree): 
        x = N.UT3Supercores.stack(_map(tree, lambda v: N.UT3Supercores(*v.a.coordinates, v.a.shape))); return cls._of(cls._new(x.supercores, x.shape), UT3Masks.stack(_map(tree, lambda v: v.masks)))
    def _ragged(self, cls): a, m = self._as_t3(); return _map(N.to_t3(a, m), lambda x: cls(x.data))
    def allclose(self, o, rtol=1e-9, atol=0.0):
        n = lambda w: N.coordinate_norm(N.UT3CorewiseTangentSupercores(w.coordinates, w.shape), self.masks)
        return n(self.a - o.a) <= atol + rtol * np.maximum(n(self.a), n(o.a))

class UT3CorewiseTangent(_Core):
    _new = N.UT3CorewiseTangentSupercores
    coordinate_norm = _f('coordinate_norm')
    def coordinate_dot(self, o): return N.coordinate_dot(self.a, _a(o), self.masks)
    def to_t3corewisetangent(self): return self._ragged(_cv.T3CorewiseTangent)
    from_t3corewisetangent = staticmethod(lambda v, x: UT3CorewiseTangent._of(N.from_t3corewisetangent(v, _a(x), getattr(x, 'masks', None)), x.masks))
class UT3CorewiseCotangent(_Core):
    _new = N.UT3CorewiseCotangentSupercores
    def pair(self, v): return N.pair(self.a, _a(v), self.masks)
    def to_t3corewisecotangent(self): return self._ragged(_cv.T3CorewiseCotangent)
    from_t3corewisecotangent = staticmethod(lambda g, x: UT3CorewiseCotangent._of(N.UT3CorewiseCotangentSupercores(N.from_t3corewisetangent(_cv.T3CorewiseTangent(g.coordinates), x.a, x.masks).coordinates, x.a.shape), x.masks))

def ut3_orthogonal_representations(x, *a, **k): return UT3BasePoint._of(*N.orthogonal_representations(x.a, x.masks, *a, **k))
def ut3svd_orthogonal_representations(x, *a, **k):
    p, m, s, t = N.t3svd_orthogonal_representations(x.a, x.masks, *a, **k); return UT3BasePoint._of(p, m), s, t

def _is_new(*xs): return any(isinstance(x, _Bundle) for x in xs)
_WORD = {'ones': 'open'}                                  # the default word of project_ambient has another name
def _ms(x): return getattr(x, 'masks', None)                # a ragged operand has none: the new function refuses it
class _Geometry:
    """Either layer: a ragged call goes to the old geometry, a uniform one to the new."""
    def __init__(self, old, new): self.old, self.new = old, new
    __eq__ = lambda s, o: isinstance(o, _Geometry) and s.new == o.new and s.old == o.old
    __hash__ = lambda s: hash(s.new)
    __repr__ = lambda s: repr(s.new)
    sharing = property(lambda s: s.new.sharing)
    shared = property(lambda s: isinstance(s.new, N.UT3SharedManifoldGeometry))
    corewise = property(lambda s: isinstance(s.new, N.UT3CorewiseGeometry))
    def _go(self, name, xs, kw, masks, wrap=None, tail=()):
        if not _is_new(*xs): return getattr(self.old, name)(*xs, *tail, **kw)
        y = getattr(self.new, name)(*map(_a, xs), *masks(), *tail, **kw)
        return y if wrap is None else wrap(y)
    def base_point(self, x):
        return self._go('base_point', (x,), {}, lambda: (_ms(x),), lambda y: x if y[0] is x.a else (UniformTuckerTensorTrain if self.corewise else UT3BasePoint)._of(*y))
    def riesz(self, *a, **k):
        g = a[-1]; w = (lambda y: UT3CorewiseTangent._of(y, _ms(g))) if self.corewise else (lambda y: UT3Tangent._of(y, _ms(g), g.frame))
        return self._go('riesz', a, k, lambda: (_ms(a[0]),), w)
    def inner(self, u, v): return self._go('inner', (u, v), {}, lambda: (_ms(u),))
    def norm(self, v): return self._go('norm', (v,), {}, lambda: (_ms(v),))
    def retract(self, p, v, **k): return self._go('retract', (p, v), k, lambda: (_ms(p),), lambda y: UniformTuckerTensorTrain._of(*y))
    def project_ambient(self, f, z, *b, **k):
        if not _is_new(f, z): return self.old.project_ambient(f, z, *b, **k)
        k.pop('method', None); b = list(b[1:]) if len(b) > 2 else list(b)
        left_boundary, right_boundary = (b + [k.pop('left_boundary', 'ones'), k.pop('right_boundary', 'ones')])[:2] if not b else (b + ['ones'])[:2]
        w = lambda b: _WORD.get(b, b) if isinstance(b, str) else b
        frame = f.frame if isinstance(f, UT3BasePoint) else f
        return UT3Tangent._of(self.new.project_ambient(_a(f), _a(z), _ms(f), _ms(z), w(left_boundary), w(right_boundary), **k), _ms(f), frame)
    def transport(self, v, f, **k): return self._go('transport', (v, f), k, lambda: (_ms(v), _ms(f)), lambda y: UT3Tangent._of(y, _ms(f), getattr(f, 'frame', f) if isinstance(f, UT3BasePoint) else f))
    def project_tied(self, p, v, **k): return self._go('project_tied', (p, v), k, lambda: (_ms(p),), lambda y: UT3Tangent._of(y, _ms(p), p.frame))
    def shared_frame_data(self, p): return self._go('shared_frame_data', (p,), {}, lambda: (_ms(p),))
    def randn(self, f, tangent_stack_shape=(), **k):
        if not _is_new(f): return self.old.randn(f, tangent_stack_shape, **k)
        zp = k.pop('zero_padding', None)
        y = self.new.randn(f.a, _ms(f), tuple(tangent_stack_shape), **k)
        if self.corewise:
            y = UT3CorewiseTangent._of(y, _ms(f))
        else: y = UT3Tangent._of(y, _ms(f), f.frame if isinstance(f, UT3BasePoint) else f)
        return y
MANIFOLD, COREWISE = _Geometry(_m.MANIFOLD, N.MANIFOLD), _Geometry(_m.COREWISE, N.COREWISE)
def shared(g, s): return _Geometry(_m.shared(g.old, s), N.shared(g.new, s))

def _coordinate_masks(frame, coordinates): return _otv._coordinate_masks(frame, coordinates)
def _flatten_leaves(tree, cls): return [tree] if isinstance(tree, cls) else [l for t in tree for l in _flatten_leaves(t, cls)]
def _frame_of(d): return UT3Frame(*d[:5], UT3FrameMasks(*d[5]))

try:
    import jax
    for _c in (UniformTuckerTensorTrain, UT3Frame, UT3BasePoint, UT3Tangent, UT3Cotangent, UT3CorewiseTangent, UT3CorewiseCotangent):
        jax.tree_util.register_pytree_node(_c, lambda x: ((x.a,), _ms(x)), functools.partial(lambda c, m, ch: c._of(ch[0], m), _c))
except ImportError: pass

def __getattr__(name):                                    # everything else is the library's: ragged classes, helpers
    for mod in (_m, _cv, _otv, _ottt, _t3t):
        if hasattr(mod, name): return getattr(mod, name)
    raise AttributeError(name)

def _replace(x, **k):                                     # dataclasses.replace for the bundles
    import dataclasses
    if not isinstance(x, _Bundle): return dataclasses.replace(x, **k)
    masks, frame = k.pop('masks', x.masks), k.pop('frame', None)
    if isinstance(frame, UT3Frame): k['frame'] = frame.a; masks = frame.masks
    return type(x)._of(dataclasses.replace(x.a, **k), masks)
