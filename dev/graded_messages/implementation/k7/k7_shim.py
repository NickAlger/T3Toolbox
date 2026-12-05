"""K7's measuring shim (a pytest plugin; design phase only, never part of the library or the suite).

Loaded with ``-p k7_shim`` (``PYTHONPATH`` holding this folder and the tree under test). Three modes, by ``K7_MODE``:

- ``census``: wraps the mask-holders (the engine ``sampling_variables`` on a uniform frame, ``ut3_unscale_coordinates``,
  ``LeastSquaresOracle.query`` on a uniform frame) and records, per call, which inputs reach them with junk in their
  padding today (nothing is changed).
- ``door``: the same wrappers write junk into the padding of every input of every call (a copy; the caller's arrays are
  untouched): what a hostile default "at the door of the mask-holders" would do to the whole suite.
- ``build``: wraps the constructors of uniform objects and packed data, and writes junk into the padding of what they
  return **when the caller is test code** (a file under ``tests/``): what a hostile default "where the tests build
  their objects" would do. Library-internal calls are untouched (the library's outputs stay canonical).

``K7_JUNK``: ``finite`` (1e3 times a normal draw), ``hostile`` (+inf, -inf, nan in different slots), ``inf``, ``nan``.
In ``build`` mode the cores of a point, a frame or a tangent always get finite junk (the user's contract: the padding
of cores must be finite, PACKING_PLAN 1.3) and the per-mode data get ``K7_JUNK``; in ``door`` mode every input gets
``K7_JUNK`` (the engine's own contract: anything). ``K7_OUT``: a folder for the per-process JSON record.

The padding is computed here, from each object's own masks and shape, by this file's own table (never the engine's
``_UNIFORM_MASKS``: a shim that read the engine's table would leave unjunked exactly the slot a mutant of that table
stops selecting). Calls with jax tracers are passed through untouched; jax eager arrays get ``jnp.where``.
"""
import dataclasses
import functools
import inspect
import json
import os
import sys
import zlib
from collections import defaultdict

import numpy as np

MODE = os.environ.get('K7_MODE', 'off')
JUNK = os.environ.get('K7_JUNK', 'finite')
OUT = os.environ.get('K7_OUT', '.')
TESTS_MARK = os.sep + 'tests' + os.sep
REC = defaultdict(lambda: defaultdict(int))
COUNTER = [0]


# ------------------------------------------------------------------ junk
def _rng():
    COUNTER[0] += 1
    test = os.environ.get('PYTEST_CURRENT_TEST', '?')
    return np.random.default_rng(zlib.crc32(test.encode()) + COUNTER[0])


def _junk(shape, which):
    z = _rng().standard_normal(shape)
    if which == 'finite':
        return 1e3 * z
    if which == 'hostile':
        return np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))
    return np.full(shape, float(which))


def _is_tracer(x):
    try:
        import jax
        return isinstance(x, jax.core.Tracer)
    except Exception:
        return False


def _is_jax(x):
    return type(x).__module__.split('.')[0] in ('jax', 'jaxlib')


def _dirty(x, real, which):
    """x with junk where ``real`` (host bool, broadcastable) is False; same dtype, same array module."""
    if x is None or _is_tracer(x):
        return x
    dt = np.dtype(x.dtype)
    if not np.issubdtype(dt, np.inexact):
        return x
    real = np.broadcast_to(real, x.shape)
    if real.all():
        return x
    junk = _junk(x.shape, which).astype(dt)
    if _is_jax(x):
        import jax.numpy as jnp
        return jnp.where(real, x, junk.astype(dt))
    return np.where(real, np.asarray(x), junk)


def _had_junk(x, real):
    """Whether x already holds anything but zero in its padding (the census)."""
    if x is None or _is_tracer(x):
        return None
    a = np.asarray(x)
    if not np.issubdtype(a.dtype, np.inexact):
        return None
    pad = ~np.broadcast_to(real, a.shape)
    if not pad.any():
        return 'no-padding'
    vals = a[pad]
    if not np.all(np.isfinite(vals)):
        return 'nonfinite'
    return 'finite' if np.any(vals != 0) else 'zero'


# ------------------------------------------------------------------ the padding, by this file's own table
SPEC = {   # one (family, part) per trailing core axis; 'lo' bonds 0..d-1, 'hi' bonds 1..d
    'down_tucker': (('down', None), ('N', None)),
    'up_tt': (('left', 'lo'), ('up', None), ('right', 'hi')),
    'left_tt': (('left', 'lo'), ('down', None), ('left', 'hi')),
    'right_tt': (('right', 'lo'), ('down', None), ('right', 'hi')),
    'tucker_var': (('up', None), ('N', None)),
    'tt_var': (('left', 'lo'), ('down', None), ('right', 'hi')),
    'edge': (('N', None),),
}


def _families(obj):
    """The families of a uniform frame (6) or point (4) .data."""
    if len(obj) == 6:
        shape, (down, up, left, right) = obj[4], obj[5]
    else:
        shape, (down, left) = obj[2], obj[3]
        up, right = down, left
    N = int(np.shape(obj[0])[-1])
    Nmask = np.arange(N) < np.asarray(shape).reshape(-1, 1)
    return dict(down=np.asarray(down, bool), up=np.asarray(up, bool), left=np.asarray(left, bool),
                right=np.asarray(right, bool), N=Nmask)


def _real(xshape, spec, fam):
    n_core = len(spec)
    n_stack = len(xshape) - 1 - n_core
    total = np.ones((1,) * len(xshape), bool)
    for j, (family, part) in enumerate(spec):
        m = fam[family]
        m = m[:-1] if part == 'lo' else (m[1:] if part == 'hi' else m)
        stack = m.shape[1:-1]
        m = m.reshape(m.shape[:1] + (1,) * (n_stack - len(stack)) + stack + (1,) * j + m.shape[-1:]
                      + (1,) * (n_core - 1 - j))
        total = total & m
    return total


def _edge_real(xshape, fam):
    """A packed per-mode array (d,)+lead+(N,): real on each mode's first N_i slots."""
    m = fam['N']
    return m.reshape(m.shape[:1] + (1,) * (len(xshape) - 2) + m.shape[-1:])


def _point_like(v):
    return (isinstance(v, tuple) and len(v) in (4, 6) and hasattr(v[0], 'shape') and not isinstance(v[0], tuple)
            and isinstance(v[-2], tuple) and isinstance(v[-1], tuple))


# ------------------------------------------------------------------ door mode: the mask-holders
def _caller_test():
    return os.environ.get('PYTEST_CURRENT_TEST', '?').rsplit(' (', 1)[0]


def _note(fn, what, status):
    REC[fn][what + ':' + str(status)] += 1


def _treat(fn, what, x, real, which):
    """census: note; door: dirty."""
    if x is None:
        return x
    _note(fn, what, _had_junk(x, real))                         # the census: what the call brought today
    if MODE == 'census':
        return x
    return _dirty(x, real, which)


def _engine_args(fn, b):
    import t3toolbox.backend.sampling_variables as sv
    frame = b['frame']
    if not (isinstance(frame, (tuple, list)) and hasattr(frame[0], 'shape') and not isinstance(frame[0], tuple)):
        _note(fn, 'call', 'ragged')
        return b
    _note(fn, 'call', 'uniform')
    fam = _families(frame)
    kind = b['kind']
    out = dict(b)
    if len(frame) == 6:
        names = ('down_tucker', 'up_tt', 'left_tt', 'right_tt')
    else:
        names = ('down_tucker', 'left_tt')
    stores = tuple(_treat(fn, 'store_' + n, frame[k], _real(frame[k].shape, SPEC[n], fam), JUNK)
                   for k, n in enumerate(names))
    out['frame'] = stores + tuple(frame[len(names):])
    if kind != 'entries' and hasattr(b['sample'], 'shape'):
        out['sample'] = _treat(fn, 'sample', b['sample'], _edge_real(b['sample'].shape, fam), JUNK)
    if kind == 'probe':
        for name in ('y', 'full_weight'):
            v = b.get(name)
            if v is not None and hasattr(v, 'shape') and np.ndim(v) >= 2:
                out[name] = _treat(fn, name, v, _edge_real(v.shape, fam), JUNK)
    var = b.get('variations')
    if var is not None and all(hasattr(a, 'shape') for a in var):
        V, H = var
        out['variations'] = (_treat(fn, 'V', V, _real(V.shape, SPEC['tucker_var'], fam), JUNK),
                             _treat(fn, 'H', H, _real(H.shape, SPEC['tt_var'], fam), JUNK))
    cd = b.get('core_directions')
    if cd is not None and all(hasattr(a, 'shape') for a in cd):
        Dd, Ld = cd
        out['core_directions'] = (_treat(fn, 'D_dot', Dd, _real(Dd.shape, SPEC['down_tucker'], fam), JUNK),
                                  _treat(fn, 'L_dot', Ld, _real(Ld.shape, SPEC['left_tt'], fam), JUNK))
    Vc = b.get('Vc')
    if Vc is not None and hasattr(Vc, 'shape'):
        out['Vc'] = _treat(fn, 'Vc', Vc, _real(Vc.shape, SPEC['tucker_var'], fam), JUNK)
    held = b.get('held')
    if held is not None and kind == 'probe':
        changed = {}
        for name in held.keys():
            v = held[name]
            if name in ('Jp', 'r', 'z') and hasattr(v, 'shape'):
                changed[name] = _treat(fn, 'held_' + name, v, _edge_real(v.shape, fam), JUNK)
        if changed and MODE == 'door':
            out['held'] = held.with_values(**changed)
    return out


def _wrap_engine():
    import t3toolbox.backend.sampling_variables as sv
    orig = sv.sampling_variables
    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def engine(*args, **kwargs):
        try:
            b = sig.bind(*args, **kwargs)
            b.apply_defaults()
            new = _engine_args('engine', dict(b.arguments))
        except Exception as e:                                  # malformed: let the library answer
            _note('engine', 'skip', type(e).__name__)
            return orig(*args, **kwargs)
        return orig(**new)
    sv.sampling_variables = engine


def _wrap_unscale():
    import t3toolbox.backend.data_preparation as dp
    orig = dp.ut3_unscale_coordinates

    @functools.wraps(orig)
    def unscale(x, scales):
        try:
            fam = _families(x)
            B = _treat('unscale', 'tucker', x[0], _real(np.shape(x[0]), SPEC['down_tucker'], fam), JUNK)
            G = _treat('unscale', 'tt', x[1], _real(np.shape(x[1]), SPEC['left_tt'], fam), JUNK)
            s = _treat('unscale', 'scales', scales, _edge_real(np.shape(scales), fam), JUNK) \
                if hasattr(scales, 'shape') else scales
            x = (B, G) + tuple(x[2:])
        except Exception as e:
            _note('unscale', 'skip', type(e).__name__)
            return orig(x, scales)
        return orig(x, s)
    dp.ut3_unscale_coordinates = unscale


def _wrap_oracle():
    import t3toolbox.backend.fitting as bf
    orig = bf.LeastSquaresOracle.query
    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def query(*args, **kwargs):
        try:
            b = sig.bind(*args, **kwargs)
            frame, batch = b.arguments['frame'], b.arguments['batch']
            if not (isinstance(frame, (tuple, list)) and hasattr(frame[0], 'shape')
                    and not isinstance(frame[0], tuple)):
                _note('oracle', 'call', 'ragged')
                return orig(*args, **kwargs)
            _note('oracle', 'call', 'uniform')
            fam = _families(frame)
            names = ('down_tucker', 'up_tt', 'left_tt', 'right_tt') if len(frame) == 6 else ('down_tucker', 'left_tt')
            stores = tuple(_treat('oracle', 'store_' + n, frame[k], _real(frame[k].shape, SPEC[n], fam), JUNK)
                           for k, n in enumerate(names))
            b.arguments['frame'] = stores + tuple(frame[len(names):])
            fields = {}
            if batch.kind != 'entries' and hasattr(batch.sample, 'shape'):
                fields['sample'] = _treat('oracle', 'sample', batch.sample, _edge_real(batch.sample.shape, fam), JUNK)
            if batch.kind == 'probe':
                for name in ('y', 'full_weight'):
                    v = getattr(batch, name)
                    if v is not None and hasattr(v, 'shape') and np.ndim(v) >= 2:
                        fields[name] = _treat('oracle', name, v, _edge_real(v.shape, fam), JUNK)
            if MODE == 'door' and fields:
                b.arguments['batch'] = dataclasses.replace(batch, **fields)
        except Exception as e:
            _note('oracle', 'skip', type(e).__name__)
            return orig(*args, **kwargs)
        return orig(*b.args, **b.kwargs)
    bf.LeastSquaresOracle.query = query


# ------------------------------------------------------------------ build mode: the constructors, from test code
def _from_tests(depth=2):
    f = sys._getframe(depth)
    return TESTS_MARK in f.f_code.co_filename


def _dirty_point_data(data):
    """A uniform point's .data with finite junk in its padding (by its own masks)."""
    fam = _families(data)
    B = _dirty(data[0], _real(np.shape(data[0]), SPEC['down_tucker'], fam), 'finite')
    G = _dirty(data[1], _real(np.shape(data[1]), SPEC['left_tt'], fam), 'finite')
    return B, G


def _dirty_frame_data(data):
    fam = _families(data)
    return tuple(_dirty(data[k], _real(np.shape(data[k]), SPEC[n], fam), 'finite')
                 for k, n in enumerate(('down_tucker', 'up_tt', 'left_tt', 'right_tt')))


def _dirty_variations_data(data):
    """UT3Variations .data (V, H, shape, (down, up, left, right)): V on up & N, H on left, down, right."""
    shape, (down, up, left, right) = data[2], data[3]
    N = int(np.shape(data[0])[-1])
    fam = dict(down=np.asarray(down, bool), up=np.asarray(up, bool), left=np.asarray(left, bool),
               right=np.asarray(right, bool), N=np.arange(N) < np.asarray(shape).reshape(-1, 1))
    # variation left/right masks are (d,)+... (one per core): lo/hi do not apply; read whole
    V = _dirty(data[0], _real(np.shape(data[0]), SPEC['tucker_var'], fam), 'finite')
    spec = (('left', None), ('down', None), ('right', None))
    H = _dirty(data[1], _real(np.shape(data[1]), spec, fam), 'finite')
    return V, H


def _ux(ux):
    try:
        B, G = _dirty_point_data(ux.data)
        _note('build', 'UT3', 'dirtied')
        return dataclasses.replace(ux, tucker_supercore=B, tt_supercore=G)
    except Exception as e:
        _note('build', 'UT3', 'skip-' + type(e).__name__)
        return ux


def _uframe(fr):
    try:
        D, U, L, R = _dirty_frame_data(fr.data)
        _note('build', 'UT3Frame', 'dirtied')
        return dataclasses.replace(fr, down_tucker_supercore=D, up_tt_supercore=U, left_tt_supercore=L,
                                   right_tt_supercore=R)
    except Exception as e:
        _note('build', 'UT3Frame', 'skip-' + type(e).__name__)
        return fr


def _uvar(v):
    try:
        V, H = _dirty_variations_data(v.data)
        _note('build', 'UT3Variations', 'dirtied')
        return dataclasses.replace(v, tucker_variations=V, tt_variations=H)
    except Exception as e:
        _note('build', 'UT3Variations', 'skip-' + type(e).__name__)
        return v


def _utangent(t):
    try:
        _note('build', 'UT3Tangent', 'seen')
        return dataclasses.replace(t, frame=_uframe(t.frame), variations=_uvar(t.variations))
    except Exception as e:
        _note('build', 'UT3Tangent', 'skip-' + type(e).__name__)
        return t


def _packed_array(a, widths, what):
    try:
        N = int(np.shape(a)[-1])
        real = (np.arange(N) < np.asarray(widths).reshape(-1, 1))
        real = real.reshape(real.shape[:1] + (1,) * (np.ndim(a) - 2) + real.shape[-1:])
        _note('build', what, 'dirtied')
        return _dirty(a, real, JUNK)
    except Exception as e:
        _note('build', what, 'skip-' + type(e).__name__)
        return a


def _pv(pv):
    return dataclasses.replace(pv, array=_packed_array(pv.array, pv.mode_sizes, 'PackedVectors'))


def _frontend_batch(fb):
    import t3toolbox.uniform_tucker_tensor_train as ut3
    fields = {}
    for name in ('sample', 'y', 'full_weight'):
        v = getattr(fb, name)
        if isinstance(v, ut3.PackedVectors):
            fields[name] = _pv(v)
    return dataclasses.replace(fb, **fields) if fields else fb


def _backend_batch(bb, ragged):
    fields = {}
    for name in ('sample', 'y', 'full_weight'):
        v, r = getattr(bb, name), getattr(ragged, name)
        if hasattr(v, 'shape') and isinstance(r, (tuple, list)) and not (name == 'sample' and bb.kind == 'entries'):
            fields[name] = _packed_array(v, [np.shape(a)[-1] for a in r], 'pack_batch.' + name)
    return dataclasses.replace(bb, **fields) if fields else bb


def _install_build():
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.uniform_frame_variations_format as ufvf
    import t3toolbox.uniform_manifold as um
    import t3toolbox.backend.packing as packing
    import t3toolbox.backend.uniform_fitting as uf
    import t3toolbox.backend.ut3_conversions as u3c
    import t3toolbox.backend.ufv_conversions as ufc
    import t3toolbox.fitting as fitting

    def classwrap(cls, name, post):
        orig = cls.__dict__[name]
        f = orig.__func__
        if isinstance(orig, staticmethod):
            @functools.wraps(f)
            def s(*a, **k):
                out = f(*a, **k)
                return post(out) if _from_tests() else out
            setattr(cls, name, staticmethod(s))
            return

        @functools.wraps(f)
        def w(klass, *a, **k):
            out = f(klass, *a, **k)
            return post(out) if _from_tests() else out
        setattr(cls, name, classmethod(w))

    for name in ('from_t3', 'randn', 'zeros', 'ones'):
        classwrap(ut3.UniformTuckerTensorTrain, name, _ux)
    classwrap(ufvf.UT3Frame, 'from_t3frame', _uframe)
    for name in ('from_t3tangent', 'zeros', 'unit'):
        sm = um.UT3Tangent.__dict__.get(name)
        if isinstance(sm, staticmethod):
            def mk_static(f):
                @functools.wraps(f)
                def w(*a, **k):
                    out = f(*a, **k)
                    return _utangent(out) if _from_tests() else out
                return staticmethod(w)
            setattr(um.UT3Tangent, name, mk_static(sm.__func__))
    classwrap(ut3.PackedVectors, 'pack', _pv)

    # the geometries' randn (instances UNIFORM_MANIFOLD / UNIFORM_COREWISE): wrap the class methods
    for cls in (um.UniformManifoldGeometry, um.UniformCorewiseGeometry):
        if 'randn' in cls.__dict__:
            orig = cls.__dict__['randn']

            def mk(orig):
                @functools.wraps(orig)
                def w(self, *a, **k):
                    out = orig(self, *a, **k)
                    return _utangent(out) if _from_tests() else out
                return w
            setattr(cls, 'randn', mk(orig))

    o_pack_vectors = packing.pack_vectors

    @functools.wraps(o_pack_vectors)
    def pack_vectors(vectors, N=None, len_P=0):
        out = o_pack_vectors(vectors, N, len_P)
        if _from_tests():
            return _packed_array(out, [np.shape(v)[-1] for v in vectors], 'pack_vectors')
        return out
    packing.pack_vectors = pack_vectors

    o_pack_batch = uf.pack_batch

    @functools.wraps(o_pack_batch)
    def pack_batch(batch, N=None):
        out = o_pack_batch(batch, N)
        return _backend_batch(out, batch) if _from_tests() else out
    uf.pack_batch = pack_batch

    o_fpack = fitting.LeastSquaresBatch.pack

    @functools.wraps(o_fpack)
    def fpack(self, *a, **k):
        out = o_fpack(self, *a, **k)
        return _frontend_batch(out) if _from_tests() else out
    fitting.LeastSquaresBatch.pack = fpack

    o_t3_to_ut3 = u3c.t3_to_ut3

    @functools.wraps(o_t3_to_ut3)
    def t3_to_ut3(*a, **k):
        out = o_t3_to_ut3(*a, **k)
        if _from_tests():
            try:
                B, G = _dirty_point_data(out)
                _note('build', 't3_to_ut3', 'dirtied')
                return (B, G) + tuple(out[2:])
            except Exception as e:
                _note('build', 't3_to_ut3', 'skip-' + type(e).__name__)
        return out
    u3c.t3_to_ut3 = t3_to_ut3

    o_fr = ufc.t3frame_to_ut3frame

    @functools.wraps(o_fr)
    def t3frame_to_ut3frame(*a, **k):
        out = o_fr(*a, **k)
        if _from_tests():
            try:
                _note('build', 't3frame_to_ut3frame', 'dirtied')
                return _dirty_frame_data(out) + tuple(out[4:])
            except Exception as e:
                _note('build', 't3frame_to_ut3frame', 'skip-' + type(e).__name__)
        return out
    ufc.t3frame_to_ut3frame = t3frame_to_ut3frame


def pytest_configure(config):
    if MODE in ('census', 'door'):
        _wrap_engine()
        _wrap_unscale()
        _wrap_oracle()
    elif MODE == 'build':
        _install_build()


def pytest_unconfigure(config):
    if MODE == 'off':
        return
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'k7_%s_%s_%d.json' % (MODE, JUNK, os.getpid())), 'w') as fh:
        json.dump({k: dict(v) for k, v in REC.items()}, fh, indent=1, sort_keys=True)
