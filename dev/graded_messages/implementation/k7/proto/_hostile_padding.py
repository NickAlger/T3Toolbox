# K7 DESIGN PROTOTYPE (dev/ only): the hostile default of the test suite, as the build would write it in
# tests/_hostile_padding.py, installed by tests/conftest.py (two lines: `import _hostile_padding` and
# `_hostile_padding.install()`, plus the two pytest hooks at the end of this file re-exported there).
"""Test-only: junk in the uniform padding, by default, in every test.

The uniform layer's contract (``docs/uniform_equivalence_contract.md``): the padding of an input is don't-care, and
every output of the sampling layer and of what is downstream of it has exactly zero padding. A test whose inputs all
come from the library's own constructors has zero padding everywhere, and cannot see code that relies on it
(``docs/contributor/testing_strategy.md``, "Hostile padding by default"). So, in every test:

1. **What a test makes.** When test code calls a constructor of a uniform object or of packed data
   (``UniformTuckerTensorTrain.from_t3`` / ``randn`` / ``zeros`` / ``ones``, ``ut3_conversions.t3_to_ut3``,
   ``UT3Frame.from_t3frame``, ``ufv_conversions.t3frame_to_ut3frame`` / ``t3variations_to_ut3variations``,
   ``UT3Tangent.from_t3tangent`` / ``zeros`` / ``unit``, the uniform geometries' ``randn``, ``PackedVectors.pack``,
   ``packing.pack_vectors``, ``uniform_fitting.pack_batch``, the frontend ``LeastSquaresBatch.pack``), it gets the
   result with junk in its padding: finite junk in the supercores of a point, a frame or a tangent (the user's
   contract: the padding of cores is finite), hostile junk (``+inf``, ``-inf``, ``nan``) in packed data. The library
   calling the same constructors gets zeros, as it promises.
2. **At the door of the mask-holders.** Every call of the engine (``sampling_variables.sampling_variables``) on a
   uniform frame or point, of ``LeastSquaresOracle.query`` on one, and of ``data_preparation.ut3_unscale_coordinates``
   gets hostile junk written into the padding of every input it reads (a copy: the caller's arrays are untouched),
   whoever calls it. These three hold the masks and select every input (G2, "liberal in"); the junk checks it on
   every call the suite makes, the optimizers' and the frontend's included.

The padding is read off each object's own masks and shape by this module's own table, never the engine's (a table
shared with the engine would leave unjunked the very slot a broken entry of the engine's table stops selecting). The
junk is drawn from a generator seeded by the test's node id, so a failure reproduces alone and under xdist.
Integer and boolean arrays never get junk (an index has no padding; masks are structure). A jax tracer is passed
through untouched (inside ``jit`` the program is the library's own).

**Opting out.** A test whose subject *is* the zeros opts out with ``@canonical_padding('<category>: <why>')`` on the
method (or ``with canonical_padding('...'):`` around the lines), the category one of:

- ``canonical output``: it asserts the library's own zero padding of what a constructor returns;
- ``precondition``: its subject is a raw primitive whose stated precondition is zero padding in (``affine_jet``,
  ``probe_data_metric``, the backend batch's ``data_metric`` on a packed batch);
- ``negative control``: it removes a mask on purpose, and junk of the default's kind would fail its check on the
  junk itself rather than on the missing mask.

A test that compares two objects' padding, or builds its reference from the uniform object it checks, is not opted
out: it compares the real slots. ``T3TOOLBOX_HOSTILE_PADDING=off`` turns the default off for a whole run, and
``=finite`` makes every junk finite (to tell, when a test fails, whether the junk is the cause).
"""
import contextlib
import contextvars
import dataclasses
import functools
import inspect
import os
import sys
import zlib

import numpy as np

_MODE = os.environ.get('T3TOOLBOX_HOSTILE_PADDING', 'on')         # 'on' | 'finite' | 'off'
_ACTIVE = contextvars.ContextVar('hostile_padding', default=True)
_TEST = ['', 0]                                                    # the test's node id, and a draw counter
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
CATEGORIES = ('canonical output', 'precondition', 'negative control')


class canonical_padding(contextlib.ContextDecorator):
    """Turn the hostile default off: a decorator of a test method, or a ``with`` block. ``reason`` starts with one
    of ``CATEGORIES`` and a colon, then says why (a ``ValueError`` otherwise, when the test module is imported)."""

    def __init__(self, reason: str):
        category = reason.split(':', 1)[0]
        if category not in CATEGORIES or not reason.split(':', 1)[1:] or not reason.split(':', 1)[1].strip():
            raise ValueError('canonical_padding: the reason starts with one of %s, a colon, and says why; got %r'
                             % (CATEGORIES, reason))
        self.reason = reason

    def __enter__(self):
        self._token = _ACTIVE.set(False)
        return self

    def __exit__(self, *exc):
        _ACTIVE.reset(self._token)
        return False


def _on():
    return _MODE != 'off' and _ACTIVE.get()


# ------------------------------------------------------------------ junk
def _rng():
    _TEST[1] += 1
    return np.random.default_rng([zlib.crc32(_TEST[0].encode()), _TEST[1]])


def _junk(shape, kind, dtype):
    z = _rng().standard_normal(shape)
    if kind == 'hostile' and _MODE != 'finite':
        out = np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))
    else:
        out = 1e3 * z
    if np.issubdtype(dtype, np.complexfloating):
        out = out + 1j * out
    return out.astype(dtype)


def _is_tracer(x):
    jax = sys.modules.get('jax')
    return jax is not None and isinstance(x, jax.core.Tracer)


def _dirty(x, real, kind):
    """``x`` with junk where ``real`` is False: the same dtype and array module, a new array."""
    if x is None or _is_tracer(x) or not np.issubdtype(np.dtype(x.dtype), np.inexact):
        return x
    real = np.broadcast_to(real, x.shape)
    if real.all():
        return x
    junk = _junk(x.shape, kind, np.dtype(x.dtype))
    if type(x).__module__.split('.')[0] in ('jax', 'jaxlib'):
        import jax.numpy as jnp
        return jnp.where(real, x, junk)
    return np.where(real, np.asarray(x), junk)


# ------------------------------------------------------------------ the padding, by this module's own table
_SPEC = {   # one (family, part) per trailing core axis; 'lo' the bonds 0 .. d-1, 'hi' the bonds 1 .. d
    'B': (('down', None), ('N', None)), 'U': (('left', 'lo'), ('up', None), ('right', 'hi')),
    'G': (('left', 'lo'), ('down', None), ('left', 'hi')), 'R': (('right', 'lo'), ('down', None), ('right', 'hi')),
    'V': (('up', None), ('N', None)), 'H': (('left', 'lo'), ('down', None), ('right', 'hi')),
    'Hv': (('left', None), ('down', None), ('right', None)),     # a UT3Variations' own masks: one per core
}


def _families(obj):
    """The mask families of a uniform frame (six elements) or point (four) ``.data``."""
    if len(obj) == 6:
        shape, (down, up, left, right) = obj[4], obj[5]
    else:
        shape, (down, left) = obj[2], obj[3]
        up, right = down, left
    N = int(np.shape(obj[0])[-1])
    return dict(down=np.asarray(down, bool), up=np.asarray(up, bool), left=np.asarray(left, bool),
                right=np.asarray(right, bool), N=np.arange(N) < np.asarray(shape).reshape(-1, 1))


def _real(xshape, spec, fam):
    n_core = len(spec)
    n_stack = len(xshape) - 1 - n_core
    total = np.ones((1,) * len(xshape), bool)
    for j, (family, part) in enumerate(spec):
        m = fam[family]
        m = m[:-1] if part == 'lo' else (m[1:] if part == 'hi' else m)
        stack = m.shape[1:-1]
        total = total & m.reshape(m.shape[:1] + (1,) * (n_stack - len(stack)) + stack + (1,) * j + m.shape[-1:]
                                  + (1,) * (n_core - 1 - j))
    return total


def _edge(xshape, sizes):
    m = np.arange(xshape[-1]) < np.asarray(sizes).reshape(-1, 1)
    return m.reshape(m.shape[:1] + (1,) * (len(xshape) - 2) + m.shape[-1:])


def _uniform(frame):
    return isinstance(frame, (tuple, list)) and len(frame) in (4, 6) and hasattr(frame[0], 'shape') \
        and not isinstance(frame[0], (tuple, list))


def _stores(frame, kind):
    names = 'BUGR' if len(frame) == 6 else 'BG'
    fam = _families(frame)
    return tuple(_dirty(frame[k], _real(np.shape(frame[k]), _SPEC[s], fam), kind)
                 for k, s in enumerate(names)) + tuple(frame[len(names):])


# ------------------------------------------------------------------ layer 2: the door of the mask-holders
def _engine_door(b):
    frame, kind = b['frame'], b['kind']
    if not _uniform(frame):
        return b
    fam = _families(frame)
    b['frame'] = _stores(frame, 'hostile')
    if kind != 'entries' and hasattr(b['sample'], 'shape'):
        b['sample'] = _dirty(b['sample'], _edge(np.shape(b['sample']), frame[-2]), 'hostile')
    for name in ('y', 'full_weight'):
        v = b.get(name)
        if kind == 'probe' and hasattr(v, 'shape') and np.ndim(v) >= 2:
            b[name] = _dirty(v, _edge(np.shape(v), frame[-2]), 'hostile')
    if b.get('variations') is not None and all(hasattr(a, 'shape') for a in b['variations']):
        V, H = b['variations']
        b['variations'] = (_dirty(V, _real(np.shape(V), _SPEC['V'], fam), 'hostile'),
                           _dirty(H, _real(np.shape(H), _SPEC['H'], fam), 'hostile'))
    if b.get('core_directions') is not None and all(hasattr(a, 'shape') for a in b['core_directions']):
        D, L = b['core_directions']
        b['core_directions'] = (_dirty(D, _real(np.shape(D), _SPEC['B'], fam), 'hostile'),
                                _dirty(L, _real(np.shape(L), _SPEC['G'], fam), 'hostile'))
    if hasattr(b.get('Vc'), 'shape'):
        b['Vc'] = _dirty(b['Vc'], _real(np.shape(b['Vc']), _SPEC['V'], fam), 'hostile')
    held = b.get('held')
    if held is not None and kind == 'probe':
        per_mode = {n: held[n] for n in held.keys() if n in ('z', 'r', 'w_tilde', 'Jp') and hasattr(held[n], 'shape')}
        if per_mode:
            b['held'] = held.with_values(**{n: _dirty(v, _edge(np.shape(v), frame[-2]), 'hostile')
                                            for n, v in per_mode.items()})
    return b


def _door(function, adapt):
    """``function`` with its arguments passed through ``adapt`` (a dict of the bound arguments in, out) when the
    default is on; anything ``adapt`` cannot read is passed on as given, for the library to answer."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if not _on():
            return function(*args, **kwargs)
        try:
            bound = signature.bind(*args, **kwargs)
            arguments = adapt(dict(bound.arguments))
        except Exception:                                            # malformed: the library's refusal, as given
            return function(*args, **kwargs)
        return function(**arguments)
    wrapper.__wrapped_by_hostile_padding__ = function
    return wrapper


def _oracle_door(b):
    frame, batch = b['frame'], b['batch']
    if not _uniform(frame):
        return b
    b['frame'] = _stores(frame, 'hostile')
    fields = {}
    if batch.kind != 'entries' and hasattr(batch.sample, 'shape'):
        fields['sample'] = _dirty(batch.sample, _edge(np.shape(batch.sample), frame[-2]), 'hostile')
    for name in ('y', 'full_weight'):
        v = getattr(batch, name)
        if batch.kind == 'probe' and hasattr(v, 'shape') and np.ndim(v) >= 2:
            fields[name] = _dirty(v, _edge(np.shape(v), frame[-2]), 'hostile')
    if fields:
        b['batch'] = dataclasses.replace(batch, **fields)
    return b


def _unscale_door(b):
    x = b['x']
    fam = _families(x)
    b['x'] = (_dirty(x[0], _real(np.shape(x[0]), _SPEC['B'], fam), 'hostile'),
              _dirty(x[1], _real(np.shape(x[1]), _SPEC['G'], fam), 'hostile')) + tuple(x[2:])
    if hasattr(b['scales'], 'shape'):
        b['scales'] = _dirty(b['scales'], _edge(np.shape(b['scales']), x[2]), 'hostile')
    return b


# ------------------------------------------------------------------ layer 1: what a test makes
def _from_test():
    """The constructor was called by test code: the caller's frame is in a file of the tests' folder (helpers
    included: they are the tests' way of making objects)."""
    return sys._getframe(2).f_code.co_filename.startswith(_TESTS_DIR)


def _made(function, post, kind='method'):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        out = function(*args, **kwargs)
        return post(out, args, kwargs) if _on() and _from_test() else out
    return wrapper


def _point(ux, *_):
    fam = _families(ux.data)
    return dataclasses.replace(ux, tucker_supercore=_dirty(ux.data[0], _real(np.shape(ux.data[0]), _SPEC['B'], fam),
                                                           'finite'),
                               tt_supercore=_dirty(ux.data[1], _real(np.shape(ux.data[1]), _SPEC['G'], fam),
                                                   'finite'))


def _frame(fr, *_):
    D, U, L, R = _stores(fr.data, 'finite')[:4]
    return dataclasses.replace(fr, down_tucker_supercore=D, up_tt_supercore=U, left_tt_supercore=L,
                               right_tt_supercore=R)


def _variations(v):
    shape, (down, up, left, right) = v.data[2], v.data[3]
    N = int(np.shape(v.data[0])[-1])
    fam = dict(down=np.asarray(down, bool), up=np.asarray(up, bool), left=np.asarray(left, bool),
               right=np.asarray(right, bool), N=np.arange(N) < np.asarray(shape).reshape(-1, 1))
    return dataclasses.replace(v, tucker_variations=_dirty(v.data[0], _real(np.shape(v.data[0]), _SPEC['V'], fam),
                                                           'finite'),
                               tt_variations=_dirty(v.data[1], _real(np.shape(v.data[1]), _SPEC['Hv'], fam),
                                                    'finite'))


def _tangent(t, *_):
    return dataclasses.replace(t, frame=_frame(t.frame), variations=_variations(t.variations))


def _packed_vectors(pv, *_):
    return dataclasses.replace(pv, array=_dirty(pv.array, _edge(np.shape(pv.array), pv.mode_sizes), 'hostile'))


def _pack_vectors(out, args, kwargs):
    vectors = args[0] if args else kwargs['vectors']
    return _dirty(out, _edge(np.shape(out), [np.shape(v)[-1] for v in vectors]), 'hostile')


def _pack_batch(out, args, kwargs):
    ragged = args[0] if args else kwargs['batch']
    fields = {}
    for name in ('sample', 'y', 'full_weight'):
        packed, given = getattr(out, name), getattr(ragged, name)
        if hasattr(packed, 'shape') and isinstance(given, (tuple, list)) and not (name == 'sample'
                                                                                  and out.kind == 'entries'):
            fields[name] = _dirty(packed, _edge(np.shape(packed), [np.shape(a)[-1] for a in given]), 'hostile')
    return dataclasses.replace(out, **fields) if fields else out


def _frontend_batch(out, *_):
    import t3toolbox.uniform_tucker_tensor_train as ut3
    fields = {name: _packed_vectors(getattr(out, name)) for name in ('sample', 'y', 'full_weight')
              if isinstance(getattr(out, name), ut3.PackedVectors)}
    return dataclasses.replace(out, **fields) if fields else out


def _point_data(out, *_):
    fam = _families(out)
    return (_dirty(out[0], _real(np.shape(out[0]), _SPEC['B'], fam), 'finite'),
            _dirty(out[1], _real(np.shape(out[1]), _SPEC['G'], fam), 'finite')) + tuple(out[2:])


def _frame_data(out, *_):
    return _stores(out, 'finite')


def install():
    """Wrap the constructors (layer 1) and the mask-holders (layer 2). Called once, by ``conftest.py``."""
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.uniform_frame_variations_format as ufvf
    import t3toolbox.uniform_manifold as um
    import t3toolbox.fitting as fitting
    import t3toolbox.backend.packing as packing
    import t3toolbox.backend.uniform_fitting as uf
    import t3toolbox.backend.ut3_conversions as u3c
    import t3toolbox.backend.ufv_conversions as ufc
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.data_preparation as prep
    import t3toolbox.backend.fitting as bf

    def static(cls, name, post):                 # a staticmethod or a classmethod, kept as it was
        raw = cls.__dict__[name]
        if isinstance(raw, staticmethod):
            setattr(cls, name, staticmethod(_made(raw.__func__, post)))
        else:
            setattr(cls, name, classmethod(_made(raw.__func__, lambda out, a, k: post(out, a[1:], k))))

    for name in ('from_t3', 'randn', 'zeros', 'ones'):
        static(ut3.UniformTuckerTensorTrain, name, _point)
    static(ufvf.UT3Frame, 'from_t3frame', _frame)
    for name in ('from_t3tangent', 'zeros', 'unit'):
        static(um.UT3Tangent, name, _tangent)
    static(ut3.PackedVectors, 'pack', _packed_vectors)
    for cls in (um.UniformManifoldGeometry, um.UniformCorewiseGeometry):
        cls.randn = _made(cls.randn, _tangent)
    fitting.LeastSquaresBatch.pack = _made(fitting.LeastSquaresBatch.pack, _frontend_batch)
    packing.pack_vectors = _made(packing.pack_vectors, _pack_vectors)
    uf.pack_batch = _made(uf.pack_batch, _pack_batch)
    u3c.t3_to_ut3 = _made(u3c.t3_to_ut3, _point_data)
    ufc.t3frame_to_ut3frame = _made(ufc.t3frame_to_ut3frame, _frame_data)

    sv.sampling_variables = _door(sv.sampling_variables, _engine_door)
    prep.ut3_unscale_coordinates = _door(prep.ut3_unscale_coordinates, _unscale_door)
    bf.LeastSquaresOracle.query = _door(bf.LeastSquaresOracle.query, _oracle_door)


# ------------------------------------------------------------------ the pytest hooks conftest.py re-exports
def pytest_runtest_setup(item):
    _TEST[0], _TEST[1] = item.nodeid, 0
