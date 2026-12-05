# K7 DESIGN PROTOTYPE, revision 1 (dev/ only): the hostile default of the test suite, as the build would write it in
# tests/_hostile_padding.py, installed by tests/conftest.py (`import _hostile_padding`, `_hostile_padding.install()`,
# and the two pytest hooks at the end of this file re-exported there). PROVISIONAL on the maintainer's answer to O1.
"""Test-only: junk in the uniform padding, by default, in every test run by pytest.

The uniform layer's contract (``docs/uniform_equivalence_contract.md``): the padding of an input is don't-care, and
every output of the sampling layer and of what is downstream of it has exactly zero padding. A test whose inputs all
come from the library's own constructors has zero padding everywhere, and cannot see code that relies on it
(``docs/contributor/testing_strategy.md``, "Hostile padding by default"). So, in every test:

1. **What a test makes.** When test code (a file under ``tests/``) calls a function of the library that *writes*
   padding (it makes a uniform object or packed data from ragged data, a shape or a seed): ``UniformTuckerTensorTrain.
   from_t3`` / ``randn`` / ``zeros`` / ``ones``, ``ut3_conversions.t3_to_ut3``, ``UT3Frame.from_t3frame``,
   ``ufv_conversions.t3frame_to_ut3frame``, ``UT3Variations.from_t3variations``,
   ``ufv_conversions.t3variations_to_ut3variations``, ``UT3Tangent.from_t3tangent`` / ``zeros`` / ``unit``, the
   uniform geometries' ``randn``, ``PackedVectors.pack``, ``packing.pack_vectors``, ``uniform_fitting.pack_batch``,
   the frontend ``LeastSquaresBatch.pack``: the result comes back with junk in its padding, finite in the supercores
   of a point, a frame, variations or a tangent (the users' contract: the padding of cores is finite), ``+inf``,
   ``-inf`` and ``nan`` in packed data. The library calling the same functions gets zeros, as it promises. Not
   wrapped, by rule: a constructor that *takes* its arrays (``UT3Tangent(frame, variations)``, ``PackedVectors(array,
   sizes)``, the dataclasses): their padding is the caller's arrays, junk already if a wrapped function made them; and
   an *operation* on a uniform input (``UT3Frame.from_ut3``, ``ut3_orthogonal_representations``,
   ``ut3_corewise_frame``): its output is a library output, whose zero padding is a guarantee its tests check.
2. **At the door of the mask-holders.** Every call of the engine (``sampling_variables.sampling_variables``) on a
   uniform frame or point, of ``LeastSquaresOracle.query`` on one, and of ``data_preparation.ut3_unscale_coordinates``
   gets ``+inf``, ``-inf`` and ``nan`` written into the padding of every input it reads (a copy: the caller's arrays
   are untouched), whoever calls it. These three hold the masks and select every input (G2, "liberal in"); the junk
   checks it on every call the suite makes, the optimizers' and the frontend's included. **The door never passes a
   call on unread when its own code fails:** if it cannot read a call's arguments, the call goes to the library as
   given only so that the library refuses it; if the library accepts it, the test fails with a
   :py:class:`HostilePaddingError` naming this module (a broken door must never look like a green suite).

The padding is read off each object's own masks and shape by this module's own table, never the engine's (a table
shared with the engine would leave unjunked the very slot a broken entry of the engine's table stops selecting). The
junk is drawn from a generator seeded by the test's node id and a counter reset at each test's setup, so a failure
reproduces alone, in any order, and under xdist. Integer and boolean arrays never get junk (an index has no padding;
masks are structure).

**What it does not reach.** Objects made outside ``tests/`` (a helper module elsewhere, an example) are the library's
own, canonical. Inside a jax trace (``jit``, ``grad``, ``vmap``) nothing is junked: a tracer is passed through
untouched, so the door does not see the compiled program's inputs (layer 1's junk enters a jitted function as data,
which is enough). Doctests, the pages' examples and ``examples/`` run without it (they show the user's mode, on
canonical inputs). ``python -m unittest`` does not load ``conftest.py``, so a run by it is a plain run. An object a
test module builds at import (at collection, before any test's setup) is seeded by the collection's draw counter,
not by a node id: reproducible in one order, not across orders; build in ``setUp`` or the test instead.

**Opting out.** A test whose subject *is* the zeros opts out with ``@canonical_padding('<category>: <why>')`` on the
method (or ``with canonical_padding('...'):`` around the lines), the category one of:

- ``canonical output``: it asserts the library's own zero padding of what a constructor returns;
- ``precondition``: its subject is a raw primitive whose stated precondition is zero padding in (``affine_jet``,
  ``probe_data_metric``, the backend batch's ``data_metric`` on a packed batch);
- ``negative control``: it removes a mask on purpose, and junk of the default's kind would fail its check on the
  junk itself rather than on the missing mask;
- ``own junk``: it writes its own junk and compares a clean run with a junk run, so its clean run must be clean
  (the coverage meta-test, and this plugin's own test).

A test that compares two objects' padding, or builds its reference from the uniform object it checks, is not opted
out: it compares the real slots. ``T3TOOLBOX_HOSTILE_PADDING=off`` turns both layers off for a whole run, and
``=finite`` makes every junk finite (to tell, when a test fails, whether the junk is the cause); any other value is
refused at install. The mode is the first line of pytest's report header.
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

_MODES = ('on', 'finite', 'off')
_MODE = os.environ.get('T3TOOLBOX_HOSTILE_PADDING', 'on')
_ACTIVE = contextvars.ContextVar('hostile_padding', default=True)
_TEST = ['', 0]                                                    # the test's node id, and a draw counter
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
CATEGORIES = ('canonical output', 'precondition', 'negative control', 'own junk')
ORIGINALS = {}                                                     # 'module.name' -> the library's own function
STATS = {}                                                         # ('made' | 'door' | 'refused', name) -> calls


class HostilePaddingError(RuntimeError):
    """The plugin itself failed on a call the library accepts: the plugin is broken, not the library."""


class canonical_padding(contextlib.ContextDecorator):
    """Turn the hostile default off: a decorator of a test method, or a ``with`` block. ``reason`` starts with one
    of ``CATEGORIES`` and a colon, then says why (a ``ValueError`` otherwise, when the test module is imported)."""

    def __init__(self, reason: str):
        category, _, why = reason.partition(':')
        if category not in CATEGORIES or not why.strip():
            raise ValueError('canonical_padding: the reason starts with one of %s, a colon, and says why; got %r'
                             % (CATEGORIES, reason))
        self.reason = reason

    def __enter__(self):
        self._tokens = getattr(self, '_tokens', []) + [_ACTIVE.set(False)]      # re-entrant: one token per entry
        return self

    def __exit__(self, *exc):
        _ACTIVE.reset(self._tokens.pop())
        return False


def _on():
    return _MODE != 'off' and _ACTIVE.get()


def _count(key):
    STATS[key] = STATS.get(key, 0) + 1


# ------------------------------------------------------------------ junk
def _rng():
    _TEST[1] += 1
    return np.random.default_rng([zlib.crc32(_TEST[0].encode()), _TEST[1]])


def _junk(shape, kind, dtype):
    z = _rng().standard_normal(shape)
    if kind == 'hostile' and _MODE != 'finite':
        out = np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))
    else:
        out = 1e3 * np.where(np.abs(z) < 1e-3, 1.0, z)             # never zero, never underflowing in float16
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
SPEC = {    # one (family, part) per trailing core axis; 'lo' the bonds 0 .. d-1, 'hi' the bonds 1 .. d
    'B': (('down', None), ('N', None)), 'U': (('left', 'lo'), ('up', None), ('right', 'hi')),
    'G': (('left', 'lo'), ('down', None), ('left', 'hi')), 'R': (('right', 'lo'), ('down', None), ('right', 'hi')),
    'V': (('up', None), ('N', None)), 'H': (('left', 'lo'), ('down', None), ('right', 'hi')),
    'Hv': (('left', None), ('down', None), ('right', None)),     # a UT3Variations' own masks: one per core
}


def families(data):
    """The mask families of a uniform frame (six elements), point (four) or variations (four, ``Hv``) ``.data``."""
    if len(data) == 6:
        shape, (down, up, left, right) = data[4], data[5]
    else:
        shape, masks = data[2], data[3]
        down, up, left, right = masks if len(masks) == 4 else (masks[0], masks[0], masks[1], masks[1])
    N = int(np.shape(data[0])[-1])
    return dict(down=np.asarray(down, bool), up=np.asarray(up, bool), left=np.asarray(left, bool),
                right=np.asarray(right, bool), N=np.arange(N) < np.asarray(shape).reshape(-1, 1))


def real(xshape, spec, fam):
    """The real slots of an array of shape ``xshape`` whose trailing core axes are read by ``spec``."""
    n_core = len(spec)
    n_stack = len(xshape) - 1 - n_core
    total = np.ones((1,) * len(xshape), bool)
    for j, (family, part) in enumerate(spec):
        m = fam[family]
        m = m[:-1] if part == 'lo' else (m[1:] if part == 'hi' else m)
        stack = m.shape[1:-1]
        total = total & m.reshape(m.shape[:1] + (1,) * (n_stack - len(stack)) + stack + (1,) * j + m.shape[-1:]
                                  + (1,) * (n_core - 1 - j))
    return np.broadcast_to(total, xshape)


def edge(xshape, sizes):
    """The real slots of a packed array: the mode axis first, the edge last (each mode's size)."""
    m = np.arange(xshape[-1]) < np.asarray(sizes).reshape(-1, 1)
    return np.broadcast_to(m.reshape(m.shape[:1] + (1,) * (len(xshape) - 2) + m.shape[-1:]), xshape)


def _uniform(frame):
    return isinstance(frame, (tuple, list)) and len(frame) in (4, 6) and hasattr(frame[0], 'shape') \
        and not isinstance(frame[0], (tuple, list))


def _stores(frame, kind):
    names = 'BUGR' if len(frame) == 6 else 'BG'
    fam = families(frame)
    return tuple(_dirty(frame[k], real(np.shape(frame[k]), SPEC[s], fam), kind)
                 for k, s in enumerate(names)) + tuple(frame[len(names):])


# ------------------------------------------------------------------ layer 2: the door of the mask-holders
def _engine_door(b):
    frame, kind = b['frame'], b['kind']
    if not _uniform(frame):
        return b
    fam = families(frame)
    b['frame'] = _stores(frame, 'hostile')
    if kind != 'entries' and hasattr(b['sample'], 'shape'):
        b['sample'] = _dirty(b['sample'], edge(np.shape(b['sample']), frame[-2]), 'hostile')
    for name in ('y', 'full_weight'):
        v = b.get(name)
        if kind == 'probe' and hasattr(v, 'shape') and np.ndim(v) >= 2:
            b[name] = _dirty(v, edge(np.shape(v), frame[-2]), 'hostile')
    if b.get('variations') is not None and all(hasattr(a, 'shape') for a in b['variations']):
        V, H = b['variations']
        b['variations'] = (_dirty(V, real(np.shape(V), SPEC['V'], fam), 'hostile'),
                           _dirty(H, real(np.shape(H), SPEC['H'], fam), 'hostile'))
    if b.get('core_directions') is not None and all(hasattr(a, 'shape') for a in b['core_directions']):
        D, L = b['core_directions']
        b['core_directions'] = (_dirty(D, real(np.shape(D), SPEC['B'], fam), 'hostile'),
                                _dirty(L, real(np.shape(L), SPEC['G'], fam), 'hostile'))
    if hasattr(b.get('Vc'), 'shape'):
        b['Vc'] = _dirty(b['Vc'], real(np.shape(b['Vc']), SPEC['V'], fam), 'hostile')
    held = b.get('held')
    if held is not None and kind == 'probe':
        per_mode = {n: held[n] for n in held.keys() if n in ('z', 'r', 'w_tilde', 'Jp') and hasattr(held[n], 'shape')}
        if per_mode:
            b['held'] = held.with_values(**{n: _dirty(v, edge(np.shape(v), frame[-2]), 'hostile')
                                            for n, v in per_mode.items()})
    return b


def _oracle_door(b):
    frame, batch = b['frame'], b['batch']
    if not _uniform(frame):
        return b
    b['frame'] = _stores(frame, 'hostile')
    fields = {}
    if batch.kind != 'entries' and hasattr(batch.sample, 'shape'):
        fields['sample'] = _dirty(batch.sample, edge(np.shape(batch.sample), frame[-2]), 'hostile')
    for name in ('y', 'full_weight'):
        v = getattr(batch, name)
        if batch.kind == 'probe' and hasattr(v, 'shape') and np.ndim(v) >= 2:
            fields[name] = _dirty(v, edge(np.shape(v), frame[-2]), 'hostile')
    if fields:
        b['batch'] = dataclasses.replace(batch, **fields)
    return b


def _unscale_door(b):
    x = b['x']
    fam = families(x)
    b['x'] = (_dirty(x[0], real(np.shape(x[0]), SPEC['B'], fam), 'hostile'),
              _dirty(x[1], real(np.shape(x[1]), SPEC['G'], fam), 'hostile')) + tuple(x[2:])
    if hasattr(b['scales'], 'shape'):
        b['scales'] = _dirty(b['scales'], edge(np.shape(b['scales']), x[2]), 'hostile')
    return b


ADAPTERS = {'backend.sampling_variables.sampling_variables': _engine_door,      # read at each call (the plugin's
            'backend.fitting.LeastSquaresOracle.query': _oracle_door,            # test breaks one on purpose)
            'backend.data_preparation.ut3_unscale_coordinates': _unscale_door}


def _door(function, name):
    """``function`` with its arguments passed through ``ADAPTERS[name]`` (a dict of the bound arguments in, out)
    when the default is on. If the adapter raises, the call is passed on as given **only for the library to refuse
    it**: a call the library then accepts fails with a :py:class:`HostilePaddingError` (B1: the door never turns
    itself off silently)."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if not _on():
            return function(*args, **kwargs)
        try:
            arguments = ADAPTERS[name](dict(signature.bind(*args, **kwargs).arguments))
        except Exception as door_error:                              # noqa: BLE001
            _count(('refused', name))
            function(*args, **kwargs)                                # the library's refusal, as it is, if it refuses
            raise HostilePaddingError(
                'tests/_hostile_padding.py: the door of %s could not write junk into a call that the library accepts '
                '(%s: %s). The plugin is broken, not the library: fix its adapter (T3TOOLBOX_HOSTILE_PADDING=off '
                'runs without it).' % (name, type(door_error).__name__, door_error)) from door_error
        _count(('door', name))
        return function(**arguments)
    wrapper.__hostile_padding_original__ = function
    return wrapper


# ------------------------------------------------------------------ layer 1: what a test makes
def _from_test():
    """The constructor was called by test code: the caller's frame is in a file of the tests' folder (helpers
    included: they are the tests' way of making objects)."""
    return sys._getframe(2).f_code.co_filename.startswith(_TESTS_DIR)


def _made(function, post, name):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        out = function(*args, **kwargs)
        if _on() and _from_test():                                    # no try: a failing post fails the test
            _count(('made', name))
            return post(out, args, kwargs)
        return out
    wrapper.__hostile_padding_original__ = function
    return wrapper


def _point(ux, *_):
    fam = families(ux.data)
    return dataclasses.replace(ux, tucker_supercore=_dirty(ux.data[0], real(np.shape(ux.data[0]), SPEC['B'], fam),
                                                           'finite'),
                               tt_supercore=_dirty(ux.data[1], real(np.shape(ux.data[1]), SPEC['G'], fam), 'finite'))


def _frame(fr, *_):
    D, U, L, R = _stores(fr.data, 'finite')[:4]
    return dataclasses.replace(fr, down_tucker_supercore=D, up_tt_supercore=U, left_tt_supercore=L,
                               right_tt_supercore=R)


def _variations_data(vd, *_):
    fam = families(vd)
    return (_dirty(vd[0], real(np.shape(vd[0]), SPEC['V'], fam), 'finite'),
            _dirty(vd[1], real(np.shape(vd[1]), SPEC['Hv'], fam), 'finite')) + tuple(vd[2:])


def _variations(v, *_):
    V, H = _variations_data(v.data)[:2]
    return dataclasses.replace(v, tucker_variations=V, tt_variations=H)


def _tangent(t, *_):
    return dataclasses.replace(t, frame=_frame(t.frame), variations=_variations(t.variations))


def _packed_vectors(pv, *_):
    return dataclasses.replace(pv, array=_dirty(pv.array, edge(np.shape(pv.array), pv.mode_sizes), 'hostile'))


def _pack_vectors(out, args, kwargs):
    vectors = args[0] if args else kwargs['vectors']
    return _dirty(out, edge(np.shape(out), [np.shape(v)[-1] for v in vectors]), 'hostile')


def _pack_batch(out, args, kwargs):
    ragged = args[0] if args else kwargs['batch']
    fields = {}
    for name in ('sample', 'y', 'full_weight'):
        packed, given = getattr(out, name), getattr(ragged, name)
        if hasattr(packed, 'shape') and isinstance(given, (tuple, list)) and not (name == 'sample'
                                                                                  and out.kind == 'entries'):
            fields[name] = _dirty(packed, edge(np.shape(packed), [np.shape(a)[-1] for a in given]), 'hostile')
    return dataclasses.replace(out, **fields) if fields else out


def _frontend_batch(out, *_):
    import t3toolbox.uniform_tucker_tensor_train as ut3
    fields = {name: _packed_vectors(getattr(out, name)) for name in ('sample', 'y', 'full_weight')
              if isinstance(getattr(out, name), ut3.PackedVectors)}
    return dataclasses.replace(out, **fields) if fields else out


def _point_data(out, *_):
    fam = families(out)
    return (_dirty(out[0], real(np.shape(out[0]), SPEC['B'], fam), 'finite'),
            _dirty(out[1], real(np.shape(out[1]), SPEC['G'], fam), 'finite')) + tuple(out[2:])


def _frame_data(out, *_):
    return _stores(out, 'finite')


def install():
    """Wrap the functions that write padding (layer 1) and the mask-holders (layer 2). Called once, by
    ``conftest.py``. Every wrapped original is recorded in ``ORIGINALS`` (the plugin's test scans the loaded library
    for a binding that would bypass a wrapper)."""
    if _MODE not in _MODES:
        raise ValueError('T3TOOLBOX_HOSTILE_PADDING is one of %s; got %r' % (_MODES, _MODE))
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

    def static(cls, attr, post):                 # a staticmethod or a classmethod, kept as it was
        raw, name = cls.__dict__[attr], '%s.%s.%s' % (cls.__module__[len('t3toolbox.'):], cls.__name__, attr)
        ORIGINALS[name] = raw.__func__
        if isinstance(raw, staticmethod):
            setattr(cls, attr, staticmethod(_made(raw.__func__, post, name)))
        else:
            setattr(cls, attr, classmethod(_made(raw.__func__, lambda out, a, k: post(out, a[1:], k), name)))

    def plain(owner, attr, wrap, post_or_name):
        name = '%s.%s' % (owner.__name__[len('t3toolbox.'):] if inspect.ismodule(owner)
                          else '%s.%s' % (owner.__module__[len('t3toolbox.'):], owner.__name__), attr)
        ORIGINALS[name] = getattr(owner, attr)
        setattr(owner, attr, wrap(getattr(owner, attr), post_or_name, name) if wrap is _made
                else wrap(getattr(owner, attr), name))

    for attr in ('from_t3', 'randn', 'zeros', 'ones'):
        static(ut3.UniformTuckerTensorTrain, attr, _point)
    static(ufvf.UT3Frame, 'from_t3frame', _frame)
    static(ufvf.UT3Variations, 'from_t3variations', _variations)
    for attr in ('from_t3tangent', 'zeros', 'unit'):
        static(um.UT3Tangent, attr, _tangent)
    static(ut3.PackedVectors, 'pack', _packed_vectors)
    for cls in (um.UniformManifoldGeometry, um.UniformCorewiseGeometry):
        plain(cls, 'randn', _made, _tangent)
    plain(fitting.LeastSquaresBatch, 'pack', _made, _frontend_batch)
    plain(packing, 'pack_vectors', _made, _pack_vectors)
    plain(uf, 'pack_batch', _made, _pack_batch)
    plain(u3c, 't3_to_ut3', _made, _point_data)
    plain(ufc, 't3frame_to_ut3frame', _made, _frame_data)
    plain(ufc, 't3variations_to_ut3variations', _made, _variations_data)

    plain(sv, 'sampling_variables', _door, None)
    plain(prep, 'ut3_unscale_coordinates', _door, None)
    plain(bf.LeastSquaresOracle, 'query', _door, None)


def header():
    """The first line of pytest's report header: whether the default is on, and in which mode."""
    if _MODE == 'off':
        return 'hostile padding: OFF (T3TOOLBOX_HOSTILE_PADDING=off): the uniform padding is the library\'s zeros'
    return ('hostile padding: %s (tests/_hostile_padding.py: junk in what tests make, %s at the mask-holders\' door; '
            'T3TOOLBOX_HOSTILE_PADDING=off to turn off)' % ('ON, finite junk only' if _MODE == 'finite' else 'ON',
                                                            'finite' if _MODE == 'finite' else 'inf/nan'))


# ------------------------------------------------------------------ the pytest hooks conftest.py re-exports
def pytest_runtest_setup(item):
    _TEST[0], _TEST[1] = item.nodeid, 0


def pytest_report_header(config):
    return header()
