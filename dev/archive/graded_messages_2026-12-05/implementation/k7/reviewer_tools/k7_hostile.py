"""K7 reviewer's pytest plugin: hostile padding at the boundary between the tests and the library, and the exposure of
the uniform engine to junk.

What it does (``-p k7_hostile``, ``PYTHONPATH=<tree>:<this dir>``):

1. **Hostile builders** (``K7H_MODE`` != ``off``). Every library *builder* of a uniform object or of packed data (the
   list ``BUILDERS``: ``from_t3``, ``PackedVectors.pack``, ``pack_vectors``, ``pack_batch``, ``LeastSquaresBatch.pack``,
   ``ut3_orthogonal_representations``, the frame and variations converters, ``randn`` / ``zeros`` / ``ones``, and the
   direct constructors of ``UniformTuckerTensorTrain``, ``UT3Frame``, ``UT3Variations``, ``UT3Tangent``,
   ``PackedVectors``) returns its object with **junk in the padding** when, and only when, it is called from test code
   (the first frame outside the library, the plugin and the dataclass machinery is a file under ``<tree>/tests/``).
   Calls made by the library itself are untouched, so the library's own canonical-out chains are not disturbed
   (the investigation's rejected mode, "the library's outputs carry junk", is NOT what this does).
   The real region is read from the object's own masks (a core) or its widths (packed data: the ragged input's last
   axes, or a ``PackedVectors``' ``mode_sizes``); jet axes are data and are never touched; an entries index has no
   padding. The junk is drawn from a private generator, so the tests' random streams are not consumed.

   ``K7H_MODE``: ``off`` (wrappers installed, nothing junked: the control), ``finite`` (``1e3 * N(0,1)`` everywhere),
   ``inf`` (cores finite as above; packed data ``+inf`` / ``-inf`` / ``nan`` by slot), ``infcores`` (both).
   ``K7H_SCOPE``: ``all`` (any test-side caller) or ``helpers`` (only when the first test-side frame is a function whose
   name does not start with ``test``: the plan's literal "the test helpers").
   ``K7H_KINDS``: comma list among ``core,packed`` (default both): which builders junk.

2. **Exposure** (always). Every uniform engine call (``sampling_variables`` on a uniform frame or point) is recorded:
   the test, the public caller (the outermost ``t3toolbox`` frame), and which of its entry inputs held nonzero (or
   non-finite) padding before the engine's selection. Records: ``K7H_OUT`` prefix, one JSON per worker.

Usage::

    K7H_MODE=finite K7H_OUT=/scratch/run1 PYTHONPATH=$TREE:$TOOLS python -B -m pytest -p k7_hostile \\
        -p no:cacheprovider -q $TREE/tests/test_x.py
    python -B k7_hostile.py report /scratch/run1
"""
import collections
import dataclasses
import functools
import inspect
import json
import os
import sys

import numpy as np

MODE = os.environ.get('K7H_MODE', 'off')
SCOPE = os.environ.get('K7H_SCOPE', 'all')
KINDS = set(os.environ.get('K7H_KINDS', 'core,packed').split(','))
OUT = os.environ.get('K7H_OUT', '')
HERE = os.path.dirname(os.path.abspath(__file__))
_RNG = np.random.default_rng(20261204)
TESTS_DIR = None
PKG_DIR = None
INJECTED = collections.Counter()           # (test, builder) -> count of junked objects
EXPOSURE = collections.defaultdict(lambda: collections.Counter())   # test -> counters
CALLERS = collections.defaultdict(lambda: collections.Counter())    # public caller -> counters
_IN_ENGINE = []


# ---------------------------------------------------------------------------------------------------- the caller
_BUSY = []


def _test_side_frame():
    """The caller: the first frame outside this plugin, the generated dataclass code and ``dataclasses`` /
    ``functools``. A library frame there means a construction by the library (left alone)."""
    f = sys._getframe(2)
    while f is not None:
        fn = f.f_code.co_filename
        if fn == __file__ or fn.startswith('<') or fn.endswith(('dataclasses.py', 'functools.py')):
            f = f.f_back
            continue
        return f
    return None


def _from_tests():
    if _BUSY:
        return False
    f = _test_side_frame()
    if f is None or not f.f_code.co_filename.startswith(TESTS_DIR):
        return False
    if SCOPE == 'helpers':
        return not f.f_code.co_name.startswith('test')
    return True


def _test_name():
    return os.environ.get('PYTEST_CURRENT_TEST', '?').rsplit(' (', 1)[0]


# ---------------------------------------------------------------------------------------------------- the junk
def _is_jax(a):
    return type(a).__module__.split('.')[0] in ('jax', 'jaxlib')


def _like(a, values):
    if _is_jax(a):
        import jax.numpy as jnp
        return jnp.asarray(values, dtype=a.dtype)
    return np.asarray(values, dtype=np.asarray(a).dtype)


def _fill(shape, nonfinite):
    z = _RNG.standard_normal(shape)
    if nonfinite:
        return np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))
    return 1.0e3 * z


def _junk_by_indicator(a, ind, nonfinite):
    """a with junk where ind == 0 (ind: 1 on the real region, broadcastable)."""
    if a is None or not hasattr(a, 'shape'):
        return a
    host = np.array(a, dtype=float) if not np.iscomplexobj(a) else np.array(a)
    ind = np.broadcast_to(np.asarray(ind) != 0, host.shape)
    if not np.issubdtype(np.asarray(a).dtype, np.floating) and not np.iscomplexobj(a):
        return a
    out = np.where(ind, host, _fill(host.shape, nonfinite))
    return _like(a, out)


def _ind_from(apply_masks, data, n):
    """The indicator of the real region of the first n supercores, from the object's own masks."""
    ones = tuple(np.ones(np.shape(x)) for x in data[:n])
    return tuple(np.asarray(m) for m in apply_masks(ones + tuple(data[n:])))


def junk_ut3_data(data):
    from t3toolbox.backend import ut3_masking
    if MODE == 'off' or 'core' not in KINDS:
        return data
    ind = _ind_from(ut3_masking.ut3_apply_masks, data, 2)
    nf = MODE == 'infcores'
    return tuple(_junk_by_indicator(a, i, nf) for a, i in zip(data[:2], ind)) + tuple(data[2:])


def junk_frame_data(data):
    from t3toolbox.backend import ufv_masking
    if MODE == 'off' or 'core' not in KINDS:
        return data
    ind = _ind_from(ufv_masking.ufv_apply_frame_masks, data, 4)
    nf = MODE == 'infcores'
    return tuple(_junk_by_indicator(a, i, nf) for a, i in zip(data[:4], ind)) + tuple(data[4:])


def junk_variations_data(data):
    from t3toolbox.backend import ufv_masking
    if MODE == 'off' or 'core' not in KINDS:
        return data
    ind = _ind_from(ufv_masking.ufv_apply_variations_masks, data, 2)
    nf = MODE == 'infcores'
    return tuple(_junk_by_indicator(a, i, nf) for a, i in zip(data[:2], ind)) + tuple(data[2:])


def junk_packed(a, widths):
    """A packed per-mode array (d,)+lead+(N,) with junk beyond each mode's width on the last axis."""
    if MODE == 'off' or 'packed' not in KINDS or a is None or not hasattr(a, 'shape') or np.ndim(a) < 2:
        return a
    N = np.shape(a)[-1]
    ind = (np.arange(N)[None, :] < np.asarray(widths)[:, None]).reshape((len(widths),) + (1,) * (np.ndim(a) - 2) + (N,))
    return _junk_by_indicator(a, ind, MODE in ('inf', 'infcores'))


# ---------------------------------------------------------------------------------------------------- by type
def junk_object(obj, widths=None, kind=None):
    import t3toolbox.uniform_tucker_tensor_train as ut3m
    import t3toolbox.uniform_frame_variations_format as ufvm
    import t3toolbox.uniform_manifold as umm
    import t3toolbox.fitting as fitm
    import t3toolbox.backend.fitting as bfit
    if isinstance(obj, ut3m.UniformTuckerTensorTrain):
        B, G = junk_ut3_data(obj.data)[:2]
        return dataclasses.replace(obj, tucker_supercore=B, tt_supercore=G)
    if isinstance(obj, ufvm.UT3Frame):
        D, U, L, R = junk_frame_data(obj.data)[:4]
        return dataclasses.replace(obj, down_tucker_supercore=D, up_tt_supercore=U, left_tt_supercore=L,
                                   right_tt_supercore=R)
    if isinstance(obj, ufvm.UT3Variations):
        V, H = junk_variations_data(obj.data)[:2]
        return dataclasses.replace(obj, tucker_variations=V, tt_variations=H)
    if isinstance(obj, umm.UT3Tangent):
        return dataclasses.replace(obj, frame=junk_object(obj.frame), variations=junk_object(obj.variations))
    if isinstance(obj, ut3m.PackedVectors):
        return dataclasses.replace(obj, array=junk_packed(obj.array, obj.mode_sizes))
    if isinstance(obj, fitm.LeastSquaresBatch):
        return _junk_batch(obj, fitm.LeastSquaresBatch, lambda v, w: junk_object(v))
    if isinstance(obj, bfit.LeastSquaresBatch) and widths is not None:
        return _junk_batch(obj, bfit.LeastSquaresBatch, lambda v, w: junk_packed(v, w), widths)
    if isinstance(obj, tuple) and kind == 'ut3':
        return junk_ut3_data(obj)
    if isinstance(obj, tuple) and kind == 'frame':
        return junk_frame_data(obj)
    if isinstance(obj, tuple) and kind == 'variations':
        return junk_variations_data(obj)
    if kind == 'packed' and widths is not None:
        return junk_packed(obj, widths)
    return obj


def _junk_batch(b, cls, junk, widths=None):
    if b.kind == 'entries' and b.y is None:
        return b
    sample = b.sample if b.kind == 'entries' else junk(b.sample, widths)
    y = junk(b.y, widths) if b.kind == 'probe' and b.y is not None else b.y
    fw = b.full_weight
    if b.kind == 'probe' and fw is not None and hasattr(fw, 'shape') or b.kind == 'probe' and fw is not None \
            and hasattr(fw, 'array'):
        fw = junk(fw, widths)
    return cls(b.kind, b.order, sample, y, block_weight=b.block_weight, full_weight=fw,
               minibatch_scale=b.minibatch_scale, drawn_indices=b.drawn_indices)


# ---------------------------------------------------------------------------------------------------- wrappers
def _widths_of_vectors(vectors):
    return [int(np.shape(v)[-1]) for v in vectors]


def _widths_of_batch(batch):
    for member in (batch.sample if batch.kind != 'entries' else None, batch.y, batch.full_weight):
        if isinstance(member, (tuple, list)) and member and hasattr(member[0], 'shape'):
            return _widths_of_vectors(member)
    return None


def _wrap(label, fn, post):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        out = fn(*args, **kwargs)
        if MODE == 'off' or not _from_tests():
            return out
        _BUSY.append(1)
        try:
            new = post(out, args, kwargs)
        except Exception as e:                      # never disturb a test by the tool's own failure; count it
            INJECTED[(_test_name(), label + ':ERROR:' + type(e).__name__)] += 1
            return out
        finally:
            _BUSY.pop()
        INJECTED[(_test_name(), label)] += 1
        return new
    wrapper.__k7h_original__ = fn
    return wrapper


def _replace_everywhere(old, new):
    """Rebind ``old`` to ``new`` in every loaded t3toolbox module (re-exports included)."""
    n = 0
    for name, mod in list(sys.modules.items()):
        if not name.startswith('t3toolbox') or mod is None:
            continue
        for k, v in list(vars(mod).items()):
            if v is old:
                setattr(mod, k, new)
                n += 1
    return n


def _wrap_class_attr(cls, name, post, kind_of='classmethod'):
    raw = inspect.getattr_static(cls, name)
    if isinstance(raw, classmethod):
        fn = raw.__func__
        setattr(cls, name, classmethod(_wrap('%s.%s' % (cls.__name__, name), fn, post)))
    elif isinstance(raw, staticmethod):
        fn = raw.__func__
        setattr(cls, name, staticmethod(_wrap('%s.%s' % (cls.__name__, name), fn, post)))
    else:
        setattr(cls, name, _wrap('%s.%s' % (cls.__name__, name), raw, post))


def _wrap_init(cls):
    """Direct construction from test code: junk the new object's padding in place (frozen: object.__setattr__)."""
    orig = cls.__init__

    @functools.wraps(orig)
    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        if MODE == 'off' or not _from_tests():
            return
        _BUSY.append(1)
        try:
            junked = junk_object(self)
            for f in dataclasses.fields(cls):
                object.__setattr__(self, f.name, getattr(junked, f.name))
            for cached in ('data', 'supercores'):
                self.__dict__.pop(cached, None)
        except Exception as e:
            INJECTED[(_test_name(), cls.__name__ + '():ERROR:' + type(e).__name__)] += 1
            return
        finally:
            _BUSY.pop()
        INJECTED[(_test_name(), cls.__name__ + '()')] += 1
    cls.__init__ = __init__


def install():
    import t3toolbox  # noqa: F401
    import t3toolbox.uniform_tucker_tensor_train as ut3m
    import t3toolbox.uniform_frame_variations_format as ufvm
    import t3toolbox.uniform_manifold as umm
    import t3toolbox.fitting as fitm
    import t3toolbox.backend.packing as packing
    import t3toolbox.backend.uniform_fitting as ufit
    import t3toolbox.backend.ut3_conversions as ut3c
    import t3toolbox.backend.ufv_conversions as ufvc
    import t3toolbox.backend.ut3_constructors as ut3k
    import t3toolbox.backend.sampling_variables as sv
    obj = lambda out, a, k: junk_object(out)
    # frontend builders
    for name in ('from_t3', 'randn', 'zeros', 'ones'):
        _wrap_class_attr(ut3m.UniformTuckerTensorTrain, name, obj)
    for name in ('from_t3frame', 'from_ut3', 'random_orthogonal', 'random_orthogonal_like'):
        _wrap_class_attr(ufvm.UT3Frame, name, obj)
    for name in ('from_t3variations',):
        if hasattr(ufvm.UT3Variations, name):
            _wrap_class_attr(ufvm.UT3Variations, name, obj)
    for name in ('from_t3tangent', 'zeros', 'unit', 'zeros_like'):
        if hasattr(umm.UT3Tangent, name):
            _wrap_class_attr(umm.UT3Tangent, name, obj)
    _wrap_class_attr(ut3m.PackedVectors, 'pack', obj)
    _wrap_class_attr(fitm.LeastSquaresBatch, 'pack', obj)
    f = ufvm.ut3_orthogonal_representations
    _replace_everywhere(f, _wrap('ufvm.ut3_orthogonal_representations', f, lambda out, a, k: junk_object(out)))
    for cls in (ut3m.UniformTuckerTensorTrain, ufvm.UT3Frame, ufvm.UT3Variations, umm.UT3Tangent, ut3m.PackedVectors):
        _wrap_init(cls)
    # backend builders
    f = packing.pack_vectors
    _replace_everywhere(f, _wrap('pack_vectors', f, lambda out, a, k: junk_packed(
        out, _widths_of_vectors(a[0] if a else k['vectors']))))
    f = ufit.pack_batch
    _replace_everywhere(f, _wrap('pack_batch', f, lambda out, a, k: junk_object(
        out, widths=_widths_of_batch(a[0] if a else k['batch']))))
    f = ut3c.t3_to_ut3
    _replace_everywhere(f, _wrap('t3_to_ut3', f, lambda out, a, k: junk_object(out, kind='ut3')))
    for name, kind in (('t3frame_to_ut3frame', 'frame'), ('t3variations_to_ut3variations', 'variations'),
                       ('ut3_corewise_frame', 'frame')):
        f = getattr(ufvc, name)
        _replace_everywhere(f, _wrap(name, f, (lambda kd: lambda out, a, k: junk_object(out, kind=kd))(kind)))
    f = ufvc.ut3_orthogonal_representations
    _replace_everywhere(f, _wrap('ufvc.ut3_orthogonal_representations', f, _junk_orth_repr))
    for name in ('ut3_zeros', 'ut3_ones', 'ut3_corewise_randn'):
        f = getattr(ut3k, name)
        _replace_everywhere(f, _wrap(name, f, lambda out, a, k: junk_object(out, kind='ut3')))
    # exposure
    _install_exposure(sv)


def _junk_orth_repr(out, a, k):
    """The backend ut3_orthogonal_representations returns (frame data, variations data) or a frame alone."""
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], tuple):
        return (junk_frame_data(out[0]), junk_variations_data(out[1]) if len(out[1]) == 4 else out[1])
    if isinstance(out, tuple) and len(out) == 6:
        return junk_frame_data(out)
    return out


# ---------------------------------------------------------------------------------------------------- exposure
def _install_exposure(sv):
    orig_masked = sv._masked
    orig_engine = sv.sampling_variables

    def _masked(x, spec, masks):
        out = orig_masked(x, spec, masks)
        if _IN_ENGINE and sys._getframe(1).f_code.co_name == 'sampling_variables':
            try:
                xa, oa = np.asarray(x), np.asarray(out)
                junk = bool(np.any((xa != oa) | np.isnan(xa)))
                nonfinite = junk and bool(np.any(~np.isfinite(xa)))
                _IN_ENGINE[-1].append((junk, nonfinite))
            except Exception:
                _IN_ENGINE[-1].append(None)                # traced: unknown
        return out

    @functools.wraps(orig_engine)
    def sampling_variables(kind, frame, *args, **kwargs):
        uniform = not isinstance(frame[0], (tuple, list))
        if not uniform:
            return orig_engine(kind, frame, *args, **kwargs)
        _IN_ENGINE.append([])
        try:
            return orig_engine(kind, frame, *args, **kwargs)
        finally:
            seen = _IN_ENGINE.pop()
            caller = _public_caller()
            for c in (EXPOSURE[_test_name()], CALLERS[caller]):
                c['uniform_calls'] += 1
                if any(s is None for s in seen):
                    c['traced'] += 1
                elif any(s[0] for s in seen):
                    c['junk_calls'] += 1
                    if any(s[1] for s in seen):
                        c['nonfinite_calls'] += 1
                else:
                    c['clean_calls'] += 1
    sv._masked = _masked
    _replace_everywhere(orig_engine, sampling_variables)


def _public_caller():
    """The outermost library frame of the current call (the public function the test, or jax, called)."""
    f, last = sys._getframe(2), None
    while f is not None:
        fn = f.f_code.co_filename
        if fn.startswith(PKG_DIR):
            mod = os.path.relpath(fn, PKG_DIR)[:-3].replace(os.sep, '.')
            last = '%s.%s' % (mod, getattr(f.f_code, 'co_qualname', f.f_code.co_name))
        f = f.f_back
    return last or '?'


# ---------------------------------------------------------------------------------------------------- pytest
def pytest_configure(config):
    global TESTS_DIR, PKG_DIR
    import t3toolbox
    PKG_DIR = os.path.dirname(os.path.abspath(t3toolbox.__file__)) + os.sep
    TESTS_DIR = os.path.join(os.path.dirname(os.path.dirname(PKG_DIR)), 'tests') + os.sep
    install()


def pytest_unconfigure(config):
    if not OUT:
        return
    wid = os.environ.get('PYTEST_XDIST_WORKER', 'main')
    with open('%s.%s.json' % (OUT, wid), 'w') as fh:
        json.dump({'mode': MODE, 'scope': SCOPE,
                   'injected': [[t, b, n] for (t, b), n in INJECTED.items()],
                   'exposure': {t: dict(c) for t, c in EXPOSURE.items()},
                   'callers': {t: dict(c) for t, c in CALLERS.items()}}, fh)


def report(prefix):
    import glob
    inj = collections.Counter()
    exp = collections.defaultdict(collections.Counter)
    errors = collections.Counter()
    for fn in glob.glob(prefix + '.*.json'):
        rec = json.load(open(fn))
        for t, b, n in rec['injected']:
            (errors if ':ERROR:' in b else inj)[b] += n
        for t, c in rec['exposure'].items():
            exp[t].update(c)
    tot = collections.Counter()
    for t, c in exp.items():
        tot.update(c)
    callers = collections.defaultdict(collections.Counter)
    for fn in glob.glob(prefix + '.*.json'):
        for k, c in json.load(open(fn)).get('callers', {}).items():
            callers[k].update(c)
    if '-v' in sys.argv:
        for k in sorted(callers):
            c = callers[k]
            print('  caller %-70s calls %6d clean %6d junk %6d nonfinite %6d traced %5d'
                  % (k, c['uniform_calls'], c['clean_calls'], c['junk_calls'], c['nonfinite_calls'], c['traced']))
    tests_with_uniform = sum(1 for c in exp.values() if c['uniform_calls'])
    tests_with_junk = sum(1 for c in exp.values() if c['junk_calls'])
    print('injected by builder: ' + ', '.join('%s %d' % kv for kv in sorted(inj.items())))
    print('tool errors: ' + (', '.join('%s %d' % kv for kv in sorted(errors.items())) or 'none'))
    print('uniform engine calls %d: clean %d, junk %d (non-finite %d), traced %d'
          % (tot['uniform_calls'], tot['clean_calls'], tot['junk_calls'], tot['nonfinite_calls'], tot['traced']))
    print('tests with a uniform engine call %d; with at least one junk call %d'
          % (tests_with_uniform, tests_with_junk))
    return exp


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        report(sys.argv[2])
