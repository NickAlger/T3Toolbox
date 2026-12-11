"""K4, fourth reviewer: a pytest plugin that records, per test node, the VALUES computed at the uniform layer's
chokepoints NORMALIZED TO THE REAL MODES, so that a node run on part A's tests and on part T's (one library, two
`tests/`) compares even when the container changed (a ragged tuple became a PackedVectors; a probe result is read
back with .unpack()); and the FORMS that reach the uniform frontend, for the list left for part R.

    R4W=<prefix> PYTHONPATH=<tree>:<this dir> python -B -m pytest <files> -p r4_witness [-n 2]
    python3 r4_witness.py compare <prefixA> <prefixB> [--files f1,f2]
    python3 r4_witness.py forms <prefix> [--left LEFT.txt]

The normalization (one rule everywhere): a per-mode object (ww, a probe c / y / full weight, scales) is read as the
packed array the engine works on -- a PackedVectors by its .array, a tuple or list packed with
packing.pack_vectors(v, N, len_P) at the object's N (exactly the engine's pack_if_ragged), one bare array as it is --
and then its padding is zeroed with the object's mode sizes (`masked`); the unmasked packed array is hashed beside
it (`raw`), so a difference in the padding only is reported apart (PADDING-ONLY), never as SAME or DIFFER. An entries
index is read as one (d,)+W int64 array whatever its container. A probe-type RESULT of a uniform method is read as
its d real modes (a PackedVectors unpacked; a ragged tuple as it is; one bare packed array sliced by the object's
shape). Everything else (frames, variations, core directions, held values, outputs of the engine, which it masks on
exit) is hashed as it is. A traced value hashes as 'traced' (the jit nodes compare by their eager calls and forms).

Unless R4W_SEED=0, numpy's and Python's global RNGs are seeded by the node id before each test: a test that draws
from them unseeded otherwise computes other values whenever xdist puts other tests before it on its worker (measured:
TestUniformLayerLocalModel::test_same_frame_guard). Both runs of a comparison must use the same setting.

Value sites (each a multiset of hashes per node):
  engine-in / engine-in-raw / engine-out   sampling_variables (both layouts; on the uniform one normalized as above)
  method-in / method-in-raw / method-out   the 13 + 6 uniform frontend methods with a per-mode or index argument
  prepare-out / prepare-out-raw            fitting.prepare_batch's return (the backend batch the backend gets)
  unscale-in / unscale-out                 data_preparation.ut3_unscale_coordinates
  query-out                                LeastSquaresOracle.query's return (the oracle's data-space sums included)
  reference-in                             sampling_definitions._setting (the dense reference, ragged)
Form sites (counters): raised (sampling_variables, prepare_batch, _require_packed, ut3_unscale_coordinates: the
exception type and its first words, whenever one of them raises), method (class.method, sample form, c form, via), prepare (point layer, batch tier, batch form,
via), engine (layer, kind, sample form, y form). `via` is `test` when user code (tests/, examples/, a doctest) calls
the method or prepare_batch directly, `translation` inside a call the 2026.5.0 translation rewrote (detected by the
identity of the args _translate returned), else `lib:<function>`.
"""
import collections
import functools
import hashlib
import inspect
import json
import os
import sys

_PREFIX = os.environ.get('R4W')
_forms = collections.Counter()
_values = collections.defaultdict(list)
_errors = collections.Counter()
_wrappers = {}
_seen_modules = [0]
_translated = set()                     # id() of the (args, kwargs) _translate returned, for this node
_USER = (os.sep + 'tests' + os.sep, os.sep + 'examples' + os.sep)
_lib = {}


# ------------------------------------------------------------------ hashing
def _traced(v):
    return 'Tracer' in type(v).__name__


def _leaves(v, out):
    if v is None:
        return out
    if isinstance(v, (tuple, list)):
        for m in v:
            _leaves(m, out)
        return out
    if isinstance(v, dict):
        for k in sorted(v, key=str):
            out.append(str(k))
            _leaves(v[k], out)
        return out
    PV = _lib.get('PV')
    if PV is not None and isinstance(v, PV):
        out.append('PV%s' % (v.mode_sizes,))
        out.append(v.array)
        return out
    data = getattr(v, 'data', None)                     # a T3 / UT3 / tangent / frame / batch object: its .data
    if data is not None and not hasattr(v, 'dtype'):
        return _leaves(data, out)
    out.append(v)
    return out


def _h(v):
    import numpy as np
    h = hashlib.sha1()
    for leaf in _leaves(v, []):
        if isinstance(leaf, str):
            h.update(leaf.encode())
            continue
        if _traced(leaf):
            return 'traced'
        try:
            a = np.asarray(leaf)
        except Exception:
            return 'opaque:' + type(leaf).__name__
        if a.dtype == object:
            return 'object:' + type(leaf).__name__
        h.update(str(a.dtype).encode() + str(a.shape).encode() + np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]


def _index(index):
    import numpy as np
    try:
        if isinstance(index, (tuple, list)):
            if any(_traced(m) for m in index):
                return 'traced'
            a = np.stack([np.asarray(m) for m in index]) if len(index) else np.zeros((0,), int)
        else:
            if _traced(index):
                return 'traced'
            a = np.asarray(index)
        if a.dtype == bool or not np.issubdtype(a.dtype, np.integer):
            return 'I-dtype:%s:%s' % (a.dtype, _h(a))
        a = a.astype(np.int64)
        return 'I' + hashlib.sha1(str(a.shape).encode() + a.tobytes()).hexdigest()[:12]
    except Exception as e:
        return 'I-unreadable:' + type(e).__name__


def _per_mode(v, shape, N, len_P=0):
    '''(masked, raw): the packed array the engine reads, its padding zeroed by the mode sizes / as it is.'''
    import numpy as np
    if v is None:
        return 'None', 'None'
    PV = _lib.get('PV')
    try:
        if PV is not None and isinstance(v, PV):
            a = v.array
        elif isinstance(v, (tuple, list)):
            if any(_traced(m) for m in v):
                return 'traced', 'traced'
            a = _lib['pack'](list(v), N, len_P)
        else:
            a = v
        if _traced(a):
            return 'traced', 'traced'
        a = np.asarray(a)
        if a.ndim < 2 or a.shape[0] != len(shape):
            return 'shape:%s' % (a.shape,), _h(a)
        real = (np.arange(a.shape[-1])[None, :] < np.asarray(shape)[:, None]).reshape(
            (len(shape),) + (1,) * (a.ndim - 2) + (a.shape[-1],))
        return _h(np.where(real, a, np.zeros((), a.dtype))), _h(a)
    except Exception as e:
        return 'unreadable:' + type(e).__name__, 'unreadable:' + type(e).__name__


def _real_modes(z, shape):
    '''A probe-type result as its d real modes (a tuple of arrays).'''
    import numpy as np
    PV = _lib.get('PV')
    if PV is not None and isinstance(z, PV):
        return tuple(z.unpack())
    if isinstance(z, (tuple, list)):
        return tuple(z)
    if _traced(z):
        return z
    a = np.asarray(z)
    return tuple(a[i, ..., :n] for i, n in enumerate(shape))


def _form(v):
    if v is None:
        return 'None'
    PV = _lib.get('PV')
    if PV is not None and isinstance(v, PV):
        return 'PV'
    if isinstance(v, (tuple, list)):
        return 'ragged-traced' if any(_traced(m) for m in v) else 'ragged'
    if hasattr(v, 'shape') and hasattr(v, 'dtype'):
        return 'traced' if _traced(v) else 'array'
    return type(v).__name__


# ------------------------------------------------------------------ where a call comes from
def _is_user(fn):
    return (any(t in fn for t in _USER) and 'r4_witness' not in fn) or fn.startswith('<doctest')


def _via(depth=3):
    '''test: the frame that called the wrapped function is user code; translation: inside a call the 2026.5.0
    translation rewrote; else lib:<the calling function>.'''
    f = sys._getframe(depth)
    caller = f
    g = f
    while g is not None:
        if (g.f_code.co_name == 'wrapper' and g.f_code.co_filename.endswith('optimizers.py')
                and id(g.f_locals.get('args')) in _translated):
            return 'translation'
        g = g.f_back
    return 'test' if _is_user(caller.f_code.co_filename) else 'lib:' + caller.f_code.co_name


def _val(site, text):
    _values[site].append(text)


# ------------------------------------------------------------------ wrapping
def _make(original, before, after=None):
    sig = None
    try:
        sig = inspect.signature(original)
    except (TypeError, ValueError):
        pass

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        bound = None
        try:
            bound = sig.bind(*args, **kwargs).arguments if sig is not None else None
            before(bound)
        except Exception as e:
            _errors['before %s: %s' % (original.__name__, type(e).__name__)] += 1
        try:
            out = original(*args, **kwargs)
        except Exception as e:                          # who raised what: a converted assertRaises answered by
            if _RAISES.get(original.__name__):          #   another check than its subject (U4/U5, E3/E4, ...)
                _forms[('raised', original.__qualname__, type(e).__name__, str(e)[:70])] += 1
            raise
        if after is not None:
            try:
                after(out, bound)
            except Exception as e:
                _errors['after %s: %s' % (original.__name__, type(e).__name__)] += 1
        return out
    wrapper._r4_wrapped = True
    return wrapper


def _wrap(owner, name, before, after=None):
    original = owner.__dict__.get(name) if isinstance(owner, type) else getattr(owner, name, None)
    if original is None or getattr(original, '_r4_wrapped', False):
        return
    if isinstance(original, (staticmethod, classmethod)):
        kind = type(original)
        inner = _make(original.__func__, before, after)
        setattr(owner, name, kind(inner))
        return
    wrapper = _make(original, before, after)
    _wrappers[id(original)] = (original, wrapper)
    setattr(owner, name, wrapper)


def _rebind_aliases():
    if len(sys.modules) == _seen_modules[0]:
        return
    _seen_modules[0] = len(sys.modules)
    for mname, module in list(sys.modules.items()):
        if module is None:
            continue
        mfile = getattr(module, '__file__', None) or ''
        if not (mname.startswith('t3toolbox') or any(t in mfile for t in _USER)):
            continue
        try:
            items = list(vars(module).items())
        except TypeError:
            continue
        for attr, value in items:
            entry = _wrappers.get(id(value))
            if entry is not None and entry[0] is value:
                try:
                    setattr(module, attr, entry[1])
                except Exception:
                    pass


_RAISES = {'sampling_variables': 1, 'prepare_batch': 1, '_require_packed': 1, 'ut3_unscale_coordinates': 1}
_PROBE_TYPE = {'probe', 'probe_corewise_tangent'}          # methods whose result is per-mode (z or J x_dot)


def _install():
    import numpy as np
    import t3toolbox                                                    # noqa: F401
    import t3toolbox.fitting as fit
    import t3toolbox.optimizers as topt
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.uniform_manifold as ut3m
    import t3toolbox.backend.packing as packing
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.sampling_definitions as sdef
    import t3toolbox.backend.data_preparation as prep
    import t3toolbox.backend.fitting as bfit
    _lib['PV'] = getattr(ut3, 'PackedVectors', None)
    _lib['pack'] = lambda v, N, len_P: packing.pack_vectors(v, N, len_P=len_P)

    def uniform_frame(frame):
        try:
            return hasattr(frame[0], 'shape') and hasattr(frame[0], 'dtype')
        except Exception:
            return False

    # -- the engine
    def engine_in(b):
        kind, frame, sample = b['kind'], b['frame'], b['sample']
        order = b.get('order', ())
        uni = uniform_frame(frame)
        _forms[('engine', 'uniform' if uni else 'ragged', str(kind), _form(sample), _form(b.get('y')))] += 1
        _val('engine-frame', '%s %s' % (kind, _h(frame)))
        rest = {k: b.get(k) for k in ('block_weight', 'variations', 'core_directions', 'Vc', 'want',
                                      'sum_over_samples')}
        held = b.get('held')
        if held is not None:
            try:
                rest['held'] = {n: held[n] for n in held.keys()}
            except Exception:
                rest['held'] = 'opaque'
        _val('engine-rest', '%s %s' % (kind, _h(rest)))
        if not uni:
            s = _index(sample) if kind == 'entries' else _h(sample)
            _val('engine-in', '%s ragged %s y=%s fw=%s' % (kind, s, _h(b.get('y')), _h(b.get('full_weight'))))
            return
        shape = tuple(frame[-2])
        N = int(np.shape(frame[0])[-1])
        len_P = len(order) if isinstance(order, (tuple, list)) else 0
        if kind == 'entries':
            sm = sr = _index(sample)
        else:
            sm, sr = _per_mode(sample, shape, N, len_P)
        if kind == 'probe':
            ym, yr = _per_mode(b.get('y'), shape, N)
            fm, fr = _per_mode(b.get('full_weight'), shape, N)
        else:
            ym = yr = _h(b.get('y'))
            fm = fr = _h(b.get('full_weight'))
        _val('engine-in', '%s uniform %s y=%s fw=%s' % (kind, sm, ym, fm))
        _val('engine-in-raw', '%s uniform %s y=%s fw=%s' % (kind, sr, yr, fr))

    def engine_out(out, b):
        _val('engine-out', '%s %s' % (b['kind'], _h(out)))
    _wrap(sv, 'sampling_variables', engine_in, engine_out)

    # -- the uniform frontend methods
    per_mode_c = {'probe_corewise_transpose', 'probe_corewise_hessian', 'probe_transpose'}
    methods = {ut3.UniformTuckerTensorTrain: ('probe', 'apply', 'entries', 'probe_corewise_transpose',
                                              'apply_corewise_transpose', 'entries_corewise_transpose',
                                              'probe_corewise_tangent', 'apply_corewise_tangent',
                                              'entries_corewise_tangent', 'probe_corewise_hessian',
                                              'apply_corewise_hessian', 'entries_corewise_hessian',
                                              'unscale_coordinates'),
               ut3m.UT3Tangent: ('probe', 'apply', 'entries', 'probe_transpose', 'apply_transpose',
                                 'entries_transpose')}
    for cls, names in methods.items():
        for name in names:
            def obj_of(b):
                for key in ('self', 'frame', 'cls'):
                    o = b.get(key)
                    if o is not None and not isinstance(o, type):
                        return o
                return None

            def geometry(o):
                o = getattr(o, 'frame', o) if not hasattr(o, 'N') else o
                return tuple(o.shape), int(o.N)

            def before(b, _name=name, _cls=cls.__name__):
                o = obj_of(b)
                shape, N = geometry(o)
                key = 'index' if 'entries' in _name else ('scales' if _name == 'unscale_coordinates' else 'ww')
                sample = b.get(key)
                c = b.get('c')
                order = b.get('order', ())
                len_P = len(order) if isinstance(order, tuple) else 0
                _forms[('method', '%s.%s' % (_cls, _name), _form(sample), _form(c), _via(3))] += 1
                if key == 'index':
                    sm = sr = _index(sample)
                elif key == 'scales':
                    sm, sr = _per_mode(sample, shape, N)
                else:
                    sm, sr = _per_mode(sample, shape, N, len_P)
                if _name in per_mode_c:
                    cm, cr = _per_mode(c, shape, N)
                else:
                    cm = cr = _h(c)
                _val('method-in', '%s.%s %s c=%s' % (_cls, _name, sm, cm))
                _val('method-in-raw', '%s.%s %s c=%s' % (_cls, _name, sr, cr))

            def after(out, b, _name=name, _cls=cls.__name__):
                if _name in _PROBE_TYPE:
                    shape, _ = geometry(obj_of(b))
                    out = _real_modes(out, shape)
                _val('method-out', '%s.%s %s' % (_cls, _name, _h(out)))
            _wrap(cls, name, before, after)

    # -- where a batch enters the frontend
    def batch_tier(batch):
        if batch is None:
            return 'None'
        if isinstance(batch, bfit.LeastSquaresBatch):
            return 'back'
        if type(batch).__module__ == 't3toolbox.fitting':
            return 'front'
        return 'other:' + type(batch).__name__

    def batch_form(batch):
        for name in ('sample', 'y', 'full_weight'):
            f = _form(getattr(batch, name, None))
            if f != 'None':
                return f
        return 'None'

    def prepare_in(b):
        x, batch = b['x'], b['batch']
        layer = 'uniform' if isinstance(x, ut3.UniformTuckerTensorTrain) else 'ragged'
        _forms[('prepare', layer, batch_tier(batch), batch_form(batch), _via(3))] += 1

    def prepare_out(out, b):
        x = b['x']
        if out is None or not hasattr(out, 'kind'):
            _val('prepare-out', 'other %s' % _h(out))
            return
        head = '%s %s' % (out.kind, out.order)
        if isinstance(x, ut3.UniformTuckerTensorTrain):
            shape, N = tuple(x.shape), int(x.N)
            if out.kind == 'entries':
                sm = sr = _index(out.sample)
            else:
                sm, sr = _per_mode(out.sample, shape, N, len(out.order) if out.kind != 'entries' else 0)
            if out.kind == 'probe':
                ym, yr = _per_mode(out.y, shape, N)
                fm, fr = _per_mode(out.full_weight, shape, N)
            else:
                ym = yr = _h(out.y)
                fm = fr = _h(out.full_weight)
        else:
            sm = sr = _index(out.sample) if out.kind == 'entries' else _h(out.sample)
            ym = yr = _h(out.y)
            fm = fr = _h(out.full_weight)
        tail = _h((out.block_weight, out.minibatch_scale, out.drawn_indices))
        _val('prepare-out', '%s s=%s y=%s fw=%s %s' % (head, sm, ym, fm, tail))
        _val('prepare-out-raw', '%s s=%s y=%s fw=%s %s %s' % (head, sr, yr, fr, tail, type(out).__module__))
    _wrap(fit, 'prepare_batch', prepare_in, prepare_out)
    if hasattr(ut3, '_require_packed'):
        _wrap(ut3, '_require_packed', lambda b: None)

    # -- the 2026.5.0 translation: the identity of what it returns marks the translated call
    def translate_out(out, b):
        try:
            _translated.add(id(out[0]))
        except Exception:
            pass
    _wrap(topt, '_translate', lambda b: None, translate_out)

    # -- unscale_coordinates' backend function, the oracle, the dense reference
    def unscale_in(b):
        x = b.get('x')
        shape, N = tuple(x[2]), int(np.shape(x[0])[-1])
        m, r = _per_mode(b.get('scales'), shape, N)
        _val('unscale-in', '%s %s' % (_h(x), m))
        _val('unscale-in-raw', r)
    _wrap(prep, 'ut3_unscale_coordinates', unscale_in, lambda out, b: _val('unscale-out', _h(out)))
    _wrap(bfit.LeastSquaresOracle, 'query', lambda b: None,
          lambda out, b: _val('query-out', '%s %s' % (tuple(b.get('want', ())), _h(out))))
    _wrap(sdef, '_setting', lambda b: _val('reference-in', '%s %s' % (
        b['kind'], _index(b['sample']) if b['kind'] == 'entries' else _h(b['sample']))))
    _rebind_aliases()


def _path():
    return '%s.%s' % (_PREFIX, os.environ.get('PYTEST_XDIST_WORKER', 'main'))


def pytest_configure(config):
    if _PREFIX:
        if os.path.exists(_path()):
            os.remove(_path())
        _install()


def pytest_runtest_setup(item):
    if _PREFIX:
        if os.environ.get('R4W_SEED', '1') == '1':     # the global RNGs seeded by the node id, so a test that draws
            import random                              # unseeded gets the same numbers whatever ran before it on its
            import zlib                                # worker (xdist schedules differ run to run); a test's own
            import numpy as np                         # seed (setUp, the body) still overrides
            s = zlib.crc32(item.nodeid.encode())
            np.random.seed(s)
            random.seed(s)
        _rebind_aliases()
        _forms.clear()
        _values.clear()
        _translated.clear()


def pytest_runtest_teardown(item):
    if not _PREFIX:
        return
    rec = dict(node=item.nodeid, forms=[list(k) + [n] for k, n in sorted(_forms.items())],
               values={site: sorted(hs) for site, hs in _values.items()}, errors=dict(_errors))
    _errors.clear()
    with open(_path(), 'a') as f:
        f.write(json.dumps(rec, default=str) + '\n')


# ------------------------------------------------------------------ reading the records
def _load(prefix):
    import glob
    rows = {}
    for path in sorted(glob.glob(prefix + '.gw*') + glob.glob(prefix + '.main')):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r['node']] = r
    return rows


_RAW = {'engine-in': 'engine-in-raw', 'method-in': 'method-in-raw', 'prepare-out': 'prepare-out-raw',
        'unscale-in': 'unscale-in-raw'}


def compare(prefix_a, prefix_b, files=None):
    '''Values node by node, a multiset of hashes per site. SAME; PADDING-ONLY (the masked sites equal, a raw site
    differs); DIFFER (a masked or unnormalized site differs); nodes on one side only listed apart.'''
    a, b = _load(prefix_a), _load(prefix_b)
    keep = (lambda n: True) if not files else (lambda n: n.split('::')[0] in files)
    only_a = sorted(n for n in a if n not in b and keep(n))
    only_b = sorted(n for n in b if n not in a and keep(n))
    raw_sites = set(_RAW.values())
    same, pad, differ, errs = [], [], [], []
    for n in sorted(set(a) & set(b)):
        if not keep(n):
            continue
        va, vb = a[n]['values'], b[n]['values']
        if a[n]['errors'] or b[n]['errors']:
            errs.append((n, a[n]['errors'], b[n]['errors']))
        sites = sorted(s for s in set(va) | set(vb) if va.get(s) != vb.get(s))
        if not sites:
            same.append(n)
        elif all(s in raw_sites for s in sites):
            pad.append((n, sites))
        else:
            detail = []
            for s in sites:
                ca, cb = collections.Counter(va.get(s, [])), collections.Counter(vb.get(s, []))
                detail.append('%s: %d vs %d calls, %d hashes only in A, %d only in B'
                              % (s, len(va.get(s, [])), len(vb.get(s, [])), sum((ca - cb).values()),
                                 sum((cb - ca).values())))
            differ.append((n, detail))
    total = len(same) + len(pad) + len(differ)
    nvals = sum(len(h) for n in same for h in a[n]['values'].values())
    print('nodes: %d common (SAME %d, PADDING-ONLY %d, DIFFER %d), %d only in A, %d only in B; %d hashes in the '
          'SAME nodes' % (total, len(same), len(pad), len(differ), len(only_a), len(only_b), nvals))
    for n in only_a:
        print('   ONLY-A', n)
    for n in only_b:
        print('   ONLY-B', n)
    for n, sites in pad:
        print('   PADDING-ONLY', n, sites)
    for n, detail in differ:
        print('   DIFFER', n)
        for d in detail:
            print('          ', d)
    for n, ea, eb in errs:
        print('   HOOK-ERRORS', n, ea, eb)
    print('RESULT:', 'PASS' if not (differ or only_a or only_b or pad or errs) else 'REVIEW')


def forms(prefix, left=None):
    '''Nodes that still hand the uniform frontend a form part R refuses, called by test code (not the library, not
    the translation): a uniform method given a ragged or bare per-mode argument or a sequence index; prepare_batch
    given a backend batch, or a ragged frontend batch for a uniform point. Against the list left for part R.'''
    rows = _load(prefix)
    hits = collections.defaultdict(set)
    for n, r in rows.items():
        for rec in r['forms']:
            site = rec[0]
            if site == 'method':
                _, name, sform, cform, via, cnt = rec
                if via == 'translation' or via.startswith('lib:'):
                    continue
                entries = '.entries' in name
                bad_s = (sform in ('ragged', 'ragged-traced') if entries
                         else sform in ('ragged', 'ragged-traced', 'array', 'traced'))
                bad_c = cform in ('ragged', 'ragged-traced', 'array', 'traced') and any(k in name for k in ('probe_corewise_transpose',
                                                                                  'probe_corewise_hessian',
                                                                                  'probe_transpose'))
                if bad_s or bad_c:
                    hits[n].add('%s sample=%s c=%s' % (name, sform, cform))
            elif site == 'prepare':
                _, layer, tier, bform, via, cnt = rec
                if via == 'translation':
                    continue
                if tier == 'back':
                    hits[n].add('prepare: backend batch (%s, %s point) via %s' % (bform, layer, via))
                elif tier == 'front' and layer == 'uniform' and bform == 'ragged':
                    hits[n].add('prepare: ragged frontend batch on a uniform point via %s' % via)
    listed = set()
    if left:
        listed = {l.split('|')[0].strip() for l in open(left) if l.strip() and not l.startswith('#')}
    errs = sum(1 for r in rows.values() if r['errors'])
    print('nodes recorded: %d (with hook errors: %d); nodes handing a refused form: %d' % (len(rows), errs, len(hits)))
    for n in sorted(hits):
        print('   %-8s %s' % ('LISTED' if n in listed else 'UNLISTED', n))
        for h in sorted(hits[n]):
            print('            ', h)
    for n in sorted(listed - set(hits)):
        print('   LISTED-NOT-SEEN', n)


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'compare':
        fl = sys.argv[sys.argv.index('--files') + 1].split(',') if '--files' in sys.argv else None
        compare(sys.argv[2], sys.argv[3], fl)
    elif len(sys.argv) >= 3 and sys.argv[1] == 'forms':
        forms(sys.argv[2], sys.argv[sys.argv.index('--left') + 1] if '--left' in sys.argv else None)
    else:
        print(__doc__)
