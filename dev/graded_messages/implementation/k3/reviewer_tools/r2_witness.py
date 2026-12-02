"""K3, second reviewer: a pytest plugin that records, per test node, (1) the FORM and layer of every entries index
and probe/apply sample reaching the library's chokepoints, with the test line that made the call, and (2) optionally
the VALUES computed there (a hash of the index read as one (d,)+W int64 array, and of every output), so that a test
run on two trees can be compared node by node.

    K3W=<prefix> [K3W_VALUES=1] PYTHONPATH=<tree>:<this dir> python -B -m pytest <files> -p r2_witness ...
    python3 r2_witness.py summarize <prefix> [--nodes] [--part-a LIST]
    python3 r2_witness.py compare <prefixA> <prefixB> [--files f1,f2]     # values, node by node

Why a second plugin (the first reviewer's k3_witness.py saw 100 of 215 red nodes in its suite run): it kept its
records in memory and wrote them in pytest_unconfigure with json.dumps, which raised on the first record whose `kind`
was not a string (`LeastSquaresBatch(ww, y)`, the batch's own refusal tests pass an array as the kind), losing every
later record of that xdist worker. Here: every value is coerced to text before it is stored, records are appended to
the worker's file at each test's teardown (aggregated per node), and an error in a hook is itself recorded. Also:
module-level aliases are rebound (a `from x import f` or a re-export such as `t3toolbox.index_to_one_hot` is wrapped
with the same wrapper object, so identity checks still hold), at configure and whenever sys.modules grows.

Chokepoints (whichever exist on the tree): tucker_tensor_train._as_index (what x.entries & co. were handed; the
caller's module gives the layer), jets.check_sample / check_data, packing.check_index / check_vectors, the engine
(sampling_variables / computed_names: the frame's layer), sampling_definitions._setting, entries.dense_entries,
entries.t3_entries_ambient_transpose, jets.index_to_one_hot, LeastSquaresBatch.__init__ and .take,
uniform_fitting.pack_batch.
"""
import collections
import functools
import hashlib
import json
import os
import sys

_PREFIX = os.environ.get('K3W')
_VALUES = os.environ.get('K3W_VALUES') == '1'
_node = [None]
_forms = collections.Counter()           # (site, kind, form, layer, members, caller) -> calls, for the current node
_values = collections.defaultdict(list)  # site -> [hash], for the current node
_errors = collections.Counter()
_wrappers = {}                           # id(original) -> (original, wrapper)
_seen_modules = [0]
_TESTS_MARK = os.sep + 'tests' + os.sep


def _text(v):
    try:
        return v if isinstance(v, str) else repr(v)[:60]
    except Exception:
        return type(v).__name__


def _form(v):
    if isinstance(v, tuple):
        return 'tuple'
    if isinstance(v, list):
        return 'list'
    if hasattr(v, 'shape') and hasattr(v, 'dtype'):
        return 'array'
    return type(v).__name__


def _members(v):
    if isinstance(v, (tuple, list)):
        return ','.join(sorted({type(m).__name__ for m in v}))
    return ''


def _caller():
    f = sys._getframe(3)
    while f is not None:
        if _TESTS_MARK in f.f_code.co_filename and 'r2_witness' not in f.f_code.co_filename:
            return '%s:%d' % (f.f_code.co_filename.split(_TESTS_MARK, 1)[1], f.f_lineno)
        f = f.f_back
    return '-'


def _layer_of_frame(frame):
    try:
        from t3toolbox.backend.common import is_ndarray
        return 'uniform' if is_ndarray(frame[0]) else 'ragged'
    except Exception:
        return '?'


def _rec(site, kind, value, layer='-'):
    try:                                    # the library or test module that called the chokepoint (3 frames up)
        via = os.path.basename(sys._getframe(3).f_code.co_filename)
    except ValueError:
        via = '?'
    _forms[(site, _text(kind), _form(value), layer, _members(value), '%s via %s' % (_caller(), via))] += 1


# ------------------------------------------------------------------ values
def _leaves(v, out):
    if v is None:
        return out
    if isinstance(v, (tuple, list)):
        for m in v:
            _leaves(m, out)
        return out
    if isinstance(v, dict):
        for k in sorted(v, key=str):
            _leaves(v[k], out)
        return out
    out.append(v)
    return out


def _hash_leaves(v):
    import numpy as np
    h = hashlib.sha1()
    for leaf in _leaves(v, []):
        if type(leaf).__name__.endswith('Tracer') or 'Tracer' in type(leaf).__name__:
            return 'traced'
        try:
            a = np.asarray(leaf)
        except Exception:
            return 'opaque:' + type(leaf).__name__
        if a.dtype == object:
            return 'object'
        h.update(str(a.dtype).encode() + str(a.shape).encode() + np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]


def _index_hash(index):
    '''The index read as one (d,)+W int64 array, whatever its container: the same entries give the same hash.'''
    import numpy as np
    try:
        if isinstance(index, (tuple, list)):
            if any('Tracer' in type(m).__name__ for m in index):
                return 'traced'
            a = np.stack([np.asarray(m) for m in index])
        else:
            if 'Tracer' in type(index).__name__:
                return 'traced'
            a = np.asarray(index)
        if not np.issubdtype(a.dtype, np.integer):
            return 'dtype:' + str(a.dtype)
        a = a.astype(np.int64)
        return 'I' + hashlib.sha1(str(a.shape).encode() + a.tobytes()).hexdigest()[:12]
    except Exception as e:
        return 'unreadable:' + type(e).__name__


def _val(site, text):
    if _VALUES:
        _values[site].append(text)


# ------------------------------------------------------------------ wrapping
def _make(original, before, after=None):
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        try:
            before(*args, **kwargs)
        except Exception as e:
            _errors['before %s: %s' % (original.__name__, type(e).__name__)] += 1
        out = original(*args, **kwargs)
        if after is not None and _VALUES:
            try:
                after(out, *args, **kwargs)
            except Exception as e:
                _errors['after %s: %s' % (original.__name__, type(e).__name__)] += 1
        return out
    wrapper._r2_wrapped = True
    return wrapper


def _wrap(module, name, before, after=None):
    original = getattr(module, name, None)
    if original is None or getattr(original, '_r2_wrapped', False):
        return
    wrapper = _make(original, before, after)
    _wrappers[id(original)] = (original, wrapper)
    setattr(module, name, wrapper)


def _rebind_aliases():
    '''Every module attribute that IS a wrapped original becomes its wrapper (from-imports, re-exports).'''
    if len(sys.modules) == _seen_modules[0]:
        return
    _seen_modules[0] = len(sys.modules)
    for mname, module in list(sys.modules.items()):
        if module is None:
            continue
        mfile = getattr(module, '__file__', None) or ''
        if not (mname.startswith('t3toolbox') or _TESTS_MARK in mfile):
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


def _install():
    import t3toolbox                                                    # noqa: F401  (re-exports loaded)
    import t3toolbox.fitting                                            # noqa: F401
    import t3toolbox.tucker_tensor_train as ttt
    import t3toolbox.backend.jets as jets
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.sampling_definitions as sdef
    import t3toolbox.backend.entries as bentries
    import t3toolbox.backend.fitting as bfit
    import t3toolbox.backend.uniform_fitting as ufit
    try:
        import t3toolbox.backend.packing as packing
    except ImportError:
        packing = None

    def as_index(index, *a, **k):
        f = sys._getframe(2)
        layer = 'uniform' if 'uniform' in os.path.basename(f.f_code.co_filename) else 'ragged'
        _rec('frontend', 'entries', index, layer)
    _wrap(ttt, '_as_index', as_index)

    _wrap(jets, 'check_sample', lambda kind, order, sample, shape, *a, **k: _rec('check_sample', kind, sample))
    _wrap(jets, 'check_data', lambda kind, order, sample, *a, **k: _rec('check_data', kind, sample))
    if packing is not None:
        _wrap(packing, 'check_index', lambda index, *a, **k: _rec('check_index', 'entries', index))
        _wrap(packing, 'check_vectors', lambda vectors, *a, **k: _rec('check_vectors', 'probe/apply', vectors))

    def engine(kind, frame, sample, *a, **k):
        _rec('engine', kind, sample, _layer_of_frame(frame))
        if _VALUES:
            _val('engine-in', '%s %s' % (kind, _index_hash(sample) if kind == 'entries' else _hash_leaves(sample)))

    def engine_out(out, kind, frame, sample, *a, **k):
        _val('engine-out', '%s %s' % (kind, _hash_leaves(out)))
    _wrap(sv, 'sampling_variables', engine, engine_out)
    _wrap(sv, 'computed_names', lambda kind, frame, sample, *a, **k: _rec('names', kind, sample,
                                                                           _layer_of_frame(frame)))

    def setting(kind, frame, sample, *a, **k):
        _rec('reference', kind, sample, 'ragged')
        _val('reference-in', '%s %s' % (kind, _index_hash(sample) if kind == 'entries' else _hash_leaves(sample)))
    _wrap(sdef, '_setting', setting)

    def dense(T, index, *a, **k):
        _rec('dense_entries', 'entries', index)
        _val('dense_entries-in', _index_hash(index))
    _wrap(bentries, 'dense_entries', dense, lambda out, *a, **k: _val('dense_entries-out', _hash_leaves(out)))

    def one_hot(index, *a, **k):
        _rec('index_to_one_hot', 'entries', index)
        _val('one_hot-in', _index_hash(index))
    _wrap(jets, 'index_to_one_hot', one_hot, lambda out, *a, **k: _val('one_hot-out', _hash_leaves(out)))

    def ambient(*a, **k):
        index = k.get('index', a[0] if a else None)
        _rec('ambient', 'entries', index)
        _val('ambient-in', _index_hash(index))
    _wrap(bentries, 't3_entries_ambient_transpose', ambient,
          lambda out, *a, **k: _val('ambient-out', _hash_leaves(out)))

    def pack_batch(batch, *a, **k):
        _rec('pack_batch', getattr(batch, 'kind', '?'), getattr(batch, 'sample', None))
    _wrap(ufit, 'pack_batch', pack_batch)

    cls = bfit.LeastSquaresBatch
    if not getattr(cls.__init__, '_r2_wrapped', False):
        init = cls.__init__

        def batch_init(self, kind=None, order=None, sample=None, *a, **k):
            try:
                _rec('batch', kind, sample)
            except Exception as e:
                _errors['batch: %s' % type(e).__name__] += 1
            return init(self, kind, order, sample, *a, **k)
        batch_init = functools.wraps(init)(batch_init)
        batch_init._r2_wrapped = True
        cls.__init__ = batch_init
    if not getattr(cls.take, '_r2_wrapped', False):
        take = cls.take

        def batch_take(self, indices, *a, **k):
            try:
                _rec('take', self.kind, self.sample)
            except Exception as e:
                _errors['take: %s' % type(e).__name__] += 1
            out = take(self, indices, *a, **k)
            if _VALUES:
                try:
                    s = out.sample
                    _val('take-out', '%s %s %s' % (self.kind, _index_hash(s) if self.kind == 'entries'
                                                   else _hash_leaves(s), _hash_leaves((out.y, out.full_weight))))
                except Exception as e:
                    _errors['take-out: %s' % type(e).__name__] += 1
            return out
        batch_take = functools.wraps(take)(batch_take)
        batch_take._r2_wrapped = True
        cls.take = batch_take
    _rebind_aliases()


def _path():
    return '%s.%s' % (_PREFIX, os.environ.get('PYTEST_XDIST_WORKER', 'main'))


def pytest_configure(config):
    if _PREFIX:
        if os.path.exists(_path()):                      # each worker owns its file: a stale one is from an old run
            os.remove(_path())
        _install()


def pytest_runtest_setup(item):
    if _PREFIX:
        _rebind_aliases()
        _node[0] = item.nodeid
        _forms.clear()
        _values.clear()


def pytest_runtest_teardown(item):
    if not _PREFIX:
        return
    rec = dict(node=item.nodeid,
               forms=[list(k) + [n] for k, n in sorted(_forms.items())],
               values={site: sorted(hs) for site, hs in _values.items()},
               errors=dict(_errors))
    _errors.clear()
    with open(_path(), 'a') as f:
        f.write(json.dumps(rec, default=_text) + '\n')
    _node[0] = None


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


RAGGED_SITES = ('reference', 'dense_entries', 'index_to_one_hot', 'ambient', 'check_sample', 'check_index', 'batch',
                'take', 'check_data')


def summarize(prefix, show=False, part_a=None):
    rows = _load(prefix)
    print('nodes recorded: %d; with hook errors: %d' % (len(rows), sum(1 for r in rows.values() if r['errors'])))
    errs = collections.Counter()
    for r in rows.values():
        errs.update(r['errors'])
    for k, n in errs.most_common(10):
        print('   hook error %6d  %s' % (n, k))
    by = collections.Counter()
    breaks = collections.defaultdict(set)
    callers = collections.defaultdict(set)
    seam = set()
    packed_on_ragged = set()
    for node, r in rows.items():
        for site, kind, form, layer, members, caller, n in r['forms']:
            by[(site, kind if kind in ('probe', 'apply', 'entries') else 'other', form, layer)] += n
            if kind == 'entries' and form == 'array' and (layer == 'ragged' or site in RAGGED_SITES):
                breaks[site].add(node)
                callers[node].add(caller)
            if kind == 'entries' and layer == 'uniform' and form in ('tuple', 'list'):
                seam.add(node)
            if kind in ('probe', 'apply') and form == 'array' and layer == 'ragged':
                packed_on_ragged.add(node)
    print('calls by (site, kind, form, layer):')
    for k, n in sorted(by.items()):
        print('   %8d  %s' % (n, k))
    nodes = set().union(*breaks.values()) if breaks else set()
    print('nodes handing the RAGGED layer an array index: %d' % len(nodes))
    for site, ns in sorted(breaks.items()):
        print('   %-18s %d' % (site, len(ns)))
    files = collections.Counter(n.split('::')[0] for n in nodes)
    for f, n in sorted(files.items()):
        print('      %4d  %s' % (n, f))
    print('nodes handing the UNIFORM layer a sequence index: %d' % len(seam))
    print('nodes handing a ragged frame a packed probe/apply sample: %d' % len(packed_on_ragged))
    if part_a is not None:
        listed = {l.split()[0] for l in open(part_a) if l.strip() and not l.startswith('#')}
        extra = sorted(nodes - listed)
        print('array-index nodes NOT in %s: %d' % (os.path.basename(part_a), len(extra)))
        for n in extra:
            print('   UNLISTED', n, sorted(callers[n])[:4])
    if show:
        for n in sorted(nodes):
            print('   BREAK', n, sorted(callers[n])[:4])
        for n in sorted(seam):
            print('   SEAM ', n)
        for n in sorted(packed_on_ragged):
            print('   PACKED-ON-RAGGED', n)


def compare(prefix_a, prefix_b, files=None):
    '''Values, node by node: the multiset of hashes per site. Nodes present on one side only are listed apart.'''
    a, b = _load(prefix_a), _load(prefix_b)
    keep = (lambda n: True) if not files else (lambda n: n.split('::')[0] in files)
    only_a = sorted(n for n in a if n not in b and keep(n))
    only_b = sorted(n for n in b if n not in a and keep(n))
    differ = []
    for n in sorted(set(a) & set(b)):
        if not keep(n):
            continue
        va, vb = a[n]['values'], b[n]['values']
        if va != vb:
            sites = sorted(s for s in set(va) | set(vb) if va.get(s) != vb.get(s))
            detail = ['%s: %d vs %d calls, %d hashes differ'
                      % (s, len(va.get(s, [])), len(vb.get(s, [])),
                         sum(((collections.Counter(va.get(s, [])) - collections.Counter(vb.get(s, [])))
                          + (collections.Counter(vb.get(s, [])) - collections.Counter(va.get(s, [])))).values()))
                      for s in sites]
            differ.append((n, detail))
    n_common = len([n for n in set(a) & set(b) if keep(n)])
    print('nodes: %d common, %d only in A, %d only in B; values differ in %d' % (n_common, len(only_a), len(only_b),
                                                                               len(differ)))
    for n in only_a:
        print('   ONLY-A', n)
    for n in only_b:
        print('   ONLY-B', n)
    for n, detail in differ:
        print('   DIFFER', n)
        for d in detail:
            print('          ', d)
    print('RESULT:', 'PASS' if not (differ or only_a or only_b) else 'REVIEW')


if __name__ == '__main__':
    if len(sys.argv) >= 3 and sys.argv[1] == 'summarize':
        pa = sys.argv[sys.argv.index('--part-a') + 1] if '--part-a' in sys.argv else None
        summarize(sys.argv[2], '--nodes' in sys.argv, pa)
    elif len(sys.argv) >= 4 and sys.argv[1] == 'compare':
        fl = sys.argv[sys.argv.index('--files') + 1].split(',') if '--files' in sys.argv else None
        compare(sys.argv[2], sys.argv[3], fl)
    else:
        print(__doc__)
