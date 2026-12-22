# K5 reviewer (Claude), 2026-12-03: who hands the uniform backend a ragged object (a pytest plugin).
#
#   K5W=<prefix> PYTHONPATH=<tree>:<this dir> python -B -m pytest -p k5_ragged_witness <tests...> [-n 2]
#   python3 k5_ragged_witness.py report <prefix>
#
# Wraps, at plugin load (before the tests import the library): the engine (sampling_variables.sampling_variables),
# every function of ut3_sampling.__all__ and utv_sampling.__all__, data_preparation.ut3_unscale_coordinates,
# LeastSquaresOracle.query, and the names K5 deletes (ut3_operations.pack_if_ragged, is_packed,
# uniform_fitting.pack_sample).  A record per call that K5 changes:
#   RAGGED  a uniform frame or point with a per-mode argument in the ragged form (a tuple or a list): the sample,
#           the entries index, a probe y or full weight, a held per-mode variable (z, r, Jp, w_tilde), c, the scales;
#           and a direction (V, H, D_dot, L_dot) or Vc given as a tuple of d arrays instead of a supercore;
#   CROSS   a uniform twin given a ragged object (or the reverse: not the twins' today, recorded anyway);
#   DELETED a call of a name K5 deletes.
# Each record carries the outermost wrapped function, the argument, and the first stack frame outside
# t3toolbox/backend (the test line, the frontend line, a doctest), and the test node id.
import json
import os
import sys
import traceback

PREFIX = os.environ.get('K5W')
_records = []
_node = ['<import>']
_depth = [0]


def _caller():
    for fr in reversed(traceback.extract_stack()[:-3]):
        f = fr.filename
        if '/t3toolbox/backend/' in f or f.endswith('k5_ragged_witness.py'):
            continue
        return '%s:%d' % (os.path.relpath(f) if not f.startswith('<') else f, fr.lineno)
    return '?'


def _ragged(v):
    return isinstance(v, (tuple, list))


def _uniform(frame):
    try:
        import t3toolbox.backend.sampling_variables as sv
        return sv.frame_form(frame)[0] == 'uniform'
    except Exception:                                            # noqa
        return None


def _note(kind, fn, arg):
    _records.append(dict(node=_node[0], kind=kind, fn=fn, arg=arg, caller=_caller(), outer=_depth[0] == 1))


def _engine_check(fn, kind, frame, sample, kw):
    if _uniform(frame) is not True:
        return
    if _ragged(sample):
        _note('RAGGED', fn, 'index' if kind == 'entries' else 'sample')
    for name in ('y', 'full_weight'):
        if kind == 'probe' and _ragged(kw.get(name)):
            _note('RAGGED', fn, name)
    for name in ('variations', 'core_directions'):
        v = kw.get(name)
        if v is not None and len(v) >= 2 and any(_ragged(m) for m in v[:2]):
            _note('RAGGED', fn, name + ' (tuple of d arrays, not a supercore)')
    if _ragged(kw.get('Vc')):
        _note('RAGGED', fn, 'Vc')
    held = kw.get('held')
    if held is not None:
        for name in held.keys():
            if name in ('z', 'r', 'Jp', 'w_tilde') and kind == 'probe' and _ragged(held[name]):
                _note('RAGGED', fn, 'held ' + name)
            elif name not in ('g', 'JtJp', 'Kp', 'f', 'r_block_sumsq', 'Jp_norm_sq') and _ragged(held[name]) \
                    and not (kind != 'probe' and name in ('z', 'r', 'Jp', 'w_tilde')):
                _note('RAGGED', fn, 'held ' + name)


def _wrap(module, name, check):
    f = getattr(module, name)
    if getattr(f, '_k5w', False):
        return

    def w(*a, **k):
        _depth[0] += 1
        try:
            try:
                check(name, a, k)
            except Exception:                                    # noqa: the witness never breaks a test
                pass
            return f(*a, **k)
        finally:
            _depth[0] -= 1
    w._k5w = True
    w.__wrapped__ = f
    w.__name__, w.__doc__, w.__qualname__ = f.__name__, f.__doc__, getattr(f, '__qualname__', f.__name__)
    w.__module__ = f.__module__
    setattr(module, name, w)


def _install():
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.ut3_sampling as ut3s
    import t3toolbox.backend.utv_sampling as utvs
    import t3toolbox.backend.data_preparation as prep
    import t3toolbox.backend.ut3_operations as uo
    import t3toolbox.backend.uniform_fitting as uf
    import t3toolbox.backend.fitting as bfit

    def eng(name, a, k):
        names = ('kind', 'frame', 'sample', 'want')
        args = dict(zip(names, a))
        args.update(k)
        _engine_check('sampling_variables', args.get('kind'), args.get('frame'), args.get('sample'), args)
    _wrap(sv, 'sampling_variables', eng)

    import inspect

    def twin(name, a, k):
        if not a:
            return
        u = _uniform(a[0])
        if u is False:
            _note('CROSS', name, 'a ragged object')
            return
        mod = ut3s if name.startswith('ut3_') else utvs
        bound = inspect.signature(getattr(mod, name).__wrapped__).bind_partial(*a, **k).arguments
        for kk in ('ww', 'index', 'c'):
            if _ragged(bound.get(kk)):
                _note('RAGGED', name, kk)
        for kk in ('core_directions', 'variations'):
            v = bound.get(kk)
            if v is not None and any(_ragged(m) for m in v[:2]):
                _note('RAGGED', name, kk + ' (tuple of d arrays)')
    for mod in (ut3s, utvs):
        for name in mod.__all__:
            _wrap(mod, name, twin)

    def unscale(name, a, k):
        sc = a[1] if len(a) > 1 else k.get('scales')
        if _ragged(sc):
            _note('RAGGED', name, 'scales')
    _wrap(prep, 'ut3_unscale_coordinates', unscale)

    def deleted(name, a, k):
        _note('DELETED', name, '-')
    for mod, name in ((uo, 'pack_if_ragged'), (uo, 'is_packed'), (uf, 'pack_sample')):
        if hasattr(mod, name):
            _wrap(mod, name, deleted)

    orig_query = bfit.LeastSquaresOracle.query
    if not getattr(orig_query, '_k5w', False):
        def query(self, frame, batch, *a, **k):
            _depth[0] += 1
            try:
                try:
                    if _uniform(frame) is True:
                        if _ragged(batch.sample):
                            _note('RAGGED', 'query', 'batch.sample')
                        if batch.kind == 'probe':
                            for n in ('y', 'full_weight'):
                                if _ragged(getattr(batch, n)):
                                    _note('RAGGED', 'query', 'batch.' + n)
                except Exception:                                # noqa
                    pass
                return orig_query(self, frame, batch, *a, **k)
            finally:
                _depth[0] -= 1
        query._k5w = True
        bfit.LeastSquaresOracle.query = query


try:
    _install()
except Exception as e:                                           # noqa
    sys.stderr.write('k5_ragged_witness: install failed: %r\n' % (e,))


def pytest_runtest_setup(item):
    _node[0] = item.nodeid


def pytest_runtest_teardown(item, nextitem):
    '''Flush per test, so that a run cut short keeps what it saw.'''
    if PREFIX and _records:
        wid = os.environ.get('PYTEST_XDIST_WORKER', 'main')
        with open('%s.%s.jsonl' % (PREFIX, wid), 'a') as fh:
            for r in _records:
                fh.write(json.dumps(r) + '\n')
        del _records[:]


def pytest_sessionfinish(session, exitstatus):
    if not PREFIX:
        return
    wid = os.environ.get('PYTEST_XDIST_WORKER', 'main')
    with open('%s.%s.jsonl' % (PREFIX, wid), 'a') as fh:
        for r in _records:
            fh.write(json.dumps(r) + '\n')


def report(prefix):
    import glob
    recs = []
    for p in sorted(glob.glob(prefix + '.*.jsonl')):
        recs += [json.loads(line) for line in open(p)]
    by = {}
    for r in recs:
        key = (r['kind'], r['fn'] if r['outer'] else '(inner) ' + r['fn'], r['arg'],
               r['caller'].rsplit(':', 1)[0])
        by.setdefault(key, set()).add(r['node'].split('::')[0])
    print('%d records' % len(recs))
    for key in sorted(by):
        print('  %-8s %-40s %-34s %-50s files=%d' % (key + (len(by[key]),)))


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[1] == 'report':
    report(sys.argv[2])
