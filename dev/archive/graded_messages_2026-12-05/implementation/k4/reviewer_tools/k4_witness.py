"""K4 reviewer: a pytest plugin (and a doctest runner) that records, per test node or per docstring, what crosses the
uniform frontend today: the automatic conversions K4 and K5 remove, the forms handed to the uniform frontend's
sampling methods, and which tier's batch reaches which tier's entry.

    K4W=<prefix> PYTHONPATH=<tree>:<this dir> python -B -m pytest <files> -p k4_witness [-n 2]
    PYTHONPATH=<tree>:<this dir> python -B k4_witness.py doctest <prefix> <module or page> ...
    python3 k4_witness.py summarize <prefix> [--nodes]

Records (site, detail, entry), where `entry` is the library function the test (or doctest) called, read off the
stack: the outermost t3toolbox frame below the first frame of a test, an example or a doctest. Its module decides the
tier: FRONT (t3toolbox/<frontend>.py) or BACK (t3toolbox/backend/...).

Sites:
  auto-pack     ut3_operations.pack_if_ragged given a sequence (an automatic conversion of a per-mode object)
  auto-unpack   unpack_vectors called by ut3_sampling / utv_sampling (the mirror's way out)
  as_index      t3._as_index (the uniform frontend's index conversion)
  check_sample  uniform_tucker_tensor_train._check_sample (form of the sample)
  method        a uniform frontend sampling method, with the form of its sample and of c
  engine-u      the engine on a uniform frame, with the forms of sample, y and full_weight
  prepare       fitting.prepare_batch: the point's layer, the batch's sample form, the batch's tier
  front-batch   a batch reaching local_model / prepare_batch (frontend entries), with its tier
  back-batch    a batch reaching LeastSquaresOracle.query / pack_batch / bopt.* directly from a test, with its tier
The batch's tier is read where it is made: the source line of the nearest test/example/doctest frame, and how that
file imports the name (`t3toolbox.fitting` / `t3toolbox` -> front, `t3toolbox.backend.fitting` -> back); a batch made
inside the library (take, pack_batch, the translation, dataclasses.replace) is `lib:<function>`.
"""
import ast
import collections
import functools
import json
import linecache
import os
import re
import sys

_PREFIX = os.environ.get('K4W')
_node = [None]
_forms = collections.Counter()
_errors = collections.Counter()
_TESTS = (os.sep + 'tests' + os.sep, os.sep + 'examples' + os.sep)
_FRONT = ('uniform_tucker_tensor_train.py', 'uniform_manifold.py', 'fitting.py', 'optimizers.py',
          'tucker_tensor_train.py', 'manifold.py', 'shared_geometry.py', '__init__.py')
_import_cache = {}
_wrapped = {}


def _is_user(code_file):
    return (any(t in code_file for t in _TESTS) and 'k4_witness' not in code_file) or code_file.startswith('<doctest')


def _is_lib(code_file):
    return (os.sep + 't3toolbox' + os.sep) in code_file


def _entry():
    '''(tier, module:function) of the library function the user code called, and the user frame.'''
    f = sys._getframe(2)
    last_lib = None
    while f is not None:
        fn = f.f_code.co_filename
        if _is_user(fn):
            break
        if _is_lib(fn):
            last_lib = f
        f = f.f_back
    if last_lib is None:
        return 'none', '-', f
    fn = last_lib.f_code.co_filename
    back = (os.sep + 'backend' + os.sep) in fn
    tier = 'BACK' if back else ('FRONT' if os.path.basename(fn) in _FRONT else 'BACK')
    return tier, '%s:%s' % (os.path.basename(fn)[:-3], last_lib.f_code.co_name), f


def _form(v):
    if v is None:
        return 'None'
    if isinstance(v, (tuple, list)):
        return 'ragged'
    if hasattr(v, 'shape') and hasattr(v, 'dtype'):
        return 'packed'
    return type(v).__name__


def _rec(site, detail):
    try:
        tier, entry, _ = _entry()
    except Exception as e:
        tier, entry = 'err', type(e).__name__
    _forms[(site, detail, tier, entry)] += 1


def _tiers_of(path):
    if path in _import_cache:
        return _import_cache[path]
    names, mods = {}, {}
    try:
        if path.startswith('<doctest'):
            raise OSError
        tree = ast.parse(open(path).read())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for a in node.names:
                    if a.name == 'LeastSquaresBatch':
                        names[a.asname or a.name] = 'back' if node.module.endswith('backend.fitting') else 'front'
                    if node.module in ('t3toolbox', 't3toolbox.backend'):
                        mods[a.asname or a.name] = node.module + '.' + a.name
            elif isinstance(node, ast.Import):
                for a in node.names:
                    mods[a.asname or a.name] = a.name
    except Exception:
        pass
    _import_cache[path] = (names, mods)
    return names, mods


def _batch_tier():
    '''Where the batch being constructed was made: the user line's spelling, or the library function. (Frame 2:
    _batch_tier <- batch_init <- the constructor's caller; R0's first run read frame 3 and missed the test's frame.)'''
    f = sys._getframe(2)
    first_lib = None
    while f is not None:
        fn = f.f_code.co_filename
        if _is_user(fn):
            break
        if first_lib is None and (_is_lib(fn) or fn.endswith('dataclasses.py')):
            first_lib = f
        f = f.f_back
    if first_lib is not None and _is_lib(first_lib.f_code.co_filename):
        return 'lib:' + first_lib.f_code.co_name
    if f is None:
        return 'unknown'
    if first_lib is not None:                      # dataclasses.replace from user code: a derived batch
        return 'derived'
    fn = f.f_code.co_filename
    line = linecache.getline(fn, f.f_lineno) if not fn.startswith('<doctest') else ''
    m = re.search(r'([\w.]*)LeastSquaresBatch\s*\(', line)
    if fn.startswith('<doctest'):
        g = f.f_globals
        return 'front?' if 'LeastSquaresBatch' in g and getattr(g.get('LeastSquaresBatch'), '__module__', '') \
            == 't3toolbox.fitting' else 'doctest'
    if not m:
        return 'unseen-line'
    owner = m.group(1).rstrip('.')
    names, mods = _tiers_of(fn)
    if not owner:
        return names.get('LeastSquaresBatch', 'bare?')
    mod = mods.get(owner.split('.')[0], owner)
    if owner.count('.'):
        mod = owner
    return 'back' if 'backend' in mod else ('front' if 't3toolbox' in mod or owner in ('fitting', 't3') else
                                            '?' + owner)


def _make(original, before):
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        try:
            before(*args, **kwargs)
        except Exception as e:
            _errors['%s: %s' % (original.__name__, type(e).__name__)] += 1
        return original(*args, **kwargs)
    wrapper._k4_wrapped = True
    return wrapper


def _wrap(owner, name, before):
    original = getattr(owner, name, None)
    if original is None or getattr(original, '_k4_wrapped', False):
        return
    if isinstance(owner, type) and isinstance(owner.__dict__.get(name), staticmethod):
        setattr(owner, name, staticmethod(_make(original, before)))
        return
    w = _make(original, before)
    _wrapped[id(original)] = (original, w)
    setattr(owner, name, w)


def _rebind():
    for mname, module in list(sys.modules.items()):
        if module is None or not mname.startswith('t3toolbox'):
            continue
        for attr, value in list(vars(module).items()):
            e = _wrapped.get(id(value))
            if e is not None and e[0] is value:
                setattr(module, attr, e[1])


def install():
    import t3toolbox                                                     # noqa
    import t3toolbox.fitting as fit
    import t3toolbox.optimizers                                          # noqa
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.uniform_manifold as ut3m
    import t3toolbox.backend.ut3_operations as ut3o
    import t3toolbox.backend.packing as packing
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.uniform_fitting as ufit
    import t3toolbox.backend.fitting as bfit
    import t3toolbox.backend.optimizers as bopt

    _wrap(ut3o, 'pack_if_ragged', lambda vectors, *a, **k: _rec('auto-pack', _form(vectors))
          if isinstance(vectors, (tuple, list)) else None)

    def unpack(packed, sizes, *a, **k):
        caller = os.path.basename(sys._getframe(2).f_code.co_filename)
        if caller in ('ut3_sampling.py', 'utv_sampling.py'):
            _rec('auto-unpack', caller)
    _wrap(packing, 'unpack_vectors', unpack)
    _wrap(ut3o, 'unpack_vectors', unpack)
    _wrap(t3, '_as_index', lambda index, *a, **k: _rec('as_index', _form(index)))
    if hasattr(ut3, '_check_sample'):
        _wrap(ut3, '_check_sample', lambda kind, order, sample, *a, **k: _rec('check_sample', '%s %s'
                                                                              % (kind, _form(sample))))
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
            def before(*a, _name='%s.%s' % (cls.__name__, name), **k):
                args = list(a[1:])                  # self, or the frame of a static transpose
                sample = args[0] if args else k.get('ww', k.get('index', k.get('scales')))
                has_c = 'transpose' in _name or 'hessian' in _name
                c = (args[1] if len(args) > 1 else k.get('c')) if has_c else None
                _rec('method', '%s sample=%s c=%s' % (_name, _form(sample), _form(c) if has_c else '-'))
            _wrap(cls, name, before)

    def engine(kind, frame, sample, *a, y=None, full_weight=None, held=None, **k):
        if sv.frame_form(frame)[0] != 'uniform':
            return
        hd = ''
        if held is not None:
            hd = ' held=' + ','.join('%s:%s' % (n, _form(held[n])) for n in held.keys())
        _rec('engine-u', '%s sample=%s y=%s full=%s%s' % (kind, _form(sample), _form(y), _form(full_weight), hd))
    _wrap(sv, 'sampling_variables', engine)

    def tier(batch):
        return getattr(batch, '_k4_tier', type(batch).__name__ if batch is not None else 'None')

    def prepare(batch, x, *a, **k):
        _rec('prepare', '%s sample=%s tier=%s' % (type(x).__name__, _form(getattr(batch, 'sample', None)),
                                                 tier(batch)))
    _wrap(fit, 'prepare_batch', prepare)
    _wrap(fit, 'local_model', lambda geometry, oracle, batch, x, *a, **k: _rec(
        'front-batch', 'local_model tier=%s x=%s' % (tier(batch), type(x).__name__)))

    def direct(name):
        def before(*a, **k):
            _, _, user = _entry()
            caller = sys._getframe(2).f_code.co_filename
            if not _is_user(caller):
                return
            batch = next((v for v in list(a) + list(k.values()) if isinstance(v, bfit.LeastSquaresBatch)), None)
            if batch is not None:
                _rec('back-batch', '%s tier=%s form=%s' % (name, tier(batch), _form(batch.sample)))
        return before
    _wrap(bfit.LeastSquaresOracle, 'query', direct('query'))
    _wrap(ufit, 'pack_batch', direct('pack_batch'))
    for name in ('newton_cg', 'gradient_descent', 'mc_sgd', 'adam', 'local_model', 'flat_draw'):
        _wrap(bopt, name, direct('bopt.' + name))

    cls = bfit.LeastSquaresBatch
    if not getattr(cls.__init__, '_k4_wrapped', False):
        init = cls.__init__

        def batch_init(self, *a, **k):
            out = init(self, *a, **k)
            try:
                object.__setattr__(self, '_k4_tier', _batch_tier())
            except Exception as e:
                _errors['tier: %s' % type(e).__name__] += 1
            return out
        batch_init = functools.wraps(init)(batch_init)
        batch_init._k4_wrapped = True
        cls.__init__ = batch_init
    _rebind()


def _path():
    return '%s.%s' % (_PREFIX, os.environ.get('PYTEST_XDIST_WORKER', 'main'))


def _flush(node):
    rec = dict(node=node, forms=[list(k) + [n] for k, n in sorted(_forms.items())], errors=dict(_errors))
    _forms.clear()
    _errors.clear()
    with open(_path(), 'a') as f:
        f.write(json.dumps(rec, default=str) + '\n')


def pytest_configure(config):
    if _PREFIX:
        if os.path.exists(_path()):
            os.remove(_path())
        install()


def pytest_runtest_setup(item):
    if _PREFIX:
        _rebind()
        _forms.clear()


def pytest_runtest_teardown(item):
    if _PREFIX:
        _flush(item.nodeid)


def run_doctests(prefix, targets):
    '''Each module's docstrings, or each page, under the wrappers; a node per docstring (module) or per page.'''
    import doctest
    import importlib
    global _PREFIX
    _PREFIX = prefix
    if os.path.exists(_path()):
        os.remove(_path())
    flags = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
    finder = doctest.DocTestFinder()
    found = []                                  # found BEFORE the wrappers: the finder skips a wrapped function
    for target in targets:                      #   (its __globals__ are not its module's)
        if target.endswith(('.md', '.rst')):
            found.append(('PAGE', target, None))
            continue
        mod = importlib.import_module(target)
        found += [('DOCTEST', test.name, test) for test in finder.find(mod) if test.examples]
    install()
    runner = doctest.DocTestRunner(optionflags=flags, verbose=False)
    for kind, name, test in found:
        _rebind()
        if kind == 'PAGE':
            r = doctest.testfile(os.path.abspath(name), module_relative=False, optionflags=flags, verbose=False,
                                 report=False)
        else:
            r = runner.run(test, out=lambda s: None)
        _flush('%s %s failed=%d' % (kind, name, r.failed))


def _load(prefix):
    import glob
    rows = {}
    for path in sorted(glob.glob(prefix + '.gw*') + glob.glob(prefix + '.main')):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                rows.setdefault(r['node'], r)
                if rows[r['node']] is not r:
                    rows[r['node']]['forms'] += r['forms']
    return rows


def summarize(prefix, show=False):
    rows = _load(prefix)
    errs = collections.Counter()
    by = collections.Counter()
    classes = collections.defaultdict(set)
    for node, r in rows.items():
        errs.update(r['errors'])
        for site, detail, tier, entry, n in r['forms']:
            by[(site, detail, tier, entry)] += n
            if site == 'auto-pack':
                classes['auto-pack via FRONT (K4)' if tier == 'FRONT' else 'auto-pack via BACK (K5)'].add(node)
            if site == 'auto-unpack':
                classes['auto-unpack via %s' % tier].add(node)
            if site == 'method' and ('sample=ragged' in detail or 'c=ragged' in detail):
                classes['uniform method given a sequence'].add(node)
            if site == 'method' and ('sample=packed' in detail or 'c=packed' in detail):
                classes['uniform method given a bare array'].add(node)
            if site == 'prepare' and detail.startswith('UniformTuckerTensorTrain') and 'sample=ragged' in detail:
                classes['prepare_batch packs a ragged batch for a uniform point'].add(node)
            if site == 'prepare' and detail.startswith('UniformTuckerTensorTrain') and 'sample=packed' in detail:
                classes['prepare_batch given a packed batch for a uniform point (unchecked today)'].add(node)
            if site in ('prepare', 'front-batch') and 'tier=back' in detail:
                classes['a backend-name batch reaches a frontend entry'].add(node)
            if site == 'back-batch' and 'tier=front' in detail:
                classes['a frontend-name batch reaches a backend entry (from the test)'].add(node)
            if site == 'engine-u' and ('y=ragged' in detail or 'full=ragged' in detail or 'sample=ragged' in detail
                                       or ':ragged' in detail):
                classes['engine-u given a sequence (via %s)' % tier].add(node)
    print('records: %d nodes; hook errors: %s' % (len(rows), dict(errs) or 0))
    for k, ns in sorted(classes.items()):
        files = collections.Counter(n.split('::')[0] for n in ns)
        print('%-70s %5d nodes in %d files' % (k, len(ns), len(files)))
        if show:
            for n in sorted(ns):
                print('      ' + n)
        else:
            print('      ' + ', '.join('%s(%d)' % (os.path.basename(f), c) for f, c in sorted(files.items())))
    print('by (site, detail, tier, entry):')
    for k, n in sorted(by.items()):
        print('   %7d  %s' % (n, k))


if __name__ == '__main__':
    if sys.argv[1:2] == ['summarize']:
        summarize(sys.argv[2], '--nodes' in sys.argv)
    elif sys.argv[1:2] == ['doctest']:
        run_doctests(sys.argv[2], sys.argv[3:])
    else:
        print(__doc__)
