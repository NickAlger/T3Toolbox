"""K3 reviewer: a pytest plugin recording, per test node, the FORM of every entries index (and every probe/apply sample)
that reaches the library's chokepoints, and on which layer. The dynamic twin of k3_scan.py's section A, whose
'unknown' and 'kind-variable' rows it resolves.

    K3_WITNESS=<out.jsonl> PYTHONPATH=<tree>:<this dir> python -B -m pytest <files> -p k3_witness -q -p no:cacheprovider
    python3 k3_witness.py summarize <out.jsonl> [--nodes]

Chokepoints wrapped (module attributes, so every caller through the module is seen):
  frontend   tucker_tensor_train._as_index          (what a user handed x.entries & co., BEFORE conversion; the
                                                     caller's module says ragged or uniform frontend)
  checkers   jets.check_sample (kind, sample), jets.check_data
  engine     sampling_variables.sampling_variables / computed_names (kind, the sample, the frame's layer)
  reference  sampling_definitions._setting (kind, sample), entries.dense_entries, jets.index_to_one_hot
  batch      fitting.LeastSquaresBatch.__init__ (kind, sample form)
  ambient    entries.t3_entries_ambient_transpose
Each record: node, site, kind, form ('array' | 'tuple' | 'list' | other type name), layer ('ragged' | 'uniform' |
'-'), and for an index its member types. Read with `summarize`: the nodes whose ragged-layer entries index is an
array (they break in K3 unless converted), those handing a tuple to the uniform layer (the seam K3 to K5), and the
probe/apply samples in array form reaching a ragged frame.
"""
import collections
import functools
import inspect
import json
import os
import sys

_OUT = os.environ.get('K3_WITNESS')
_records = []
_node = [None]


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
        return sorted({type(m).__name__ for m in v})
    return []


def _layer_of_frame(frame):
    try:
        from t3toolbox.backend.common import is_ndarray
        return 'uniform' if is_ndarray(frame[0]) else 'ragged'
    except Exception:
        return '?'


def _rec(site, kind, value, layer='-'):
    _records.append(dict(node=_node[0], site=site, kind=kind, form=_form(value), layer=layer,
                         members=_members(value)))


def _wrap(module, name, hook):
    original = getattr(module, name)
    if getattr(original, '_k3_wrapped', False):
        return

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        try:
            hook(*args, **kwargs)
        except Exception:
            pass
        return original(*args, **kwargs)
    wrapper._k3_wrapped = True
    setattr(module, name, wrapper)


def _install():
    import t3toolbox.tucker_tensor_train as ttt
    import t3toolbox.backend.jets as jets
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.sampling_definitions as sdef
    import t3toolbox.backend.entries as bentries
    import t3toolbox.backend.fitting as bfit

    def as_index(index, *a, **k):
        caller = inspect.stack()[2].filename
        layer = 'uniform' if 'uniform' in os.path.basename(caller) else 'ragged'
        _rec('frontend', 'entries', index, layer)
    _wrap(ttt, '_as_index', as_index)

    def check_sample(kind, order, sample, shape, *a, **k):
        _rec('check_sample', kind, sample)
    if hasattr(jets, 'check_sample'):
        _wrap(jets, 'check_sample', check_sample)

    def engine(kind, frame, sample, *a, **k):
        _rec('engine', kind, sample, _layer_of_frame(frame))
    _wrap(sv, 'sampling_variables', engine)
    if hasattr(sv, 'computed_names'):
        _wrap(sv, 'computed_names', engine)

    def setting(kind, frame, sample, *a, **k):
        _rec('reference', kind, sample, 'ragged')
    _wrap(sdef, '_setting', setting)

    def dense(T, index, *a, **k):
        _rec('dense_entries', 'entries', index)
    _wrap(bentries, 'dense_entries', dense)

    def one_hot(index, *a, **k):
        _rec('index_to_one_hot', 'entries', index)
    _wrap(jets, 'index_to_one_hot', one_hot)

    def ambient(index, *a, **k):
        _rec('ambient', 'entries', index)
    _wrap(bentries, 't3_entries_ambient_transpose', ambient)

    init = bfit.LeastSquaresBatch.__init__
    if not getattr(init, '_k3_wrapped', False):
        @functools.wraps(init)
        def batch_init(self, kind, order, sample, *a, **k):
            try:
                _rec('batch', kind, sample)
            except Exception:
                pass
            return init(self, kind, order, sample, *a, **k)
        batch_init._k3_wrapped = True
        bfit.LeastSquaresBatch.__init__ = batch_init


def pytest_configure(config):
    if _OUT:
        _install()


def pytest_runtest_setup(item):
    _node[0] = item.nodeid


def pytest_runtest_teardown(item):
    _node[0] = None


def pytest_unconfigure(config):
    if _OUT and _records:
        worker = os.environ.get('PYTEST_XDIST_WORKER', 'main')
        with open('%s.%s' % (_OUT, worker), 'w') as f:
            for r in _records:
                f.write(json.dumps(r) + '\n')


# ------------------------------------------------------------------------------------------------------ summarize
def _load(prefix):
    import glob
    rows = []
    for path in sorted(glob.glob(prefix + '*')):
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def summarize(prefix, show_nodes=False):
    rows = _load(prefix)
    entries = [r for r in rows if r['kind'] in ('entries', 'entries_derivatives')]
    print('records: %d (entries %d)' % (len(rows), len(entries)))
    print('entries by (site, form, layer):')
    for key, n in sorted(collections.Counter((r['site'], r['form'], r['layer']) for r in entries).items()):
        print('   %6d  %s' % (n, key))
    breaks = collections.defaultdict(set)
    for r in entries:
        if r['form'] == 'array' and (r['layer'] == 'ragged' or r['site'] in (
                'reference', 'dense_entries', 'index_to_one_hot', 'ambient', 'check_sample', 'batch')):
            breaks[r['site']].add(r['node'])
    nodes = set().union(*breaks.values()) if breaks else set()
    print('nodes handing the RAGGED layer an array index (break in K3 unless converted): %d' % len(nodes))
    for site, ns in sorted(breaks.items()):
        print('   %-18s %d' % (site, len(ns)))
    files = collections.Counter(n.split('::')[0] for n in nodes if n)
    for f, n in sorted(files.items()):
        print('      %4d  %s' % (n, f))
    seam = {r['node'] for r in entries if r['layer'] == 'uniform' and r['form'] in ('tuple', 'list')}
    print('nodes handing the UNIFORM layer a sequence index (the K3..K5 seam): %d' % len(seam))
    members = collections.Counter(tuple(r['members']) for r in entries if r['form'] in ('tuple', 'list'))
    print('member types of sequence indices:', dict(members))
    packed_on_ragged = {r['node'] for r in rows if r['kind'] in ('probe', 'apply') and r['form'] == 'array'
                        and r['layer'] == 'ragged'}
    print('nodes handing a ragged frame a packed probe/apply sample: %d' % len(packed_on_ragged))
    if show_nodes:
        for n in sorted(nodes):
            print('   BREAK', n)
        for n in sorted(seam):
            print('   SEAM ', n)
        for n in sorted(packed_on_ragged):
            print('   PACKED-ON-RAGGED', n)


if __name__ == '__main__':
    if len(sys.argv) >= 3 and sys.argv[1] == 'summarize':
        summarize(sys.argv[2], '--nodes' in sys.argv)
    else:
        print(__doc__)
