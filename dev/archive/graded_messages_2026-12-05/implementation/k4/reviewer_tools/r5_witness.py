"""K4, fifth reviewer: part R's witness. `r4_witness.py` (the values at the uniform layer's chokepoints, normalized to
the real modes; the forms; the RNGs seeded by node id) with three additions for part R:
  1. more raise sites: the refusals part R adds (`_require_index_array`, `_require_no_edge`, the translation's
     `_old_sample_ragged`) are recorded as `raised` forms beside r4's (the engine, `prepare_batch`, `_require_packed`,
     the unscale function), so the M3 rule (a test's expected exception answered by another check) is read node by node;
  2. `compare A B --map MAP` maps renamed nodes (R-D9) before comparing, and prints, besides r4's values verdict, the
     nodes whose RAISED set changed (type, function and first words), each to be read;
  3. `forms B` lists, on part R's run, every node whose TEST code hands the uniform frontend a form part R refuses
     and the refusal that answered it (expected: only refusal tests).
    R4W=<prefix> PYTHONPATH=<tree>:<this dir> python -B -m pytest <files> -p r5_witness [-n 2]
    python3 r5_witness.py compare <prefixA> <prefixB> [--map MAP] [--files f1,f2]
    python3 r5_witness.py raised <prefixA> <prefixB> [--map MAP]
    python3 r5_witness.py refused <prefixB>
MAP: lines `old node id | new node id` (# comments). Validated on part T's tree against reviewer 4's R1 records
(see REVIEWER5_PLAN.md). The value sites, the normalization and the seeding are r4's, unchanged.
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r4_witness as _w  # noqa: E402

_w._RAISES.update({'_require_index_array': 1, '_require_no_edge': 1, '_old_sample_ragged': 1})
_r4_install = _w._install


def _install():
    _r4_install()
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.optimizers as topt
    for owner, name in ((ut3, '_require_index_array'), (ut3, '_require_no_edge'), (topt, '_old_sample_ragged')):
        if hasattr(owner, name):
            _w._wrap(owner, name, lambda b: None)
    _w._rebind_aliases()


_w._install = _install


def pytest_configure(config):
    _w.pytest_configure(config)


def pytest_runtest_setup(item):
    _w.pytest_runtest_setup(item)


def pytest_runtest_teardown(item):
    _w.pytest_runtest_teardown(item)


# ------------------------------------------------------------------ reading
def _mapping(path):
    m = {}
    if path:
        for line in open(path):
            if line.strip() and not line.lstrip().startswith('#'):
                old, new = [s.strip() for s in line.split('|')[:2]]
                m[old] = new
    return m


def _mapped_load(prefix, mapping):
    rows = _w._load(prefix)
    return {mapping.get(n, n): r for n, r in rows.items()}


def _raised(rec):
    return sorted(tuple(f[1:4]) for f in rec['forms'] if f[0] == 'raised')


def compare(a_prefix, b_prefix, mapping, files=None):
    import tempfile
    a = _mapped_load(a_prefix, mapping)
    with tempfile.TemporaryDirectory() as d:                 # r4's compare on the mapped records
        p = os.path.join(d, 'A')
        with open(p + '.main', 'w') as f:
            for r in a.values():
                r = dict(r, node=mapping.get(r['node'], r['node']))
                f.write(json.dumps(r) + '\n')
        _w.compare(p, b_prefix, files)
    raised(a_prefix, b_prefix, mapping)


def raised(a_prefix, b_prefix, mapping):
    a, b = _mapped_load(a_prefix, mapping), _w._load(b_prefix)
    changed = [n for n in sorted(set(a) & set(b)) if _raised(a[n]) != _raised(b[n])]
    print('RAISED sets changed on %d common nodes' % len(changed))
    for n in changed:
        ra, rb = collections.Counter(_raised(a[n])), collections.Counter(_raised(b[n]))
        print('   ', n)
        for k in sorted(set(ra) | set(rb)):
            if ra[k] != rb[k]:
                print('        %3d -> %3d  %s %s %s' % (ra[k], rb[k], k[0], k[1], k[2]))


def refused(b_prefix):
    '''Nodes whose test code hands the uniform frontend a refused form, with what answered it.'''
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _w.forms(b_prefix)
    print(buf.getvalue().rstrip())
    rows = _w._load(b_prefix)
    hit = [l.split()[-1] for l in buf.getvalue().splitlines() if l.strip().startswith(('LISTED', 'UNLISTED'))]
    for n in hit:
        if n in rows:
            print('   %s raised: %s' % (n, sorted(set('%s %s' % (k[0], k[1]) for k in _raised(rows[n])))))


if __name__ == '__main__':
    args = sys.argv[1:]
    mp = _mapping(args[args.index('--map') + 1]) if '--map' in args else {}
    fl = args[args.index('--files') + 1].split(',') if '--files' in args else None
    if args and args[0] == 'compare':
        compare(args[1], args[2], mp, fl)
    elif args and args[0] == 'raised':
        raised(args[1], args[2], mp)
    elif args and args[0] == 'refused':
        refused(args[1])
    else:
        print(__doc__)
