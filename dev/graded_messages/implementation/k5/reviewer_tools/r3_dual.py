"""K5, third reviewer (Claude), 2026-12-03: the DUAL-ENGINE witness for part S. Every call the suite makes to the
engine (`sampling_variables.sampling_variables`) and to `data_preparation.ut3_unscale_coordinates` on the tree under
review is made again, with the same arguments, on a frozen copy of the tree before part S (part T's library, renamed
`t3toolbox_T`), and the two results are classed output by output, by the name wanted. So the suite's own inputs
(clean, finite junk, hostile junk, float32, every kind and call) become a differential oracle for part S, and a
signed zero or a 1e-16 is told from a real difference (which the hash witnesses cannot do).

Make the frozen copy once (`r3_mkT.sh`), then:
    R3D=<prefix> R3D_T=<dir holding t3toolbox_T> PYTHONPATH=<tree>:<this dir> python -B -m pytest ... -p r3_dual
    python3 r3_dual.py report <prefix> [-v]
R3D_JAX=1 also replays eager jax calls (default: numpy only; a call with any traced leaf is never replayed, so no
equation is added to a trace and the program-size gate is untouched). The replay runs under
`warnings.catch_warnings()` + `np.errstate(all='ignore')`, so the tree before's warnings (0 * inf) reach no test.

Classes of an output (worst leaf wins): BIT (bytes equal); SZ (values equal, the bytes differ only where both are
zero); RND (finite, equal to rtol 1e-13 of the array's max |value|); ZEROED (every differing slot is exactly 0 on the
tree under review: junk the tree before let through, padding); NFFIX (non-finite before, finite now); DTYPE; SHAPE;
DIFF. Calls: S-RAISE-ONLY (a refusal added), T-RAISE-ONLY (a refusal removed), RAISE-DIFF (type or words changed),
RAISE-SAME. Each class key carries the layout (u/r), the kind, the call's junk flag (nf: a non-finite input leaf).
"""
import collections
import functools
import json
import os
import sys

_PREFIX = os.environ.get('R3D')
_TDIR = os.environ.get('R3D_T')
_JAX = os.environ.get('R3D_JAX', '0') == '1'
_counts = collections.Counter()
_details = []
_errors = collections.Counter()
_T = {}


def _is_tracer(x):
    return 'Tracer' in type(x).__name__


def _is_jax(x):
    return type(x).__module__.startswith(('jax', 'jaxlib'))


def _leaves(v, out):
    if v is None or isinstance(v, (str, bytes, bool, int, float, complex)):
        if isinstance(v, (float, int)) and not isinstance(v, bool):
            out.append(v)
        return out
    if isinstance(v, (tuple, list)):
        for m in v:
            _leaves(m, out)
        return out
    if isinstance(v, dict):
        for k in sorted(v, key=str):
            _leaves(v[k], out)
        return out
    if hasattr(v, 'keys') and hasattr(v, '__getitem__') and not hasattr(v, 'shape'):     # HeldVariables
        try:
            for k in sorted(v.keys()):
                _leaves(v[k], out)
            return out
        except Exception:
            pass
    arr = getattr(v, 'array', None)                     # a PackedVectors
    if arr is not None and not hasattr(v, 'shape'):
        out.append(arr)
        return out
    out.append(v)
    return out


def _to_T(v):
    '''An argument for the tree before: a HeldVariables rebuilt as its class; everything else as it is.'''
    if type(v).__name__ == 'HeldVariables':
        return _T['HV'](**{k: v[k] for k in v.keys()})
    return v


def _arrays(v):
    import numpy as np
    out = []
    for leaf in _leaves(v, []):
        try:
            out.append(np.asarray(leaf))
        except Exception:
            out.append(None)
    return out


def _class_leaf(a, b):
    import numpy as np
    if a is None or b is None:
        return 'OPAQUE', 0.0
    if a.shape != b.shape:
        return 'SHAPE', 0.0
    if a.dtype != b.dtype:
        return 'DTYPE', 0.0
    if a.tobytes() == b.tobytes():
        return 'BIT', 0.0
    if a.dtype.kind not in 'fc':
        return 'DIFF', 1.0
    fa, fb = np.isfinite(a), np.isfinite(b)
    if np.array_equal(a, b, equal_nan=True):
        differ = a.view(np.uint8).reshape(a.shape + (-1,)) != b.view(np.uint8).reshape(b.shape + (-1,))
        at = differ.any(axis=-1)
        return ('SZ' if np.all((a[at] == 0) & (b[at] == 0)) else 'DIFF'), 0.0
    neq = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    if np.all(b[neq] == 0) and not np.any((a[neq] == 0)):
        return 'ZEROED', 0.0
    if not np.all(fa) and np.all(fb):
        both = fa & fb
        scale = float(np.max(np.abs(b))) if b.size else 0.0
        ok = np.allclose(a[both], b[both], rtol=0, atol=1e-13 * max(scale, 1e-300))
        return ('NFFIX' if ok else 'DIFF'), 0.0
    if np.all(fa) and np.all(fb):
        scale = float(np.max(np.abs(a))) if a.size else 0.0
        err = float(np.max(np.abs(a - b))) / max(scale, 1e-300)
        tol = 1e-13 if a.dtype in (np.float64, np.complex128) else 1e-5
        return ('RND' if err <= tol else 'DIFF'), err
    return 'DIFF', 1.0


_RANK = ['BIT', 'SZ', 'RND', 'ZEROED', 'NFFIX', 'DTYPE', 'SHAPE', 'OPAQUE', 'DIFF']


def _classify(out_T, out_S):
    la, lb = _arrays(out_T), _arrays(out_S)
    if len(la) != len(lb):
        return 'SHAPE', 0.0
    worst, err = 'BIT', 0.0
    for a, b in zip(la, lb):
        c, e = _class_leaf(a, b)
        if _RANK.index(c) > _RANK.index(worst):
            worst = c
        err = max(err, e)
    return worst, err


def _flag(leaves):
    import numpy as np
    for leaf in leaves:
        try:
            a = np.asarray(leaf)
            if a.dtype.kind in 'fc' and not np.all(np.isfinite(a)):
                return 'nf'
        except Exception:
            pass
    return 'f'


def _replayable(leaves):
    for leaf in leaves:
        if _is_tracer(leaf):
            return False
        if _is_jax(leaf) and not _JAX:
            return False
    return True


def _record(cls_key, detail=None):
    _counts[cls_key] += 1
    if detail is not None and len(_details) < 60:
        _details.append(detail)


def _make(site, original, before_fn, describe):
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        s_exc, out = None, None
        try:
            out = original(*args, **kwargs)
        except Exception as e:
            s_exc = e
        try:
            _replay(site, before_fn, describe, args, kwargs, out, s_exc)
        except Exception as e:                          # the witness never changes an outcome
            _errors['%s: %s' % (site, type(e).__name__)] += 1
        if s_exc is not None:
            raise s_exc
        return out
    wrapper.__dict__.pop('_r4_wrapped', None)
    wrapper._r3_dual = True
    return wrapper


def _replay(site, before_fn, describe, args, kwargs, out, s_exc):
    import warnings
    import numpy as np
    leaves = _leaves((args, kwargs), [])
    if not _replayable(leaves):
        _counts['%s|skipped' % site] += 1
        return
    layout, kind, names = describe(args, kwargs)
    flag = _flag(leaves)
    t_exc, out_T = None, None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with np.errstate(all='ignore'):
            try:
                out_T = before_fn(*[_to_T(a) for a in args], **{k: _to_T(v) for k, v in kwargs.items()})
            except Exception as e:
                t_exc = e
    head = '%s|%s|%s|%s' % (site, layout, kind, flag)
    if s_exc is not None or t_exc is not None:
        if s_exc is not None and t_exc is not None:
            same = type(s_exc) is type(t_exc) and str(s_exc) == str(t_exc)
            c = 'RAISE-SAME' if same else 'RAISE-DIFF'
        else:
            c = 'S-RAISE-ONLY' if s_exc is not None else 'T-RAISE-ONLY'
        det = None if c == 'RAISE-SAME' else dict(
            cls=c, head=head, T='%s: %s' % (type(t_exc).__name__, str(t_exc)[:300]) if t_exc else None,
            S='%s: %s' % (type(s_exc).__name__, str(s_exc)[:300]) if s_exc else None)
        _record('%s|*|%s' % (head, c), det)
        return
    if len(names) != len(out) or len(out_T) != len(out):
        names = ['#%d' % i for i in range(len(out))]
    for name, a, b in zip(names, out_T, out):
        c, err = _classify(a, b)
        det = None if c in ('BIT', 'SZ') else dict(cls=c, head=head, key=name, err=err)
        _record('%s|%s|%s' % (head, name, c), det)


def _install():
    if _TDIR and _TDIR not in sys.path:
        sys.path.insert(0, _TDIR)
    import t3toolbox_T.backend.sampling_variables as tsv
    import t3toolbox_T.backend.data_preparation as tprep
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.data_preparation as prep
    _T['HV'] = tsv.HeldVariables
    assert 'Tpkg' in tsv.__file__ or 't3toolbox_T' in tsv.__file__, tsv.__file__
    assert tsv.packing.__name__.startswith('t3toolbox_T'), tsv.packing.__name__

    def eng_describe(args, kwargs):
        import inspect
        b = inspect.signature(tsv.sampling_variables).bind(*args, **kwargs).arguments
        frame = b.get('frame')
        try:
            uni = hasattr(frame[0], 'shape') and hasattr(frame[0], 'dtype')
        except Exception:
            uni = False
        want = b.get('want')
        return ('u' if uni else 'r'), str(b.get('kind')), list(want) if isinstance(want, (tuple, list)) else []

    def uns_describe(args, kwargs):
        return 'u', 'unscale', ['tucker', 'tt', 'shape', 'masks']

    for owner, name, before, describe in ((sv, 'sampling_variables', tsv.sampling_variables, eng_describe),
                                          (prep, 'ut3_unscale_coordinates', tprep.ut3_unscale_coordinates,
                                           uns_describe)):
        current = getattr(owner, name)
        if getattr(current, '_r3_dual', False):
            continue
        setattr(owner, name, _make(name, current, before, describe))


def _path():
    return '%s.%s' % (_PREFIX, os.environ.get('PYTEST_XDIST_WORKER', 'main'))


def pytest_configure(config):
    if _PREFIX:
        if os.path.exists(_path()):
            os.remove(_path())
        _install()


def pytest_runtest_setup(item):
    if _PREFIX:
        _counts.clear()
        del _details[:]


def pytest_runtest_teardown(item):
    if not _PREFIX:
        return
    rec = dict(node=item.nodeid, counts=dict(_counts), details=list(_details), errors=dict(_errors))
    _errors.clear()
    with open(_path(), 'a') as f:
        f.write(json.dumps(rec, default=str) + '\n')


# ------------------------------------------------------------------ the report
ROUNDING_KEYS = {('sampling_variables', 'u', 'probe', 'f'), ('sampling_variables', 'u', 'probe', 'Jp_norm_sq')}


def report(prefix, verbose=False):
    import glob
    rows = {}
    for path in sorted(glob.glob(prefix + '.gw*') + glob.glob(prefix + '.main')):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r['node']] = r
    total = collections.Counter()
    by_class = collections.Counter()
    flagged = collections.defaultdict(list)
    hook_errors = collections.Counter()
    for node, r in rows.items():
        for k, n in r['errors'].items():
            hook_errors[k] += n
        for key, n in r['counts'].items():
            total[key] += n
            parts = key.split('|')
            if len(parts) < 6:
                continue
            site, layout, kind, flag, name, cls = parts
            by_class[cls] += n
            why = None
            if cls in ('S-RAISE-ONLY', 'T-RAISE-ONLY', 'RAISE-DIFF', 'DIFF', 'DTYPE', 'SHAPE', 'OPAQUE'):
                why = cls
            elif cls == 'RND' and (site, layout, kind, name) not in ROUNDING_KEYS:
                why = 'RND-UNLISTED'
            elif cls in ('SZ', 'RND', 'ZEROED', 'NFFIX') and layout == 'r':
                why = 'RAGGED-' + cls
            elif cls == 'ZEROED' and not (name == 'w' or flag == 'nf' or site == 'ut3_unscale_coordinates'):
                why = 'ZEROED-CLEAN'
            elif cls == 'NFFIX' and flag != 'nf':
                why = 'NFFIX-CLEAN'
            if why:
                flagged[why].append((node, key, n))
    print('nodes recorded: %d; replayed calls by class: %s' % (len(rows), dict(sorted(by_class.items()))))
    print('skipped (traced or jax): %d' % sum(n for k, n in total.items() if k.endswith('|skipped')))
    print('hook errors: %s' % dict(hook_errors))
    keys = collections.Counter()
    for key, n in total.items():
        parts = key.split('|')
        if len(parts) == 6 and parts[5] not in ('BIT',):
            keys['|'.join(parts[:3] + parts[4:])] += n
    print('non-BIT classes by site|layout|kind|name|class (calls):')
    for k, n in sorted(keys.items()):
        print('   %-70s %d' % (k, n))
    for why, items in sorted(flagged.items()):
        print('FLAG %s: %d keys' % (why, len(items)))
        for node, key, n in items[: (None if verbose else 12)]:
            print('     %s  %s  x%d' % (node, key, n))
    if verbose:
        for node, r in sorted(rows.items()):
            for d in r['details']:
                if d['cls'] not in ('RND',):
                    print('   DETAIL', node, d)
    print('RESULT:', 'PASS' if not flagged and not hook_errors else 'REVIEW')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == 'report':
        report(a[1], '-v' in a)
    else:
        print(__doc__)
