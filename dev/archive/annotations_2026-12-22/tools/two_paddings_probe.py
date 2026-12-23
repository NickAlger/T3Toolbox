"""A pytest plugin (`-p two_paddings_probe`, PYTHONPATH=$PWD:$PWD/tests:this folder, PROBE=folder): which functions accept two
uniform arguments of different paddings under one letter? Each successful call of a function that shares a rank or mode
letter between uniform arguments is repeated with one of them padded one slot wider, and the results are compared: equal
shapes entry by entry; else the slots that both have. The first few calls of each function are probed; the summary is made
by `python two_paddings_probe.py FOLDER`."""
import collections, dataclasses, functools, inspect, json, os, sys, time
import numpy as np

SEEN, OUT, BUSY, LIMIT = collections.Counter(), collections.defaultdict(lambda: [0, '']), [False], 4


def _leaf_axes(pattern, value, tp):                   # [(axis from the end, letter)] of a uniform leaf
    body = pattern.body
    if type(body) is not tp.Leaf or body.keyword != 'elm_shape' or not body.expr or type(body.expr[-1]) is not tp.Axes \
            or not hasattr(value, 'shape') or 'uniform' not in pattern.tags:   # either form keeps its notation
        return []
    axes = body.expr[-1].axes
    return [(k - len(axes), a.name) for k, a in enumerate(axes) if type(a) is tp.Axis and a.index and a.index[0] == 'i']


def _parts(pattern, value, tp):                       # [(name, part pattern, part value)] or None
    body = pattern.body
    if type(body) is tp.Alternatives:
        found = [m for m in body.members if type(m.body) is tp.Parts]
        if value is None or isinstance(value, str) or not found:
            return None
        body = found[0].body
    if type(body) is not tp.Parts:
        return None
    if tp._class_fields(type(value)):
        return [(n, p, getattr(value, n)) for n, p in zip(body.names, body.patterns)]
    if isinstance(value, (tuple, list)) and len(value) == len(body.names):
        return list(zip(body.names, body.patterns, value))
    return None


def letters(pattern, value, tp):
    parts = _parts(pattern, value, tp)
    if parts is not None:
        return set().union(*[letters(p, v, tp) for _, p, v in parts])
    if type(pattern.body) is tp.Alternatives:
        return set().union(*[letters(m, value, tp) for m in pattern.body.members])
    return {name for _, name in _leaf_axes(pattern, value, tp)}


def widened(pattern, value, letter, tp):
    parts = _parts(pattern, value, tp)
    if parts is not None:
        new = [widened(p, v, letter, tp) for _, p, v in parts]
        return type(value)(**{n: v for (n, _, _), v in zip(parts, new)}) if tp._class_fields(type(value)) else tuple(new)
    if type(pattern.body) is tp.Alternatives:
        pattern = next((m for m in pattern.body.members if _leaf_axes(m, value, tp)), pattern)
    axes = {k for k, name in _leaf_axes(pattern, value, tp) if name == letter}
    if not axes:
        return value
    import jax.numpy as jnp
    pad = [(0, int(k - value.ndim in axes)) for k in range(value.ndim)]
    return np.pad(value, pad) if isinstance(value, np.ndarray) else jnp.pad(value, pad)


def leaves_of(x):
    if hasattr(x, 'shape') and hasattr(x, 'dtype'):
        return [np.asarray(x)]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return [a for f in dataclasses.fields(x) for a in leaves_of(getattr(x, f.name))]
    if isinstance(x, (tuple, list)):
        return [a for y in x for a in leaves_of(y)]
    return []


def compare(old, new):
    a, b = leaves_of(old), leaves_of(new)
    if len(a) != len(b):
        return 'other structure'
    worst, wider = 0., False
    for x, y in zip(a, b):
        if x.ndim != y.ndim:
            return 'other number of axes'
        if x.shape != y.shape:
            wider = True
            cut = tuple(slice(0, min(p, q)) for p, q in zip(x.shape, y.shape))
            x, y = x[cut], y[cut]
        if x.size:
            x, y = x.astype(float), y.astype(float)
            worst = max(worst, float(np.max(np.abs(x - y)) / (np.max(np.abs(x)) + 1e-300)) if np.any(x != y) else 0.)
    tol = 1e-3 if any(x.dtype == np.float32 for x in a) else 1e-8
    return ('same numbers' if worst < tol else 'other numbers') + (', wider result' if wider else '')


def wrap(func, comments):
    from t3toolbox.backend.base import type_patterns as tp
    name = '%s:%s' % (comments[0].module, comments[0].function)
    signature = inspect.signature(func)
    inputs = {c.target: c for c in comments if c.cls == 'read' and c.case is None and c.target[:2] != '->' and c.patterns}

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if BUSY[0] or len(inputs) < 2 or SEEN[name] >= LIMIT:
            return func(*args, **kwargs)
        state, start = np.random.get_state(), time.time()
        result = func(*args, **kwargs)
        if time.time() - start > 1. or inspect.isgenerator(result):
            return result
        BUSY[0], after = True, np.random.get_state()
        try:
            bound = signature.bind(*args, **kwargs)
            chosen = {}
            for n, c in inputs.items():
                if n in bound.arguments:
                    v = bound.arguments[n]
                    k = next((k for k, cls in enumerate(c.classes) if cls == type(v).__name__), 0)
                    chosen[n] = (c.patterns[k], letters(c.patterns[k], v, tp))
            if any(tp._traced(a) for v in bound.arguments.values() for a in _raw(v)):
                return result
            shared = [(n, l) for n, (_, ls) in chosen.items() for l in sorted(ls)
                      if any(l in other for m, (_, other) in chosen.items() if m != n)]
            if shared:
                SEEN[name] += 1
            for n, l in shared:
                trial = signature.bind(*args, **kwargs)
                try:
                    trial.arguments[n] = widened(chosen[n][0], bound.arguments[n], l, tp)
                except Exception as e:                # noqa: BLE001
                    verdict = 'cannot be padded alone: %s' % str(e)[:90]
                else:
                    np.random.set_state(state)
                    try:
                        verdict = compare(result, func(*trial.args, **trial.kwargs))
                    except Exception as e:            # noqa: BLE001
                        verdict = 'fails: %s' % type(e).__name__
                        entry = OUT[(name, n, l, verdict)]; entry[1] = str(e).split('\n')[0][:150]
                OUT[(name, n, l, verdict)][0] += 1
        except Exception as e:                        # noqa: BLE001
            OUT[(name, '', '', 'the probe failed: %s %s' % (type(e).__name__, str(e)[:80]))][0] += 1
        finally:
            BUSY[0] = False
            np.random.set_state(after)
        return result
    return wrapper


def _raw(x):
    if hasattr(x, 'shape'):
        return [x]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return [a for f in dataclasses.fields(x) for a in _raw(getattr(x, f.name))]
    return [a for y in x for a in _raw(y)] if isinstance(x, (tuple, list)) else []


def pytest_configure(config):
    import _comment_test_mode as mode
    mode.wrap = wrap
    mode.install()


def pytest_sessionfinish(session):
    with open(os.path.join(os.environ['PROBE'], '%d.json' % os.getpid()), 'w') as f:
        json.dump([[list(k), v] for k, v in OUT.items()], f)


if __name__ == '__main__':
    import glob
    table = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, '']))
    for f in glob.glob(sys.argv[1] + '/*.json'):
        for (name, n, l, verdict), (count, text) in json.load(open(f)):
            e = table[(name.replace('t3toolbox.', '').replace('backend.', ''), n, l)][verdict]; e[0] += count; e[1] = e[1] or text
    for key in sorted(table):
        print('%-88s' % ' '.join(key), '; '.join('%s x%d%s' % (v, c, ' [%s]' % t[-100:] if t and '-v' in sys.argv else '')
                                                for v, (c, t) in sorted(table[key].items())))
