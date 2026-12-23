"""A pytest plugin, used on 2026-12-21 for the measurements of plan_uniform_notation_2026-12-21.html: with test mode on, for each
call that returned, compare the padded widths and the masks that its letters stand for."""
import collections, json, os, re
import numpy as np
import t3toolbox.backend.base.type_patterns as tp
SEEN, ODD = collections.Counter(), {}
def expr_axes(leaf):
    """[(axis from the end, letter, index offset)] of the last parenthesized term."""
    if not isinstance(leaf, tp.Leaf) or not leaf.expr or type(leaf.expr[-1]) is not tp.Axes: return []
    ax = leaf.expr[-1].axes
    return [(k - len(ax), a) for k, a in enumerate(ax)]
def words(a):                       # a letter, or a sum/product of letters
    if type(a) is tp.Axis: return (a.name, a.index) if isinstance(a.name, str) else None
    return a
def leaves(value, pattern, path):
    b = pattern.body
    if type(b) is tp.Alternatives:
        for m in b.members:
            if type(m.body) is tp.Parts and isinstance(value, tuple) and len(value) == len(m.body.names): yield from leaves(value, m, path); return
            if type(m.body) is tp.Leaf and hasattr(value, 'shape') and 'uniform' in m.tags: yield path, value, m
        return
    if type(b) is tp.Parts and isinstance(value, tuple) and len(value) == len(b.names):
        for v, n, p in zip(value, b.names, b.patterns): yield from leaves(v, p, path + '.' + n)
    elif type(b) is tp.Leaf and b.keyword == 'elm_shape' and hasattr(value, 'shape') and ('uniform' in pattern.tags or 'ragged or uniform' in pattern.tags):
        yield path, value, pattern
def value_of(a, table):             # the width of an axis expression from the letters' widths
    if type(a) is tp.Axis: return table.get(a.name) if isinstance(a.name, str) else a.name
    tot = 0
    for prod in a.products:
        q = 1
        for x in prod:
            v = value_of(x, table)
            if v is None: return None
            q *= v
        tot += q
    return tot
def note(kind, who, what):
    SEEN[kind] += 1
    if not kind.startswith('ok'):
        ODD.setdefault('%s | %s | %s' % (kind, who, what), [0])[0] += 1
def study(who, arguments):
    width, first, masks = {}, {}, {}
    found = []
    for name, (value, pattern) in arguments.items():
        pattern = tp.type_pattern(pattern) if isinstance(pattern, str) else pattern
        found += list(leaves(value, pattern, name))
    for path, v, p in found:
        for k, a in expr_axes(p.body):
            if type(a) is not tp.Axis or not isinstance(a.name, str) or a.index is None or a.index[0] != 'i': continue
            w = v.shape[k]; r = 'return' if path.startswith('returned') else 'input'
            if a.name in width:
                p0 = first[a.name]; r0 = 'return' if p0.startswith('returned') else 'input'
                note('ok width' if width[a.name] == w else 'WIDTH %s~%s' % (r0, r), who, '%s: %s ~ %s' % (a.name, p0, path))
            else: width[a.name], first[a.name] = w, path
            if getattr(v, 'dtype', None) == bool and isinstance(v, np.ndarray) and len(expr_axes(p.body)) == 1:
                bonds = {j + a.index[1]: v[j] for j in range(v.shape[0])}
                if a.name in masks:
                    p0, m = masks[a.name]; r0 = 'return' if p0.startswith('returned') else 'input'; tag = '%s~%s' % (r0, r)
                    kind = 'ok mask'
                    for j in set(bonds) & set(m):
                        x, y = (bonds[j], m[j]) if bonds[j].ndim >= m[j].ndim else (m[j], bonds[j])
                        try: y = np.broadcast_to(y, x.shape)
                        except ValueError: kind = 'MASK shape ' + tag; break
                        if not np.array_equal(x, y):
                            kind = 'MASK same count, other pattern ' + tag if np.array_equal(x.sum(-1), y.sum(-1)) else 'MASK other count ' + tag
                            if 'count ' + tag in kind and 'other count' in kind: break
                    note(kind, who, '%s: %s ~ %s' % (a.name, p0, path))
                else: masks[a.name] = (path, bonds)
    for path, v, p in found:        # sums and products: do the widths, and the masks, combine as written?
        for k, a in expr_axes(p.body):
            if type(a) is not tp.Sum: continue
            w = value_of(a, width)
            if w is not None: note('ok combined width' if w == v.shape[k] else 'COMBINED WIDTH', who, path)
            if isinstance(v, np.ndarray) and v.dtype == bool:
                try: ms = [[np.stack([masks[x.name][1][j + x.index[1]] for j in range(v.shape[0])]) for x in prod] for prod in a.products]
                except KeyError: SEEN['a combined mask with an unknown part'] += 1; continue
                try:
                    want = np.concatenate([__import__('functools').reduce(lambda s, t: (s[..., :, None] & t[..., None, :]).reshape(s.shape[:-1] + (-1,)), q) for q in ms], -1)
                    note('ok combined mask' if want.shape == v.shape and np.array_equal(want, v) else 'COMBINED MASK', who, path)
                except Exception as e: note('COMBINED MASK shapes', who, path)
def pytest_configure(config):
    import _comment_test_mode as mode
    old_key = mode._key
    def _key(value):
        if isinstance(value, np.ndarray) and value.dtype == bool: return ('mask', value.shape, value.tobytes())
        if type(value) in (tuple, list, tp._Fields): return (type(value).__name__, tuple(_key(v) for v in value))
        return old_key(value)
    mode._key = _key
    old = mode._match
    def _match(spec, given, arguments):
        out = old(spec, given, arguments)
        if out[0] in ('fit', 'open') and any(n.startswith('returned') for n in arguments):
            try: study(spec.name, arguments)
            except Exception as e: SEEN['recorder failed: %s' % type(e).__name__] += 1
        return out
    mode._match = _match
def pytest_sessionfinish(session):
    with open(os.path.join(os.environ['MASKWATCH'], '%d.json' % os.getpid()), 'w') as f: json.dump([SEEN, ODD], f)
