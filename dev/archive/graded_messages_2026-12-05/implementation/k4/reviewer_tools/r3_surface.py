#!/usr/bin/env python3
"""K4, third reviewer: the public surface and the import graph, part A against the base.

    PYTHONPATH=<tree> python -B r3_surface.py record OUT.json      # the surface of one tree (k1's r10_surface)
    python3 r3_surface.py diff OLD.json NEW.json                    # added / removed / changed, and the private names
    python3 r3_surface.py imports BASE BUILD                        # import edges of t3toolbox/ added or removed

Expected for part A (note rev. 4 §1, §7.1; prose §1): ADDED `PackedVectors` (top level, `uniform_tucker_tensor_train`)
with `pack`, `unpack`, `allclose`, `corewise_equal`, `validate`, `d`, `N`; the frontend `LeastSquaresBatch` (top level
and `t3toolbox.fitting` now name it: CHANGED there, its home module `t3toolbox.fitting`) with `pack`, `unpack`, `take`,
`data_metric`, `check`, `n_measurements`, `data`. CHANGED nothing else but a docstring's first line where the design
gives one (the backend batch's is unchanged). Private: added `_require_packed`, `_given_where_packed`,
`_accept_packed` (part A's interim; part R removes it), `backend.fitting._read_kind_and_order`; KEPT `_check_sample`,
`_as_index`, `_is_packed` (part R deletes them).
Imports (CLAUDE.md, the plan's §4.3): no ragged frontend module imports a uniform one; no backend module imports a
frontend one; `uniform_fitting` imports `backend.fitting`, not the reverse. Every new edge is printed with its verdict.
"""
import ast
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k1', 'reviewer_tools'))

MODULES = ('t3toolbox', 't3toolbox.fitting', 't3toolbox.optimizers', 't3toolbox.uniform_tucker_tensor_train',
           't3toolbox.uniform_manifold', 't3toolbox.tucker_tensor_train', 't3toolbox.manifold',
           't3toolbox.backend.fitting', 't3toolbox.backend.uniform_fitting', 't3toolbox.backend.packing',
           't3toolbox.backend.ut3_sampling', 't3toolbox.backend.utv_sampling')
PRIVATE = (('t3toolbox.uniform_tucker_tensor_train', n) for n in
           ('_check_sample', '_require_packed', '_given_where_packed', '_accept_packed', '_require_index_array'))
PRIVATE = tuple(PRIVATE) + (('t3toolbox.tucker_tensor_train', '_as_index'), ('t3toolbox.fitting', '_is_packed'),
                            ('t3toolbox.backend.fitting', '_read_kind_and_order'),
                            ('t3toolbox.optimizers', '_old_sample_ragged'))
RAGGED = {'tucker_tensor_train', 'manifold', 'frame_variations_format'}
UNIFORM = {'uniform_tucker_tensor_train', 'uniform_manifold', 'uniform_frame_variations_format'}


def edges(tree):
    out = set()
    root = os.path.join(tree, 't3toolbox')
    for dp, _, fs in os.walk(root):
        for f in fs:
            if not f.endswith('.py'):
                continue
            path = os.path.join(dp, f)
            mod = os.path.relpath(path, os.path.dirname(root))[:-3].replace('/', '.').replace('.__init__', '')
            for node in ast.walk(ast.parse(open(path, encoding='utf-8').read())):     # inside functions and ifs too
                if isinstance(node, ast.Import):
                    targets = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    targets = [node.module] + ['%s.%s' % (node.module, a.name) for a in node.names]
                else:
                    continue
                for t in targets:
                    if t.startswith('t3toolbox') and os.path.exists(os.path.join(os.path.dirname(root),
                                                                                  t.replace('.', '/') + '.py')):
                        out.add((mod, t))
    return out


def verdict(a, b):
    sa, sb = a.split('.')[-1], b.split('.')[-1]
    if '.backend.' in a and '.backend.' not in b and b != 't3toolbox':
        return 'BACKEND->FRONTEND'
    if sa in RAGGED and sb in UNIFORM:
        return 'RAGGED->UNIFORM'
    if a.endswith('backend.fitting') and b.endswith('uniform_fitting'):
        return 'FITTING->UNIFORM_FITTING'
    return 'ok'


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'imports':
        old, new = edges(sys.argv[2]), edges(sys.argv[3])
        for a, b in sorted(new - old):
            print('ADDED   %-10s %s -> %s' % (verdict(a, b), a, b))
        for a, b in sorted(old - new):
            print('REMOVED %s -> %s' % (a, b))
        bad = [(a, b) for a, b in new - old if verdict(a, b) != 'ok']
        pre = [(a, b) for a, b in old if verdict(a, b) != 'ok']
        print('edges: base %d, build %d; NEW violations: %s (pre-existing, by this crude rule: %d, e.g. backend -> '
              't3toolbox.corewise)' % (len(old), len(new), sorted(bad) or 'none', len(pre)))
    else:
        import r10_surface
        r10_surface.MODULES = MODULES
        if cmd == 'diff':
            r10_surface.diff(sys.argv[2], sys.argv[3])
            a, b = (json.load(open(p)).get('__private__', {}) for p in sys.argv[2:4])
            for k in sorted(set(a) | set(b)):
                print('PRIVATE %-60s %s -> %s' % (k, a.get(k), b.get(k)))
        else:
            import importlib
            r10_surface.record(sys.argv[2])
            rec = json.load(open(sys.argv[2]))
            rec['__private__'] = {'%s.%s' % (m, n): hasattr(importlib.import_module(m), n) for m, n in PRIVATE}
            json.dump(rec, open(sys.argv[2], 'w'), indent=1, sort_keys=True)
