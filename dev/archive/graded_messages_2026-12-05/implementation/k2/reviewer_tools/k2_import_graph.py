#!/usr/bin/env python3
"""K2 reviewer: the import facts K2 must keep (plan §3.1: packing imports `common` and the jet-shape reader of
`contractions` only, so that the engine, jets, data_preparation, fitting and both frontends can import it; no ragged
module imports a uniform one). Built on tests/test_import_graph.py's graph (module files, every import statement).

    PYTHONPATH=<tree> python -B k2_import_graph.py <tree>

Prints: packing's imports and every importer of packing; which names packing takes from contractions (only the
jet-shape reader `_read_order` is allowed); the backend graph's acyclicity; and the edges from a module of the ragged
or shared families to a uniform one (ut3_*, utv_*, ufv_*, uniform_*), as a baseline to compare across trees.
Exit 1 if packing imports anything else, or takes anything else from contractions.
"""
import ast
import pathlib
import sys

tree = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(tree / 'tests'))
import test_import_graph as g  # noqa: E402

ok = True
P = 't3toolbox.backend.packing'
if P in g.GRAPH:
    imports = g.GRAPH[P]
    print('packing imports:', sorted(imports))
    if not imports <= {'t3toolbox.backend.common', 't3toolbox.backend.contractions'}:
        ok = False
        print('FAIL: packing imports more than common and contractions')
    src = ast.parse(g.MODULES[P].read_text())
    used = {n.attr for n in ast.walk(src) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == 'contractions'}
    used |= {a.name for n in ast.walk(src) if isinstance(n, ast.ImportFrom) and n.module and
             n.module.endswith('contractions') for a in n.names}
    print('names taken from contractions:', sorted(used))
    if used - {'_read_order'}:
        ok = False
        print('FAIL: packing takes more than the jet-shape reader from contractions')
    print('importers of packing:', sorted(m for m, s in g.GRAPH.items() if P in s))
else:
    print('no packing module on this tree')
backend = [m for m in g.MODULES if m.startswith('t3toolbox.backend.')]
cycle = g.find_cycle(g.GRAPH, backend)
print('backend graph acyclic:', cycle is None, '' if cycle is None else cycle)
ok &= cycle is None


def family(m):
    leaf = m.rsplit('.', 1)[-1]
    if leaf.startswith(('ut3_', 'utv_', 'ufv_', 'uniform_')):
        return 'uniform'
    return 'other'


edges = sorted((m, t) for m, s in g.GRAPH.items() for t in s if family(m) == 'other' and family(t) == 'uniform')
print('edges from a non-uniform module to a uniform one (%d):' % len(edges))
for m, t in edges:
    print('   %s -> %s' % (m, t))
print('RESULT:', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
