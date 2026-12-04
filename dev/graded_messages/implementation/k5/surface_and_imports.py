"""Public surface (each module's __all__, else its top-level names without a leading _) and import edges, by ast.
    python3 surface.py BEFORE AFTER"""
import ast, pathlib, sys
def read(root):
    surf, edges = {}, set()
    for p in sorted(pathlib.Path(root, 't3toolbox').rglob('*.py')):
        mod = '.'.join(p.relative_to(root).with_suffix('').parts)
        tree = ast.parse(p.read_text()); names = None; top = set()
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__all__' for t in n.targets):
                names = set(ast.literal_eval(n.value))
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)): top.add(n.name)
        surf[mod] = names if names is not None else {x for x in top if not x.startswith('_')}
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                edges |= {(mod, a.name) for a in n.names if a.name.startswith('t3toolbox')}
            elif isinstance(n, ast.ImportFrom) and n.module and n.module.startswith('t3toolbox'):
                if n.module == 't3toolbox.backend' : edges |= {(mod, 't3toolbox.backend.' + a.name) for a in n.names}
                else: edges.add((mod, n.module))
    return surf, edges
(sa, ea), (sb, eb) = read(sys.argv[1]), read(sys.argv[2])
for m in sorted(set(sa) | set(sb)):
    add, rem = sb.get(m, set()) - sa.get(m, set()), sa.get(m, set()) - sb.get(m, set())
    if add or rem: print('surface %s: added %s removed %s' % (m, sorted(add), sorted(rem)))
print('import edges: %d -> %d' % (len(ea), len(eb)))
for e in sorted(eb - ea): print('  added  ', e)
for e in sorted(ea - eb): print('  removed', e)
