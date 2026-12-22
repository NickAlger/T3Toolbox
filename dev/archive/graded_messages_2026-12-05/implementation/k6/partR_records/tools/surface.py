"""The public surface (each module's __all__, by ast) and the module imports, BASE against NEW."""
import ast, pathlib, sys
base, new = map(pathlib.Path, sys.argv[1:3])
def info(root):
    out = {}
    for p in sorted((root / 't3toolbox').rglob('*.py')):
        tree = ast.parse(p.read_text())
        names, imports = None, set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == '__all__' for t in n.targets):
                names = [ast.literal_eval(e) for e in n.value.elts]
            if isinstance(n, ast.Import):
                imports |= {a.name for a in n.names}
            if isinstance(n, ast.ImportFrom) and n.module:
                imports.add(n.module)
        out[str(p.relative_to(root))] = (names, imports)
    return out
B, N = info(base), info(new)
for f in sorted(set(B) | set(N)):
    (nb, ib), (nn, inn) = B.get(f, (None, set())), N.get(f, (None, set()))
    added = [x for x in (nn or []) if x not in (nb or [])]; removed = [x for x in (nb or []) if x not in (nn or [])]
    if added or removed: print('%s __all__: +%s -%s' % (f, added, removed))
    if ib != inn: print('%s imports: +%s -%s' % (f, sorted(inn - ib), sorted(ib - inn)))
