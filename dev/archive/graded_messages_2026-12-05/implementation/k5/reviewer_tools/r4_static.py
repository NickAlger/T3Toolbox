"""K5, fourth reviewer (Claude), 2026-12-04: the static diff of two trees' libraries (stdlib `ast` only).

    python3 r4_static.py OLD_TREE NEW_TREE

1. The public surface: every module's `__all__` (and, for a module without one, its top-level public defs), added and
   removed names.
2. The import graph inside `t3toolbox`: edges (module -> module) added and removed, anywhere in a module (function
   bodies included); a cycle among the top-level edges of `t3toolbox.backend`.
3. `typ.Any` in signatures (parameters and returns of every def, nested included), per function, added and removed;
   `backend/sampling_definitions.py` exempt (the maintainer's rule).
"""
import ast
import pathlib
import sys


def modules(root):
    base = pathlib.Path(root)
    for p in sorted((base / 't3toolbox').rglob('*.py')):
        name = '.'.join(p.relative_to(base).with_suffix('').parts)
        if name.endswith('.__init__'):
            name = name[:-9]
        yield name, ast.parse(p.read_text())


def surface(tree):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__all__' for t in node.targets):
            try:
                return set(ast.literal_eval(node.value))
            except ValueError:
                return set()
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith('_')}


def imports(name, tree, top_only=False):
    out = set()
    nodes = tree.body if top_only else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names if a.name.startswith('t3toolbox')}
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('t3toolbox'):
            mods = {node.module}
            for a in node.names:                           # from t3toolbox.backend import fitting as bfit
                mods.add(node.module + '.' + a.name)
            out |= mods
    return out


def anys(name, tree):
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            hits = [a.arg for a in args if a.annotation is not None and 'typ.Any' in ast.unparse(a.annotation)]
            if node.returns is not None and 'typ.Any' in ast.unparse(node.returns):
                hits.append('->')
            if hits:
                out['%s.%s' % (name, node.name)] = hits
    return out


def main(old, new):
    A, B = dict(modules(old)), dict(modules(new))
    names = set(A) | set(B)
    print('== 1. the public surface')
    for m in sorted(names):
        sa = surface(A[m]) if m in A else set()
        sb = surface(B[m]) if m in B else set()
        if sa != sb:
            print('  %s: added %s, removed %s' % (m, sorted(sb - sa), sorted(sa - sb)))
    print('== 2. the import graph (t3toolbox modules only)')
    known = set(B)
    for m in sorted(names):
        ia = {i for i in (imports(m, A[m]) if m in A else set()) if i in names}
        ib = {i for i in (imports(m, B[m]) if m in B else set()) if i in names}
        if ia != ib:
            print('  %s: + %s  - %s' % (m, sorted(ib - ia), sorted(ia - ib)))
    graph = {m: {i for i in imports(m, B[m], top_only=True) if i in known and i.startswith('t3toolbox.backend')}
             for m in B if m.startswith('t3toolbox.backend')}
    seen, stack, cycles = set(), [], []

    def visit(m):
        if m in stack:
            cycles.append(stack[stack.index(m):] + [m])
            return
        if m in seen:
            return
        seen.add(m)
        stack.append(m)
        for n in sorted(graph.get(m, ())):
            visit(n)
        stack.pop()
    for m in sorted(graph):
        visit(m)
    print('  backend top-level cycles in NEW: %s' % (cycles or 'none'))
    print('== 3. typ.Any in signatures (sampling_definitions exempt)')
    aa = {k: v for m in A if not m.endswith('sampling_definitions') for k, v in anys(m, A[m]).items()}
    ab = {k: v for m in B if not m.endswith('sampling_definitions') for k, v in anys(m, B[m]).items()}
    removed = added = 0
    for k in sorted(set(aa) | set(ab)):
        va, vb = aa.get(k, []), ab.get(k, [])
        gone = [p for p in va if p not in vb] + [p for p in vb if False]
        new_ = [p for p in vb if p not in va]
        if gone or new_:
            removed += len(gone)
            added += len(new_)
            print('  %-70s - %s  + %s' % (k, gone, new_))
    print('  removed %d, added %d (OLD total %d, NEW total %d)'
          % (removed, added, sum(map(len, aa.values())), sum(map(len, ab.values()))))


if __name__ == '__main__':
    main(*sys.argv[1:3])
