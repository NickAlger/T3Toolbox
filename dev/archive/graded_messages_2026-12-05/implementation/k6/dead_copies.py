"""The dead nested copies in backend/sampling_steps.py: what they are, that nothing reads them, and that removing
them changes nothing else.

Usage: python -B dead_copies.py BASE_ROOT [NEW_ROOT]

1. In BASE, every `def` nested directly in the body of a module-level function, with whether its name is read
   anywhere in that function (an `ast.Name` load), and whether it is, by `ast.dump`, the module-level function of the
   same name (the copy it is). Such a statement runs on every call that reaches it (it binds a local name) and does
   nothing else.
2. With NEW: NEW has no nested `def` in those functions, and the module's AST equals BASE's with exactly those
   statements dropped (comments are not in the AST: the banners that go with them are read in `diff BASE NEW`).
"""
import ast
import sys


def nested_defs(tree):
    """(enclosing function, nested def, read in the function?) for each def directly in a module function's body."""
    out = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        for stmt in fn.body:
            if isinstance(stmt, ast.FunctionDef):
                read = any(isinstance(n, ast.Name) and n.id == stmt.name and isinstance(n.ctx, ast.Load)
                           for n in ast.walk(fn))
                out.append((fn, stmt, read))
    return out


def without(tree, defs):
    ids = {id(s) for _, s, read in defs if not read}           # only the copies that nothing reads
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef):
            fn.body = [s for s in fn.body if id(s) not in ids]
    return tree


path = '/t3toolbox/backend/sampling_steps.py'
load = lambda root: ast.parse(open(root + path).read())
base = load(sys.argv[1])
found = nested_defs(base)
top = {n.name: n for n in base.body if isinstance(n, ast.FunctionDef)}
print('nested defs in the bodies of module-level functions, BASE: %d' % len(found))
for fn, stmt, read in found:
    print('  %-18s line %4d: def %-16s read in %s: %-5s the module-level %s, identical by ast.dump: %s'
          % (fn.name, stmt.lineno, stmt.name, fn.name, read, stmt.name,
             stmt.name in top and ast.dump(stmt) == ast.dump(top[stmt.name])))
    if not read and stmt.name in top and ast.dump(stmt) != ast.dump(top[stmt.name]):
        import difflib
        a = ast.unparse(stmt).splitlines()
        b = ast.unparse(top[stmt.name]).splitlines()
        print('     differs from the module-level one:')
        for line in difflib.unified_diff(b, a, 'module-level', 'nested', lineterm='', n=0):
            print('       ' + line)
if len(sys.argv) > 2:
    new = load(sys.argv[2])
    print('NEW: nested defs left: %s' % [(fn.name, s.name, read) for fn, s, read in nested_defs(new)])
    again = load(sys.argv[1])                                   # one parse: the statements are dropped by identity
    print('NEW == BASE with those statements dropped (ast.dump): %s'
          % (ast.dump(new) == ast.dump(without(again, nested_defs(again)))))
