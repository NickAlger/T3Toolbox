"""The `typ.Any`s of the signatures K6 writes, changes or deletes (K_BRIEF.md §5), between two trees.

Usage: python -B any_count.py BASE_ROOT NEW_ROOT

For every top-level function and method of the modules K6 touches, its header (the def line to the line before its
body, comments included) in BASE and in NEW; a header that is new, deleted or changed is listed with the number of
`typ.Any` in it on each side, and the parameter or return comment each sits on.
"""
import ast
import sys

MODULES = ('t3toolbox/backend/jets.py', 't3toolbox/backend/data_preparation.py', 't3toolbox/fitting.py',
           't3toolbox/backend/geometry.py', 't3toolbox/backend/optimizers.py', 't3toolbox/backend/sampling_steps.py',
           't3toolbox/tucker_tensor_train.py', 't3toolbox/uniform_tucker_tensor_train.py')


def headers(path):
    try:
        source = open(path).read()
    except FileNotFoundError:
        return {}
    lines = source.splitlines()
    out = {}

    def visit(node, prefix):
        for child in getattr(node, 'body', []):
            if isinstance(child, ast.FunctionDef):
                body0 = child.body[0]
                if isinstance(body0, ast.Expr) and isinstance(getattr(body0, 'value', None), ast.Constant):
                    body0 = body0                                   # the docstring is the first body line
                out[prefix + child.name] = '\n'.join(lines[child.lineno - 1:body0.lineno - 1])
            elif isinstance(child, ast.ClassDef):
                visit(child, prefix + child.name + '.')
    visit(ast.parse(source), '')
    return out


base_root, new_root = sys.argv[1], sys.argv[2]
added = removed = 0
for module in MODULES:
    old, new = headers(base_root + '/' + module), headers(new_root + '/' + module)
    for name in sorted(set(old) | set(new)):
        a, b = old.get(name), new.get(name)
        if a == b:
            continue
        na, nb = (h.count('typ.Any') if h else 0 for h in (a, b))
        if na or nb:
            status = 'new' if a is None else 'deleted' if b is None else 'changed'
            lines = [l.strip() for l in (b or a).splitlines() if 'typ.Any' in l]
            print('%-45s %-8s %-28s base %d -> new %d   %s' % (module.split('/')[-1], status, name, na, nb,
                                                              ' | '.join(lines)[:160]))
            added += max(nb - na, 0)
            removed += max(na - nb, 0)
print('typ.Any: %d removed, %d added (over the headers K6 writes, changes or deletes)' % (removed, added))
