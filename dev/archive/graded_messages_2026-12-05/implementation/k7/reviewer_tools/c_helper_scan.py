"""Static scan: every call of the four shared helpers (and of the dd.* functions that reach _packed) in the tests:
the enclosing test (or helper function), whether at module level, and junk= keyword if given."""
import ast, sys, os, collections
root = sys.argv[1] + '/tests'
H = {'uniform', 'frontend_batch', '_packed', 'UniformCase'}
out = collections.defaultdict(set); toplevel = []
for dp, _, fs in os.walk(root):
    for f in fs:
        if not f.endswith('.py'): continue
        p = os.path.join(dp, f); rel = os.path.relpath(p, root)
        tree = ast.parse(open(p).read())
        stack = []
        class V(ast.NodeVisitor):
            def visit_FunctionDef(self, n):
                stack.append(n.name); self.generic_visit(n); stack.pop()
            visit_AsyncFunctionDef = visit_FunctionDef
            def visit_ClassDef(self, n):
                stack.append(n.name); self.generic_visit(n); stack.pop()
            def visit_Call(self, n):
                fn = n.func; name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, 'id', None)
                base = getattr(fn.value, 'id', None) if isinstance(fn, ast.Attribute) else None
                if name in H and (name != 'uniform' or base in ('F', '_fits')):
                    kw = [k.arg + '=' + ast.unparse(k.value) for k in n.keywords if k.arg == 'junk']
                    where = '.'.join(stack) or '<module>'
                    out[(rel, name)].add(where + (' ' + kw[0] if kw else ''))
                    if not any(s.startswith('test') or s[0].islower() for s in stack): toplevel.append((rel, n.lineno, name, where))
                self.generic_visit(n)
        V().visit(tree)
for (rel, name), ws in sorted(out.items()):
    print('%-45s %-15s %3d sites-in: %s' % (rel, name, len(ws), ' '.join(sorted(ws))[:400]))
print('calls outside any function:', toplevel)
