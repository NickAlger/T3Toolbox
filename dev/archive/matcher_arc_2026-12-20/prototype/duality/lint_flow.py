"""Level (c): does a value declared Y* (or P⊗V_i*, P, ...) reach a parameter declared Y without a metric in between?

A simple intra-function (intra-snippet) dataflow over the AST, nothing inter-procedural:

- a local gets a type when it is assigned the result of a call whose callee declares a return type (the callee is
  found by its last name: ``probing.t3_probe(...)``, ``x.probe(...)``, ``batch.data_metric(...)``); a tuple target
  takes the declared returns in order; ``a = b`` copies b's type; ``np.asarray(b)``, ``b * s``, ``b / s`` keep b's
  type (the lint cannot tell a scaling from a metric: the first limitation);
- at every call to a callee that declares parameter types, each argument that is a typed local is compared with the
  parameter's declared type (after expanding ``Y`` / ``Y*`` for the kind in the callee's name).

Run over: the library's fitting and optimization code (backend/fitting.py, backend/optimizers.py, fitting.py,
optimizers.py), every example under examples/, and the doctest examples of the sampling and tangent modules (each
docstring's examples read as one snippet).

    python lint_flow.py              # writes lint_flow.out.txt
"""
import ast
import collections
import doctest
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, HERE)
import corpus                                                         # noqa: E402
from lint_signatures import declarations, closing_returns, normal, kind_of   # noqa: E402

KEEP = ('asarray', 'array', 'stack', 'tuple', 'list', 'pack_if_ragged', '_require_packed')


def callee_table(decl):
    '''last name -> list of (qualname, params in order, {param: type}, [return types])'''
    table = collections.defaultdict(list)
    for q, d in decl.items():
        if any(d['params'].values()) or any(d['returns']):
            table[q.split('.')[-1]].append((q, list(d['params']), d['params'], d['returns']))
    return table


def _name(func):
    return func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else None)


class Flow(ast.NodeVisitor):
    def __init__(self, table, where):
        self.table, self.where, self.env, self.hits, self.calls_checked = table, where, {}, [], 0
        self.kind_hint = None                   # the kind of the snippet's sampling calls, when the callee has none

    def type_of(self, node):
        if isinstance(node, ast.Name):
            return self.env.get(node.id)
        if isinstance(node, ast.Call):
            nm = _name(node.func)
            if nm in KEEP and node.args:
                return self.type_of(node.args[0])
            cands = self.table.get(nm, [])
            rets = {tuple(c[3]) for c in cands if any(c[3])}
            if len(rets) == 1:
                ret = next(iter(rets))
                return ret[0] if len(ret) == 1 else ret
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div, ast.Sub, ast.Add)):
            return self.type_of(node.left) or self.type_of(node.right)
        return None

    def visit_Assign(self, node):
        self.generic_visit(node)
        t = self.type_of(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if isinstance(t, tuple):
                    self.env[target.id] = None
                else:
                    self.env[target.id] = t
            elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(t, tuple):
                for e, tt in zip(target.elts, t):
                    if isinstance(e, ast.Name):
                        self.env[e.id] = tt

    def visit_Call(self, node):
        self.generic_visit(node)
        nm = _name(node.func)
        if nm and kind_of(nm):
            self.kind_hint = kind_of(nm)
        cands = self.table.get(nm, [])
        if not cands:
            return
        for q, order, ptypes, _ in cands:
            names = [p for p in order if p != 'self'] if isinstance(node.func, ast.Attribute) else order
            bound = list(zip(names, node.args)) + [(k.arg, k.value) for k in node.keywords if k.arg]
            literal = [a.value for a in list(node.args) + [k.value for k in node.keywords]
                       if isinstance(a, ast.Constant) and a.value in ('probe', 'apply', 'entries')]
            kind = kind_of(q) or (literal[0] if literal else None) or self.kind_hint or 'probe'
            for pname, arg in bound:
                want = ptypes.get(pname)
                have = self.type_of(arg)
                if want is None or have is None or isinstance(have, tuple):
                    continue
                self.calls_checked += 1
                hk = kind
                if normal(have, hk) != normal(want, hk):
                    self.hits.append((self.where(node), q, pname, have, want, ast.unparse(arg)[:60]))
            break                                                   # the first candidate with types decides


def run_source(src, table, label, line0=0):
    tree = ast.parse(src)
    f = Flow(table, lambda n: '%s:%d' % (label, line0 + getattr(n, 'lineno', 0)))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for fn in ast.walk(node):                                # each function body on its own (intra-function)
                if isinstance(fn, ast.FunctionDef):
                    g = Flow(table, f.where)
                    for stmt in fn.body:
                        g.visit(stmt)
                    f.hits += g.hits
                    f.calls_checked += g.calls_checked
        else:
            f.visit(node)
    return f


def doctest_snippets(path):
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    parser = doctest.DocTestParser()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module)):
            doc = ast.get_docstring(node, clean=False)
            if not doc or '>>>' not in doc:
                continue
            examples = parser.get_examples(doc)
            code = ''.join(e.source for e in examples)
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            yield getattr(node, 'name', '<module>'), getattr(node, 'lineno', 0), code


def main():
    recs = corpus.extract()
    decl = declarations(recs)
    closing_returns(decl)
    table = callee_table(decl)
    buf = io.StringIO()
    w = lambda *a: print(*a, file=buf)
    w('# lint_flow.py: Y* into Y (and every other declared-type mismatch) along intra-function dataflow\n')
    w('callees with a declared parameter or return type: %d names' % len(table))
    groups = [
        ('library: fitting and optimization', [os.path.join(REPO, 't3toolbox', p) for p in
                                               ('backend/fitting.py', 'backend/optimizers.py', 'backend/uniform_fitting.py',
                                                'fitting.py', 'optimizers.py')]),
        ('examples/', sorted(os.path.join(REPO, 'examples', f) for f in os.listdir(os.path.join(REPO, 'examples'))
                             if f.endswith('.py'))),
    ]
    for title, files in groups:
        checked, hits = 0, []
        for path in files:
            f = run_source(open(path, encoding='utf-8').read(), table, os.path.relpath(path, REPO))
            checked += f.calls_checked
            hits += f.hits
        w('\n## %s: %d files, %d typed argument flows checked, %d mismatches' % (title, len(files), checked, len(hits)))
        for h in hits:
            w('  %s  %s(%s=...): %s given, %s declared   [%s]' % h)
    w('\n## doctest examples (each docstring one snippet)')
    mods = ['backend/probing.py', 'backend/apply.py', 'backend/entries.py', 'backend/utv_sampling.py',
            'backend/ut3_sampling.py', 'backend/jets.py', 'backend/fitting.py', 'backend/sampling_variables.py',
            'manifold.py', 'uniform_manifold.py', 'tucker_tensor_train.py', 'uniform_tucker_tensor_train.py',
            'fitting.py']
    total_checked, total = 0, []
    for m in mods:
        path = os.path.join(REPO, 't3toolbox', m)
        for name, line, code in doctest_snippets(path):
            f = run_source(code, table, '%s:%s(doc@%d)' % (m.split('/')[-1], name, line))
            total_checked += f.calls_checked
            total += f.hits
    w('%d modules, %d typed argument flows checked, %d mismatches' % (len(mods), total_checked, len(total)))
    for h in total:
        w('  %s  %s(%s=...): %s given, %s declared   [%s]' % h)
    w('\n## seeded snippets (written here, never in the library)')
    seeded = '''
import t3toolbox.backend.probing as probing
import t3toolbox.backend.jets as jets
z = probing.t3_probe(x, ww, order)
r = z - y
g_wrong = probing.t3_probe_corewise_transpose(x, ww, r, order)          # Y* into Y: no metric
m = jets.probe_data_metric(order, r, block_weight, full_weight)
g_right = probing.t3_probe_corewise_transpose(x, ww, m, order)          # through the metric: Y
Jp = probing.tv_probe(frame, variations, ww, order)
back = probing.tv_probe_transpose(frame, ww, Jp, order)                 # Y* into Y again
swap = probing.tv_probe_transpose(frame, m, ww, order)                  # c and the sample swapped
'''
    f = run_source(seeded, table, 'seeded')
    w('%d typed argument flows checked, %d mismatches:' % (f.calls_checked, len(f.hits)))
    for h in f.hits:
        w('  %s  %s(%s=...): %s given, %s declared   [%s]' % h)
    text = buf.getvalue()
    open(os.path.join(HERE, 'lint_flow.out.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
