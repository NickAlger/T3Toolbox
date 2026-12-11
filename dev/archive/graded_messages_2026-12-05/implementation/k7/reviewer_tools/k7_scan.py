"""K7 reviewer's static scan of the tests: where uniform objects and packed data are built, and where garbage is put.

Usage: python -B k7_scan.py TREE [--detail]

For every test file (``tests/**/*.py``), by ``ast``:

- PRODUCERS: calls of a library function or method that returns a uniform object or packed data (by the final
  attribute or name: ``from_t3``, ``pack_vectors``, ``PackedVectors.pack``, ``pack_batch``, ``.pack()``, ...).
  Each call is attributed to the innermost enclosing function: a *helper* (any def whose name does not start with
  ``test``, ``setUp`` and ``setUpClass`` included, at any depth) or a *test* (``test*``), or the module level.
- GARBAGE helpers: defs whose name says corrupt / garbage / junk / dirty / hostile, and module constants
  ``GARBAGE`` / ``JUNK``.

The counts are a map of the ground, not a verdict: a helper here builds a uniform object or packed data and may or
may not already fill the padding (read it).
"""
import ast
import collections
import os
import sys

PRODUCERS = {
    # frontend uniform objects
    'from_t3', 'from_t3frame', 'from_t3variations', 'from_ut3', 'random_orthogonal', 'random_orthogonal_like',
    'UniformTuckerTensorTrain', 'UT3Frame', 'UT3Variations', 'UT3Tangent', 'UT3Weights', 'UT3FrameWeights',
    'ut3_orthogonal_representations', 'ut3_corewise_frame', 'stack_tangents',
    # backend uniform data
    't3_to_ut3', 't3frame_to_ut3frame', 't3variations_to_ut3variations', 'ut3_zeros', 'ut3_ones',
    'ut3_corewise_randn',
    # packed data
    'pack_vectors', 'pack_index', 'pack_batch', 'PackedVectors',
}
METHOD_PRODUCERS = {'pack'}                 # x.pack(...) / PackedVectors.pack(...) / batch.pack()
UNIFORM_FACTORIES = {'randn', 'zeros', 'ones'}  # only when the receiver names a uniform class
UNIFORM_CLASS_HINT = ('Uniform', 'UT3', 'ut3', 'UT3Tangent')
GARBAGE_WORDS = ('corrupt', 'garbage', 'junk', 'dirty', 'hostile')


def _callee(node):
    f = node.func
    if isinstance(f, ast.Name):
        return f.id, None
    if isinstance(f, ast.Attribute):
        recv = f.value
        rname = recv.id if isinstance(recv, ast.Name) else (recv.attr if isinstance(recv, ast.Attribute) else None)
        return f.attr, rname
    return None, None


def _is_producer(node):
    name, recv = _callee(node)
    if name is None:
        return None
    if name in PRODUCERS:
        return name if recv is None else '%s.%s' % (recv, name)
    if name in METHOD_PRODUCERS:
        return '%s.pack' % (recv or '?')
    if name in UNIFORM_FACTORIES and recv and any(h in recv for h in UNIFORM_CLASS_HINT):
        return '%s.%s' % (recv, name)
    return None


class Visitor(ast.NodeVisitor):
    def __init__(self):
        self.stack = []
        self.calls = []                    # (role, func qualname, producer, line)
        self.garbage_defs = []
        self.garbage_consts = []

    def visit_FunctionDef(self, node):
        if any(w in node.name.lower() for w in GARBAGE_WORDS) and not node.name.startswith('test'):
            self.garbage_defs.append(('.'.join(self.stack + [node.name]), node.lineno))
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_Assign(self, node):
        if not self.stack:
            for t in node.targets:
                if isinstance(t, ast.Name) and any(w.upper() in t.id for w in ('GARBAGE', 'JUNK')):
                    self.garbage_consts.append((t.id, node.lineno, ast.unparse(node.value)))
        self.generic_visit(node)

    def visit_Call(self, node):
        p = _is_producer(node)
        if p is not None:
            funcs = [s for s in self.stack]
            inner = None
            for s in reversed(funcs):
                if s[:1].islower() or s.startswith('_') or s.startswith('setUp'):
                    inner = s
                    break
            if inner is None:
                role = 'module'
            elif inner.startswith('test'):
                role = 'test'
            else:
                role = 'helper'
            self.calls.append((role, '.'.join(funcs) or '<module>', p, node.lineno))
        self.generic_visit(node)


def scan(tree, detail=False):
    root = os.path.join(tree, 'tests')
    per_file = {}
    for dp, _, fns in os.walk(root):
        for fn in sorted(fns):
            if not fn.endswith('.py'):
                continue
            path = os.path.join(dp, fn)
            src = open(path).read()
            v = Visitor()
            v.visit(ast.parse(src))
            per_file[os.path.relpath(path, tree)] = v
    tot = collections.Counter()
    print('%-52s %6s %6s %6s  %s' % ('file', 'helper', 'test', 'module', 'garbage helpers / constants'))
    for path in sorted(per_file):
        v = per_file[path]
        c = collections.Counter(r for r, *_ in v.calls)
        tot.update(c)
        if not v.calls and not v.garbage_defs:
            continue
        g = ', '.join('%s:%d' % x for x in v.garbage_defs)
        g += (' | ' if g and v.garbage_consts else '') + ', '.join('%s=%s' % (n, val) for n, _, val in v.garbage_consts)
        print('%-52s %6d %6d %6d  %s' % (path, c['helper'], c['test'], c['module'], g))
    print('TOTAL producer calls: helper %d, test %d, module %d' % (tot['helper'], tot['test'], tot['module']))
    helpers = collections.Counter()
    by_prod = collections.Counter()
    for path, v in per_file.items():
        for role, func, p, line in v.calls:
            by_prod[(role, p.split('.')[-1])] += 1
            if role == 'helper':
                helpers[(path, func)] += 1
    print('helpers that call a producer: %d (in %d files)' % (len(helpers), len({p for p, _ in helpers})))
    print('by producer (role, name): ' + ', '.join('%s/%s %d' % (r, n, k) for (r, n), k in sorted(by_prod.items())))
    print('files with a garbage helper or constant: %d'
          % sum(1 for v in per_file.values() if v.garbage_defs or v.garbage_consts))
    if detail:
        for (path, func), k in sorted(helpers.items()):
            print('  helper %s::%s  %d' % (path, func, k))


if __name__ == '__main__':
    scan(sys.argv[1], '--detail' in sys.argv)
