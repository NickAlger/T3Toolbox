"""K6 part T's ``ast`` diff: every node part T changes in a test file is a call of a K6 function (its function, its
arguments) or a dict of the kind-first functions that such a call reads.

    python ast_diff.py TREE_A TREE_T FILE...

Both trees' ASTs are normalized, then compared by ``ast.dump`` (no line numbers):
- a call of today's name ``f(kind, *rest)`` becomes ``K6(*rest)``; a call of a kind-first name, or of a subscript of a
  dict of them (``D[kind](...)``), ``K6(*args)``; ``entries_data_block_norms(y) if kind == 'entries' else
  D[kind](order, y)`` becomes ``K6(order, y)`` (today's ``data_block_norms(kind, order, y)``);
- an assignment of a dict of the kind-first functions (a module's or a function's) is dropped.
Anything else that differs is printed. The kinds themselves are not compared here: the value witness shows them.
A string constant that holds a script (``test_jax_absent``) is parsed and normalized the same way.
"""
import ast
import sys

OLD = {'derivatives_to_taylor', 'taylor_to_derivatives', 'data_block_norms', 'rescale_direction', 'rescale_coordinates'}
NEW = {'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
       'apply_taylor_to_derivatives', 'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms',
       'probe_rescale_direction', 'apply_rescale_direction', 'probe_rescale_coordinates', 'apply_rescale_coordinates'}


def _name(f):
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def _is_new_dict(node):
    return (isinstance(node, ast.Dict) and node.values and
            all(_name(v) in NEW for v in node.values)) or \
        (isinstance(node, ast.Call) and _name(node.func) == 'dict' and node.args and   # dict(D, entries=lambda: today's)
         isinstance(node.args[0], ast.Name))


DICT_NAMES = set()
IF_SPLITS = []


def _is_k6_func(f):
    if _name(f) in NEW:
        return True
    if isinstance(f, ast.Subscript):
        return _is_new_dict(f.value) or (isinstance(f.value, ast.Name) and f.value.id in DICT_NAMES)
    return False


class Normalize(ast.NodeTransformer):

    def visit_Call(self, node):
        self.generic_visit(node)
        if _name(node.func) in OLD and node.args:
            rest = node.args[1:]
            if (_name(node.func) == 'data_block_norms' and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == 'entries' and ast.dump(rest[0]) == ast.dump(ast.Tuple([], ast.Load()))):
                rest = rest[1:]                         # entries_data_block_norms(y): the entries kind's () dropped
            return ast.Call(func=ast.Name('K6', ast.Load()), args=rest, keywords=node.keywords)
        if _is_k6_func(node.func):
            return ast.Call(func=ast.Name('K6', ast.Load()), args=node.args, keywords=node.keywords)
        return node

    def visit_IfExp(self, node):
        self.generic_visit(node)
        if (isinstance(node.body, ast.Call) and isinstance(node.orelse, ast.Call) and
                _name(node.body.func) == 'K6' and _name(node.orelse.func) == 'K6'):
            return node.orelse
        return node

    def visit_If(self, node):
        self.generic_visit(node)                # if kind == 'entries': today's call; else: the kind-first one
        if (isinstance(node.test, ast.Compare) and isinstance(node.test.comparators[0], ast.Constant)
                and node.test.comparators[0].value == 'entries' and node.orelse
                and ast.dump(ast.Module(node.body, [])) == ast.dump(ast.Module(node.orelse, []))):
            IF_SPLITS.append(node.lineno)
            return node.body
        return node

    def visit_Assign(self, node):
        self.generic_visit(node)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in DICT_NAMES:
            return None
        if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple)
                and all(isinstance(t, ast.Name) and t.id in DICT_NAMES for t in node.targets[0].elts)):
            return None
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str) and '\nimport ' in node.value:       # a subprocess script
            try:
                tree = ast.parse(node.value)
            except SyntaxError:
                return node
            return ast.Constant('SCRIPT:' + ast.dump(Normalize().visit(tree)))
        return node


def collect_dict_names(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if _is_new_dict(node.value):
                DICT_NAMES.add(node.targets[0].id)


def normalized(path):
    tree = ast.parse(open(path).read())
    collect_dict_names(tree)
    return Normalize().visit(tree)


def main(a_root, t_root, files):
    bad = 0
    for f in files:
        DICT_NAMES.clear()
        collect_dict_names(ast.parse(open('%s/%s' % (t_root, f)).read()))
        a = Normalize().visit(ast.parse(open('%s/%s' % (a_root, f)).read()))
        del IF_SPLITS[:]
        t = Normalize().visit(ast.parse(open('%s/%s' % (t_root, f)).read()))
        note = '(dicts: %s%s)' % (', '.join(sorted(DICT_NAMES)) or '-',
                                  '; entries split in a script: %d' % len(IF_SPLITS) if IF_SPLITS else '')
        if ast.dump(a) == ast.dump(t):
            print('%-40s the same after normalizing %s' % (f, note))
            continue
        bad += 1
        print('%-40s DIFFERS %s' % (f, note))
        for i, (x, y) in enumerate(zip(a.body, t.body)):
            if ast.dump(x) != ast.dump(y):
                print('   statement %d at line %s / %s' % (i, getattr(x, 'lineno', '?'), getattr(y, 'lineno', '?')))
    return bad


if __name__ == '__main__':
    sys.exit(1 if main(sys.argv[1], sys.argv[2], sys.argv[3:]) else 0)
