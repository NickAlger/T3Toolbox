#!/usr/bin/env python3
"""K5, second reviewer: K3's `r2_astdiff.py` (test files unit by unit on the AST: EQUAL / MECHANICAL / OTHER / GONE /
NEW; for every OTHER unit the counts of assertions, subTests, literal cases, the assertRaises types and regexes before
and after) with K5's part T conversions normalized away, on top of K4's (r4_astdiff.NormalizeK4):

  <mod>.pack_vectors(x, ...) / pack_vectors(x, ...)       -> x     (any N=, len_P=; packing's, ut3_operations', a local)
  <mod>.unpack_vectors(x, ...) / unpack_vectors(x, ...)   -> x
  <mod>.pack_if_ragged(x, ...)                            -> x
  <mod>.pack_index(x) / <mod>.pack_sample(k, o, x, N)      -> x
  <mod>.form_of(v) == 'packed'                            -> is_packed(v)   (and <mod>.is_packed(v) -> is_packed(v))
  a module alias of packing / ut3_operations              -> one name (`PK`) in attribute owners
Everything else stays OTHER and is printed both sides unparsed. MECHANICAL says the test is the same once the
container is ignored; it does NOT say the right N, len_P or mode sizes were passed (the witness's values do).

    python3 r2_astdiff.py OLDROOT NEWROOT [--files tests/a.py ...] [--show MECHANICAL]
"""
import ast
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', '..', 'k4', 'reviewer_tools'))
sys.path.insert(0, os.path.join(_HERE, '..', '..', 'k3', 'reviewer_tools'))
import r2_astdiff  # noqa: E402  (K3's)
import r4_astdiff  # noqa: E402

_ONE = {'pack_vectors', 'unpack_vectors', 'pack_if_ragged', 'pack_index'}
_MODS = {'packing', 'ut3_operations', 'uo', 'ut3o', 'pk', 'bpacking', 'packing_v', 'ut3_ops'}


class NormalizeK5(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
        if name in _ONE and node.args:
            return node.args[0]
        if name == 'pack_sample' and len(node.args) >= 3:
            return node.args[2]
        if name in ('is_packed',) and node.args:
            return ast.Call(func=ast.Name(id='is_packed', ctx=ast.Load()), args=node.args, keywords=[])
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        if (isinstance(node.left, ast.Call) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)
                and isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value == 'packed'):
            f = node.left.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
            if name == 'form_of' and node.left.args:
                return ast.Call(func=ast.Name(id='is_packed', ctx=ast.Load()), args=node.left.args, keywords=[])
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id in _MODS:
            node.value = ast.Name(id='PK', ctx=ast.Load())
        return node


def norm(node):
    import copy
    tree = r4_astdiff.NormalizeK4().visit(copy.deepcopy(node))
    tree = NormalizeK5().visit(tree)
    return ast.dump(tree, annotate_fields=False, include_attributes=False)


if __name__ == '__main__':
    r2_astdiff.norm = norm
    r2_astdiff.main()
