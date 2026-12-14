#!/usr/bin/env python3
"""K4, fourth reviewer: K3's `r2_astdiff.py` (test files unit by unit on the AST; EQUAL / MECHANICAL / OTHER / GONE /
NEW; for every OTHER test unit the counts of assertions, subTests, literal cases and the assertRaises types and
regexes before and after) with K4's containers normalized away instead of K3's:

  PackedVectors.pack(x, ...) and <mod>.PackedVectors.pack(x, ...)   -> x     (any N=, order=)
  PackedVectors(x, sizes), <mod>.PackedVectors(x, sizes)            -> x
  <expr>.unpack()                                                   -> <expr>
  <expr>.pack(N=...) / <expr>.pack()   (the frontend batch's)       -> <expr>
  F.frontend_batch(b, ...) / frontend_batch(b, ...)                 -> b
  packing.pack_index(i)                                             -> i
  fitting.LeastSquaresBatch(...)                                    -> LeastSquaresBatch(...)
  the harnesses' own wrappers _pv(x, ...), _packed(x, ...), _ragged(x) -> x
Everything else (an argument dropped, another sample, a comparison changed, an exception type) stays OTHER and is
printed, both sides unparsed, to be read by hand. MECHANICAL is "the same test once the container is ignored"; it
does NOT say the right N or order was passed (the witness's values do).

    python3 r4_astdiff.py OLDROOT NEWROOT [--files tests/a.py ...] [--show MECHANICAL]
"""
import ast
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k3', 'reviewer_tools'))
import r2_astdiff  # noqa: E402

_WRAPPERS = {'frontend_batch', 'pack_index', '_pv', '_packed', '_ragged'}


class NormalizeK4(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if isinstance(f, ast.Attribute):
            owner = ast.unparse(f.value)
            if f.attr == 'pack' and owner.split('.')[-1] == 'PackedVectors' and node.args:
                return node.args[0]
            if f.attr == 'PackedVectors' and node.args:
                return node.args[0]
            if f.attr in ('unpack',) and not node.args and not node.keywords:
                return f.value
            if f.attr == 'pack' and not node.args:                    # batch.pack(N=...) / batch.pack()
                return f.value
            if f.attr in _WRAPPERS and node.args:
                return node.args[0]
            if f.attr == 'LeastSquaresBatch':
                node.func = ast.Name(id='LeastSquaresBatch', ctx=ast.Load())
                return node
        elif isinstance(f, ast.Name):
            if f.id == 'PackedVectors' and node.args:
                return node.args[0]
            if f.id in _WRAPPERS and node.args:
                return node.args[0]
        return node


def norm(node):
    import copy
    return ast.dump(NormalizeK4().visit(copy.deepcopy(node)), annotate_fields=False, include_attributes=False)


if __name__ == '__main__':
    r2_astdiff.norm = norm
    r2_astdiff.main()
