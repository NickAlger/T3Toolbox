#!/usr/bin/env python3
"""K4 second reviewer: a static cross-check of round 1's F14 (tests that stay green after K4 without testing their
subject, because K4's container refusal answers first under the same exception type).

    python3 r2_masked_scan.py ROOT [--all]

Lists every `assertRaises` / `assertRaisesRegex` (context-manager and call forms) in ROOT/tests whose expected
exception is TypeError (or a tuple holding it, or Exception) and whose guarded code calls a name K4 puts a container
refusal in front of: the uniform sampling methods, `unscale_coordinates`, `local_model`, the four optimizers,
`LeastSquaresBatch(...)`, `prepare_batch`, `data_metric`, `pack`. Each such site is a candidate: on K4's tree its
TypeError may now be the container's (U1 to U3, I1 to I3, B1 to B4, E1, E2, E5) and not the one the test means. The
implementer's dynamic shim (`k4/proto_edit_r2.py --shim`) lists the nodes where a K4 refuser actually raised; this scan
is the independent list to hold it against (calls through a local name, a lambda or a helper, are listed as
INDIRECT and read by hand) (a candidate the shim does not list was answered by its own subject; a
shim node this scan misses is a helper-mediated call). `--all` also lists ValueError sites (U4, U5, E3, E4, B5, B6
answer before a later ValueError of the subject).
"""
import ast
import os
import sys

NAMES = {'probe', 'apply', 'entries', 'probe_corewise_transpose', 'apply_corewise_transpose',
         'entries_corewise_transpose', 'probe_corewise_tangent', 'apply_corewise_tangent', 'entries_corewise_tangent',
         'probe_corewise_hessian', 'apply_corewise_hessian', 'entries_corewise_hessian', 'probe_transpose',
         'apply_transpose', 'entries_transpose', 'unscale_coordinates', 'local_model', 'newton_cg', 'mc_sgd', 'adam',
         'gradient_descent', 'LeastSquaresBatch', 'prepare_batch', 'data_metric', 'pack', 'take', 'check'}


BUILTIN_CALLS = {'len', 'tuple', 'list', 'dict', 'range', 'zip', 'int', 'float', 'str', 'print', 'type',
                 'isinstance', 'getattr', 'sorted', 'enumerate', 'map', 'sum', 'max', 'min', 'abs', 'bool'}


def exc_names(node):
    if isinstance(node, ast.Tuple):
        return {n for e in node.elts for n in exc_names(e)}
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    return set()


def called(nodes):
    out = []
    for n in nodes:
        for c in ast.walk(n):
            if isinstance(c, ast.Call):
                f = c.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
                if name in NAMES:
                    out.append((c.lineno, name))
                elif isinstance(f, ast.Name) and f.id not in BUILTIN_CALLS:
                    out.append((c.lineno, 'INDIRECT:' + f.id))     # a lambda or a helper: read by hand
    return out


def scan(path, want):
    src = open(path).read()
    tree = ast.parse(src)
    lines = src.splitlines()
    hits = []
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for fn in funcs:
        for node in ast.walk(fn):
            if isinstance(node, ast.With):
                for item in node.items:
                    ce = item.context_expr
                    if (isinstance(ce, ast.Call) and isinstance(ce.func, ast.Attribute)
                            and ce.func.attr in ('assertRaises', 'assertRaisesRegex') and ce.args
                            and exc_names(ce.args[0]) & want):
                        for ln, name in called(node.body):
                            hits.append((node.lineno, fn.name, '/'.join(sorted(exc_names(ce.args[0]))), name,
                                         lines[ln - 1].strip()[:100]))
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr in ('assertRaises', 'assertRaisesRegex') and len(node.args) >= 2
                  and exc_names(node.args[0]) & want):
                rest = node.args[2:] if node.func.attr == 'assertRaisesRegex' else node.args[1:]
                tgt = rest[0] if rest else None
                name = (tgt.attr if isinstance(tgt, ast.Attribute) else getattr(tgt, 'id', None)) if tgt else None
                if name in NAMES or called(rest):
                    hits.append((node.lineno, fn.name, '/'.join(sorted(exc_names(node.args[0]))), name or 'call',
                                 lines[node.lineno - 1].strip()[:100]))
    return sorted(set(hits))


def main():
    root = sys.argv[1]
    want = {'TypeError', 'Exception'} | ({'ValueError'} if '--all' in sys.argv else set())
    total = 0
    for dirpath, _, files in sorted(os.walk(os.path.join(root, 'tests'))):
        for f in sorted(files):
            if f.endswith('.py'):
                p = os.path.join(dirpath, f)
                for ln, fn, exc, name, text in scan(p, want):
                    total += 1
                    print('%s:%d  %s  [%s] %s  | %s' % (os.path.relpath(p, root), ln, fn, exc, name, text))
    print('candidate sites: %d' % total)


if __name__ == '__main__':
    main()
