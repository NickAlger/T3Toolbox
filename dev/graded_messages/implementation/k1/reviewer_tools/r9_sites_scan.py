#!/usr/bin/env python3
"""Reviewer 9: an independent search for what k1/part4_sites.py could miss, to run on part 4's built tree.

    python3 r9_sites_scan.py ROOT [--part3 ROOT_part3]

Standard library only. ROOT holds t3toolbox/, tests/, examples/, docs/. part4_sites.py keys its KEEP table by the
callee's bare NAME, globally (a `run(..., weight=)` in any file is kept as test_sampling_typed's `run`); it sees only the
keyword `weight=`, `.weight` loads, the constant 'weight', and three deleted names. This scan lists, by file and
enclosing function:
  W=      every `weight=` keyword, with its callee, so each KEEP can be checked against the file its reason names;
  KW**    a call expanding `**name` where `name` was bound in the same function to a dict literal or dict(...) call
          holding the key `weight` (a weight passed through **kwargs);
  POS     a positional call that may carry a weight: LeastSquaresBatch with more than 4 positional arguments (a scale or
          a weight landing in y's place is caught by the constructor, more than 4 by Python), the harness's fit (> 5) and
          derivative_fit (> 6), and every call of a function of the same file whose part-3 definition had a parameter
          `weight` (--part3), with an argument at or after that parameter's position;
  STR     a string constant equal to 'weight', 'block_weight' or 'full_weight' (getattr / hasattr / setattr / a field
          tuple / a dict key), and every getattr/hasattr/setattr whose name argument is not a constant;
  ATTR    `.weight` read or written (Load, Store, Del);
  PLACED  a `full_weight=` or `block_weight=` whose value is (or is a name bound in the same function to) a call of
          blocks_to_weight, prepare_derivative_data, derivative_weight_to_taylor_weight or _canonical_weight: a placed
          one-weight form passed as one of the two weights (for apply and entries the wrong one is legal and bitwise);
  TEXT    every line of any file (code, comments, docstrings, pages' prose, examples) naming a deleted name:
          check_weight, pack_data, _pack_data_space, _arrays_of, _y_times_metric_y, _y_metric_y, _y_block_metric_y,
          and `full_weight=batch.weight` (the bridge).
"""
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1])
PART3 = pathlib.Path(sys.argv[sys.argv.index('--part3') + 1]) if '--part3' in sys.argv else None
NAMES = {'weight', 'block_weight', 'full_weight'}
PLACERS = {'blocks_to_weight', 'prepare_derivative_data', 'derivative_weight_to_taylor_weight', '_canonical_weight'}
DELETED = re.compile(r'\b(check_weight|pack_data|_pack_data_space|_arrays_of|_y_times_metric_y|_y_metric_y|'
                     r'_y_block_metric_y)\b|full_weight=batch\.weight')


def callee(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)


def scopes(tree):
    '''(qualified name, function node) for every function, and ('<module>', tree).'''
    out = [('<module>', tree)]

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = prefix + child.name
                if not isinstance(child, ast.ClassDef):
                    out.append((q, child))
                walk(child, q + '.')
            else:
                walk(child, prefix)
    walk(tree, '')
    return out


def own_nodes(fn):
    '''The nodes of a function, not of the functions nested in it.'''
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(n))


def weight_params(path):
    '''{function name: index of its parameter `weight`} in a file (positional parameters only).'''
    out = {}
    try:
        tree = ast.parse(path.read_text())
    except (SyntaxError, FileNotFoundError):
        return out
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.Lambda)):
            names = [a.arg for a in n.args.posonlyargs + n.args.args]
            if 'weight' in names and isinstance(n, ast.FunctionDef):
                i = names.index('weight')
                out[n.name] = i - (1 if names and names[0] in ('self', 'cls') else 0)
    return out


def scan_py(path, rel):
    text = path.read_text()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [('SKIP', rel, 0, '', 'cannot parse')]
    lines = text.splitlines()
    old_params = weight_params(PART3 / rel) if PART3 else {}
    rows = []

    def row(kind, scope, node, what):
        i = getattr(node, 'lineno', 0)
        rows.append((kind, rel, i, scope, what + '   | ' + (lines[i - 1].strip()[:110] if i else '')))
    for scope, fn in scopes(tree):
        bound = {}
        for n in own_nodes(fn):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                bound[n.targets[0].id] = n.value
        for n in own_nodes(fn):
            if isinstance(n, ast.Call):
                name = callee(n)
                for k in n.keywords:
                    if k.arg == 'weight':
                        row('W=', scope, n, 'callee %s' % name)
                    if k.arg is None and isinstance(k.value, ast.Name) and k.value.id in bound:
                        v = bound[k.value.id]
                        keys = set()
                        if isinstance(v, ast.Dict):
                            keys = {getattr(x, 'value', None) for x in v.keys}
                        elif isinstance(v, ast.Call) and callee(v) == 'dict':
                            keys = {kk.arg for kk in v.keywords}
                        if keys & NAMES:
                            row('KW**', scope, n, 'callee %s **%s holds %s' % (name, k.value.id, sorted(keys & NAMES)))
                    if k.arg in ('full_weight', 'block_weight'):
                        v = k.value
                        if isinstance(v, ast.Name) and v.id in bound:
                            v = bound[v.id]
                        placers = {callee(c) for c in ast.walk(v) if isinstance(c, ast.Call)} & PLACERS
                        if placers:
                            row('PLACED', scope, n, '%s= from %s' % (k.arg, sorted(placers)))
                npos = len(n.args)
                if name == 'LeastSquaresBatch' and npos > 4:
                    row('POS', scope, n, 'LeastSquaresBatch with %d positional arguments' % npos)
                if name == 'fit' and npos > 5 or name == 'derivative_fit' and npos > 6:
                    row('POS', scope, n, '%s with %d positional arguments' % (name, npos))
                if name in old_params and npos > old_params[name]:
                    row('POS', scope, n, '%s: part 3 had `weight` at position %d; %d positional given'
                        % (name, old_params[name], npos))
                if name in ('getattr', 'hasattr', 'setattr') and len(n.args) >= 2 and \
                        not isinstance(n.args[1], ast.Constant):
                    row('STR', scope, n, '%s with a computed name %s' % (name, ast.unparse(n.args[1])))
            elif isinstance(n, ast.Constant) and n.value in NAMES:
                row('STR', scope, n, repr(n.value))
            elif isinstance(n, ast.Attribute) and n.attr == 'weight':
                row('ATTR', scope, n, '%s (%s)' % (ast.unparse(n), type(n.ctx).__name__))
    return rows


def main():
    rows = []
    for sub in ('t3toolbox', 'tests', 'examples'):
        for path in sorted((ROOT / sub).rglob('*.py')):
            rel = str(path.relative_to(ROOT))
            rows.extend(scan_py(path, rel))
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or path.suffix not in ('.py', '.md', '.rst', '.txt', '.ipynb', '.tex', '.toml', '.cfg') \
                or any(p in ('dev', '.git', '_build', 'build') for p in path.relative_to(ROOT).parts):
            continue
        rel = str(path.relative_to(ROOT))
        try:
            for i, line in enumerate(path.read_text(errors='replace').splitlines(), 1):
                if DELETED.search(line):
                    rows.append(('TEXT', rel, i, '', line.strip()[:140]))
        except OSError:
            continue
    order = ('PLACED', 'KW**', 'POS', 'TEXT', 'W=', 'ATTR', 'STR', 'SKIP')
    for kind in order:
        sel = [r for r in rows if r[0] == kind]
        print('== %s: %d' % (kind, len(sel)))
        for _, rel, i, scope, what in sel:
            print('  %s:%d  %s  %s' % (rel, i, scope, what))
    ipynb = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob('*.ipynb') if '.git' not in p.parts)
    print('== notebooks (not scanned by part4_sites.py): %s' % (ipynb or 'none'))


if __name__ == '__main__':
    main()
