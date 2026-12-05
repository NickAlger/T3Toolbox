#!/usr/bin/env python3
"""K3 reviewer: a static scan of what K3 touches, on any tree (no import of the library).

    python3 k3_scan.py <tree-root> [--json OUT.json] [--section A|B|C|D] [--list A_array|A_unknown|...]

Reads every .py file under t3toolbox/, tests/, examples/ (the code AND the doctest examples in every string literal),
and the ```python blocks of docs/*.md and docs/contributor/*.md (the >>> sessions). Sections:

  A  every call that takes an ENTRIES INDEX (frontend methods, backend functions, the engine and the dense reference
     with kind 'entries', the batch, the checkers, index_to_one_hot, the old optimizer call form), with the index
     argument classified by its expression: 'array' (one array, (d,)+W: breaks in K3), 'seq' (a tuple or a list, or a
     function returning one: np.nonzero, np.unravel_index, tuple(...)), 'scalar-seq' (a literal of ints), 'unknown'
     (an attribute, a parameter, a loop variable: read by hand or by the dynamic witness). A Name is resolved through
     its last assignment above the call in the same function (one level of aliasing, then recursively).
     Also: calls whose kind is a variable (a loop over the kinds) that may be 'entries': listed as 'kind-variable'.
  B  every reference to the old checkers and helpers K3 replaces or changes: jets.check_sample, check_data,
     _check_of_type_of_z, jets._require_input_jets, _as_index, _sample_shape, index_to_one_hot, ut3._check_sample;
     code (ast) and text (every file incl. .md/.rst/.txt; docstrings and comments).
  C  the ragged layer's surface that takes a per-mode object (by parameter name), per module: the list the refusal
     table (k3_refusals.py) must cover.
  D  reads of a container's shape on a per-mode object: np.shape(X), np.ndim(X), X.shape / X.ndim / X.dtype,
     np.shape(X[0]), X[0].shape, len(X) on names that hold a sample, an index or a probe object of the type of z, in
     the sampling and fitting modules and the two ragged frontends.
Exit 0 always; the record is the output.
"""
import argparse
import ast
import collections
import json
import os
import re
import sys

PY_DIRS = ('t3toolbox', 'tests', 'examples')
MD_GLOBS = ('docs', os.path.join('docs', 'contributor'))

# ---------------------------------------------------------------------------------------------------------- A: table
# callee name -> (positional index of the entries index, keyword name). Methods are matched by attribute name.
INDEX_ARG = {
    # frontend (TuckerTensorTrain, T3Tangent, the uniform twins); static methods take it first or after the frame
    'entries': (0, 'index'),
    'entries_corewise_transpose': (0, 'index'),
    'entries_corewise_tangent': (0, 'index'),
    'entries_corewise_hessian': (0, 'index'),
    'entries_ambient_transpose': (0, 'index'),
    'entries_transpose': (1, 'index'),
    # backend
    't3_entries': (1, 'index'),
    't3_entries_ambient_transpose': (0, 'index'),
    'tv_entries': (2, 'index'),
    'tv_entries_transpose': (1, 'index'),
    't3_entries_corewise_tangent': (1, 'index'),
    't3_entries_corewise_transpose': (1, 'index'),
    't3_entries_corewise_hessian': (1, 'index'),
    'ut3_entries': (1, 'index'),
    'ut3_entries_corewise_tangent': (1, 'index'),
    'ut3_entries_corewise_transpose': (1, 'index'),
    'ut3_entries_corewise_hessian': (1, 'index'),
    'utv_entries': (2, 'index'),
    'utv_entries_transpose': (1, 'index'),
    'dense_entries': (1, 'index'),
    'index_to_one_hot': (0, 'index'),
    'pack_index': (0, 'index'),
    'unpack_index': (0, 'index'),
    'check_index': (0, 'index'),
    'check_entries_data': (1, 'index'),
    'check_entries_full_weight': (1, 'index'),
    '_uniform_index': (0, 'index'),
}
# calls whose kind is an argument: (position of the kind, position of the sample, keyword of the sample)
KIND_ARG = {
    'sampling_variables': (0, 2, 'sample'),
    'computed_names': (0, 2, 'sample'),
    'LeastSquaresBatch': (0, 2, 'sample'),
    'check_sample': (0, 2, 'sample'),
    'check_data': (0, 2, 'sample'),
    '_check_of_type_of_z': (0, 2, 'sample'),
    'pack_sample': (0, 2, 'sample'),
    # the old optimizer call form: (geometry, kind, sample, data, x0, ...)
    'newton_cg': (1, 2, 'sample'),
    'gradient_descent': (1, 2, 'sample'),
    'mc_sgd': (1, 2, 'sample'),
    'adam': (1, 2, 'sample'),
    '_old_fit': (0, 1, 'sample'),
}
SDEF_PREFIXES = ('sdef.', 'sampling_definitions.')     # the dense reference: f(kind, frame, sample, ...)

ARRAY_CALLS = {'array', 'asarray', 'stack', 'zeros', 'ones', 'full', 'empty', 'vstack', 'column_stack', 'row_stack',
               'concatenate', 'argwhere', 'zeros_like', 'ones_like', 'full_like', 'pack_index', 'broadcast_to',
               'reshape', 'astype', 'copy', 'ascontiguousarray', 'moveaxis', 'transpose', 'flip', 'randint',
               'device_put', 'take'}
SEQ_CALLS = {'nonzero', 'unravel_index', 'tuple', 'list', 'unpack_index', 'meshgrid', 'indices_tuple', 'zip'}
PER_MODE_NAMES = {'sample', 'index', 'ww', 'y', 'value', 'full_weight', 'idx', 'r', 'c', 'Jp', 'vectors', 'data',
                  'main', 'sample_b', 'val_sample'}
# reads of a shape off a container (section D): the modules where it matters
D_MODULES = ('t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/sampling_steps.py',
             't3toolbox/backend/jets.py', 't3toolbox/backend/fitting.py', 't3toolbox/backend/uniform_fitting.py',
             't3toolbox/backend/data_preparation.py', 't3toolbox/backend/probing.py', 't3toolbox/backend/apply.py',
             't3toolbox/backend/entries.py', 't3toolbox/backend/sampling_definitions.py',
             't3toolbox/tucker_tensor_train.py', 't3toolbox/manifold.py', 't3toolbox/fitting.py',
             't3toolbox/optimizers.py', 't3toolbox/backend/optimizers.py', 't3toolbox/backend/optimizer_display.py')
OLD_NAMES = ('check_sample', 'check_data', '_check_of_type_of_z', '_require_input_jets', '_as_index', '_sample_shape',
             'index_to_one_hot', '_check_sample', '_check_against_z')
C_PARAMS = {'ww', 'sample', 'index', 'y', 'c', 'full_weight', 'Jp', 'r', 'vectors', 'held'}
C_MODULES = ('t3toolbox/backend/probing.py', 't3toolbox/backend/apply.py', 't3toolbox/backend/entries.py',
             't3toolbox/tucker_tensor_train.py', 't3toolbox/manifold.py', 't3toolbox/backend/jets.py',
             't3toolbox/backend/data_preparation.py', 't3toolbox/backend/sampling_definitions.py',
             't3toolbox/backend/sampling_variables.py', 't3toolbox/backend/fitting.py')


# --------------------------------------------------------------------------------------------------------- sources
class Source:
    def __init__(self, path, rel, code, line0, origin):
        self.path, self.rel, self.code, self.line0, self.origin = path, rel, code, line0, origin


def _doctest_code(text):
    '''The >>> / ... lines of a docstring or page, as code, with a map from code line to text line.'''
    lines, where = [], []
    for k, line in enumerate(text.split('\n')):
        s = line.strip()
        if s.startswith('>>> ') or s == '>>>':
            lines.append(s[4:])
            where.append(k)
        elif (s.startswith('... ') or s == '...') and lines:
            lines.append(s[4:])
            where.append(k)
    return lines, where


def _parse_lenient(lines):
    '''Parse a doctest session; on a syntax error, statement by statement (a >>> line with its ... lines).'''
    try:
        return [(ast.parse('\n'.join(lines)), 0)]
    except SyntaxError:
        pass
    out, block, start = [], [], 0
    for k, line in enumerate(lines + [None]):
        if line is None or (block and not line.startswith((' ', '\t', ')', ']', '}')) and not _continues(block)):
            if block:
                try:
                    out.append((ast.parse('\n'.join(block)), start))
                except SyntaxError:
                    pass
            block, start = [], k
        if line is not None:
            block.append(line)
    return out


def _continues(block):
    text = '\n'.join(block)
    return text.count('(') > text.count(')') or text.count('[') > text.count(']') or text.rstrip().endswith('\\')


def sources(root):
    for d in PY_DIRS:
        for dirpath, _, files in os.walk(os.path.join(root, d)):
            if '__pycache__' in dirpath:
                continue
            for f in sorted(files):
                if not f.endswith('.py'):
                    continue
                path = os.path.join(dirpath, f)
                rel = os.path.relpath(path, root)
                text = open(path, encoding='utf-8').read()
                try:
                    tree = ast.parse(text)
                except SyntaxError:
                    continue
                yield Source(path, rel, tree, 0, 'code')
                for node in ast.walk(tree):                    # doctests in every string literal
                    if isinstance(node, ast.Constant) and isinstance(node.value, str) and '>>>' in node.value:
                        lines, where = _doctest_code(node.value)
                        for sub, start in _parse_lenient(lines):
                            yield Source(path, rel, sub, node.lineno + (where[start] if where else 0), 'doctest')
    for d in MD_GLOBS:
        full = os.path.join(root, d)
        if not os.path.isdir(full):
            continue
        for f in sorted(os.listdir(full)):
            if not f.endswith(('.md', '.rst')):
                continue
            path = os.path.join(full, f)
            rel = os.path.relpath(path, root)
            text = open(path, encoding='utf-8').read()
            lines, where = _doctest_code(text)                  # every >>> session of the page, fenced or not
            for sub, start in _parse_lenient(lines):
                yield Source(path, rel, sub, (where[start] if where else 0), 'page')


# -------------------------------------------------------------------------------------------------------- helpers
def callee_name(func):
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def dotted(func):
    try:
        return ast.unparse(func)
    except Exception:
        return '?'


def scopes_of(tree):
    '''(function or module node, its body statements in order) for every scope, to resolve names locally.'''
    out = [tree]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            out.append(node)
    return out


def parents(tree):
    par = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            par[child] = node
    return par


def enclosing(node, par, types):
    while node in par:
        node = par[node]
        if isinstance(node, types):
            return node
    return None


def assignments_in(scope):
    '''name -> [(line, value node)] for simple assignments within a scope (not into nested functions).'''
    out = collections.defaultdict(list)
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)) and node is not scope:
            continue
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id].append((node.lineno, node.value))
                elif isinstance(t, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List)) \
                        and len(t.elts) == len(node.value.elts):
                    for tt, vv in zip(t.elts, node.value.elts):
                        if isinstance(tt, ast.Name):
                            out[tt.id].append((node.lineno, vv))
        elif isinstance(node, (ast.For, ast.comprehension)):
            for n in ast.walk(node.target):
                if isinstance(n, ast.Name):
                    out[n.id].append((getattr(node, 'lineno', 0), 'loop'))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            out[node.target.id].append((node.lineno, node.value))
        stack.extend(ast.iter_child_nodes(node))
    return out


def classify(expr, assigns, line, depth=0):
    '''array | seq | scalar-seq | unknown, with a short reason.'''
    if depth > 6:
        return 'unknown', 'deep'
    if isinstance(expr, (ast.Tuple, ast.List)):
        if all(isinstance(e, ast.Constant) or (isinstance(e, ast.UnaryOp) and isinstance(e.operand, ast.Constant))
               for e in expr.elts):
            return 'scalar-seq', 'literal of numbers'
        return 'seq', 'literal %s' % type(expr).__name__.lower()
    if isinstance(expr, ast.Call):
        name = callee_name(expr.func)
        if name in SEQ_CALLS:
            return 'seq', name
        if name == 'where' and len(expr.args) == 1:
            return 'seq', 'where(cond)'
        if name in ARRAY_CALLS:
            return 'array', name
        if name in ('choice', 'integers', 'randint'):
            return 'array', name
        return 'unknown', 'call %s' % name
    if isinstance(expr, ast.Name):
        hits = [(ln, v) for ln, v in assigns.get(expr.id, ()) if ln <= line]
        if not hits:
            return 'unknown', 'name %s (a parameter or a global)' % expr.id
        ln, v = max(hits, key=lambda h: h[0])
        if v == 'loop':
            return 'unknown', 'loop variable %s' % expr.id
        kind, why = classify(v, assigns, ln, depth + 1)
        return kind, '%s = %s' % (expr.id, why)
    if isinstance(expr, ast.Attribute):
        if expr.attr == 'T':
            return 'array', '.T'
        return 'unknown', 'attribute .%s' % expr.attr
    if isinstance(expr, ast.Subscript):
        return 'unknown', 'subscript'
    if isinstance(expr, ast.Starred):
        return 'unknown', 'starred'
    if isinstance(expr, ast.BinOp):
        return 'array', 'arithmetic'
    return 'unknown', type(expr).__name__


def arg_of(call, pos, kw):
    for k in call.keywords:
        if k.arg == kw:
            return k.value
    if pos is not None and pos < len(call.args) and not any(isinstance(a, ast.Starred) for a in call.args[:pos + 1]):
        return call.args[pos]
    return None


def kind_value(call, pos):
    for k in call.keywords:
        if k.arg == 'kind':
            return k.value
    if pos < len(call.args):
        return call.args[pos]
    return None


def is_entries(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.lower() in (
        'entries', 'entries_derivatives')


# --------------------------------------------------------------------------------------------------------- scan A
def scan_A(root):
    rows = []
    for src in sources(root):
        par = parents(src.code)
        assigns_by_scope = {}
        for node in ast.walk(src.code):
            if not isinstance(node, ast.Call):
                continue
            name = callee_name(node.func)
            full = dotted(node.func)
            scope = enclosing(node, par, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) or src.code
            if scope not in assigns_by_scope:
                assigns_by_scope[scope] = assignments_in(scope)
            assigns = assigns_by_scope[scope]
            func = enclosing(node, par, (ast.FunctionDef, ast.AsyncFunctionDef))
            cls = enclosing(node, par, (ast.ClassDef,))
            where = '%s::%s' % (cls.name if cls else '', func.name if func else '<module>')
            line = src.line0 + node.lineno if src.origin != 'code' else node.lineno
            expr = None
            how = None
            if name in INDEX_ARG and not (name == 'entries' and isinstance(node.func, ast.Name)):
                pos, kw = INDEX_ARG[name]
                if name == 'entries_transpose' and full.split('.')[0] in ('self',):
                    pos = 0
                expr = arg_of(node, pos, kw)
                how = 'callee'
            elif name in KIND_ARG or full.startswith(SDEF_PREFIXES):
                kpos, spos, skw = KIND_ARG.get(name, (0, 2, 'sample'))
                kv = kind_value(node, kpos)
                if kv is None:
                    continue
                if is_entries(kv):
                    expr = arg_of(node, spos, skw)
                    how = 'kind'
                elif isinstance(kv, ast.Name) and kv.id in ('kind', 'k', 'kinds', 'base'):
                    rows.append(dict(file=src.rel, line=line, origin=src.origin, where=where, callee=full,
                                     cls='kind-variable', why='kind=%s' % kv.id, expr=''))
                    continue
                else:
                    continue
            else:
                continue
            if expr is None:
                rows.append(dict(file=src.rel, line=line, origin=src.origin, where=where, callee=full,
                                 cls='unknown', why='argument not found (%s)' % how, expr=''))
                continue
            c, why = classify(expr, assigns, node.lineno)
            rows.append(dict(file=src.rel, line=line, origin=src.origin, where=where, callee=full, cls=c, why=why,
                             expr=ast.unparse(expr)[:90]))
    return rows


# --------------------------------------------------------------------------------------------------------- scan B
def scan_B(root):
    code, text = [], []
    pat = re.compile(r'\b(%s)\b' % '|'.join(OLD_NAMES))
    for src in sources(root):
        if src.origin != 'code':
            continue
        for node in ast.walk(src.code):
            if isinstance(node, ast.Attribute) and node.attr in OLD_NAMES:
                code.append(dict(file=src.rel, line=node.lineno, name=node.attr, expr=ast.unparse(node)[:80]))
            elif isinstance(node, ast.Name) and node.id in OLD_NAMES:
                code.append(dict(file=src.rel, line=node.lineno, name=node.id, expr=node.id))
            elif isinstance(node, (ast.FunctionDef,)) and node.name in OLD_NAMES:
                code.append(dict(file=src.rel, line=node.lineno, name=node.name, expr='def ' + node.name))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in OLD_NAMES:
                code.append(dict(file=src.rel, line=node.lineno, name=node.value, expr='string %r' % node.value))
    for dirpath, _, files in os.walk(root):
        if any(p in dirpath for p in ('.git', '__pycache__', 'dev', '_build', 'sphinx', 'node_modules')):
            continue
        for f in files:
            if not f.endswith(('.py', '.md', '.rst', '.txt', '.tex')):
                continue
            path = os.path.join(dirpath, f)
            try:
                lines = open(path, encoding='utf-8').read().split('\n')
            except UnicodeDecodeError:
                continue
            for k, line in enumerate(lines, 1):
                for m in pat.finditer(line):
                    text.append(dict(file=os.path.relpath(path, root), line=k, name=m.group(1),
                                     text=line.strip()[:110]))
    return code, text


# --------------------------------------------------------------------------------------------------------- scan C
def scan_C(root):
    rows = []
    for mod in C_MODULES:
        path = os.path.join(root, mod)
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path, encoding='utf-8').read())
        par = parents(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or node.name.startswith('__'):
                continue
            params = [a.arg for a in node.args.args + node.args.kwonlyargs]
            hit = [p for p in params if p in C_PARAMS]
            if not hit:
                continue
            cls = enclosing(node, par, (ast.ClassDef,))
            public = not node.name.startswith('_') and (cls is None or not cls.name.startswith('_'))
            rows.append(dict(file=mod, line=node.lineno, func=('%s.' % cls.name if cls else '') + node.name,
                             params=hit, public=public))
    return rows


# --------------------------------------------------------------------------------------------------------- scan D
def scan_D(root):
    rows = []
    for mod in D_MODULES:
        path = os.path.join(root, mod)
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path, encoding='utf-8').read())
        par = parents(tree)
        for node in ast.walk(tree):
            what = None
            if isinstance(node, ast.Call) and callee_name(node.func) in ('shape', 'ndim', 'len', 'size') \
                    and dotted(node.func) in ('np.shape', 'np.ndim', 'len', 'np.size', 'xnp.shape', 'jnp.shape'):
                if node.args:
                    a = node.args[0]
                    if isinstance(a, ast.Name) and a.id in PER_MODE_NAMES:
                        what = '%s(%s)' % (dotted(node.func), a.id)
                    elif isinstance(a, ast.Subscript) and isinstance(a.value, ast.Name) and a.value.id in \
                            PER_MODE_NAMES and isinstance(a.slice, ast.Constant):
                        what = '%s(%s[%r])' % (dotted(node.func), a.value.id, a.slice.value)
                    elif isinstance(a, ast.Attribute) and a.attr in ('sample', 'y', 'full_weight'):
                        what = '%s(%s)' % (dotted(node.func), ast.unparse(a))
            elif isinstance(node, ast.Attribute) and node.attr in ('shape', 'ndim', 'dtype'):
                v = node.value
                if isinstance(v, ast.Name) and v.id in PER_MODE_NAMES:
                    what = '%s.%s' % (v.id, node.attr)
                elif isinstance(v, ast.Subscript) and isinstance(v.value, ast.Name) and v.value.id in PER_MODE_NAMES:
                    what = '%s.%s' % (ast.unparse(v), node.attr)
                elif isinstance(v, ast.Attribute) and v.attr in ('sample',):
                    what = '%s.%s' % (ast.unparse(v), node.attr)
            if what:
                func = enclosing(node, par, (ast.FunctionDef,))
                rows.append(dict(file=mod, line=node.lineno, func=func.name if func else '<module>', read=what))
    seen, out = set(), []
    for r in rows:
        key = (r['file'], r['line'], r['read'])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return sorted(out, key=lambda r: (r['file'], r['line']))


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--json')
    ap.add_argument('--list', help='print the rows of one class of section A (array, unknown, seq, scalar-seq, '
                                   'kind-variable), or B_code, B_text, C, D')
    args = ap.parse_args()
    A = scan_A(args.root)
    Bc, Bt = scan_B(args.root)
    C = scan_C(args.root)
    D = scan_D(args.root)
    if args.json:
        json.dump(dict(A=A, B_code=Bc, B_text=Bt, C=C, D=D), open(args.json, 'w'), indent=1)
    if args.list:
        rows = {'B_code': Bc, 'B_text': Bt, 'C': C, 'D': D}.get(args.list) or [r for r in A if r['cls'] == args.list]
        for r in rows:
            print('  '.join('%s' % v for v in r.values()))
        return
    print('== A: calls taking an entries index (%d)' % len(A))
    by = collections.Counter(r['cls'] for r in A)
    print('   by class:', dict(by))
    for origin in ('code', 'doctest', 'page'):
        sub = [r for r in A if r['origin'] == origin]
        print('   %-8s by top dir:' % origin, dict(collections.Counter(
            (r['file'].split(os.sep)[0], r['cls']) for r in sub)))
    tests = collections.defaultdict(set)
    for r in A:
        if r['file'].startswith('tests') and r['origin'] == 'code' and r['cls'] in ('array', 'unknown'):
            tests[r['cls']].add((r['file'], r['where']))
    print('   test scopes with an array index: %d; with an unknown one: %d (by hand or by the witness)'
          % (len(tests['array']), len(tests['unknown'])))
    files = collections.Counter(r['file'] for r in A if r['cls'] == 'array')
    print('   files with an array index:', len(files))
    for f, n in sorted(files.items()):
        print('      %4d  %s' % (n, f))
    print('   module doctests (array):', sorted({(r['file'], r['line']) for r in A
                                                   if r['origin'] == 'doctest' and r['cls'] == 'array'}))
    print('   pages (array):', sorted({(r['file'], r['line']) for r in A
                                        if r['origin'] == 'page' and r['cls'] == 'array'}))
    print('   examples (array or unknown):', sorted({(r['file'], r['line'], r['cls']) for r in A
                                                     if r['file'].startswith('examples')
                                                     and r['cls'] in ('array', 'unknown')}))
    print('== B: references to the old checkers and helpers: code %d, text %d' % (len(Bc), len(Bt)))
    print('   code by (top, name):', dict(collections.Counter((r['file'].split(os.sep)[0], r['name']) for r in Bc)))
    print('   text by (top, name):', dict(collections.Counter((r['file'].split(os.sep)[0], r['name']) for r in Bt)))
    print('== C: ragged-layer functions taking a per-mode object: %d (%d public)'
          % (len(C), sum(r['public'] for r in C)))
    print('   by module:', dict(collections.Counter(r['file'] for r in C)))
    print('== D: shape reads on a per-mode object: %d' % len(D))
    print('   by module:', dict(collections.Counter(r['file'] for r in D)))


if __name__ == '__main__':
    main()
