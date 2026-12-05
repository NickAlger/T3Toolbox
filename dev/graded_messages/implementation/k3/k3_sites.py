#!/usr/bin/env python3
"""K3's site scan (stdlib only: ``ast`` + ``doctest``): every place that K3's change of form reaches.

    python3 k3_sites.py [REPO] [--detail] [--json OUT]

Scanned: every ``.py`` under ``t3toolbox/``, ``tests/``, ``examples/`` (the code, and the ``>>>`` examples of every
string constant in it, i.e. the module doctests), and the ``>>>`` examples of ``docs/*.md``, ``docs/contributor/*.md``,
``docs/*.rst``. A doctest's statements are parsed one by one (a failed parse is listed, never skipped silently).

Families (one line per site, ``file:line [where] family callee  argument-class  argument-text``):

  INDEX    a call that takes an entries index: the frontend's ``entries*`` methods, the backend's ``t3_entries*``,
           ``tv_entries*``, ``ut3_entries*``, ``utv_entries*``, ``dense_entries``, ``index_to_one_hot``,
           ``pack_index`` / ``unpack_index`` / ``check_index``, the engine (``sampling_variables`` /
           ``computed_names`` with the literal kind ``'entries'``), the batch (``LeastSquaresBatch('entries', ...)``),
           the old checkers with ``'entries'``. The index argument is classed by its syntax:
             RAGGED   a tuple or list display, ``tuple(...)``, ``list(...)``, ``np.nonzero``/``np.where``/
                      ``np.unravel_index``/``np.indices``-free multi-index calls, ``unpack_index(...)``
             ARRAY    ``np.array``/``asarray``/``stack``/``zeros``/``ones``/``arange``/``random``/``choice``/... or a
                      ``pack_index(...)``, or an arithmetic/subscript expression on such
             NAME     a bare name or attribute (resolved only by a run: the prototype's red list says which)
  OLD      a call of ``jets.check_sample``, ``jets.check_data``, ``jets._check_of_type_of_z``,
           ``jets._require_input_jets``, ``_as_index``, the uniform frontend's ``_check_sample``
  ENGINE   (library only) a ragged-path read of a per-mode object's container or of ``value[i]`` for a shape, in the
           modules K3 touches: ``isinstance(..., (tuple, list))``, ``is_ndarray(...)``, ``is_packed(...)``,
           ``np.shape(<name>[...])``, ``np.ndim(<name>)`` on a sample or index
Exit 0; the counts are the record.
"""
import ast
import doctest
import json
import os
import re
import sys

REPO = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else \
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
DETAIL = '--detail' in sys.argv

INDEX_CALLEES = {
    # frontend methods (ragged, uniform, tangent)
    'entries', 'entries_ambient_transpose', 'entries_corewise_transpose', 'entries_corewise_tangent',
    'entries_corewise_hessian', 'entries_transpose',
    # backend
    't3_entries', 't3_entries_ambient_transpose', 'tv_entries', 'tv_entries_transpose', 't3_entries_corewise_tangent',
    't3_entries_corewise_transpose', 't3_entries_corewise_hessian', 'dense_entries',
    'ut3_entries', 'ut3_entries_corewise_tangent', 'ut3_entries_corewise_transpose', 'ut3_entries_corewise_hessian',
    'utv_entries', 'utv_entries_transpose',
    'index_to_one_hot', 'pack_index', 'unpack_index', 'check_index', 'check_entries_data',
    'check_entries_full_weight',
}
# the position of the index among the positional arguments (default 0); keyword name 'index'
INDEX_POS = {
    't3_entries': 1, 't3_entries_corewise_tangent': 1, 't3_entries_corewise_transpose': 1,
    't3_entries_corewise_hessian': 1, 'dense_entries': 1, 'ut3_entries': 1, 'ut3_entries_corewise_tangent': 1,
    'ut3_entries_corewise_transpose': 1, 'ut3_entries_corewise_hessian': 1, 'tv_entries': 2, 'tv_entries_transpose': 2,
    'utv_entries': 2, 'utv_entries_transpose': 2, 'entries_transpose': 1, 'check_entries_data': 1,
    'check_entries_full_weight': 1,
}
KIND_FIRST = {'sampling_variables': 2, 'computed_names': 2, 'LeastSquaresBatch': 2, 'check_sample': 2,
              'check_data': 2, '_check_of_type_of_z': 2, '_check_sample': 2}
OLD = {'check_sample', 'check_data', '_check_of_type_of_z', '_require_input_jets', '_as_index', '_check_sample'}
RAGGED_CALLS = {'tuple', 'list', 'nonzero', 'unravel_index', 'unpack_index', 'where', 'argwhere_T'}
ARRAY_CALLS = {'array', 'asarray', 'stack', 'zeros', 'ones', 'arange', 'randint', 'choice', 'full', 'zeros_like',
               'ones_like', 'pack_index', 'concatenate', 'reshape', 'broadcast_to', 'astype', 'repeat', 'tile',
               'transpose', 'vstack', 'column_stack', 'indices', 'empty', 'eye', 'ravel_multi_index'}
ENGINE_FILES = ('t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/fitting.py',
                't3toolbox/backend/uniform_fitting.py', 't3toolbox/backend/sampling_definitions.py',
                't3toolbox/backend/jets.py', 't3toolbox/backend/entries.py', 't3toolbox/backend/probing.py',
                't3toolbox/backend/apply.py', 't3toolbox/backend/sampling_steps.py', 't3toolbox/fitting.py',
                't3toolbox/optimizers.py', 't3toolbox/tucker_tensor_train.py', 't3toolbox/manifold.py')


def callee(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)


def klass(expr):
    if isinstance(expr, (ast.Tuple, ast.List)):
        return 'RAGGED'
    if isinstance(expr, ast.Call):
        name = callee(expr)
        if name in RAGGED_CALLS:
            return 'RAGGED'
        if name in ARRAY_CALLS:
            return 'ARRAY'
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in ARRAY_CALLS:
            return 'ARRAY'
        return 'CALL'
    if isinstance(expr, (ast.BinOp, ast.UnaryOp)):
        return 'ARRAY'
    if isinstance(expr, ast.Subscript):
        return 'SUBSCRIPT'
    return 'NAME'


def text(src_lines, node):
    try:
        seg = ast.get_source_segment('\n'.join(src_lines), node) if len(src_lines) < 400 else None
    except Exception:            # noqa: BLE001
        seg = None
    if seg is None:
        line = src_lines[node.lineno - 1] if node.lineno - 1 < len(src_lines) else ''
        seg = line[node.col_offset:node.col_offset + 80] if node.end_lineno == node.lineno else line.strip()[:80]
    return ' '.join(seg.split())[:90]


def literal_kind(node, pos):
    if len(node.args) > pos - 2 >= 0 or (pos - 2 == 0 and node.args):
        arg = node.args[pos - 2] if pos - 2 < len(node.args) else None
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    for kw in node.keywords:
        if kw.arg == 'kind' and isinstance(kw.value, ast.Constant):
            return kw.value.value
    return None


def index_arg(node, name):
    for kw in node.keywords:
        if kw.arg in ('index', 'sample'):
            return kw.value
    pos = INDEX_POS.get(name, 0)
    if name in KIND_FIRST:
        pos = 2 if name in ('sampling_variables', 'computed_names', 'LeastSquaresBatch') else 2
        if name in ('check_sample', '_check_sample'):
            pos = 2
        if name in ('check_data', '_check_of_type_of_z'):
            pos = 2
    return node.args[pos] if pos < len(node.args) else None


def scan_tree(tree, src_lines, path, where, base_line, out):
    lib = path.startswith('t3toolbox/')
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = callee(node)
            if name is None:
                continue
            line = base_line + node.lineno
            if name in OLD:
                out.append(dict(file=path, line=line, where=where, family='OLD', callee=name, cls='',
                                arg=text(src_lines, node)))
            kind = literal_kind(node, 2) if name in KIND_FIRST else None
            if name in INDEX_CALLEES or (name in KIND_FIRST and kind == 'entries'):
                if name == 'entries' and isinstance(node.func, ast.Name):
                    continue                                   # a local helper named entries
                arg = index_arg(node, name)
                out.append(dict(file=path, line=line, where=where, family='INDEX', callee=name,
                                cls=klass(arg) if arg is not None else 'NOARG',
                                arg=text(src_lines, arg) if arg is not None else text(src_lines, node)))
        if lib and where == 'code' and path in ENGINE_FILES and isinstance(node, ast.Call):
            name = callee(node)
            t = text(src_lines, node)
            hit = None
            if name == 'isinstance' and len(node.args) == 2 and 'tuple' in ast.dump(node.args[1]):
                hit = 'isinstance-seq'
            elif name in ('is_ndarray', 'is_packed', 'pack_if_ragged'):
                hit = name
            elif name in ('shape', 'ndim') and node.args and isinstance(node.args[0], ast.Subscript):
                hit = 'shape-of-member'
            elif name == 'ndim' and node.args and isinstance(node.args[0], (ast.Name, ast.Attribute)) and \
                    re.search(r'sample|index', t):
                hit = 'ndim-of-sample'
            if hit:
                out.append(dict(file=path, line=base_line + node.lineno, where=where, family='ENGINE', callee=hit,
                                cls='', arg=t))


def doctest_blocks(text_, name):
    parser = doctest.DocTestParser()
    try:
        examples = parser.get_examples(text_, name)
    except ValueError:
        return []
    return examples


def scan_examples(examples, path, base_line, out, failures):
    for ex in examples:
        src = ex.source
        try:
            tree = ast.parse(src)
        except SyntaxError:
            failures.append('%s:%d (doctest statement not parsed)' % (path, base_line + ex.lineno + 1))
            continue
        scan_tree(tree, src.splitlines(), path, 'doctest', base_line + ex.lineno, out)


def main():
    out, failures = [], []
    for top in ('t3toolbox', 'tests', 'examples'):
        for dirpath, _, files in os.walk(os.path.join(REPO, top)):
            if '__pycache__' in dirpath:
                continue
            for fn in sorted(files):
                if not fn.endswith('.py'):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, REPO)
                src = open(full, encoding='utf-8').read()
                tree = ast.parse(src)
                lines = src.splitlines()
                scan_tree(tree, lines, rel, 'code', 0, out)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str) and '>>>' in node.value:
                        scan_examples(doctest_blocks(node.value, rel), rel, node.lineno - 1, out, failures)
    for sub in ('docs', 'docs/contributor'):
        d = os.path.join(REPO, sub)
        for fn in sorted(os.listdir(d)):
            if not (fn.endswith('.md') or fn.endswith('.rst')) or fn == 'doctest_style.md':
                continue
            rel = os.path.join(sub, fn)
            scan_examples(doctest_blocks(open(os.path.join(d, fn), encoding='utf-8').read(), rel), rel, 0, out,
                          failures)
    out.sort(key=lambda s: (s['family'], s['file'], s['line']))
    tally = {}
    for s in out:
        key = (s['family'], s['file'].split('/')[0], s['where'], s['cls'])
        tally[key] = tally.get(key, 0) + 1
    print('K3 sites in %s' % REPO)
    for key in sorted(tally):
        print('  %-6s %-10s %-8s %-9s %4d' % (key + (tally[key],)))
    by_file = {}
    for s in out:
        by_file.setdefault((s['family'], s['file']), 0)
        by_file[s['family'], s['file']] += 1
    print('\nper file:')
    for (fam, f), n in sorted(by_file.items()):
        print('  %-6s %-62s %4d' % (fam, f, n))
    if failures:
        print('\nnot parsed (%d):' % len(failures))
        for f in failures:
            print('  ' + f)
    if DETAIL:
        print('\nsites:')
        for s in out:
            print('  %s:%d [%s] %s %s %s  %s' % (s['file'], s['line'], s['where'], s['family'], s['callee'], s['cls'],
                                                s['arg']))
    if '--json' in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=0)


if __name__ == '__main__':
    main()
