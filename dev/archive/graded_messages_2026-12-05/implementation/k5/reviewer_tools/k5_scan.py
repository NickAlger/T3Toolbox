# K5 reviewer (Claude), 2026-12-03: a static scan of what K5 touches.
#
#   python3 k5_scan.py ROOT [--detail]
#
# An ast scan of ROOT/t3toolbox, tests, examples, the doctest code of every string literal there (>>> lines), and the
# >>> lines of docs/*.md and docs/contributor/*.md.  Sections:
#   A. every reference to the names K5 deletes: pack_if_ragged, is_packed, pack_sample, pack_data, and the packers'
#      re-export from ut3_operations (ut3_operations.pack_vectors / unpack_vectors, by attribute or by import);
#   B. every read of a container's type in the sampling and fitting backend (isinstance(_, (tuple, list)),
#      isinstance(_, tuple|list), is_ndarray(, is_jax_ndarray(, packing._form(, form_of(, is_packed();
#   C. where the uniform backend mirrors or unpacks: unpack_vectors / unpack_index / pack_vectors / pack_index /
#      pack_if_ragged calls inside the backend's sampling, fitting and data-preparation modules;
#   D. every multiply by a mask and every masking call in those modules (an operand whose name holds 'mask', _masked,
#      _mask_variable, ufv_apply_variations_masks, ut3_apply_masks, where(), _selected), and every reduction
#      (sum, einsum, contract, add.at, .at[].add) there: the places junk in an input's padding can reach;
#   E. the per-mode Python loops of the plan's section 6 (for/comprehension over range(d), range(len(..)),
#      range(setting.d), _modes(, zip over a per-mode value) in sampling_variables, sampling_steps, fitting.
# Counts per file; --detail lists file:line and the source line.
import ast
import os
import re
import sys

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '.')
DETAIL = '--detail' in sys.argv

BACKEND_K5 = ['sampling_variables', 'sampling_steps', 'ut3_sampling', 'utv_sampling', 'ut3_operations', 'packing',
              'uniform_fitting', 'fitting', 'data_preparation', 'jets', 'optimizers', 'geometry']
DELETED = {'pack_if_ragged', 'is_packed', 'pack_sample', 'pack_data'}
REEXPORT = {'pack_vectors', 'unpack_vectors'}


def py_files(sub):
    base = os.path.join(ROOT, sub)
    for d, _, fs in os.walk(base):
        if '__pycache__' in d or '/.' in d:
            continue
        for f in sorted(fs):
            if f.endswith('.py'):
                yield os.path.join(d, f)


def doctest_code(text):
    lines, block = [], []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith('>>> ') or s == '>>>':
            block.append(s[4:])
        elif s.startswith('... ') or s == '...':
            if block:
                block[-1] += '\n' + s[4:]
        else:
            if block:
                lines += block
                block = []
    lines += block
    return lines


def sources():
    '''(label, path, tree, line_offset) for every Python unit scanned.'''
    for sub in ('t3toolbox', 'tests', 'examples'):
        for p in py_files(sub):
            src = open(p).read()
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            yield ('code', p, tree, src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and '>>>' in node.value:
                    for chunk in doctest_code(node.value):
                        try:
                            yield ('doctest', p + ':%d' % node.lineno, ast.parse(chunk), chunk)
                        except SyntaxError:
                            pass
    for sub in ('docs', 'docs/contributor'):
        base = os.path.join(ROOT, sub)
        if not os.path.isdir(base):
            continue
        for f in sorted(os.listdir(base)):
            if f.endswith('.md'):
                p = os.path.join(base, f)
                for chunk in doctest_code(open(p).read()):
                    try:
                        yield ('page', p, ast.parse(chunk), chunk)
                    except SyntaxError:
                        pass


def rel(p):
    return os.path.relpath(p.split(':')[0], ROOT) + ((':' + p.split(':')[1]) if ':' in p else '')


def line_of(src, node):
    try:
        return src.splitlines()[node.lineno - 1].strip()[:150]
    except Exception:                                            # noqa
        return ''


def main():
    A, B, C, D, E = {}, {}, {}, {}, {}

    def add(table, key, item):
        table.setdefault(key, []).append(item)

    for kind, path, tree, src in sources():
        r = rel(path)
        module = os.path.splitext(os.path.basename(path.split(':')[0]))[0]
        in_backend = '/t3toolbox/backend/' in path and kind == 'code'
        for node in ast.walk(tree):
            # A: the deleted names and the re-export
            if isinstance(node, ast.Attribute):
                if node.attr in DELETED:
                    add(A, node.attr, (kind, r, getattr(node, 'lineno', 0), line_of(src, node)))
                if node.attr in REEXPORT and isinstance(node.value, (ast.Name, ast.Attribute)):
                    base = node.value.attr if isinstance(node.value, ast.Attribute) else node.value.id
                    if base in ('ut3_operations', 'uo', 'ut3o', 'ut3_ops'):
                        add(A, 'ut3_operations.' + node.attr, (kind, r, node.lineno, line_of(src, node)))
            if isinstance(node, ast.Name) and node.id in DELETED and isinstance(node.ctx, ast.Load):
                add(A, node.id, (kind, r, node.lineno, line_of(src, node)))
            if isinstance(node, ast.ImportFrom) and node.module:
                for a in node.names:
                    if a.name in DELETED or (node.module.endswith('ut3_operations') and a.name in REEXPORT):
                        add(A, 'import ' + a.name, (kind, r, node.lineno, line_of(src, node)))
            if not in_backend or module not in BACKEND_K5:
                continue
            # B: container-type reads
            if isinstance(node, ast.Call):
                fn = node.func
                fname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else '')
                if fname == 'isinstance' and len(node.args) == 2:
                    t = ast.unparse(node.args[1])
                    if re.search(r'\btuple\b|\blist\b', t):
                        add(B, (r, 'isinstance(_, %s)' % t), (node.lineno, line_of(src, node)))
                if fname in ('is_ndarray', 'is_jax_ndarray', '_form', 'form_of', 'is_packed'):
                    add(B, (r, fname), (node.lineno, line_of(src, node)))
                # C: packing and unpacking in the backend
                if fname in ('unpack_vectors', 'unpack_index', 'pack_vectors', 'pack_index', 'pack_if_ragged',
                             'pack_sample'):
                    add(C, (r, fname), (node.lineno, line_of(src, node)))
                # D: masking calls and reductions
                if fname in ('_masked', '_mask_variable', 'ufv_apply_variations_masks', 'ut3_apply_masks', 'where',
                             '_selected', 'prefix_mask'):
                    add(D, (r, 'mask:' + fname), (node.lineno, line_of(src, node)))
                if fname in ('sum', 'einsum', 'contract', 'add', 'tensordot', 'dot', 'matmul') and fname != 'add' \
                        or (fname == 'add' and isinstance(fn, ast.Attribute) and 'at' in ast.unparse(fn)):
                    add(D, (r, 'reduce:' + fname), (node.lineno, line_of(src, node)))
                # E: per-mode loops through helpers
                if fname in ('_modes', '_arrays', '_arrays_of'):
                    add(E, (r, 'helper ' + fname), (node.lineno, line_of(src, node)))
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                names = ast.unparse(node)
                if re.search(r'mask', names, re.I) and not re.search(r'masks\[|_masks\(', names[:0]):
                    add(D, (r, 'multiply-by-mask'), (node.lineno, line_of(src, node)))
            if isinstance(node, (ast.For, ast.comprehension)):
                it = ast.unparse(node.iter)
                if re.search(r'range\((setting\.)?d\)|range\(len\(|range\(self\.d\)|range\(setting\.d\)|zip\(', it) \
                        or (module in ('sampling_variables', 'sampling_steps', 'fitting', 'ut3_sampling', 'utv_sampling')
                            and re.fullmatch(r'(enumerate\()?[A-Za-z_][\w.]*(\[\d\])?\)?', it)):
                    add(E, (r, 'loop ' + it[:60]), (getattr(node, 'lineno', getattr(node.iter, 'lineno', 0)),
                                                    line_of(src, node.iter)))

    def show(title, table):
        print('\n== %s: %d keys, %d sites' % (title, len(table), sum(len(v) for v in table.values())))
        for key in sorted(table, key=str):
            items = table[key]
            print('  %-75s %d' % (key if isinstance(key, str) else ' | '.join(key), len(items)))
            if DETAIL:
                for it in items:
                    print('      ' + ' '.join(str(x) for x in it))

    # A by area
    print('== A. the names K5 deletes, and the re-export, by area (code / doctest / page)')
    for name in sorted(A):
        areas = {}
        for kind, r, ln, s in A[name]:
            area = kind + ':' + ('library' if r.startswith('t3toolbox') else r.split('/')[0])
            areas[area] = areas.get(area, 0) + 1
        print('  %-36s %s' % (name, areas))
        if DETAIL:
            for kind, r, ln, s in A[name]:
                print('      %s %s:%s  %s' % (kind, r, ln, s))
    show('B. container-type reads in the sampling and fitting backend', B)
    show('C. packing and unpacking inside the backend', C)
    show('D. masking and reductions (where junk can reach)', D)
    show('E. per-mode loops (section 6)', E)


if __name__ == '__main__':
    main()
