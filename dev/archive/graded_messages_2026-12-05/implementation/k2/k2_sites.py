#!/usr/bin/env python3
"""K2's site lists, by a scan of the tree (stdlib only: `ast` for code, a line scan for texts).

    python3 k2_sites.py [REPO] [--detail]

Sections:
  A. every reference to a name K2 moves or that a later slice deletes (pack_vectors, unpack_vectors, is_packed,
     pack_if_ragged, pack_sample), by file: code (an ast Name/Attribute/import) or text (a docstring, a comment, a page);
  B. the texts that name `unpack_vectors(packed, mode_sizes)` or the old parameter `unpacking_shape`;
  C. every reference to a private K2 moves or reads (_check_against_z, _stack_of_frame, _check_of_type_of_z,
     _read_block_weight, _require_input_jets) and to the old checkers (check_sample, check_data);
  D. the sites whose behaviour the `RaggedOrPacked` contract touches: calls of `affine_jet` with ww alone, and every
     call of xcat / xappend / xprepend;
  E. the `typ.Any`s of K1's table (k1/any_table.py, base 282b46a9), each classed by what K2's two types do to it.
"""
import ast
import collections
import importlib.util
import pathlib
import re
import sys

ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
REPO = pathlib.Path(ARGS[0]) if ARGS else pathlib.Path(__file__).resolve().parents[4]
DETAIL = '--detail' in sys.argv
CODE_DIRS = ('t3toolbox', 'tests', 'examples')
TEXT_GLOBS = ('docs/*.md', 'docs/contributor/*.md', 'docs/*.rst')

MOVED = ('pack_vectors', 'unpack_vectors')
LATER = ('is_packed', 'pack_if_ragged', 'pack_sample')
PRIVATES = ('_check_against_z', '_stack_of_frame', '_check_of_type_of_z', '_read_block_weight', '_require_input_jets',
            'check_sample', 'check_data')


def py_files():
    for d in CODE_DIRS:
        yield from sorted((REPO / d).rglob('*.py'))


def code_refs(path, names):
    '''(line, name, how) for every ast reference to one of names: 'import', 'call', 'ref'.'''
    tree = ast.parse(path.read_text(), filename=str(path))
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            out += [(node.lineno, a.name, 'import') for a in node.names if a.name in names]
        elif isinstance(node, ast.Attribute) and node.attr in names:
            out.append((node.lineno, node.attr, 'call' if id(node) in calls else 'ref'))
        elif isinstance(node, ast.Name) and node.id in names:
            out.append((node.lineno, node.id, 'call' if id(node) in calls else 'ref'))
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            out.append((node.lineno, node.name, 'def'))
    return out


def text_refs(path, names, code_lines):
    '''(line, name) for every line that names one of names in a docstring, a comment or a page, and is not a code
    reference already counted (a line with both is counted as code).'''
    pat = re.compile(r'\b(%s)\b' % '|'.join(map(re.escape, names)))
    out = []
    for k, line in enumerate(path.read_text().splitlines(), 1):
        if k in code_lines:
            continue
        out += [(k, m.group(1)) for m in pat.finditer(line)]
    return out


def rel(path):
    return str(path.relative_to(REPO))


def section_refs(title, names):
    print('## %s' % title)
    by_file = collections.OrderedDict()
    for path in py_files():
        refs = code_refs(path, names)
        lines = {k for k, _, _ in refs}
        texts = text_refs(path, names, lines)
        if refs or texts:
            by_file[rel(path)] = (refs, texts)
    for g in TEXT_GLOBS:
        for path in sorted(REPO.glob(g)):
            texts = text_refs(path, names, set())
            if texts:
                by_file[rel(path)] = ([], texts)
    totals = collections.Counter()
    for f, (refs, texts) in by_file.items():
        c = collections.Counter('%s %s' % (n, how) for _, n, how in refs)
        c.update('%s text' % n for _, n in texts)
        totals.update(c)
        print('- `%s`: %s' % (f, ', '.join('%s x%d' % kv for kv in sorted(c.items()))))
        if DETAIL:
            for k, n, how in refs:
                print('    %s:%d %s %s' % (f, k, n, how))
            for k, n in texts:
                print('    %s:%d %s text' % (f, k, n))
    print('totals: ' + ', '.join('%s %d' % kv for kv in sorted(totals.items())))
    print()


def section_b():
    print('## B. texts naming unpack_vectors(packed, mode_sizes), or unpacking_shape')
    pat = re.compile(r'unpack_vectors\(packed, mode_sizes\)|unpacking_shape|unpack_vectors`')
    n = 0
    for path in list(py_files()) + [p for g in TEXT_GLOBS for p in sorted(REPO.glob(g))]:
        for k, line in enumerate(path.read_text().splitlines(), 1):
            if pat.search(line):
                n += 1
                print('- `%s:%d`: %s' % (rel(path), k, line.strip()[:150]))
    print('count: %d' % n)
    print()


def section_d():
    print('## D. sites the RaggedOrPacked contract touches (a sequence in gives a tuple out)')
    for path in py_files():
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
            if name == 'affine_jet' and len(node.args) == 1 and not node.keywords \
                    and not isinstance(node.args[0], ast.Starred):
                print('- `%s:%d` affine_jet with ww alone: `%s`' % (rel(path), node.lineno, ast.unparse(node)[:100]))
            elif name in ('xcat', 'xappend', 'xprepend'):
                print('- `%s:%d` %s: `%s`' % (rel(path), node.lineno, name, ast.unparse(node)[:100]))
    print()


# what K2's two types do to each typ.Any of K1's table: (signature, parameter) -> class
CLASSES = {
    ('probe_data_metric', 'r'): 'K2: RaggedOrPacked',
    ('probe_data_metric', 'full_weight'): 'K2: RaggedOrPacked',
    ('probe_data_metric', 'return'): 'K2: RaggedOrPacked',
    ('_check_against_z', 'value'): 'K2 (moved to packing): the union alias, if ruled',
    ('LeastSquaresBatch.<fields>', 'sample'): 'the union alias, if ruled (the batch: either form, past K5)',
    ('LeastSquaresBatch.<fields>', 'y'): 'the union alias, if ruled (the batch: either form, past K5)',
    ('LeastSquaresBatch.<fields>', 'full_weight'): 'the union alias, if ruled (the batch: either form, past K5)',
    ('LeastSquaresBatch.__init__', 'sample'): 'the union alias, if ruled (the batch: either form, past K5)',
    ('LeastSquaresBatch.__init__', 'y'): 'the union alias, if ruled (the batch: either form, past K5)',
    ('LeastSquaresBatch.__init__', 'full_weight'): 'the union alias, if ruled (the batch: either form, past K5)',
    ('LeastSquaresBatch.data_metric', 'r'): 'RaggedOrPacked fits (M r in r\'s form); not K2\'s (the batch is K4\'s)',
    ('LeastSquaresBatch.data_metric', 'return'): 'RaggedOrPacked fits (M r in r\'s form); not K2\'s (the batch is K4\'s)',
    ('_probe_pairs', 'r'): 'RaggedOrPacked fits (r and the full weight co-vary); private',
    ('_probe_pairs', 'full_weight'): 'RaggedOrPacked fits (r and the full weight co-vary); private',
    ('_check_data_space', 'value'): 'the union alias (private; the oracle reads either form)',
    ('_take_data_space', 'value'): 'RaggedOrPacked fits (the form in is the form out); private',
    ('_take_data_space', 'return'): 'RaggedOrPacked fits (the form in is the form out); private',
    ('_check_of_type_of_z', 'value'): 'deleted in K3 (with check_data)',
    ('_check_of_type_of_z', 'sample'): 'deleted in K3 (with check_data)',
    ('check_data', 'sample'): 'deleted in K3',
    ('check_data', 'y'): 'deleted in K3',
}
ENGINE = ('sampling_variables', 'computed_names', '_data_space_arrays', '_check_y', '_check_full_weight')
STEPS = ('_modes', '_with_K', '_weighted_sum', 'Jp_norm_sq_step', 'w_tilde_step', 'r_step', 'f_step',
         'r_block_sumsq_step')


def section_e():
    print('## E. the typ.Any of K1\'s table, classed by what K2\'s two types do')
    spec = importlib.util.spec_from_file_location('any_table', REPO / 'dev/graded_messages/implementation/k1/any_table.py')
    sys_argv, sys.argv = sys.argv, ['any_table.py', str(REPO)]
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = sys_argv
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main()
    rows = [line for line in buf.getvalue().splitlines() if line.startswith('| `')]
    counts = collections.Counter()
    for line in rows:
        cells = [c.strip().strip('`') for c in line.strip('|').split('|')]
        module, sig, _, param, ann = cells
        cls = CLASSES.get((sig, param))
        if cls is None:
            if sig in ENGINE and param in ('sample', 'y', 'full_weight', 'value'):
                cls = 'the union alias, K5 (the engine reads either form by its frame\'s layer)'
            elif sig in STEPS and param in ('full_weight', 'value', 'r', 'Jp', 'z', 'y'):
                cls = 'RaggedOrPacked fits (a step\'s per-mode arguments co-vary, its result in their form): K5'
            elif sig == 'sampling_variables' and param == 'return':
                cls = 'predates K1 (a tuple of anything the names give): the audit'
            else:
                cls = 'not a form: duck-typed or a pytree of the caller\'s (the audit)'
        counts[cls] += 1
        if DETAIL:
            print('- `%s` `%s` `%s`: %s' % (module, sig, param, cls))
    for cls, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print('- %d: %s' % (n, cls))
    print('total: %d' % sum(counts.values()))
    print()


if __name__ == '__main__':
    print('# K2 sites on %s\n' % REPO)
    section_refs('A. the names K2 moves (pack_vectors, unpack_vectors) and the names K5 deletes', MOVED + LATER)
    section_b()
    section_refs('C. the privates K2 moves or reads, and the old checkers', PRIVATES)
    section_d()
    section_e()
