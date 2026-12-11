#!/usr/bin/env python3
"""K5's scan of the sites (stdlib only: ast, doctest, re). Run from anywhere:

    python3 k5_sites.py ROOT > record.txt        (ROOT: the repository, or a scratch copy of it)

Sections:
  A. the names K5 deletes or moves: every call and reference of `pack_if_ragged`, `is_packed`, `pack_sample`,
     `pack_data`, and of the re-export path `ut3_operations.pack_vectors` / `ut3_operations.unpack_vectors`
     (code by `ast`: Call, Attribute, Name, ImportFrom; module doctests and pages by regex on their example lines).
  B. every read of a container's type in the sampling and fitting backend (`ast` Call nodes: `isinstance(x, (tuple,
     list))` either order, `isinstance(x, tuple)`, `isinstance(x, list)`, `is_ndarray(`, `is_jax_ndarray(`,
     `is_packed(`, `packing._form(`, `form_of(`), each with its enclosing function and its class from CLASSES.
  C. every multiplication by a mask in the uniform sampling path (`ast` BinOp Mult with an operand whose source
     mentions `mask`, and calls of `_masked`, `_mask_variable`, `ut3_apply_masks`, `ufv_apply_*masks`).
  D. the mirror: calls of `unpack_vectors` / `pack_vectors` / `pack_index` in the library (where a function converts
     for its caller).
"""
import ast
import doctest
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1]).resolve()
DELETED = ('pack_if_ragged', 'is_packed', 'pack_sample', 'pack_data')
MOVED = ('pack_vectors', 'unpack_vectors')          # their path through ut3_operations
BACKEND = ['sampling_variables', 'sampling_steps', 'jets', 'data_preparation', 'fitting', 'uniform_fitting',
           'ut3_sampling', 'utv_sampling', 'ut3_operations', 'probing', 'apply', 'entries', 'optimizers',
           'optimizer_display', 'packing', 'geometry']
UNIFORM_PATH = ['sampling_variables', 'sampling_steps', 'ut3_sampling', 'utv_sampling', 'fitting', 'uniform_fitting',
                'data_preparation']

# B's classes, by (module, enclosing function): R = becomes a refusal (or is one), F = the form reader stays/is it,
# N = nothing (a read that K5 removes with its branch), K6 = a helper K6 makes ragged only, S = not a per-mode form
# (a structural read of something else: a frame, a member, a pytree), P = the ragged layer's own refusal (K3), stays.
CLASSES = {
    ('sampling_variables', '_read_K'): ('S', 'frame-shaped direction stacks; uniform branch reads the supercore'),
    ('sampling_variables', '_read_setting'): ('N', "the entries W read off a ragged or packed index: K5 reads each "
                                                 'layout in its own branch'),
    ('sampling_variables', '_data_space_arrays'): ('R', "apply/entries tuple refused (stays); probe count: the packed "
                                                        'count on uniform only after the form refusal'),
    ('sampling_variables', '_check_block_weight'): ('R', 'stays'),
    ('sampling_variables', '_check_form'): ('R', "K5: a sequence where one array is due becomes the container's "
                                                 'TypeError'),
    ('sampling_variables', '_mask_variable'): ('S', 'not a form read'),
    ('sampling_variables', '_uniform_index'): ('N', 'the dtype of a sequence read through np.asarray: goes (a '
                                                    'sequence is refused before)'),
    ('sampling_variables', '_leaves'): ('S', 'a pytree walk'),
    ('sampling_variables', '_cast'): ('S', 'a pytree walk'),
    ('sampling_variables', 'frame_form'): ('S', 'the frame, not a per-mode object'),
    ('sampling_variables', '_require_ragged_engine_sample'): ('P', 'K3'),
    ('sampling_variables', 'sampling_variables'): ('R', 'the entry: ragged refusals (K3) and, from K5, the '
                                                       'uniform ones'),
    ('sampling_steps', 'w_one_hot_step'): ('N', 'uniform: one comparison against arange(N); the branch on the '
                                               "index's container goes"),
    ('sampling_steps', '_with_K'): ('F', 'ragged tuple vs one array: the layer is the engine\'s; stays as the '
                                        'step\'s reading of its operand'),
    ('sampling_steps', 'w_tilde_step'): ('F', 'packed in, packed out'),
    ('sampling_steps', 'g_step'): ('F', 'the pair as given'),
    ('sampling_steps', 'r_step'): ('F', 'one op on packed'),
    ('sampling_steps', '_modes'): ('F', 'K5: packed -> one entry'),
    ('sampling_steps', 'r_block_sumsq_step'): ('F', 'K5: packed -> one reduction'),
    ('ut3_sampling', 'ut3_probe'): ('N', 'the mirror goes'),
    ('ut3_sampling', 'ut3_probe_corewise_tangent'): ('N', 'the mirror goes'),
    ('utv_sampling', 'utv_probe'): ('N', 'the mirror goes'),
    ('ut3_operations', 'is_packed'): ('N', 'deleted'),
    ('ut3_operations', 'pack_if_ragged'): ('N', 'deleted'),
    ('uniform_fitting', 'pack_sample'): ('N', 'deleted'),
    ('uniform_fitting', 'pack_batch'): ('R', 'K5: a packed member is refused (the batch must be ragged), or read'),
    ('fitting', '_y_metric_y_terms'): ('R', 'K5: a ragged y or full weight on a uniform frame refused'),
    ('fitting', '_take_data_space'): ('F', "the batch's own form: a drawn batch keeps it"),
    ('fitting', 'take'): ('F', "the batch's own form"),
    ('fitting', '_W'): ('F', "the batch's own form"),
    ('fitting', '_w_axes'): ('F', "the batch's own form"),
    ('fitting', '__repr__'): ('F', 'the batch prints its form'),
    ('fitting', '_same_leaves'): ('S', 'a pytree walk'),
    ('fitting', '_scale_tree'): ('S', 'a pytree walk'),
    ('data_preparation', 'ut3_unscale_coordinates'): ('R', 'K5: packed scales only'),
}

CLASSES.update({
    ('jets', 'affine_jet'): ('F', 'parametric over the two forms (plan 3.3): stays'),
    ('jets', '_read_block_weight'): ('R', 'a block weight is one array: the refusal stays'),
    ('jets', 'index_to_one_hot'): ('P', 'ragged only since K3'),
    ('jets', 'derivative_block_weight_to_taylor'): ('R', 'a block table is one array: stays'),
})
# a module's other reads: (class, reason)
MODULE_DEFAULT = {
    'jets': ('K6', 'a probe helper of jets: ragged only from K6 (plan 3.3, 5)'),
    'data_preparation': ('K6', 'check_coordinate_scales: its exception type is K6 (O7)'),
    'packing': ('F', 'the form reader, the packers and the checkers: unchanged'),
    'probing': ('P', "the ragged layer's refusal (K3)"),
    'entries': ('P', "the ragged layer's refusal (K3)"),
    'apply': ('P', "the ragged layer's refusal (K3)"),
    'optimizers': ('S', 'a pytree or a jax-dispatch read, not a per-mode form'),
    'fitting': ('S', 'a jax-dispatch read'),
    'ut3_operations': ('S', 'a pytree walk'),
}


def modules(dirs):
    for d in dirs:
        for path in sorted((ROOT / d).rglob('*.py')):
            if '__pycache__' not in path.parts:
                yield path


def enclosing(tree):
    '''node -> the name of the innermost enclosing def (or <module>).'''
    owner = {}

    def walk(node, name):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else name
            owner[child] = inner
            walk(child, inner)
    walk(tree, '<module>')
    return owner


def callee(node):
    f = node.func
    if isinstance(f, ast.Name):
        return f.id, None
    if isinstance(f, ast.Attribute):
        return f.attr, ast.unparse(f.value)
    return None, None


def section_a():
    print('## A. The names K5 deletes or moves\n')
    rows = []
    for path in modules(['t3toolbox', 'tests', 'examples']):
        rel = path.relative_to(ROOT)
        tree = ast.parse(path.read_text())
        owner = enclosing(tree)
        for node in ast.walk(tree):
            kind = None
            if isinstance(node, ast.Call):
                name, recv = callee(node)
                if name in DELETED:
                    kind = 'call %s' % name
                elif name in MOVED and recv is not None and recv.endswith('ut3_operations'):
                    kind = 'call ut3_operations.%s' % name
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.endswith('ut3_operations'):
                names = [a.name for a in node.names if a.name in DELETED + MOVED]
                if names:
                    kind = 'import %s' % ','.join(names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.endswith('uniform_fitting'):
                names = [a.name for a in node.names if a.name in DELETED]
                if names:
                    kind = 'import %s' % ','.join(names)
            elif (isinstance(node, ast.Attribute) and node.attr in DELETED + MOVED
                  and not isinstance(owner.get(node), type(None))):
                parent_call = False
                recv = ast.unparse(node.value)
                if node.attr in MOVED and not recv.endswith('ut3_operations'):
                    continue
                kind = 'ref %s.%s' % (recv, node.attr)
            if kind:
                rows.append((str(rel), node.lineno, owner.get(node, '<module>'), kind))
    seen = set()
    for row in rows:                                   # a call is also an Attribute: keep the call
        key = row[:2]
        if row[3].startswith('ref') and any(r[:2] == key and r[3].startswith('call') for r in rows):
            continue
        if row in seen:
            continue
        seen.add(row)
        print('%s:%d | %s | %s' % row)
    print()
    # module doctests
    parser = doctest.DocTestParser()
    pat = re.compile(r'\b(%s)\b|ut3_operations\.(pack_vectors|unpack_vectors)' % '|'.join(DELETED))
    for path in modules(['t3toolbox']):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=False)
                if not doc:
                    continue
                for ex in parser.get_examples(doc):
                    if pat.search(ex.source):
                        print('doctest %s:%s | %s' % (path.relative_to(ROOT), getattr(node, 'name', '<module>'),
                                                      ex.source.strip().splitlines()[0][:110]))
    # pages (example lines and prose)
    for page in sorted(list((ROOT / 'docs').glob('*.md')) + list((ROOT / 'docs' / 'contributor').glob('*.md'))
                       + list((ROOT / 'docs').glob('*.rst'))):
        for n, line in enumerate(page.read_text().splitlines(), 1):
            if pat.search(line):
                kind = 'example' if line.lstrip().startswith(('>>>', '...')) else 'prose'
                print('page %s:%d | %s | %s' % (page.relative_to(ROOT), n, kind, line.strip()[:110]))
    print()


def section_b():
    print('## B. Reads of a container\'s type in the sampling and fitting backend\n')
    counts = {}
    for mod in BACKEND:
        path = ROOT / 't3toolbox' / 'backend' / (mod + '.py')
        tree = ast.parse(path.read_text())
        owner = enclosing(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name, recv = callee(node)
            what = None
            if name == 'isinstance' and len(node.args) == 2:
                arg = node.args[1]
                if isinstance(arg, ast.Tuple) and sorted(ast.unparse(e) for e in arg.elts) == ['list', 'tuple']:
                    what = 'isinstance(tuple,list)'
                elif ast.unparse(arg) in ('tuple', 'list'):
                    what = 'isinstance(%s)' % ast.unparse(arg)
            elif name in ('is_ndarray', 'is_jax_ndarray', 'is_packed', 'form_of'):
                what = name
            elif name == '_form' and recv == 'packing':
                what = 'packing._form'
            elif name == '_form' and mod == 'packing':
                what = '_form'
            if what:
                fn = owner.get(node, '<module>')
                cls, why = CLASSES.get((mod, fn), MODULE_DEFAULT.get(mod, ('?', '')))
                counts[cls] = counts.get(cls, 0) + 1
                print('%s:%d | %s | %s | %s | %s' % ('t3toolbox/backend/%s.py' % mod, node.lineno, fn, what, cls, why))
    print('\nby class: %s\n' % ', '.join('%s %d' % kv for kv in sorted(counts.items())))


def section_c():
    print('## C. Multiplications by a mask in the uniform sampling path\n')
    for mod in UNIFORM_PATH:
        path = ROOT / 't3toolbox' / 'backend' / (mod + '.py')
        src = path.read_text()
        tree = ast.parse(src)
        owner = enclosing(tree)
        for node in ast.walk(tree):
            hit = None
            if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Mult):
                parts = (node.left, node.right) if isinstance(node, ast.BinOp) else (node.target, node.value)
                if any('mask' in ast.unparse(p).lower() for p in parts):
                    hit = 'product: %s' % ast.unparse(node)[:100]
            elif isinstance(node, ast.Call):
                name, _ = callee(node)
                if name in ('_masked', '_mask_variable', 'ut3_apply_masks') or (name or '').startswith('ufv_apply_'):
                    hit = 'call %s' % name
                elif name == 'where':
                    hit = 'selection: %s' % ast.unparse(node)[:100]
            if hit:
                print('%s:%d | %s | %s' % ('t3toolbox/backend/%s.py' % mod, node.lineno, owner.get(node, '<module>'),
                                           hit))
    print()


def section_d():
    print('## D. Library conversions of a per-mode object (pack_vectors / unpack_vectors / pack_index / unpack_index)\n')
    for path in modules(['t3toolbox']):
        tree = ast.parse(path.read_text())
        owner = enclosing(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name, recv = callee(node)
                if name in ('pack_vectors', 'unpack_vectors', 'pack_index', 'unpack_index', 'pack_if_ragged'):
                    print('%s:%d | %s | %s%s' % (path.relative_to(ROOT), node.lineno, owner.get(node, '<module>'),
                                                 (recv + '.') if recv else '', name))
    print()


if __name__ == '__main__':
    section_a()
    section_b()
    section_c()
    section_d()
