"""K4 reviewer: a static scan of what K4 touches (written before the design note; run on any tree).

    python3 k4_scan.py ROOT [--detail]

Sections (each line `file:line  function  text`):
  A. every reference to the names K4 removes, reduces or re-types, in t3toolbox/, tests/, examples/ and in the doctest
     code of the library's strings and of docs/*.md|rst (``>>>`` lines);
  B. the frontend's form readers: in the frontend modules, every isinstance(..., (tuple, list)), is_ndarray, is_packed,
     _form / form_of, pack_if_ragged / pack_vectors / unpack_vectors / pack_batch call, by function;
  C. LeastSquaresBatch, per test / example / page file: how the name is imported (frontend `t3toolbox.fitting` or
     `t3toolbox`, backend `t3toolbox.backend.fitting`), the constructions by tier, and per function the entries it
     calls: frontend (local_model, the optimizers, prepare_batch) and backend (oracle.query, bopt.*, pack_batch,
     flat_draw, make_newton_display, uniform_minimal).  MIX-A = a frontend-name batch made and a backend entry called
     in one function; MIX-B = a backend-name batch made and a frontend entry called.  (A static approximation: a
     batch made by a helper is attributed to the helper; the witness plugin k4_witness.py measures the flow.)
  D. the uniform frontend's sampling methods called in tests/examples/pages on a receiver whose name says uniform
     (`u*`, `*_u`, `uniform*`): a hint list only; the witness measures it.
  E. Sphinx: every role naming LeastSquaresBatch / PackedVectors, and every bare annotation `LeastSquaresBatch`
     outside its defining module (a fuzzy, refspecific reference: ambiguous under -W once two classes share the name).
"""
import ast
import collections
import os
import re
import sys

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
DETAIL = '--detail' in sys.argv

NAMES_A = ('_is_packed', '_check_sample', '_as_index', 'prepare_batch', '_frontend_draw', 'unscale_coordinates',
           'ut3_unscale_coordinates', 'pack_batch', 'pack_sample', 'pack_if_ragged', 'is_packed', '_old_fit',
           '_old_draw', '_translate', '_setup', 'check_coordinate_scales', 'PackedVectors')
FRONTEND_MODULES = ('t3toolbox/uniform_tucker_tensor_train.py', 't3toolbox/uniform_manifold.py',
                    't3toolbox/fitting.py', 't3toolbox/optimizers.py', 't3toolbox/tucker_tensor_train.py',
                    't3toolbox/manifold.py', 't3toolbox/__init__.py', 't3toolbox/shared_geometry.py')
READERS_B = ('is_ndarray', 'is_packed', '_form', 'form_of', 'pack_if_ragged', 'pack_vectors', 'unpack_vectors',
             'pack_batch', 'pack_sample', 'pack_index', 'unpack_index', '_is_packed', '_as_index', 'asarray')
FRONT_ENTRIES = ('local_model', 'newton_cg', 'gradient_descent', 'mc_sgd', 'adam', 'prepare_batch', '_setup')
BACK_ENTRIES = ('query', 'pack_batch', 'pack_sample', 'flat_draw', 'make_newton_display', 'uniform_minimal')
BOPT_FUNCS = ('newton_cg', 'gradient_descent', 'mc_sgd', 'adam', 'local_model', 'point_value_and_gradient')
UNIFORM_METHODS = ('probe', 'apply', 'entries', 'probe_corewise_transpose', 'apply_corewise_transpose',
                   'entries_corewise_transpose', 'probe_corewise_tangent', 'apply_corewise_tangent',
                   'entries_corewise_tangent', 'probe_corewise_hessian', 'apply_corewise_hessian',
                   'entries_corewise_hessian', 'probe_transpose', 'apply_transpose', 'entries_transpose',
                   'unscale_coordinates')


def files(sub, exts=('.py',)):
    base = os.path.join(ROOT, sub)
    for d, _, fs in os.walk(base):
        if '_build' in d or '__pycache__' in d:
            continue
        for f in sorted(fs):
            if f.endswith(exts):
                yield os.path.join(d, f)


def rel(p):
    return os.path.relpath(p, ROOT)


class Funcs(ast.NodeVisitor):
    '''line -> the innermost enclosing def/class qualname.'''
    def __init__(self, tree):
        self.spans = []
        self._stack = []
        self.visit(tree)

    def generic_visit(self, node):
        named = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        if named:
            self._stack.append(node.name)
            self.spans.append((node.lineno, getattr(node, 'end_lineno', node.lineno), '.'.join(self._stack)))
        super().generic_visit(node)
        if named:
            self._stack.pop()

    def at(self, line):
        best = '<module>'
        for a, b, q in self.spans:
            if a <= line <= b:
                best = q
        return best


def doctest_code(text):
    '''The code of the >>> / ... lines of a docstring or page, joined; None if it does not parse.'''
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith('>>> ') or s == '>>>':
            lines.append(s[4:])
        elif s.startswith('... ') or s == '...':
            if lines:
                lines.append(s[4:])
    return '\n'.join(lines)


def ref_names(tree):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.append((node.id, node.lineno))
        elif isinstance(node, ast.Attribute):
            out.append((node.attr, node.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out.append(('def ' + node.name, node.lineno))
    return out


def section_a():
    print('=' * 100)
    print('A. references to the names K4 removes, reduces or re-types (code; and doctest code in strings and pages)')
    hits = collections.defaultdict(list)
    for sub in ('t3toolbox', 'tests', 'examples'):
        for path in files(sub):
            src = open(path).read()
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            fx = Funcs(tree)
            for name, line in ref_names(tree):
                bare = name[4:] if name.startswith('def ') else name
                if bare in NAMES_A:
                    hits[bare].append('%s:%d  %s  %s' % (rel(path), line, fx.at(line),
                                                          'DEF' if name.startswith('def ') else 'ref'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and '>>>' in node.value:
                    code = doctest_code(node.value)
                    try:
                        sub_tree = ast.parse(code)
                    except SyntaxError:
                        continue
                    for name, _ in ref_names(sub_tree):
                        if name in NAMES_A:
                            hits[name].append('%s:%d  %s  DOCTEST' % (rel(path), node.lineno, fx.at(node.lineno)))
    for path in list(files('docs', ('.md', '.rst'))) + [os.path.join(ROOT, 'README.md')]:
        if not os.path.exists(path):
            continue
        text = open(path).read()
        for k, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith(('>>>', '...')):
                for name in NAMES_A:
                    if re.search(r'\b%s\b' % re.escape(name), line):
                        hits[name].append('%s:%d  PAGE  %s' % (rel(path), k, line.strip()[:90]))
    for name in NAMES_A:
        rows = hits.get(name, [])
        by_tier = collections.Counter(r.split('/')[0] for r in rows)
        print('  %-26s %4d  %s' % (name, len(rows), dict(by_tier)))
        if DETAIL or name in ('_is_packed', '_check_sample', '_as_index', 'prepare_batch', '_frontend_draw',
                              'unscale_coordinates', 'pack_if_ragged', 'is_packed', '_old_fit', '_old_draw'):
            for r in rows:
                if DETAIL or not r.startswith('tests'):
                    print('        ' + r)
            if not DETAIL:
                n_t = sum(1 for r in rows if r.startswith('tests'))
                if n_t:
                    tf = collections.Counter(r.split(':')[0] for r in rows if r.startswith('tests'))
                    print('        tests: %d refs in %d files: %s' % (n_t, len(tf), ', '.join(
                        '%s(%d)' % (os.path.basename(f), n) for f, n in sorted(tf.items()))))


def section_b():
    print('=' * 100)
    print('B. form readers and converters in the frontend modules, by function')
    for m in FRONTEND_MODULES:
        path = os.path.join(ROOT, m)
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path).read())
        fx = Funcs(tree)
        rows = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
                if name == 'isinstance' and len(node.args) == 2:
                    t = ast.unparse(node.args[1]) if hasattr(ast, 'unparse') else '?'
                    if 'tuple' in t or 'list' in t:
                        rows.append((node.lineno, fx.at(node.lineno), 'isinstance(%s, %s)'
                                     % (ast.unparse(node.args[0]), t)))
                elif name in READERS_B:
                    rows.append((node.lineno, fx.at(node.lineno), ast.unparse(node)[:100]))
        print('  %s: %d' % (m, len(rows)))
        for line, fn, text in sorted(rows):
            print('      %5d  %-45s %s' % (line, fn, text))


def import_tiers(tree):
    '''alias -> 'front' | 'back' for LeastSquaresBatch, and module aliases of t3toolbox.fitting / backend.fitting /
    t3toolbox / t3toolbox.optimizers / backend.optimizers / uniform_fitting.'''
    name_tier, mod_alias = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                if a.name == 'LeastSquaresBatch':
                    tier = 'back' if node.module.endswith('backend.fitting') else 'front'
                    name_tier[a.asname or a.name] = tier
                if node.module in ('t3toolbox', 't3toolbox.backend') and a.name in ('fitting', 'optimizers',
                                                                                     'uniform_fitting'):
                    mod_alias[a.asname or a.name] = ('t3toolbox.backend.' if node.module.endswith('backend')
                                                     else 't3toolbox.') + a.name
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith('t3toolbox'):
                    mod_alias[a.asname or a.name] = a.name
    return name_tier, mod_alias


def classify_calls(fn_node, name_tier, mod_alias):
    made, front, back = collections.Counter(), collections.Counter(), collections.Counter()
    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name):
            if f.id in name_tier:
                made[name_tier[f.id]] += 1
            elif f.id in FRONT_ENTRIES:
                front[f.id] += 1
            elif f.id in BACK_ENTRIES:
                back[f.id] += 1
        elif isinstance(f, ast.Attribute):
            owner = ast.unparse(f.value) if hasattr(ast, 'unparse') else ''
            mod = mod_alias.get(owner, owner)
            if f.attr == 'LeastSquaresBatch':
                made['back' if 'backend' in mod else ('front' if mod.startswith('t3toolbox') else '?' + owner)] += 1
            elif f.attr in FRONT_ENTRIES and mod in ('t3toolbox.fitting', 't3toolbox.optimizers', 't3toolbox'):
                front[f.attr] += 1
            elif f.attr in BOPT_FUNCS and mod == 't3toolbox.backend.optimizers':
                back['bopt.' + f.attr] += 1
            elif f.attr in BACK_ENTRIES:
                back[f.attr] += 1
            elif f.attr in FRONT_ENTRIES and 'backend' not in mod:
                front['?' + owner + '.' + f.attr] += 1
    return made, front, back


def section_c():
    print('=' * 100)
    print('C. LeastSquaresBatch: imports, constructions by tier, and the entries each function calls')
    tot = collections.Counter()
    mix_a, mix_b = [], []
    for sub in ('tests', 'examples'):
        for path in files(sub):
            try:
                tree = ast.parse(open(path).read())
            except SyntaxError:
                continue
            name_tier, mod_alias = import_tiers(tree)
            src = open(path).read()
            if 'LeastSquaresBatch' not in src and 'local_model' not in src and 'newton_cg' not in src:
                continue
            per_file = collections.Counter()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) and c is not node
                           for c in ast.walk(node)) and node.name.startswith('Test'):
                        continue
                    made, front, back = classify_calls(node, name_tier, mod_alias)
                    per_file.update({'made_' + k: v for k, v in made.items()})
                    label = '%s:%d %s' % (rel(path), node.lineno, node.name)
                    if made.get('front') and back:
                        mix_a.append('%s  made=%s back=%s' % (label, dict(made), dict(back)))
                    if made.get('back') and front:
                        mix_b.append('%s  made=%s front=%s' % (label, dict(made), dict(front)))
            tot.update(per_file)
            if per_file or name_tier:
                print('  %-58s import %-22s %s' % (rel(path), ','.join('%s:%s' % kv for kv in name_tier.items())
                                                  or '-', dict(per_file)))
    print('  constructions in tests/examples by tier (function bodies; nested defs counted in each enclosing '
          'function too):', dict(tot))
    print('  MIX-A (frontend-name batch + backend entry in one function): %d' % len(mix_a))
    for r in mix_a:
        print('      ' + r)
    print('  MIX-B (backend-name batch + frontend entry in one function): %d' % len(mix_b))
    for r in mix_b:
        print('      ' + r)
    # module doctests and pages
    print('  doctests / pages constructing LeastSquaresBatch, and the import they use:')
    for path in list(files('t3toolbox')) + list(files('docs', ('.md', '.rst'))):
        text = open(path).read()
        if 'LeastSquaresBatch(' not in text:
            continue
        imports = sorted(set(re.findall(r'from (t3toolbox[\w.]*) import [^\n]*LeastSquaresBatch', text)))
        uses = len(re.findall(r'LeastSquaresBatch\(', text))
        print('      %-58s %3d constructions; imports: %s' % (rel(path), uses, imports or '-'))


def section_d():
    print('=' * 100)
    print('D. uniform frontend sampling calls in tests/examples/pages on a receiver named uniform (hint list)')
    pat = re.compile(r'\b(u\w*|\w*_u|uniform\w*)\.(%s)\(' % '|'.join(UNIFORM_METHODS))
    pat2 = re.compile(r'\b(UT3Tangent)\.(probe_transpose|apply_transpose|entries_transpose)\(')
    count = collections.Counter()
    for path in list(files('tests')) + list(files('examples')) + list(files('docs', ('.md', '.rst'))) \
            + list(files('t3toolbox')):
        for k, line in enumerate(open(path), 1):
            for m in list(pat.finditer(line)) + list(pat2.finditer(line)):
                count[(rel(path).split('/')[0], m.group(2))] += 1
                if DETAIL:
                    print('      %s:%d  %s' % (rel(path), k, line.strip()[:100]))
    for (tier, meth), n in sorted(count.items()):
        print('  %-10s %-30s %d' % (tier, meth, n))


def section_e():
    print('=' * 100)
    print('E. Sphinx references to LeastSquaresBatch / PackedVectors, and bare annotations outside the defining module')
    role = re.compile(r':py:[a-z]+:`([~.!]*[\w.]*(?:LeastSquaresBatch|PackedVectors)[\w.]*)`')
    for path in list(files('t3toolbox')) + list(files('docs', ('.md', '.rst'))):
        text = open(path).read()
        flat = re.sub(r'\s*\n\s*', ' ', text)
        for m in role.finditer(flat):
            target = m.group(1)
            kind = ('FUZZY(refspecific)' if target.lstrip('~').startswith('.') else
                    'qualified' if 't3toolbox.' in target else 'bare(current module)')
            print('  %-50s %-22s %s' % (rel(path), kind, target))
    for path in files('t3toolbox'):
        if path.endswith(os.path.join('backend', 'fitting.py')):
            continue
        tree = ast.parse(open(path).read())
        fx = Funcs(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                anns = [a.annotation for a in node.args.args + node.args.kwonlyargs if a.annotation is not None]
                if node.returns is not None:
                    anns.append(node.returns)
                for a in anns:
                    t = ast.unparse(a)
                    if 'LeastSquaresBatch' in t:
                        print('  ANNOTATION %s:%d %s%s: %s' % (rel(path), node.lineno, fx.at(node.lineno),
                                                              ' (private)' if node.name.startswith('_') else '', t))


if __name__ == '__main__':
    print('k4_scan on', ROOT)
    section_a()
    section_b()
    section_c()
    section_d()
    section_e()
