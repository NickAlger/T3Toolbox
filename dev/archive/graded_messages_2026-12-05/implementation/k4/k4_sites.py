#!/usr/bin/env python3
"""K4's site scan (stdlib only: ``ast`` + ``doctest`` + ``re``): every place K4's frontend change reaches.

    python3 k4_sites.py [REPO] [--detail]

Scanned: every ``.py`` under ``t3toolbox/``, ``tests/``, ``examples/`` (the code, and the ``>>>`` examples of every
string constant: the module doctests), and the ``>>>`` examples of ``docs/*.md``, ``docs/contributor/*.md``,
``docs/*.rst``, ``README.md``. A doctest is parsed statement by statement (a failed parse is listed, never skipped).

Families (``file:line [where] FAMILY detail``):

  REMOVED   a reference to what K4 deletes or rewrites: ``_check_sample``, ``_as_index``, ``_is_packed``,
            ``prepare_batch``, ``_frontend_draw``, ``pack_if_ragged``, ``is_packed`` (in frontend modules only: the
            backend ones are K5's), ``unscale_coordinates`` on a uniform object (every call listed; the run says which
            object), ``pack_batch``
  BATCH     a construction ``LeastSquaresBatch(...)`` (or ``dc.replace`` of a batch is not followed), classed by where
            the file takes the name: FRONT (``t3toolbox.fitting``, ``t3toolbox``, ``fitting.``/``t3t.`` attribute),
            BACK (``t3toolbox.backend.fitting``, ``bfit.``/``fb.``/``bf.``/``backend_fitting.`` attribute), ? (unknown)
  CONSUMER  a call that takes a batch, classed FRONT (``local_model`` of ``t3toolbox.fitting``, the frontend
            optimizers ``newton_cg``/``mc_sgd``/``adam``/``gradient_descent`` of ``t3toolbox.optimizers`` or
            ``t3toolbox``) or BACK (``bopt.*`` / ``backend.optimizers`` optimizers and ``local_model``, ``.query(``,
            ``pack_batch``, ``make_newton_display``, ``flat_draw``, ``point_value_and_gradient``)
  MIX       per FILE: the batch name's tier and the consumers' tiers. FRONT-name + BACK-consumer (the plan's first
            measurement); BACK-name + FRONT-consumer (its second)
  XREF      a Sphinx role naming ``LeastSquaresBatch`` (``:py:class:`` and friends, MyST ``{py:class}``), short (no
            module) or qualified (the plan's third measurement)
  UMETHOD   (library code only) the uniform frontend's per-mode parameters: each method of
            ``UniformTuckerTensorTrain`` / ``UT3Tangent`` with a parameter ``ww``, ``c``, ``index`` or ``scales``
Exit 0; the counts are the record.
"""
import ast
import collections
import doctest
import os
import re
import sys

REPO = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else \
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
DETAIL = '--detail' in sys.argv

REMOVED = {'_check_sample', '_as_index', '_is_packed', 'prepare_batch', '_frontend_draw', 'pack_if_ragged',
           'is_packed', 'unscale_coordinates', 'pack_batch'}
FRONT_OPT = {'newton_cg', 'mc_sgd', 'adam', 'gradient_descent'}
BACK_CALLS = {'pack_batch', 'make_newton_display', 'flat_draw', 'point_value_and_gradient'}
FRONT_MODS = {'t3toolbox.fitting', 't3toolbox', 't3toolbox.optimizers'}
BACK_MODS = {'t3toolbox.backend.fitting', 't3toolbox.backend.optimizers', 't3toolbox.backend.uniform_fitting',
             't3toolbox.backend.optimizer_display'}

sites = []


def rel(path):
    return os.path.relpath(path, REPO)


class Scan(ast.NodeVisitor):
    def __init__(self, path, where, lib, line0=0):
        self.path, self.where, self.lib, self.line0 = path, where, lib, line0
        self.aliases = {}           # local name -> module or 'module.name'

    def add(self, node, family, detail):
        sites.append((rel(self.path), self.line0 + getattr(node, 'lineno', 0), self.where, family, detail))

    def visit_Import(self, node):
        for a in node.names:
            self.aliases[a.asname or a.name.split('.')[0]] = a.name if a.asname else a.name.split('.')[0]
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        mod = node.module or ''
        for a in node.names:
            self.aliases[a.asname or a.name] = '%s.%s' % (mod, a.name)
            if a.name in REMOVED and not self.lib_backend():
                self.add(node, 'REMOVED', 'import %s from %s' % (a.name, mod))
        self.generic_visit(node)

    def lib_backend(self):
        return self.lib and '/backend/' in self.path

    def tier_of_name(self, func):
        '''For a call target: (tier, name) where tier is FRONT / BACK / ? from the alias table.'''
        if isinstance(func, ast.Name):
            full = self.aliases.get(func.id, '')
            name = func.id
        elif isinstance(func, ast.Attribute):
            base = func.value
            name = func.attr
            if isinstance(base, ast.Name):
                full = self.aliases.get(base.id, base.id) + '.' + name
            else:
                full = '?.' + name
        else:
            return '?', ''
        mod = full.rsplit('.', 1)[0]
        if mod in BACK_MODS or '.backend.' in full:
            return 'BACK', name
        if mod in FRONT_MODS:
            return 'FRONT', name
        return '?', name

    def visit_Call(self, node):
        tier, name = self.tier_of_name(node.func)
        if name == 'LeastSquaresBatch':
            kind = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else '?'
            self.add(node, 'BATCH', '%s kind=%s' % (tier, kind))
        if name == 'local_model' or (name in FRONT_OPT):
            self.add(node, 'CONSUMER', '%s %s' % (tier, name))
        elif name in BACK_CALLS or name == 'query':
            self.add(node, 'CONSUMER', '%s %s' % ('BACK' if name != 'query' else 'BACK', name))
        if name in REMOVED and not self.lib_backend():
            self.add(node, 'REMOVED', '%s %s' % (tier, name))
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if self.lib and self.where.startswith(('class UniformTuckerTensorTrain', 'class UT3Tangent')):
            params = [a.arg for a in node.args.args]
            per_mode = [p for p in params if p in ('ww', 'c', 'index', 'scales')]
            if per_mode:
                self.add(node, 'UMETHOD', '%s(%s)' % (node.name, ', '.join(per_mode)))
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        old = self.where
        self.where = 'class %s' % node.name
        self.generic_visit(node)
        self.where = old


def scan_source(path, src, where, lib, line0=0, aliases=None):
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        sites.append((rel(path), line0 + (e.lineno or 0), where, 'UNPARSED', str(e)))
        return None
    s = Scan(path, where, lib, line0)
    if aliases:
        s.aliases.update(aliases)
    s.visit(tree)
    return s


def doctest_sources(text):
    parser = doctest.DocTestParser()
    out = []
    try:
        for ex in parser.get_examples(text):
            out.append((ex.lineno, ex.source))
    except ValueError as e:
        out.append((0, None))
    return out


XREF = re.compile(r'(:py:[a-z]+:|\{py:[a-z]+\})`([^`]*LeastSquaresBatch[^`]*)`')


def scan_xrefs(path, text):
    for i, line in enumerate(text.splitlines(), 1):
        for m in XREF.finditer(line):
            target = m.group(2).lstrip('~').lstrip('.')
            short = not target.startswith('t3toolbox.')
            sites.append((rel(path), i, '', 'XREF', '%s %s%s' % ('SHORT' if short else 'QUALIFIED', m.group(1),
                                                                  m.group(2))))


def main():
    files = []
    for top in ('t3toolbox', 'tests', 'examples'):
        for d, _, fs in os.walk(os.path.join(REPO, top)):
            files += [os.path.join(d, f) for f in fs if f.endswith('.py')]
    for path in sorted(files):
        src = open(path).read()
        lib = rel(path).startswith('t3toolbox/')
        s = scan_source(path, src, 'code', lib)
        aliases = dict(s.aliases) if s else {}
        scan_xrefs(path, src)
        tree = ast.parse(src)
        for node in ast.walk(tree):                         # the doctests of every string constant
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and '>>>' in node.value:
                line = 0
                for lineno, source in doctest_sources(node.value):
                    if source is None:
                        sites.append((rel(path), node.lineno, 'doctest', 'UNPARSED', 'doctest parse'))
                        continue
                    sd = scan_source(path, source, 'doctest', False, node.lineno + lineno, aliases)
                    if sd:
                        aliases.update(sd.aliases)
    pages = []
    for d in ('docs', os.path.join('docs', 'contributor')):
        for f in sorted(os.listdir(os.path.join(REPO, d))):
            if f.endswith(('.md', '.rst')):
                pages.append(os.path.join(REPO, d, f))
    pages.append(os.path.join(REPO, 'README.md'))
    for path in pages:
        text = open(path).read()
        scan_xrefs(path, text)
        aliases = {}
        for lineno, source in doctest_sources(text):
            if source is None:
                sites.append((rel(path), 0, 'page', 'UNPARSED', 'doctest parse'))
                continue
            sd = scan_source(path, source, 'page', False, lineno + 1, aliases)
            if sd:
                aliases.update(sd.aliases)

    fam = collections.Counter(s[3] for s in sites)
    print('# K4 site scan of %s' % REPO)
    print('# counts by family:', dict(sorted(fam.items())))
    # BATCH by tier and place
    for family in ('REMOVED', 'BATCH', 'CONSUMER', 'XREF', 'UMETHOD'):
        rows = [s for s in sites if s[3] == family]
        by = collections.Counter((s[0].split('/')[0] if not s[0].startswith('t3toolbox/backend') else 't3toolbox/backend',
                                  s[2], s[4].split()[0] if family != 'REMOVED' else s[4]) for s in rows)
        print('\n## %s (%d)' % (family, len(rows)))
        for k, v in sorted(by.items()):
            print('  %4d  %s' % (v, '  '.join(k)))
    # MIX: per file
    per_file = collections.defaultdict(lambda: collections.Counter())
    for f, _, where, family, detail in sites:
        if family in ('BATCH', 'CONSUMER'):
            per_file[f][(family, detail.split()[0])] += 1
    print('\n## MIX (per file: batch names by tier / consumers by tier)')
    m1, m2 = [], []
    for f, c in sorted(per_file.items()):
        fb_ = c[('BATCH', 'FRONT')]
        bb = c[('BATCH', 'BACK')]
        fc = c[('CONSUMER', 'FRONT')]
        bc = c[('CONSUMER', 'BACK')]
        flag = []
        if fb_ and bc:
            flag.append('FRONT-name+BACK-consumer')
            m1.append(f)
        if bb and fc:
            flag.append('BACK-name+FRONT-consumer')
            m2.append(f)
        print('  %-60s batch FRONT %3d BACK %3d ? %3d | consumer FRONT %3d BACK %3d  %s'
              % (f, fb_, bb, c[('BATCH', '?')], fc, bc, ' '.join(flag)))
    print('\n# FRONT-name + BACK-consumer: %d files; BACK-name + FRONT-consumer: %d files' % (len(m1), len(m2)))
    if DETAIL:
        print('\n## detail')
        for s in sorted(sites):
            print('%s:%d [%s] %s %s' % s)


main()
