#!/usr/bin/env python3
"""K1 part 5: every reference to the four one-weight functions of `backend/jets.py` that part 5 deletes, and to the
private helpers only they use, by `ast`, `tokenize` and `doctest` (standard library only; never imports the library).
Part 5's prose (`prose_edits.md` §9) and plan (`K1_part5_PLAN.md`) are built on this scan's output, and the build's last
check is that it finds nothing left but the listed keeps and the sites out of K1's scope.

    python3 part5_sites.py [REPO] [--detail] [--kind KIND]    # exit 1 while a site to act on is left

THE NAMES. `OLD`: `data_metric` (the function of `jets`, re-exported by `t3toolbox.fitting`; never the batch's method
`batch.data_metric(r)` nor `probe_data_metric` and its siblings), `blocks_to_weight`,
`derivative_weight_to_taylor_weight`, `prepare_derivative_data`. `PRIVATE`: the private helpers of `jets` whose every
caller is an `OLD` function or another such helper (a fixpoint over `jets.py`'s own call graph, computed here and
printed; a helper that also has a caller that stays is not one, and its own texts are scanned for the old names like
any text).

THE PLACES, counted apart: `lib` the library's code (`t3toolbox/**.py`), `libdoc` its docstrings' doctests, `tests`,
`examples`, `pages` the pages' doctests (`docs/*.md`, `docs/contributor/*.md`, `docs/*.rst`), `prose` every other text:
docstrings and comments of the library, tests and examples, and the pages' text outside their doctests.

THE SITES (KIND):
- DEF     the definition of an OLD or PRIVATE function (its body, docstring and doctests go with it: the sites inside
          its span are counted as IN-DEF, not one by one);
- CALL    a call `name(...)`, `<module>.name(...)` (for `data_metric`, only on a module: `jets.`, `bjets.`,
          `fitting.`, ...; a call on anything else is the batch's method, listed apart as METHOD, never a site);
- IMPORT  `from ... import name`;
- REF     any other load of the name (passed as a value, `getattr`'s attribute, ...);
- STR     a string constant equal to a name (`__all__`, a list of names, a `getattr` key, a case label);
- STRTXT  a string constant (not a docstring) that contains a name (a message, source code run in a subprocess);
- ROLE    a cross-reference role in prose, `:py:func:`name`` (with or without a module path);
- PROSE   any other mention in a docstring, a comment, or a page's text.

THE VERDICTS: what part 5 does with the site (read from the tables below, keyed by file and scope, first match):
DELETE (goes with its function or its re-export), REWRITE (the text or the call, to the target named), TESTDEL (a test
deleted with its subject), REBASE (a test that stays, on another oracle, named), KEEP (on purpose, with the reason),
OUT (out of K1's scope: P17, P19 or K6, with the reason), UNCLASSIFIED (no rule: never left at the end). The exit
status is 1 while a DELETE, REWRITE, TESTDEL, REBASE or UNCLASSIFIED site is left.
"""
import ast
import collections
import doctest
import io
import pathlib
import re
import sys
import tokenize

ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
REPO = pathlib.Path(ARGS[0]) if ARGS else pathlib.Path(__file__).resolve().parents[4]
DETAIL = '--detail' in sys.argv
ONLY_KIND = sys.argv[sys.argv.index('--kind') + 1] if '--kind' in sys.argv else None

OLD = ('data_metric', 'blocks_to_weight', 'derivative_weight_to_taylor_weight', 'prepare_derivative_data')
JETS = 't3toolbox/backend/jets.py'
# the modules through which an OLD name is reached as an attribute (`jets.data_metric`): their dotted paths
MODULES = ('t3toolbox.backend.jets', 't3toolbox.fitting')


# -------------------------------------------------------------------------------------------------------------------
# The private helpers only the OLD functions use (a fixpoint over jets.py's own call graph)
# -------------------------------------------------------------------------------------------------------------------

def jets_call_graph(tree):
    '''{top-level function name: the set of names it calls or loads}, and the names loaded at module level.'''
    graph, module_level = {}, set()
    for node in tree.body:
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            graph[node.name] = names
        else:
            module_level |= names
    return graph, module_level


def only_old_helpers(tree):
    graph, module_level = jets_call_graph(tree)
    private = {f for f in graph if f.startswith('_')}
    dead = set(OLD)
    while True:
        new = {h for h in private - dead
               if h not in module_level
               and all(f in dead for f, uses in graph.items() if h in uses and f != h)
               and any(h in uses for f, uses in graph.items() if f != h)}
        if not new:
            return sorted(dead - set(OLD)), graph
        dead |= new


JETS_TREE = ast.parse((REPO / JETS).read_text())
BUILT = not any(isinstance(n, ast.FunctionDef) and n.name == 'data_metric' for n in JETS_TREE.body)   # part 5 built
PRIVATE, GRAPH = only_old_helpers(JETS_TREE)
NAMES = tuple(OLD) + tuple(PRIVATE)


# -------------------------------------------------------------------------------------------------------------------
# The verdicts. RULES: (kind or None, file glob or exact, scope regex or None, line-text regex or None, verdict, why).
# First match wins. A scope is the enclosing `Class.function` (a doctest's: its docstring's owner; a page: '<page>';
# module level: '<module>').
# -------------------------------------------------------------------------------------------------------------------

S1 = 'S1: "pass ``data_metric(r, weight, minibatch_scale)``" -> the kind\'s metric (prose_edits.md §9.3)'
S2 = 'S2: "``c = data_metric(r, weight, minibatch_scale)``" -> the kind\'s metric (prose_edits.md §9.3)'
PREP = 'the derivative data go through prepare_probe/apply_derivative_data since part 4: the text says so (§9.6)'
HISTORY = 'history: the text says what the test replaced; nothing calls the name (§9.6)'
RULES = [
    # ---- jets.py: the functions themselves, their __all__ entries, the texts that name them
    ('DEF', JETS, None, None, 'DELETE', 'the function, its docstring and doctests'),
    ('IN-DEF', JETS, None, None, 'DELETE', 'inside a deleted function'),
    ('STR', JETS, r'^<module>$', None, 'DELETE', "its entry in jets.__all__"),
    (None, JETS, r'^<module>$', r"its method ``data_metric``", 'KEEP',
     "the batch's method, which the bullet names in the deleted function's place (§9.1.2)"),
    (None, JETS, r'^<module>$', None, 'REWRITE', "jets' module docstring (prose_edits.md §9.1)"),
    (None, JETS, r'^_taylor_weight$', None, 'REWRITE',
     "_taylor_weight folds into _taylor_block_weight, its one caller left; its message goes (§9.1, P5-2)"),
    (None, JETS, r'^_metric$', None, 'REWRITE', "_metric's callers sentence (§9.1)"),
    # ---- t3toolbox/fitting.py: the re-exports
    ('IMPORT', 't3toolbox/fitting.py', None, None, 'DELETE', 'the re-export (D4)'),
    ('STR', 't3toolbox/fitting.py', None, None, 'DELETE', 'its entry in t3toolbox.fitting.__all__ (D4)'),
    (None, 't3toolbox/fitting.py', r'^<module>$', None, 'REWRITE', "the module docstring's list (§9.2)"),
    # ---- the six docstring-only modules: the fixed substitutions
    (None, 't3toolbox/backend/probing.py', None, r'c = data_metric', 'REWRITE', S2),
    (None, 't3toolbox/backend/probing.py', None, None, 'REWRITE', S1),
    (None, 't3toolbox/backend/apply.py', None, r'c = data_metric', 'REWRITE', S2),
    (None, 't3toolbox/backend/apply.py', None, None, 'REWRITE', S1),
    (None, 't3toolbox/backend/entries.py', None, r'c = data_metric', 'REWRITE', S2),
    (None, 't3toolbox/backend/entries.py', None, None, 'REWRITE', S1),
    (None, 't3toolbox/manifold.py', None, r'c = data_metric', 'REWRITE', S2),
    (None, 't3toolbox/manifold.py', None, None, 'REWRITE', S1),
    (None, 't3toolbox/tucker_tensor_train.py', None, r'c = data_metric', 'REWRITE', S2),
    (None, 't3toolbox/tucker_tensor_train.py', None, None, 'REWRITE', S1),
    (None, 't3toolbox/uniform_tucker_tensor_train.py', None, r'c = data_metric', 'REWRITE', S2),
    (None, 't3toolbox/uniform_tucker_tensor_train.py', None, None, 'REWRITE', S1),
    # ---- the contributor page whose exemplar is data_metric's signature
    (None, 'docs/contributor/signature_style.md', None, None, 'REWRITE',
     "the exemplar of the sampling signatures becomes probing.t3_probe_corewise_transpose's (§9.5)"),
    # ---- tests/test_data_metric.py (§9.6, plan §2)
    (None, 'tests/test_data_metric.py', r'^TestValues\.', None, 'REBASE',
     'onto probe/apply/entries_data_metric with the full weights the rule allows, against metric_loop'),
    (None, 'tests/test_data_metric.py', r'^TestStructure\.test_both_factors_are_required$', None, 'REBASE',
     'moved to TestTheThreeMetrics.test_every_argument_is_required: the three metrics take every argument (P5-4)'),
    (None, 'tests/test_data_metric.py', r'^TestStructure\.', None, 'TESTDEL',
     "data_metric's own pairing rule; what still holds is TestTheThreeMetrics.test_the_refusals' (and P5-4)"),
    (None, 'tests/test_data_metric.py', r'^TestPrecision\.', None, 'REBASE',
     'onto apply_data_metric with a full weight F + (1,): the same grid of dtypes'),
    (None, 'tests/test_data_metric.py', r'^TestBlocksToWeight\.(test_the_placement_against_a_loop|test_wrong_blocks_raise)',
     None, 'TESTDEL', 'blocks_to_weight is its subject'),
    (None, 'tests/test_data_metric.py', r'^TestBlocksToWeight\.', None, 'REBASE',
     "the bitwise bridge kept as a test of the kind's metric with the blocks as its block weight (note §6.2)"),
    (None, 'tests/test_data_metric.py', r'^<module>$', None, 'REWRITE', 'the module docstring'),
    # ---- tests/test_jets.py
    (None, 'tests/test_jets.py', r'^TestDerivativeData\.(test_the_weight_goes_the_opposite_way_on_its_jet_axes|'
     r'test_the_objective_written_on_derivatives_is_reproduced|test_a_given_weight_and_validation_data_are_converted)',
     None, 'TESTDEL', "the one-weight function is its subject; TestTheDerivativeBlockWeight has the block weight's"),
    (None, 'tests/test_jets.py', r'^TestDerivativeData\.', None, 'REBASE',
     'onto prepare_probe/apply_derivative_data, the factorial table written out (§9.6)'),
    # (on the built tree: what is left in TestFrontendReach is its list of the names t3toolbox.fitting lacks)
    ('STR', 'tests/test_jets.py', r'^TestFrontendReach\.', None, 'KEEP' if BUILT else 'REWRITE',
     'the absence of the four from t3toolbox.fitting, asserted (§9.6)' if BUILT else
     'the re-exported names (D4); the four old names join the not-re-exported list'),
    (None, 'tests/test_jets.py', r'^TestFrontendReach\.', None, 'REWRITE',
     'the re-exported names (D4); the four old names join the not-re-exported list'),
    (None, 'tests/test_jets.py', r'^TestTheDerivativeBlockWeight\.', None, 'KEEP', HISTORY),
    (None, 'tests/test_jets.py', r'^TestCheckers\.', None, 'REWRITE', "the old placement written out in the test"),
    (None, 'tests/test_jets.py', r'^<module>$', None, 'REWRITE', 'the module docstring'),
    # ---- tests/test_dispatch.py
    (None, 'tests/test_dispatch.py', r'^_fmodel$', None, 'REWRITE', PREP),
    (None, 'tests/test_dispatch.py', r'^TestDispatch\._data_metric_cases$', None, 'REBASE',
     'the jit cases of the three metrics with both weights, a traced scale (test renamed)'),
    (None, 'tests/test_dispatch.py', r'^TestDispatch\.test_jit_data_metric_and_blocks_to_weight$', None, 'REBASE',
     'renamed test_jit_the_three_data_metrics'),
    (None, 'tests/test_dispatch.py', None, None, 'TESTDEL', "an old function's row (its rows go; the test stays)"),
    # ---- tests/test_jax_absent.py
    (None, 'tests/test_jax_absent.py', None, None, 'TESTDEL', "the old functions' lines of the jax-absent script"),
    # ---- tests/test_type_laws.py: the laws hold of the metrics that stay
    (None, 'tests/test_type_laws.py', r'^TestDataMetric\.test_blocks_to_weight_and_the_batch_method$', None,
     'TESTDEL', "the blocks_to_weight subTest goes; the batch method's stays (test renamed)"),
    (None, 'tests/test_type_laws.py', None, None, 'REBASE', 'the same law, on probe/apply_data_metric'),
    # ---- tests/test_sampling_typed.py
    (None, 'tests/test_sampling_typed.py', None, None, 'REBASE',
     'the laws on derivative_block_weight_to_taylor, prepare_*_derivative_data and the metrics (§9.6)'),
    # ---- the rest of the tests
    (None, 'tests/test_block_sums.py', None, None, 'REWRITE', "'per block' placed by the test itself (§9.6)"),
    (None, 'tests/test_fitting.py', None, None, 'REWRITE', PREP),
    (None, 'tests/_fits.py', None, None, 'REWRITE', PREP),
    (None, 'tests/backend/test_curvature.py', None, None, 'REWRITE', PREP),
    (None, 'tests/backend/test_optimizers.py', None, None, 'REWRITE', PREP),
    (None, 'tests/test_oracle_data_space.py', None, None, 'KEEP', HISTORY),
    (None, 'tests/test_sampling_definitions.py', None, None, 'KEEP',
     "a subTest label naming the old full form, which the test refuses as a block weight"),
]


def verdict(kind, rel, scope, text):
    for k, f, s, t, v, why in RULES:
        if k is not None and k != kind:
            continue
        if k is None and kind in ('DEF', 'IN-DEF'):
            continue
        if f != rel:
            continue
        if s is not None and not re.search(s, scope):
            continue
        if t is not None and not re.search(t, text):
            continue
        return v, why
    return 'UNCLASSIFIED', ''


# -------------------------------------------------------------------------------------------------------------------
# The scan
# -------------------------------------------------------------------------------------------------------------------

def mention_regex():
    '''A mention of a name in text: not part of a longer identifier; `data_metric` not after `probe_` etc. (the
    `(?<![\\w])` excludes them) and, after a dot, only after a module's name (jets., fitting., ...).'''
    return re.compile(r'(?<![\w])(?:([\w]+)\.)?(%s)\b' % '|'.join(re.escape(n) for n in NAMES))


MENTION = mention_regex()
MODULE_WORDS = {'jets', 'bjets', 'backend_jets', 'fitting', 'fit', 'tfit', 't3fit', 'backend'}


def mentions(text):
    '''(name, is_role) for every mention of an old name in a line of text; a method-style `<x>.data_metric` with
    `<x>` not a module's word is the batch's method and is skipped.'''
    out = []
    for m in MENTION.finditer(text):
        qualifier, name = m.group(1), m.group(2)
        if qualifier is not None and qualifier not in MODULE_WORDS and not text[:m.start()].endswith(
                ('t3toolbox.', 'backend.')):
            if name == 'data_metric':
                continue                    # batch.data_metric, LeastSquaresBatch.data_metric, b.data_metric: a method
        start = text.rfind(':py:', 0, m.start())
        if name == 'data_metric' and start != -1 and text[start:].startswith(':py:meth:') \
                and ' ' not in text[start:m.start()]:
            continue                        # :py:meth:`data_metric`: the batch's method
        is_role = start != -1 and '`' in text[start:m.start()] and ' ' not in text[start:m.start()].split('`', 1)[1]
        out.append((name, is_role))
    return out


class Scope(ast.NodeVisitor):
    '''The enclosing scope of every node: a {line: qualname} map built from the definitions' spans.'''

    def __init__(self, tree):
        self.spans = []                     # (first line, last line, qualname, is_old_def)
        self._stack = []
        self.visit(tree)

    def _visit_def(self, node):
        self._stack.append(node.name)
        self.spans.append((node.lineno, node.end_lineno, '.'.join(self._stack),
                           len(self._stack) == 1 and node.name in NAMES and not isinstance(node, ast.ClassDef)))
        self.generic_visit(node)
        self._stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _visit_def

    def at(self, line):
        best = None
        for first, last, name, _ in self.spans:
            if first <= line <= last and (best is None or first >= best[0]):
                best = (first, name)
        return best[1] if best else '<module>'

    def in_old_def(self, line):
        return any(first <= line <= last and old for first, last, _, old in self.spans)


def module_aliases(tree):
    '''Local names bound to `t3toolbox.backend.jets` or `t3toolbox.fitting` (`import ... as x`, `from ... import x`).'''
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in MODULES:
                    out.add(a.asname or a.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                if '%s.%s' % (node.module, a.name) in MODULES:
                    out.add(a.asname or a.name)
    return out


def code_sites(source, aliases):
    '''(kind, name, line, detail) for the code of one source (a file, or one doctest example).'''
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None, []
    aliases = aliases | module_aliases(tree)
    out, methods = [], []
    docstring_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, 'value', None), ast.Constant) \
                    and isinstance(first.value.value, str):
                docstring_nodes.add(id(first.value))
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in NAMES:
                out.append(('CALL', f.id, node.lineno, ast.unparse(f)))
                called.add(id(f))
            elif isinstance(f, ast.Attribute) and f.attr in NAMES:
                receiver = ast.unparse(f.value)
                on_module = receiver in aliases or receiver.endswith(('.jets', '.fitting')) \
                    or receiver in MODULE_WORDS
                if f.attr == 'data_metric' and not on_module:
                    methods.append((receiver, node.lineno))
                elif receiver in ('self', 'cls'):
                    pass                                    # a method of the test's own class (`self._check_pair`)
                else:
                    out.append(('CALL', f.attr, node.lineno, ast.unparse(f)))
                called.add(id(f))
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name in NAMES:
                    out.append(('IMPORT', a.name, node.lineno, 'from %s import %s' % (node.module, a.name)))
    for node in tree.body:                                  # top-level definitions only (a method is not one)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in NAMES:
            out.append(('DEF', node.name, node.lineno, 'def %s' % node.name))
    for node in ast.walk(tree):
        if id(node) in called:
            continue
        if isinstance(node, ast.Name) and node.id in NAMES and isinstance(node.ctx, ast.Load):
            out.append(('REF', node.id, node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and node.attr in NAMES and isinstance(node.ctx, ast.Load):
            receiver = ast.unparse(node.value)
            if receiver in ('self', 'cls'):
                continue
            if node.attr == 'data_metric' and not (receiver in aliases or receiver in MODULE_WORDS
                                                   or receiver.endswith(('.jets', '.fitting'))):
                continue
            out.append(('REF', node.attr, node.lineno, ast.unparse(node)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
            if node.value in NAMES:
                out.append(('STR', node.value, node.lineno, repr(node.value)))
            else:
                for name, _ in mentions(node.value):
                    out.append(('STRTXT', name, node.lineno, node.value.strip().splitlines()[0][:60]))
                    break
    return tree, out, methods


def text_sites(path_rel, source):
    '''(kind, name, line, text) for the prose of a Python file: docstrings (outside their doctest examples) and
    comments.'''
    out = []
    lines = source.splitlines()
    doctest_lines = set()
    tree = ast.parse(source)
    parser = doctest.DocTestParser()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if not (isinstance(first, ast.Expr) and isinstance(getattr(first, 'value', None), ast.Constant)
                    and isinstance(first.value.value, str)):
                continue
            for i in range(first.lineno, first.end_lineno + 1):
                text = lines[i - 1]
                stripped = text.strip()
                if stripped.startswith(('>>>', '...')):
                    doctest_lines.add(i)
                    continue
                for name, is_role in mentions(text):
                    out.append(('ROLE' if is_role else 'PROSE', name, i, stripped))
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                for name, is_role in mentions(tok.string):
                    out.append(('ROLE' if is_role else 'PROSE', name, tok.start[0], lines[tok.start[0] - 1].strip()))
    except tokenize.TokenError:
        pass
    return out


def docstring_examples(tree):
    parser = doctest.DocTestParser()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=True)
            if not doc or '>>>' not in doc:
                continue
            start = node.body[0].lineno
            try:
                for ex in parser.get_examples(doc):
                    yield ex.source, start + ex.lineno
            except ValueError:
                continue


def scan():
    sites, methods, skipped = [], [], []
    files = sorted(REPO.glob('t3toolbox/**/*.py')) + sorted(REPO.glob('tests/**/*.py')) \
        + sorted(REPO.glob('examples/*.py'))
    for path in files:
        rel = str(path.relative_to(REPO))
        place = 'lib' if rel.startswith('t3toolbox/') else 'tests' if rel.startswith('tests/') else 'examples'
        source = path.read_text()
        tree, found, meth = code_sites(source, set())
        scope = Scope(tree)
        methods += [(rel, line, r) for r, line in meth]
        for kind, name, line, detail in found:
            in_def = kind != 'DEF' and scope.in_old_def(line)
            sites.append((place, rel, line, 'IN-DEF' if in_def else kind, name, scope.at(line), detail))
        if place == 'lib':
            aliases = module_aliases(tree)
            for source_ex, line in docstring_examples(tree):
                _, ex_found, ex_meth = code_sites(source_ex, aliases)
                methods += [(rel, line, r) for r, _ in ex_meth]
                for kind, name, _, detail in ex_found:
                    in_def = scope.in_old_def(line)
                    sites.append(('libdoc', rel, line, 'IN-DEF' if in_def else kind, name, scope.at(line), detail))
        for kind, name, line, text in text_sites(rel, source):
            in_def = scope.in_old_def(line)
            sites.append(('prose', rel, line, 'IN-DEF' if in_def else kind, name, scope.at(line), text))
    pages = sorted(REPO.glob('docs/*.md')) + sorted(REPO.glob('docs/contributor/*.md')) + sorted(REPO.glob('docs/*.rst'))
    parser = doctest.DocTestParser()
    for path in pages:
        rel = str(path.relative_to(REPO))
        text = path.read_text()
        lines = text.splitlines()
        example_lines = set()
        try:
            examples = parser.get_examples(text)
        except ValueError:
            examples = None
            skipped.append(rel)
        for ex in examples or ():
            n = ex.source.count('\n')
            example_lines |= set(range(ex.lineno + 1, ex.lineno + 1 + n))
            _, ex_found, ex_meth = code_sites(ex.source, set())
            methods += [(rel, ex.lineno + 1, r) for r, _ in ex_meth]
            for kind, name, line, detail in ex_found:
                sites.append(('pages', rel, ex.lineno + line, kind, name, '<page>', detail))
        for i, line in enumerate(lines, 1):
            if i in example_lines or line.lstrip().startswith(('>>>', '...')):
                continue
            for name, is_role in mentions(line):
                sites.append(('prose', rel, i, 'ROLE' if is_role else 'PROSE', name, '<page>', line.strip()))
    return sites, methods, skipped


ACT = ('DELETE', 'REWRITE', 'TESTDEL', 'REBASE', 'UNCLASSIFIED')


def main():
    sites, methods, skipped = scan()
    print('K1 part 5 sites (k1/part5_sites.py), %s' % REPO)
    print('OLD: %s' % ', '.join(OLD))
    print('PRIVATE (jets helpers whose every caller is an OLD function or such a helper): %s'
          % (', '.join(PRIVATE) or 'none'))
    rows = []
    for place, rel, line, kind, name, scope, detail in sites:
        v, why = verdict(kind, rel, scope, detail)
        rows.append((place, rel, line, kind, name, scope, detail, v, why))
    by = collections.Counter((r[0], r[3]) for r in rows)
    print('\nBy place and kind:')
    for place in ('lib', 'libdoc', 'tests', 'examples', 'pages', 'prose'):
        cells = ['%s %d' % (k, by[(place, k)]) for k in
                 ('DEF', 'IN-DEF', 'CALL', 'IMPORT', 'REF', 'STR', 'STRTXT', 'ROLE', 'PROSE') if by[(place, k)]]
        print('  %-8s %s' % (place, ', '.join(cells) or '-'))
    print('\nBy verdict:')
    for v, n in collections.Counter(r[7] for r in rows).most_common():
        print('  %-12s %d' % (v, n))
    print('\nBy file (sites; verdicts):')
    per_file = collections.OrderedDict()
    for r in rows:
        per_file.setdefault(r[1], []).append(r)
    for rel, rs in per_file.items():
        print('  %-48s %4d  %s' % (rel, len(rs), ', '.join('%s %d' % kv for kv in
                                                          sorted(collections.Counter(r[7] for r in rs).items()))))
    if DETAIL:
        print('\nEvery site (place kind verdict file:line scope name | detail | why):')
        for r in sorted(rows, key=lambda r: (r[1], r[2])):
            if ONLY_KIND and r[3] != ONLY_KIND and r[7] != ONLY_KIND:
                continue
            print('  %-7s %-7s %-12s %s:%d %s %s | %s%s' % (r[0], r[3], r[7], r[1], r[2], r[5], r[4], r[6][:90],
                                                          (' | ' + r[8]) if r[8] else ''))
        print('\nNot sites: the batch\'s method `<x>.data_metric(...)` (file:line receiver):')
        for rel, line, receiver in sorted(methods):
            print('  %s:%d %s' % (rel, line, receiver))
    for rel in skipped:
        print('SKIPPED (doctest cannot parse it; CI skips it too): %s' % rel)
    left = sum(1 for r in rows if r[7] in ACT)
    print('\nsites left to act on: %d' % left)
    return 1 if left else 0


if __name__ == '__main__':
    sys.exit(main())
