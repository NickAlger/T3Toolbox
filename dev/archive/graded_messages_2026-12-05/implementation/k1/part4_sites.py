#!/usr/bin/env python3
"""K1 part 4: every site of the batch's one weight that part 4 must change, by `ast` (standard library only; never
imports the library). The list of K1_part4's prose (`prose_edits.md` §8.11 (b)) is this scan's output, and the build's
last check is that the scan finds nothing left to change.

    python3 part4_sites.py [REPO] [--detail]          # exit 1 if a CHANGE or UNCLASSIFIED site is left

Scanned: the library's code and its docstrings' doctests (`t3toolbox/**.py`), the tests (`tests/**.py`), the examples,
and the pages' doctests (`docs/*.md`, `docs/contributor/*.md`, `docs/*.rst`; a page doctest cannot parse is listed as
SKIPPED, as CI skips `doctest_style.md`). Each source is parsed with `ast`; a doctest example on its own.

What is a site:
- W=   a call with the keyword `weight=` (any callee). Its verdict is the callee's in KEEP below (a callee that keeps a
       parameter named `weight` after part 4, with the reason), else CHANGE;
- DEF  a function or lambda with a parameter named `weight`: KEEP by (file, name) in KEEP, KEEP_FILES, else CHANGE (a test-local
       helper that takes a block table is renamed `block_weight`, D5);
- .w   a read of the attribute `.weight`: KEEP by the (file, expression) of KEEP_ATTRIBUTES (an object that is not a
       batch), else CHANGE;
- 'w'  the string literal 'weight' (a field named by a string: `getattr`, a tuple of field names, a dict key): KEEP by
       (file, line text) in KEEP_STRINGS, else CHANGE;
- CALL a call of `check_weight`, `pack_data` or `_pack_data_space`, and a definition of one: CHANGE (deleted in
       part 4).
UNCLASSIFIED is a W= or DEF whose callee is in neither table and is not plainly a batch's (never left at the end).
"""
import ast
import collections
import doctest
import os
import pathlib
import sys

REPO = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else \
    pathlib.Path(__file__).resolve().parents[4]
DETAIL = '--detail' in sys.argv

OPTIMIZERS = ('newton_cg', 'mc_sgd', 'adam', 'gradient_descent')

# Callees (of a `weight=` keyword) and functions (with a `weight` parameter) that keep the name after part 4.
KEEP = {
    # the 2026.5.0 vocabulary, translated by the library or rebuilt by the harness (they take the old omega)
    'old_vocabulary': 'the 2026.5.0 vocabulary (tests/_fits.py), mapped to the block weight inside',
    'old_model': 'the 2026.5.0 factory form (tests/_fits.py)',
    'factory': "old_factory's 2026.5.0 factories (tests/_fits.py)",
    '_fmodel': "test_dispatch's 2026.5.0-form model (through old_vocabulary)",
    '_model': "test_fitting's 2026.5.0-form model (through old_vocabulary)",
    '_pair': "test_fitting's 2026.5.0-form pair (through old_vocabulary)",
    '_old_gradient_descent': "the translation's old signatures (t3toolbox/optimizers.py)",
    '_old_mc_sgd': "the translation's old signatures",
    '_old_newton_cg': "the translation's old signatures",
    '_old_fit': "the translation's builder of an old-form batch (its argument is the old omega)",
    '_old_draw': "the translation's wrapper of an old draw (the old omega)",
    '_canonical_weight': "the frontend's canonicalization of the old omega (t3toolbox/fitting.py)",
    # labels, not arguments
    'subTest': 'a subTest label',
    '_probe_weight': "test_curvature.py: an old-form probe-derivative weight as the (d, order+1) table (old vocabulary)",
    # the tests' dense oracles and engine-level helpers of one weight of the type of z, not a batch's field
    'weighted_residual': 'oracle_sweeps/oracle.py: the dense oracle of one full-form weight (the old-vocabulary sweeps)',
    'weighted_residual_full': 'oracle_sweeps/oracle.py: the dense oracle of one full-form weight',
    'weighted_full': 'oracle_sweeps/oracle.py: the dense oracle of one full-form weight',
    'misfit': 'oracle_sweeps/oracle.py: the dense misfit of one full-form weight',
    'misfit_full': 'oracle_sweeps/oracle.py: the dense misfit of one full-form weight',
    'build_exact_model': 'oracle_sweeps/sweep_exact.py: the 2026.5.0-form sweep (old_factory)',
    'sampling_matrix': 'oracle_sweeps/sweep_exact.py: the dense sampling matrix of the old-form weight',
    'build_model': 'oracle_sweeps/sweep_models.py: the 2026.5.0-form sweep (old_factory)',
    'hand_objective': 'oracle_sweeps/sweep_optimizers.py: the dense objective of the old-form weight',
    'dict': 'oracle_sweeps/sweep_optimizers.py: the keyword arguments of an old-form optimizer call',
    'twin': '_generic_twin.py: the engine-level generic twin, a block table (d,)+F of its own',
    'loop': 'test_dense_oracle.py: the reference-level loop (part 1)',
    'weight_of': 'test_sampling_definitions.py: the reference-level helper (part 1)',
    'weighted': 'test_sampling_definitions.py: the reference-level helper (part 1)',
    'function': 'test_engine_data_space.py: an engine-level helper (part 2)',
    'mode_weights': 'test_jets.py: the per-mode weights of the old one-weight function (part 5 deletes it)',
    'objective': 'test_jets.py: the objective on derivatives (part 3)',
    'dense_sums': 'test_block_sums.py: the dense block sums of one full-form weight',
    'engine_weight': 'test_block_sums.py: the engine-half helper (part 2)',
    'query': 'test_sampling_typed.py: an engine-level helper (part 2)',
    'run': 'test_sampling_typed.py: an engine-level helper (part 2)',
}
# where each name of KEEP may be kept: (file, name) is the key (review r2 of part 4's prose, finding 2); a name of
# KEEP met in another file is CHANGE. subTest labels, old-form optimizer calls, the one-weight functions of jets
# and the lambdas over them or over the engine are kept by rule, wherever they are (each is what it is by its
# callee, not by its file).
KEEP_FILES = {
    '_canonical_weight': ('t3toolbox/fitting.py',),
    '_fmodel': ('tests/test_dispatch.py',),
    '_model': ('tests/test_fitting.py',),
    '_old_draw': ('t3toolbox/optimizers.py',),
    '_old_fit': ('t3toolbox/optimizers.py',),
    '_old_gradient_descent': ('t3toolbox/optimizers.py',),
    '_old_mc_sgd': ('t3toolbox/optimizers.py',),
    '_old_newton_cg': ('t3toolbox/optimizers.py',),
    '_pair': ('tests/test_fitting.py',),
    '_probe_weight': ('tests/backend/test_curvature.py',),
    'build_exact_model': ('tests/oracle_sweeps/sweep_exact.py',),
    'build_model': ('tests/oracle_sweeps/sweep_models.py',),
    'dense_sums': ('tests/test_block_sums.py',),
    'dict': ('tests/oracle_sweeps/sweep_optimizers.py',),
    'engine_weight': ('tests/test_block_sums.py',),
    'factory': ('tests/_fits.py',),
    'function': ('tests/test_engine_data_space.py',),
    'hand_objective': ('tests/oracle_sweeps/sweep_optimizers.py',),
    'loop': ('tests/test_dense_oracle.py',),
    'misfit': ('tests/oracle_sweeps/oracle.py',),
    'misfit_full': ('tests/oracle_sweeps/oracle.py',),
    'mode_weights': ('tests/test_jets.py',),
    'objective': ('tests/test_jets.py',),
    'old_model': ('tests/_fits.py',),
    'old_vocabulary': ('tests/_fits.py', 'tests/test_optimizers_frontend.py'),
    'query': ('tests/test_sampling_typed.py',),
    'run': ('tests/test_sampling_typed.py',),
    'sampling_matrix': ('tests/oracle_sweeps/sweep_exact.py',),
    'twin': ('tests/_generic_twin.py',),
    'weight_of': ('tests/test_sampling_definitions.py',),
    'weighted': ('tests/test_sampling_definitions.py',),
    'weighted_full': ('tests/oracle_sweeps/oracle.py',),
    'weighted_residual': ('tests/oracle_sweeps/oracle.py',),
    'weighted_residual_full': ('tests/oracle_sweeps/oracle.py',),
}
# the one-weight functions of jets (a weight of the type of z), kept until part 5 deletes them with their last callers
ONE_WEIGHT = ('data_metric', 'blocks_to_weight', 'derivative_weight_to_taylor_weight', 'prepare_derivative_data',
              '_taylor_weight', '_taylor_weights', '_mode_weights')
ENGINE = ('sampling_variables', 'computed_names')
# reads of `.weight` on objects that are not a batch: (file, the expression's source)
KEEP_ATTRIBUTES = {
    ('tests/test_sampling_stacks.py', 'self.weight'): "an engine test Case's own field",
    ('tests/test_sampling_stacks.py', 'case.weight'): "an engine test Case's own field",
    ('tests/test_sampling_stacks.py', 'one.weight'): "an engine test Case's own field",
    ('tests/test_sampling_uniform.py', 'self.weight'): "an engine test Case's own field",
    ('tests/test_dispatch.py', 'case.weight'): "an engine test Case's own field (test_sampling_uniform.UniformCase, "
                                               "passed to the engine as its full weight: an engine row of part 2)",
}
KEEP_STRINGS = {
    ('tests/test_fitting.py', "with self.assertRaisesRegex(ValueError, 'weight'):"): 'a message pattern',
    ('tests/test_optimizers_frontend.py', "self.assertFalse({'kind', 'sample', 'data', 'order', 'weight', "
                                          "'chunk_size', 'val_sample',"): "the old call form's argument names",
    ('t3toolbox/optimizers.py', "oracle, batch = _old_fit(a['kind'], a['sample'], a['data'], shape, a['order'], "
                                "a['weight'], name, stack)"): "the old call form's argument",
    ('t3toolbox/optimizers.py', "draw = _old_draw(draw, a['kind'], shape, a['order'], a['weight'], n / min(int(a['batch']), "
                                "n), name,"): "the old call form's argument",
    ('tests/test_data_metric.py', "self.assertEqual(['r', 'weight', 'minibatch_scale'], list(parameters))"):
        "the old data_metric's parameters (part 5 deletes it)",
}
DELETED = ('check_weight', 'pack_data', '_pack_data_space')


def kept(rel, name):
    '''A name of KEEP, in a file where it is kept (subTest everywhere: a label).'''
    return name in KEEP and (name == 'subTest' or rel in KEEP_FILES.get(name, ()))


def callee(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)


def sites(source, rel, lines, offset=0):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    out = []
    text = source.splitlines()

    def at(node):
        i = node.lineno - 1
        return offset + node.lineno, (text[i].strip() if i < len(text) else '')
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = callee(node)
            if any(k.arg == 'weight' for k in node.keywords):
                if name in ONE_WEIGHT:
                    out.append(('W=', 'KEEP', name, 'a one-weight function of jets, deleted in part 5') + at(node))
                elif name in OPTIMIZERS:          # the new form takes (geometry, oracle, batch, x0): no weight keyword
                    out.append(('W=', 'KEEP', name, 'an old-form optimizer call (translated)') + at(node))
                elif kept(rel, name):
                    out.append(('W=', 'KEEP', name, KEEP[name]) + at(node))
                else:
                    out.append(('W=', 'CHANGE', name, '') + at(node))
            if name in DELETED:
                out.append(('CALL', 'CHANGE', name, 'deleted in part 4') + at(node))
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
            a = node.args
            if any(p.arg == 'weight' for p in a.posonlyargs + a.args + a.kwonlyargs):
                name = getattr(node, 'name', 'lambda')
                inner = {callee(c) for c in ast.walk(node) if isinstance(c, ast.Call)} - {None}
                if kept(rel, name):
                    verdict = ('KEEP', KEEP[name])
                elif name in ONE_WEIGHT or (name == 'lambda' and inner & set(ONE_WEIGHT)):
                    verdict = ('KEEP', 'a one-weight function of jets, or a lambda over one: deleted in part 5')
                elif name == 'lambda' and inner & set(ENGINE):
                    verdict = ('KEEP', 'a lambda over the engine, its full weight named weight (part 2)')
                else:
                    verdict = ('CHANGE', '')
                out.append(('DEF',) + (verdict[0], name, verdict[1]) + at(node))
            if getattr(node, 'name', None) in DELETED:
                out.append(('CALL', 'CHANGE', node.name, 'a definition, deleted in part 4') + at(node))
        elif isinstance(node, ast.Attribute) and node.attr == 'weight' and isinstance(node.ctx, ast.Load):
            expr = ast.unparse(node)
            key = (rel, expr)
            if key in KEEP_ATTRIBUTES:
                out.append(('.w', 'KEEP', expr, KEEP_ATTRIBUTES[key]) + at(node))
            else:
                out.append(('.w', 'CHANGE', expr, '') + at(node))
        elif isinstance(node, ast.Constant) and node.value == 'weight':
            line = at(node)
            key = (rel, line[1])
            if key in KEEP_STRINGS:
                out.append(("'w'", 'KEEP', 'weight', KEEP_STRINGS[key]) + line)
            else:
                out.append(("'w'", 'CHANGE', 'weight', '') + line)
    return out


def docstring_examples(path):
    """(the example's source, its first line in the file) for every doctest example of the module's docstrings."""
    tree = ast.parse(path.read_text())
    parser = doctest.DocTestParser()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=True)
            if not doc or '>>>' not in doc:
                continue
            start = node.body[0].lineno if node.body else 1
            try:
                for ex in parser.get_examples(doc):
                    yield ex.source, start + ex.lineno
            except ValueError:
                continue


def main():
    results = collections.OrderedDict()
    skipped = []
    py = sorted(REPO.glob('t3toolbox/**/*.py')) + sorted(REPO.glob('tests/**/*.py')) + sorted(REPO.glob('examples/*.py'))
    for path in py:
        rel = str(path.relative_to(REPO))
        text = path.read_text()
        found = sites(text, rel, text.splitlines()) or []
        if rel.startswith('t3toolbox/'):
            for source, line in docstring_examples(path):
                found += [s[:4] + (line, s[5]) for s in (sites(source, rel, None) or [])]
        if found:
            results[rel] = found
    pages = sorted(REPO.glob('docs/*.md')) + sorted(REPO.glob('docs/contributor/*.md')) + sorted(REPO.glob('docs/*.rst'))
    parser = doctest.DocTestParser()
    for path in pages:
        rel = str(path.relative_to(REPO))
        try:
            examples = parser.get_examples(path.read_text())
        except ValueError:
            skipped.append(rel)
            continue
        found = []
        for ex in examples:
            found += [s[:4] + (ex.lineno + 1, s[5]) for s in (sites(ex.source, rel, None) or [])]
        if found:
            results[rel] = found
    left = 0
    print('K1 part 4 sites (k1/part4_sites.py), %s' % REPO)
    print('file | change: W= DEF .w \'w\' CALL | keep')
    for rel, found in results.items():
        change = collections.Counter(s[0] for s in found if s[1] == 'CHANGE')
        keep = sum(1 for s in found if s[1] == 'KEEP')
        left += sum(change.values())
        if change or DETAIL:
            print('%s | %s | %d' % (rel, ' '.join('%s %d' % (k, change.get(k, 0)) for k in
                                                   ('W=', 'DEF', '.w', "'w'", 'CALL')), keep))
        if DETAIL:
            for kind, verdict, name, why, line, src in sorted(found, key=lambda s: s[4]):
                print('    %-5s %-6s %5d  %-28s %s%s' % (kind, verdict, line, name, src[:70],
                                                       ('   # ' + why) if why else ''))
    for rel in skipped:
        print('SKIPPED (doctest cannot parse it; CI skips it too): %s' % rel)
    print('sites left to change: %d' % left)
    return 1 if left else 0


if __name__ == '__main__':
    sys.exit(main())
