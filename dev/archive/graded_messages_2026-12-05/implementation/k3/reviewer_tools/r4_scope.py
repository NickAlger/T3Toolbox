#!/usr/bin/env python3
"""K3, fourth reviewer: the scope of part A's library diff, unit by unit. K1's and K2's reviews each found an edit
script that touched more than it should; this lists every changed line of t3toolbox/ by the unit it sits in, against
the units the design names (K3_DESIGN_NOTE.md §1, prose §3 and §5), and checks the form of what changed.

    python3 r4_scope.py BASE BUILD [-v]

For each library file that differs: every unit with a changed line (a function or method by its qualified name; a
nested function counts as its outermost def; module-level lines as <module:docstring>, <module:import>,
<module:__all__> or <module:other>), classed
    NAMED      the design names it (ALLOWED below)
    MAYBE      the design may touch it (a text it names may sit there): read it
    UNNAMED    nothing names it: a finding unless explained
and every unit the design names that did NOT change (MISSING: an edit not made, or made elsewhere).
Then, on changed lines only: a line over 120 columns, a tab, trailing whitespace; and for every changed `def`
signature the house alignment (signature_style.md): the names in one column, the types in one column, the comment
column constant within each blank-line-delimited group, a continuation comment line (`#` alone) under its group's
column. Unchanged lines are byte for byte by construction (difflib on the raw lines; a changed line is listed).
Exit 0; the record is the output.
"""
import ast
import difflib
import fnmatch
import os
import re
import sys

VERBOSE = '-v' in sys.argv

# file -> (NAMED patterns, MAYBE patterns); qualified names, fnmatch-style; '@<n>' = the unit holding BASE line n
ALLOWED = {
    'backend/sampling_variables.py': (
        ['<module:docstring>', '<module:import>', '_read_setting', '_check_stacks', '_data_space_arrays', '_check_form',
         '_require_layout', '_uniform_index', 'sampling_variables'],
        ['_check_y', '_check_full_weight', '_closure_facts', '<module:other>']),
    'backend/sampling_steps.py': (
        ['w_one_hot_step', '<module:import>'],
        ['xi_gather_step', 'H_readout_step', 'V_scatter_step', '<module:other>']),
    'backend/probing.py': (
        ['<module:docstring>', '<module:import>', 't3_probe', 't3_probe_corewise_tangent', 't3_probe_corewise_transpose',
         't3_probe_corewise_hessian', 'tv_probe', 'tv_probe_transpose', 't3_probe_ambient_transpose', 'dense_probe'],
        []),
    'backend/apply.py': (
        ['<module:docstring>', '<module:import>', 't3_apply', 't3_apply_corewise_tangent', 't3_apply_corewise_transpose',
         't3_apply_corewise_hessian', 'tv_apply', 'tv_apply_transpose', 't3_apply_ambient_transpose', 'dense_apply'],
        []),
    'backend/entries.py': (
        ['<module:docstring>', '<module:import>', 't3_entries', 't3_entries_ambient_transpose', 'tv_entries',
         'tv_entries_transpose', 't3_entries_corewise_tangent', 't3_entries_corewise_transpose',
         't3_entries_corewise_hessian', 'dense_entries'],
        []),
    'backend/jets.py': (
        ['<module:docstring>', '<module:import>', '<module:__all__>', 'index_to_one_hot', 'check_sample', 'check_data',
         '_check_of_type_of_z', '_require_input_jets'],
        ['<module:other>']),                                    # the section banners around the deleted checkers
    'backend/packing.py': (
        ['<module:docstring>', '_index_member', '_require_index_members', 'pack_index', 'check_vectors', 'check_index',
         '_check_data', '_check_against_z', 'check_probe_data', 'check_apply_data', 'check_entries_data',
         'check_probe_full_weight', 'check_apply_full_weight', 'check_entries_full_weight'],
        ['_require_input_jets', '_require_ragged_sample', '<module:import>']),
    'backend/fitting.py': (
        ['<module:import>', 'LeastSquaresBatch', 'LeastSquaresBatch.__init__', 'LeastSquaresBatch.check',
         'LeastSquaresBatch._w_axes', 'LeastSquaresBatch._W', 'LeastSquaresBatch.take', '_y_metric_y_terms',
         '_take_data_space'],
        ['LeastSquaresBatch.n_measurements', '_check_data_space', '<module:docstring>']),
    'backend/uniform_fitting.py': (
        ['pack_sample', 'pack_batch', '<module:other>'],        # the comment block :31-37 is module-level
        ['<module:import>']),
    'backend/sampling_definitions.py': (
        ['<module:docstring>', '_setting', '_modes_of_data', '@992', '@2646', '@281'],
        ['<module:other>']),
    'tucker_tensor_train.py': (
        ['<module:import>', '<module:other>',                   # the comment block :55-61
         'TuckerTensorTrain.entries', 'TuckerTensorTrain.apply', 'TuckerTensorTrain.probe',
         'TuckerTensorTrain.*_transpose', 'TuckerTensorTrain.*_corewise_tangent', 'TuckerTensorTrain.*_corewise_hessian'],
        []),
    'manifold.py': (
        ['<module:import>', 'T3Tangent.probe', 'T3Tangent.apply', 'T3Tangent.entries', 'T3Tangent.probe_transpose',
         'T3Tangent.apply_transpose', 'T3Tangent.entries_transpose'],
        []),
    'uniform_tucker_tensor_train.py': (['_check_sample', '<module:import>'], []),
    'fitting.py': (['_is_packed'], []),
    'optimizers.py': (['_old_fit'], []),
}


def units_of(src):
    '''line number (1-based) -> unit name, for every line of src.'''
    tree = ast.parse(src)
    n = len(src.splitlines())
    unit = ['<module:other>'] * (n + 2)
    doc = tree.body[0] if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(
        getattr(tree.body[0], 'value', None), ast.Constant) and isinstance(tree.body[0].value.value, str) else None
    if doc is not None:
        for i in range(doc.lineno, doc.end_lineno + 1):
            unit[i] = '<module:docstring>'

    def mark(node, name):
        start = min([d.lineno for d in getattr(node, 'decorator_list', [])] + [node.lineno])
        for i in range(start, node.end_lineno + 1):
            unit[i] = name

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for i in range(node.lineno, node.end_lineno + 1):
                unit[i] = '<module:import>'
        elif isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == '__all__' for t in node.targets):
            for i in range(node.lineno, node.end_lineno + 1):
                unit[i] = '<module:__all__>'
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mark(node, node.name)
        elif isinstance(node, ast.ClassDef):
            mark(node, node.name)                               # the class's own lines: docstring, fields
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    mark(sub, '%s.%s' % (node.name, sub.name))
    return unit


def classify(rel, name, base_units_at):
    named, maybe = ALLOWED.get(rel, ([], []))
    for pat in named:
        if pat.startswith('@'):
            if base_units_at(int(pat[1:])) == name:
                return 'NAMED'
        elif fnmatch.fnmatchcase(name, pat):
            return 'NAMED'
    for pat in maybe:
        if fnmatch.fnmatchcase(name, pat):
            return 'MAYBE'
    return 'UNNAMED'


SIG_ARG = re.compile(r'^(\s+)(\w+):(\s+)(\S.*?)(?:(\s+)(#.*))?$')


def check_signature(lines, start, rel, qual, report):
    '''lines: the build's lines; start: the def line index (0-based). The house alignment of the signature.'''
    i, depth, rows = start, 0, []
    while i < len(lines):
        line = lines[i]
        code = line.split('#')[0]
        depth += code.count('(') + code.count('[') - code.count(')') - code.count(']')
        rows.append((i, line))
        if depth <= 0 and code.rstrip().endswith(':'):
            break
        i += 1
    groups, cur = [], []
    name_cols, type_cols = set(), set()
    for idx, line in rows[1:]:
        if not line.strip():
            groups.append(cur)
            cur = []
            continue
        m = SIG_ARG.match(line)
        if m and not line.lstrip().startswith(')'):
            name_cols.add(len(m.group(1)))
            type_cols.add(len(m.group(1)) + len(m.group(2)) + 1 + len(m.group(3)))
            if m.group(6):
                cur.append((idx, line.index('#', len(m.group(1)) + len(m.group(2)) + 1 + len(m.group(3)) + len(
                    m.group(4).split('#')[0]))))
        elif line.lstrip().startswith(')'):
            groups.append(cur)                                  # the returns are a group of their own
            cur = []
        elif line.lstrip().startswith('#'):
            cur.append((idx, len(line) - len(line.lstrip())))
        elif '#' in line and "'" not in line.split('#')[0] and '"' not in line.split('#')[0]:
            cur.append((idx, line.index('#')))                  # a wrapped type's line, or a return element
    groups.append(cur)
    if len(name_cols) > 1:
        report.append('%s %s: argument names in %d columns %s' % (rel, qual, len(name_cols), sorted(name_cols)))
    if len(type_cols) > 1:
        report.append('%s %s: types in %d columns %s' % (rel, qual, len(type_cols), sorted(type_cols)))
    for g in groups:
        cols = sorted({c for _, c in g})
        if len(cols) > 1:
            report.append('%s %s: comment column not one within a group: %s (lines %s)' % (
                rel, qual, cols, [idx + 1 for idx, _ in g]))


def main():
    global BASE, BUILD
    BASE, BUILD = sys.argv[1], sys.argv[2]
    files = []
    for root, _, fs in os.walk(os.path.join(BUILD, 't3toolbox')):
        for f in fs:
            if f.endswith('.py'):
                files.append(os.path.relpath(os.path.join(root, f), os.path.join(BUILD, 't3toolbox')))
    for root, _, fs in os.walk(os.path.join(BASE, 't3toolbox')):
        for f in fs:
            rel = os.path.relpath(os.path.join(root, f), os.path.join(BASE, 't3toolbox'))
            if f.endswith('.py') and rel not in files:
                files.append(rel)
    totals = {'NAMED': 0, 'MAYBE': 0, 'UNNAMED': 0, 'MISSING': 0}
    form = []
    for rel in sorted(files):
        pa, pb = os.path.join(BASE, 't3toolbox', rel), os.path.join(BUILD, 't3toolbox', rel)
        a = open(pa).read() if os.path.exists(pa) else ''
        b = open(pb).read() if os.path.exists(pb) else ''
        if a == b:
            if rel in ALLOWED and ALLOWED[rel][0]:
                print('%-34s UNCHANGED, though the design names it' % rel)
                totals['MISSING'] += 1
            continue
        la, lb = a.splitlines(), b.splitlines()
        ua, ub = units_of(a), units_of(b)
        changed = {}
        sm = difflib.SequenceMatcher(None, la, lb, autojunk=False)
        n_lines = 0
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == 'equal':
                continue
            for i in range(i1, i2):
                changed.setdefault(ua[i + 1], set()).add('-%d' % (i + 1))
            for j in range(j1, j2):
                changed.setdefault(ub[j + 1], set()).add('+%d' % (j + 1))
                n_lines += 1
                line = lb[j]
                if len(line) > 120:
                    form.append('%s:%d over 120 columns (%d)' % (rel, j + 1, len(line)))
                if '\t' in line:
                    form.append('%s:%d a tab' % (rel, j + 1))
                if line != line.rstrip():
                    form.append('%s:%d trailing whitespace' % (rel, j + 1))
        print('%s: %d build lines added or changed, %d units' % (rel, n_lines, len(changed)))
        for name in sorted(changed):
            verdict = classify(rel, name, lambda n: ua[n])
            totals[verdict] += 1
            span = sorted(changed[name], key=lambda s: int(s[1:]))
            print('   %-8s %-48s %s' % (verdict, name, (' '.join(span[:6]) + (' ...' if len(span) > 6 else ''))))
        named = ALLOWED.get(rel, ([], []))[0]
        for pat in named:
            hit = any(classify(rel, n, lambda k: ua[k]) == 'NAMED' and (
                fnmatch.fnmatchcase(n, pat) or (pat.startswith('@') and ua[int(pat[1:])] == n)) for n in changed)
            if not hit:
                print('   MISSING  %s (named by the design, unchanged)' % pat)
                totals['MISSING'] += 1
        # the signatures of every changed def
        tree = ast.parse(b)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                span = range(node.lineno, (node.body[0].lineno if node.body else node.lineno) + 1)
                if any(ub[k] in changed and any(('+%d' % k) in changed[ub[k]] for k in [k]) for k in span):
                    check_signature(lb, node.lineno - 1, rel, node.name, form)
    print('\nform of the changed lines and signatures:')
    for f in form:
        print('   ' + f)
    if not form:
        print('   none')
    print(totals)


if __name__ == '__main__':
    main()
