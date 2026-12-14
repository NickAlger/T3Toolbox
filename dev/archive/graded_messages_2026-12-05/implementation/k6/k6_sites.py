"""K6's scan: every call of a kind-switched helper K6 splits, and every other reference to its names.

Usage (from the repository root, or with the root as the first argument):

    python -B dev/graded_messages/implementation/k6/k6_sites.py [ROOT] > record.txt

Reads (stdlib only: ast, doctest, re) every .py file under t3toolbox/, tests/, examples/, the docstrings' doctest
examples of t3toolbox/ (by doctest's own parser), and the doctest examples of every page docs/*.md and
docs/contributor/*.md (docs/howdoi/ is another session's and is listed apart). For each call of one of the names
below it records the file, the line, the call's kind (its first argument when a string literal; else the source of
that argument) and the new name it maps to. A reference that is not a call (an import, a re-export in __all__, a
docstring role, a comment) is listed by a word-boundary regex, apart from the calls.

The kind-free names (check_coordinate_scales, the geometry member aligned_padded_frame) are listed by every call
and every reference too, since K6 changes their behaviour (not their name).
"""
import ast
import doctest
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
SPLIT = {                              # today's name -> {kind: new name}
    'derivatives_to_taylor': {'probe': 'probe_derivatives_to_taylor', 'apply': 'apply_derivatives_to_taylor',
                              'entries': '(none: entries has no jets; the data as given)'},
    'taylor_to_derivatives': {'probe': 'probe_taylor_to_derivatives', 'apply': 'apply_taylor_to_derivatives',
                              'entries': '(none: entries has no jets; the data as given)'},
    'data_block_norms': {'probe': 'probe_data_block_norms', 'apply': 'apply_data_block_norms',
                         'entries': 'entries_data_block_norms'},
    'rescale_direction': {'probe': 'probe_rescale_direction', 'apply': 'apply_rescale_direction'},
    'rescale_coordinates': {'probe': 'probe_rescale_coordinates', 'apply': 'apply_rescale_coordinates'},
}
OTHER = ('check_coordinate_scales', 'aligned_padded_frame', '_aligned_padded_frame', '_kind_and_order',
         '_require_kind', '_arrays', '_of_type_of_z', '_scale_slots')
NAMES = tuple(SPLIT) + OTHER
WORD = re.compile(r'\b(%s)\b' % '|'.join(NAMES))


def files(sub, ext):
    for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, sub)):
        dirnames[:] = sorted(d for d in dirnames if d not in ('_build', '__pycache__', 'autoapi'))
        for f in sorted(filenames):
            if f.endswith(ext):
                yield os.path.join(dirpath, f)


def called_name(call):
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def calls_in(source, where, line0=0):
    out = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = called_name(node)
            if name in NAMES:
                kind = None
                if name in SPLIT and node.args:
                    a = node.args[0]
                    kind = a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else \
                        'NONLITERAL:' + ast.get_source_segment(source, a)
                out.append((where, line0 + node.lineno, name, kind))
    return out


def doctest_sources(text, name):
    parser = doctest.DocTestParser()
    try:
        examples = parser.get_examples(text, name)
    except ValueError:
        return []
    return [(ex.source, ex.lineno) for ex in examples]


def main():
    rel = lambda p: os.path.relpath(p, ROOT)
    calls, refs = [], []
    for sub in ('t3toolbox', 'tests', 'examples'):
        for path in files(sub, '.py'):
            src = open(path).read()
            calls += [(rel(path), ln, n, k, 'code') for (_, ln, n, k) in calls_in(src, path)]
            if sub == 't3toolbox':                      # the docstrings' examples
                tree = ast.parse(src)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                        doc = ast.get_docstring(node, clean=False)
                        if not doc:
                            continue
                        body0 = node.body[0].lineno if not isinstance(node, ast.Module) else 1
                        for s, ln in doctest_sources(doc, rel(path)):
                            calls += [(rel(path), body0 + ln, n, k, 'doctest')
                                      for (_, ln2, n, k) in calls_in(s, path)]
            for i, line in enumerate(src.splitlines(), 1):
                for m in WORD.finditer(line):
                    refs.append((rel(path), i, m.group(1), line.strip()[:150]))
    for sub in ('docs',):
        for path in files(sub, '.md'):
            r = rel(path)
            text = open(path).read()
            tag = 'OTHER SESSION' if r.startswith('docs/howdoi') else 'page'
            for s, ln in doctest_sources(text, r):
                calls += [(r, ln + 1, n, k, tag + ' doctest') for (_, ln2, n, k) in calls_in(s, path)]
            for i, line in enumerate(text.splitlines(), 1):
                for m in WORD.finditer(line):
                    refs.append((r, i, m.group(1), line.strip()[:150]))
        for path in files(sub, '.rst'):
            text = open(path).read()
            for i, line in enumerate(text.splitlines(), 1):
                for m in WORD.finditer(line):
                    refs.append((rel(path), i, m.group(1), line.strip()[:150]))

    print('# K6 scan, root %s' % ROOT)
    print('\n## A. Calls of the split names, by file (kind -> new name)\n')
    tally = {}
    for (f, ln, n, k, where) in sorted(calls):
        if n not in SPLIT:
            continue
        new = SPLIT[n].get(k, '?? ' + str(k))
        print('%-55s %5d  %-8s %-22s %-10s -> %s' % (f, ln, where, n, k, new))
        top = f.split('/')[0] if not f.startswith('t3toolbox/backend') else 't3toolbox/backend'
        tally[(top, where, n)] = tally.get((top, where, n), 0) + 1
    print('\n## B. Tally of A (top folder, where, name): count\n')
    for key in sorted(tally):
        print('%-60s %d' % (' / '.join(key), tally[key]))
    print('\n## C. Calls of the other names K6 touches\n')
    for (f, ln, n, k, where) in sorted(calls):
        if n in SPLIT:
            continue
        print('%-55s %5d  %-8s %s' % (f, ln, where, n))
    print('\n## D. Every reference by word (calls included), by file\n')
    per = {}
    for (f, ln, n, line) in refs:
        per.setdefault(f, []).append((ln, n, line))
    for f in sorted(per):
        print('### %s (%d)' % (f, len(per[f])))
        for ln, n, line in per[f]:
            print('  %5d %-24s %s' % (ln, n, line))


main()
