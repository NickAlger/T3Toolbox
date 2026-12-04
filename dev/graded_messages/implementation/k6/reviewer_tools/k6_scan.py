"""K6 reviewer: every reference to the names K6 renames or changes, by place and by kind.

    /home/nick/miniconda3/envs/t3toolbox/bin/python -B k6_scan.py ROOT [--detail]

Places: lib (code under t3toolbox/), lib-doctest (a `>>>` or `...` line of a docstring under t3toolbox/), test,
test-doctest, example, page (`docs/**/*.md`, `*.rst`, `>>>` lines and prose alike), page-doctest. `docs/_build` and
the other session's `docs/howdoi/` are read and reported apart (their files are not this arc's to change).
For a call, the kind is read from its first argument when that is a string literal ('probe', 'apply', 'entries');
otherwise `var` (a variable kind: a loop or a parameter). A reference that is not a call (an import, `__all__`, a
`:py:func:` role, a See Also line, prose) is `ref`.
"""
import collections
import os
import re
import sys

NAMES = ['derivatives_to_taylor', 'taylor_to_derivatives', 'data_block_norms', 'rescale_direction',
         'rescale_coordinates', 'check_coordinate_scales', 'aligned_padded_frame', '_aligned_padded_frame',
         '_kind_and_order', '_arrays', '_of_type_of_z', '_scale_slots', '_require_kind', 'H_readout_step']
CALL = re.compile(r"(?<![\w.])(?:[\w.]*\.)?(%s)\s*\(\s*(['\"]?)(\w*)" % '|'.join(NAMES))
REF = re.compile(r"(?<!\w)(%s)(?!\w)" % '|'.join(NAMES))


def place_of(path, line):
    doct = line.lstrip().startswith(('>>>', '... '))
    if '/docs/howdoi/' in path or path.startswith('docs/howdoi'):
        return 'howdoi'
    if path.startswith('t3toolbox/'):
        return 'lib-doctest' if doct else 'lib'
    if path.startswith('tests/'):
        return 'test-doctest' if doct else 'test'
    if path.startswith('examples/'):
        return 'example'
    if path.startswith('docs/'):
        return 'page-doctest' if doct else 'page'
    return 'other'


def main(root, detail):
    counts = collections.Counter()
    rows = []
    for top in ('t3toolbox', 'tests', 'examples', 'docs'):
        for dirpath, _, files in os.walk(os.path.join(root, top)):
            if '/_build' in dirpath or '__pycache__' in dirpath:
                continue
            for fn in files:
                if not fn.endswith(('.py', '.md', '.rst')):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root)
                with open(full, encoding='utf-8') as f:
                    lines = f.read().split('\n')
                for n, line in enumerate(lines, 1):
                    seen = set()
                    for m in CALL.finditer(line):
                        name, quote, arg = m.group(1), m.group(2), m.group(3)
                        if re.search(r'def\s+$', line[:m.start(1)]):
                            kind = 'def'
                        elif quote and arg in ('probe', 'apply', 'entries'):
                            kind = arg
                        elif quote:
                            kind = 'str:' + arg
                        else:
                            kind = 'var'
                        seen.add(m.start(1) if m.group(0).startswith(name) else m.start(1))
                        key = (name, place_of(rel, line), kind)
                        counts[key] += 1
                        rows.append('%s:%d\t%s\t%s\t%s' % (rel, n, name, place_of(rel, line), kind))
                    for m in REF.finditer(line):
                        if any(abs(m.start(1) - s) < 1 for s in seen):
                            continue
                        # skip the call matches already counted (same start)
                        if any(r.startswith('%s:%d\t%s' % (rel, n, m.group(1))) for r in rows[-5:]) and \
                                CALL.search(line[m.start():]) and CALL.search(line[m.start():]).start() == 0:
                            continue
                        counts[(m.group(1), place_of(rel, line), 'ref')] += 1
                        rows.append('%s:%d\t%s\t%s\tref' % (rel, n, m.group(1), place_of(rel, line)))
    for name in NAMES:
        sub = {k: v for k, v in counts.items() if k[0] == name}
        if not sub:
            continue
        print('== %s: %d' % (name, sum(sub.values())))
        for (nm, place, kind), v in sorted(sub.items()):
            print('   %-14s %-12s %d' % (place, kind, v))
    if detail:
        print('\n'.join(rows))


if __name__ == '__main__':
    main(sys.argv[1], '--detail' in sys.argv)
