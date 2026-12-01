#!/usr/bin/env python3
"""Reviewer 9: each example's printed output on the tree before K1 against part 4's, line by line.

    # run the examples of a tree, one at a time (scratch script; any runner that writes <name>.out per example will do):
    #   cd ROOT && MPLBACKEND=Agg PYTHONPATH=ROOT python -B examples/<name>.py > OUT/<name>.out 2>&1
    python3 r9_examples_compare.py OLD_DIR NEW_DIR

For every <name>.out in OLD_DIR: IDENTICAL (the same text), NUMBERS EQUAL (the text differs only in lines that report
time: 'time', 'sec', ' s)', 'elapsed', 'ms', 'compile'), or DIFFERS, with the first differing lines and, line by line,
the largest relative difference of the numbers in them (an optimizer path that differs is then read on what it
promises: the loss, the iteration count, the stop reason).
"""
import pathlib
import re
import sys

NUM = re.compile(r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?')
TIMING = re.compile(r'time|sec\b|seconds|\d s\)|elapsed|\bms\b|compile|wall', re.I)


def lines(path):
    return [l.rstrip() for l in path.read_text(errors='replace').splitlines()]


def main():
    old, new = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    for po in sorted(old.glob('*.out')):
        pn = new / po.name
        if not pn.exists():
            print('%-52s MISSING in %s' % (po.stem, new))
            continue
        a, b = lines(po), lines(pn)
        if a == b:
            print('%-52s IDENTICAL (%d lines)' % (po.stem, len(a)))
            continue
        fa = [l for l in a if not TIMING.search(l)]
        fb = [l for l in b if not TIMING.search(l)]
        if fa == fb:
            print('%-52s NUMBERS EQUAL (only timing lines differ)' % po.stem)
            continue
        print('%-52s DIFFERS (%d vs %d lines)' % (po.stem, len(fa), len(fb)))
        shown = 0
        for x, y in zip(fa, fb):
            if x == y:
                continue
            nx, ny = [float(v) for v in NUM.findall(x)], [float(v) for v in NUM.findall(y)]
            worst = max((abs(p - q) / max(abs(q), 1e-300) for p, q in zip(nx, ny)), default=float('nan')) \
                if len(nx) == len(ny) else float('nan')
            print('    - %s\n    + %s\n      (numbers: %d vs %d, largest relative difference %.2e)'
                  % (x[:150], y[:150], len(nx), len(ny), worst))
            shown += 1
            if shown >= 8:
                break
        if len(fa) != len(fb):
            print('    (line counts differ: the tails)\n    - %s\n    + %s' % (fa[len(fb):][:3], fb[len(fa):][:3]))


if __name__ == '__main__':
    main()
