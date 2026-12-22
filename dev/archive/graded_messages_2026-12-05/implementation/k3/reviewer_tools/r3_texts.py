#!/usr/bin/env python3
"""K3, third reviewer: is each text block of k3/prose_edits.md in a tree, word for word (whitespace normalized)?

    python3 r3_texts.py TREE [--prose PATH] [-v]

Every ```text block of the prose file is split at its elision lines (a line that is only '...') into fragments; a
fragment is FOUND when its words, whitespace collapsed, occur in the whitespace-collapsed text of any .py / .md / .rst
file under TREE/t3toolbox, TREE/docs, TREE/examples. Doctest prompts are kept. A block's verdict: FOUND (every
fragment), PARTIAL, or ABSENT. On the tree before part A the 'before' blocks are FOUND and the 'after' blocks ABSENT;
on the build every 'after' block must be FOUND and every 'before' block of a replaced text ABSENT (read the list).
Prints the section heading each block sits under, so a reader can tell 'before' from 'after'.
"""
import os
import re
import sys

args = [a for a in sys.argv[1:] if not a.startswith('-')]
TREE = args[0]
here = os.path.dirname(os.path.abspath(__file__))
PROSE = os.path.join(here, '..', 'prose_edits.md')
if '--prose' in sys.argv:
    PROSE = sys.argv[sys.argv.index('--prose') + 1]
VERBOSE = '-v' in sys.argv

norm = lambda s: re.sub(r'\s+', ' ', s).strip()
corpus = []
for sub in ('t3toolbox', 'docs', 'examples', 'README.md'):
    root = os.path.join(TREE, sub)
    paths = [root] if os.path.isfile(root) else [os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs]
    for p in paths:
        if p.endswith(('.py', '.md', '.rst')) and '/_build/' not in p and '/archive/' not in p:
            corpus.append(norm(open(p, encoding='utf-8', errors='replace').read()))
corpus = '\n'.join(corpus)

text = open(PROSE, encoding='utf-8').read()
heading, counts = '', {'FOUND': 0, 'PARTIAL': 0, 'ABSENT': 0}
for m in re.finditer(r'^(#+ [^\n]*)$|^```text\n(.*?)^```', text, re.S | re.M):
    if m.group(1):
        heading = m.group(1)[:70]
        continue
    block = m.group(2)
    frags = [norm(f) for f in re.split(r'^\s*\.\.\.\s*$', block, flags=re.M) if norm(f)]
    found = [f in corpus for f in frags]
    verdict = 'FOUND' if all(found) else ('PARTIAL' if any(found) else 'ABSENT')
    counts[verdict] += 1
    line = text[:m.start()].count('\n') + 1
    print('%-7s prose:%-5d %-70s %s' % (verdict, line, heading, norm(block)[:60]))
    if VERBOSE and verdict == 'PARTIAL':
        for f, ok in zip(frags, found):
            if not ok:
                print('          missing: %s' % f[:150])
print(counts)
