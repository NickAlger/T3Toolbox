#!/usr/bin/env python3
"""K3, fifth reviewer: for a prose block that r3_texts.py reports ABSENT or PARTIAL, the closest passage of the tree
and the words that differ (so each can be attributed to a later revision, or found a slip).

    python3 r5_attribute.py TREE PROSE_LINE [PROSE_LINE ...]

PROSE_LINE: the line r3_texts.py prints (`prose:<n>`), the first line of the block's body. The block's words are
searched in every .py/.md/.rst of TREE/t3toolbox, docs, examples and README.md: the file with the longest run of
matching words wins, and the word-level differences against the matching window are printed (- prose, + tree).
"""
import difflib
import os
import re
import sys

TREE = sys.argv[1]
PROSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'prose_edits.md')
lines = open(PROSE).read().splitlines()


def block_at(n):
    body = []
    start = n if lines[n - 1].startswith('```') else n - 1       # r3_texts prints the fence's line
    for line in lines[start:]:
        if line.startswith('```'):
            break
        body.append(line)
    return ' '.join(body).split()


files = []
for top in ('t3toolbox', 'docs', 'examples'):
    for root, _, names in os.walk(os.path.join(TREE, top)):
        if '_build' in root:
            continue
        files += [os.path.join(root, f) for f in names if f.endswith(('.py', '.md', '.rst'))]
files.append(os.path.join(TREE, 'README.md'))
texts = {f: open(f).read().split() for f in files}

for arg in sys.argv[2:]:
    n = int(arg.replace('prose:', ''))
    words = block_at(n)
    best = None
    for f, tw in texts.items():
        sm = difflib.SequenceMatcher(None, words, tw, autojunk=False)
        size = sum(b.size for b in sm.get_matching_blocks())
        if best is None or size > best[0]:
            best = (size, f, sm)
    size, f, sm = best
    blocks = [b for b in sm.get_matching_blocks() if b.size]
    lo, hi = blocks[0].b, blocks[-1].b + blocks[-1].size
    print('== prose:%d (%d words): %s, %d words matched' % (n, len(words), os.path.relpath(f, TREE), size))
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, words, texts[f][lo:hi], autojunk=False).get_opcodes():
        if op != 'equal':
            print('   - %s\n   + %s' % (' '.join(words[i1:i2])[:300], ' '.join(texts[f][lo + j1:lo + j2])[:300]))
