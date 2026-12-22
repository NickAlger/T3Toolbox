#!/usr/bin/env python3
"""K3, fourth reviewer: the prose's INLINE before/after pairs, which r3_texts.py (fenced ```text blocks only) does not
read. Prose §1 to §6 of k3/prose_edits.md write many edits in a sentence: `"BEFORE" becomes "AFTER"` (or with
backticks, or `->`/`is replaced by`), and some `"BEFORE" becomes <a fenced block>`. For each pair: is AFTER in the tree
(whitespace collapsed, over t3toolbox/, docs/, examples/, README.md), and is BEFORE gone?

    python3 r4_inline.py TREE [--prose PATH] [-v]

Verdicts per pair: DONE (after found, before absent), BOTH (after found, before still found: read it, a before text
may legitimately survive elsewhere, e.g. in the uniform twin), TODO (after absent, before found: the edit is not
made), NEITHER (both absent: the quote does not match the tree; read it). A pair whose AFTER is a fenced block is
BEFORE-only (its after is r3_texts.py's). On the tree before part A, every pair should be TODO (validated on base).
A quote is split at its elisions ('...'), and each fragment must be found. Exit 0; the record is the output.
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
body = text[text.index('## 1. `TuckerTensorTrain.entries`'):text.index('## 7. Corrections')]
body = re.sub(r'```text\n.*?```', '<BLOCK>', body, flags=re.S)
flat = norm(body)
Q = r'(?:"([^"]{8,}?)"|`([^`]{8,}?)`)'
pat = re.compile(Q + r'[,:]? (?:becomes|→|->|is replaced by)[:,]? (?:' + Q[3:-1] + r'|(<BLOCK>))')


def clean(s):
    """The quote's fragments: split at an elision ('...' or '…'), outer brackets of an elided quote dropped."""
    s = s.strip()
    if s.startswith('(...') and s.endswith(')'):
        s = s[1:-1]
    return tuple(f for f in (norm(x).strip(' ,;') for x in re.split(r'\.\.\.|…', s)) if len(f) >= 6)


def found(frags):
    return bool(frags) and all(f in corpus for f in frags)


counts = {}
for m in pat.finditer(flat):
    before = clean(m.group(1) or m.group(2) or '')
    after = None if m.group(5) else clean(m.group(3) or m.group(4) or '')
    heading = re.findall(r'### [^#]*?(?= \*\*|$)', flat[:m.start()])
    where = (heading[-1][:40] if heading else '')
    fb = found(before)
    if after is None:
        verdict = 'BEFORE-GONE' if not fb else 'BEFORE-STAYS'
    else:
        fa = found(after)
        verdict = {(True, False): 'DONE', (True, True): 'BOTH', (False, True): 'TODO', (False, False): 'NEITHER'}[
            (fa, fb)]
    counts[verdict] = counts.get(verdict, 0) + 1
    print('%-12s %-40s %s' % (verdict, where, ' ... '.join(before)[:70]))
    if VERBOSE or verdict in ('NEITHER', 'BOTH', 'BEFORE-STAYS'):
        print('             before: %s' % ' ... '.join(before)[:200])
        if after is not None:
            print('             after:  %s' % ' ... '.join(after)[:200])
print(counts)
