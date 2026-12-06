#!/usr/bin/env python3
"""K4, sixth reviewer: R7's references as built. For every autoapi page, each Sphinx cross-reference (`<code
class="xref py ...">`) whose rendered text names one of NAMES is reported as LINKED (inside an `<a>`; its href) or
UNLINKED (Sphinx is not nitpicky: an unresolved short name renders as plain code, with no warning).

    python3 r6_links.py HTML [NAME ...]        (default NAMES: PackedVectors LeastSquaresBatch pack unpack)

Prints, per name, the pages with UNLINKED references, and the distinct targets of the LINKED ones (so that the two
classes named LeastSquaresBatch, t3toolbox.fitting's and t3toolbox.backend.fitting's, are told apart by href).
"""
import collections
import html
import os
import re
import sys

ROOT = sys.argv[1]
NAMES = sys.argv[2:] or ['PackedVectors', 'LeastSquaresBatch', 'pack', 'unpack']
XREF = re.compile(r'(<a [^>]*href="([^"]*)"[^>]*>)?\s*<code class="xref py py-(\w+)[^"]*">(.*?)</code>', re.S)

linked = collections.defaultdict(collections.Counter)      # name -> (page, href) counts
unlinked = collections.defaultdict(collections.Counter)    # name -> page counts
for dirpath, _, files in os.walk(os.path.join(ROOT, 'autoapi')):
    for f in files:
        if not f.endswith('.html'):
            continue
        page = os.path.relpath(os.path.join(dirpath, f), ROOT)
        text = open(os.path.join(dirpath, f), encoding='utf-8').read()
        for m in XREF.finditer(text):
            shown = html.unescape(re.sub(r'<[^>]+>', '', m.group(4))).strip()
            last = shown.split('.')[-1].rstrip('()')
            if last not in NAMES:
                continue
            if m.group(1):
                href = m.group(2)
                href = os.path.normpath(os.path.join(os.path.dirname(page), href.split('#')[0])) + (
                    '#' + href.split('#')[1] if '#' in href else '')
                linked[last][(page, shown, href)] += 1
            else:
                unlinked[last][(page, shown)] += 1

for name in NAMES:
    print('== %s: %d linked, %d unlinked' % (name, sum(linked[name].values()), sum(unlinked[name].values())))
    targets = collections.Counter()
    for (page, shown, href), n in linked[name].items():
        targets[href.split('#')[-1]] += n
    for t, n in sorted(targets.items()):
        print('   LINKED -> %-70s x%d' % (t, n))
    for (page, shown), n in sorted(unlinked[name].items()):
        print('   UNLINKED %-80s %r x%d' % (page, shown, n))
