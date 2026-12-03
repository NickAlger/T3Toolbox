#!/usr/bin/env python3
"""K5 (K4's red.py, K5's causes): the red list of a `pytest -v -n 2` log, node by node, each with its cause read off the failure text.

    python3 red.py LOG [--nodes]

A node is red if it FAILED, ERRORed, or has a SUBFAILED subtest. Its cause is the first line of the matching
`E   ` exception text in the log's FAILURES section (pytest prints one per failed node or subtest), classed by the
patterns of CAUSES (first match wins). Prints the count per cause and per file; --nodes lists every node.
"""
import collections
import re
import sys

LOG = sys.argv[1]
CAUSES = [
    ('proto-bug-ragged-K', r"cannot access local variable 'K'"),
    ('deleted-name', r"has no attribute '(pack_if_ragged|is_packed|pack_sample|pack_vectors|unpack_vectors)'|"
                     r"cannot import name '(pack_if_ragged|is_packed|pack_sample|pack_vectors|unpack_vectors)'"),
    ('ragged-to-uniform-engine', r"on a uniform frame (the input jets|the entries index|y of the probe kind|the full "
                                 r"weight of the probe kind|the held \S+ \(the c)"),
    ('ragged-to-uniform-oracle', r"LeastSquaresOracle.query: on a uniform frame"),
    ('ragged-point-to-twin', r"is the uniform layer's function"),
    ('scales-packed-only', r"ut3_unscale_coordinates: scales"),
    ('pack-batch-ragged-only', r"pack_batch: packs a ragged batch|no per-mode member"),
    ('held-container-TypeError', r"the held \S+ is one array of shape"),
    ('type-not-value', r"TypeError not raised|ValueError not raised|but TypeError|TypeError:"),
    ('message-regex', r"does not match|AssertionError: .* not found in"),
    ('import-graph', r"t3toolbox\.backend\.ut3_operations"),
    ('other', r'.'),
]


def main():
    text = open(LOG, errors='replace').read()
    red = collections.OrderedDict()
    for m in re.finditer(r'^(?:\[gw\d+\] \[\s*\d+%\] )?(FAILED|ERROR|SUBFAILED)(?:\(.*?\))? (tests/\S+)', text, re.M):
        red.setdefault(m.group(2), collections.Counter())[m.group(1)] += 1
    # failure sections: "____ Class.test [label] ____" or "____ test_name ____"; take the E lines inside each
    sections = re.split(r'\n_+ (Test\S+|test\S+)(?: .*?)? _+\n', text)
    causes_by_title = collections.defaultdict(list)
    for title, body in zip(sections[1::2], sections[2::2]):
        e_lines = [ln[1:].strip() for ln in body.splitlines() if ln.startswith('E ')]
        first = next((ln for ln in e_lines if re.search(r'Error|Exception|assert|not raised', ln)),
                     e_lines[0] if e_lines else '')
        causes_by_title[title.split(' ')[0].split('[')[0]].append(first)
    per_cause, per_file, rows = collections.Counter(), collections.Counter(), []
    for node, counts in red.items():
        short = node.split('::', 1)[1].replace('::', '.') if '::' in node else node
        texts = causes_by_title.get(short, []) or causes_by_title.get(short.split('.')[-1], [])
        cause = 'unread'
        for name, pattern in CAUSES:
            if any(re.search(pattern, t) for t in texts):
                cause = name
                break
        per_cause[cause] += 1
        per_file[node.split('::')[0]] += 1
        rows.append((node, dict(counts), cause, texts[0][:160] if texts else ''))
    print('red nodes: %d' % len(red))
    for cause, n in per_cause.most_common():
        print('  %-28s %4d' % (cause, n))
    print('per file:')
    for f, n in sorted(per_file.items()):
        print('  %-62s %4d' % (f, n))
    if '--nodes' in sys.argv:
        for node, counts, cause, t in rows:
            print('%s  %s  %s\n      %s' % (node, counts, cause, t))


if __name__ == '__main__':
    main()
