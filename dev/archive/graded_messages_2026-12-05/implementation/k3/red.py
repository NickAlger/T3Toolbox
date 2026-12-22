#!/usr/bin/env python3
"""K3: the red list of a `pytest -v -n 2` log, node by node, each with its cause read off the failure text.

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
    ('index-array:engine', r"on a ragged frame the index is a tuple"),
    ('sample-array:engine', r"on a ragged frame the sample is a tuple"),
    ('probe-y-array:engine', r"a probe y or full weight is a tuple or a list"),
    ('index-array:check_index', r"index must be a tuple or a list of \d+ integer arrays"),
    ('index-array:one_hot', r"PROTO index_to_one_hot"),
    ('index-array:dense', r"PROTO (dense_entries|the dense reference)"),
    ('index-array:ambient', r"PROTO t3_entries_ambient_transpose"),
    ('uniform-object', r"a ragged function; got a uniform object"),
    ('held-array', r"the held \S+ is a tuple or a list of \d+ arrays on a ragged frame"),
    ('vectors-form', r"PROTO check_vectors"),
    ('data-container', r"PROTO _check_against_z|of the type of z; got a (tuple|list)"),
    ('d7-no-object', r"PROTO (t3_probe_ambient_transpose|t3_apply_ambient_transpose|dense_probe|dense_apply)"),
    ('reference-stack-or-sample', r"PROTO the dense reference (has no stack|: the input jets)"),
    ('index-member', r"index\[\d+\] (has shape .* the d arrays of an index|must be an integer array)"),
    ('oracle-sums-array', r"PROTO oracle sums"),
    ('ragged-sample-required', r"is the ragged form, a tuple or a list"),
    ('vectors-container', r"must be a tuple or a list of .* arrays, one per mode"),
    ('type-not-value', r"TypeError not raised|ValueError not raised|but TypeError|TypeError:"),
    ('message-regex', r"does not match|AssertionError: .* not found in"),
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
