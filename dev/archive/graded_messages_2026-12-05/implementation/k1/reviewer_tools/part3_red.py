"""Reviewer 7: part 3's red against part 2's, node by node, subtest by subtest, cause by cause (standard library only).

    python3 part3_red.py k1/part2_suite_v.log.gz PART3_LOG [--red k1/part2_EXPECTED_RED.txt] [--touched FILE ...]

Both logs are `pytest tests/ -v -n 2` logs (plain or gzipped). Printed:
  NEW RED      a node red in part 3 and not in part 2 (a finding unless the handover explains it by a rewrite);
  GREEN NOW    a node red in part 2 and passing in part 3 (§2.8 expects none: read it);
  GONE         a node red in part 2 absent from part 3's log (renamed or deleted: the tally must map it);
  SUBTESTS     a node red in both whose set of failing subtest labels differs;
  CAUSE MOVED  a failure section (same head in both logs) whose cause, the first `E ...Error...` line with its
               numbers kept, differs (§2.8: no cause moves).
--red checks part 2's log against its recorded list first (they must be the same 172 nodes). --touched marks the red
nodes in files part 3 edits (their edits hide behind a red node until part 4: read each).
"""
import argparse
import collections
import gzip
import re

LINE = re.compile(r'^(?:\[gw\d+\] \[\s*\d+%\] )?(SUBFAILED|SUBPASSED|FAILED|PASSED|ERROR|SKIPPED|XFAIL)(\(.*?\)|\[.*?\])? '
                  r'(tests/\S+)', re.M)
HEAD = re.compile(r'^_+ ([A-Za-z][^\n]*?) _+$', re.M)


def read(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', errors='replace') as fh:
        text = fh.read()
    outcome, subfail = {}, collections.defaultdict(set)
    for kind, labels, node in LINE.findall(text):
        node = node.split(' ')[0]
        if kind == 'SUBFAILED':
            subfail[node].add(labels)
            outcome.setdefault(node, 'PASSED')          # a node line may come later and say FAILED
        elif kind in ('FAILED', 'ERROR'):
            outcome[node] = 'FAILED'
        elif kind in ('PASSED', 'SKIPPED', 'XFAIL') and outcome.get(node) != 'FAILED':
            outcome[node] = kind
    red = {n for n, o in outcome.items() if o == 'FAILED'} | set(subfail)
    causes = collections.defaultdict(list)
    heads = list(HEAD.finditer(text))
    for k, m in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(text)
        body = text[m.end():end].split('\n=====')[0]
        errs = [l[1:].strip() for l in body.split('\n') if l.startswith('E ')]
        err = next((e for e in errs if re.search(r'\w+(Error|Exception)\b', e)), errs[0] if errs else '?')
        causes[m.group(1).strip()].append(err[:300])
    return outcome, red, subfail, causes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('--red')
    ap.add_argument('--touched', nargs='*', default=['tests/test_jets.py', 'tests/test_data_metric.py',
                                                     'tests/test_type_laws.py', 'tests/test_dispatch.py',
                                                     'tests/test_jax_absent.py'])
    a = ap.parse_args()
    o_out, o_red, o_sub, o_cause = read(a.old)
    n_out, n_red, n_sub, n_cause = read(a.new)
    print('part 2: %d nodes, %d red; part 3: %d nodes, %d red' % (len(o_out), len(o_red), len(n_out), len(n_red)))
    if a.red:
        listed = {l.split()[0] for l in open(a.red) if l.startswith('tests/')}
        print('part 2 log against its recorded list: in the log only %s; in the list only %s'
              % (sorted(o_red - listed), sorted(listed - o_red)))
    counts = collections.Counter()
    for node in sorted(o_red | n_red):
        touched = ' [a file part 3 edits]' if any(node.startswith(f) for f in a.touched) else ''
        if node in n_red and node not in o_red:
            tag = 'NEW RED'
        elif node in o_red and node not in n_out:
            tag = 'GONE'
        elif node in o_red and node not in n_red:
            tag = 'GREEN NOW'
        elif o_sub.get(node, set()) != n_sub.get(node, set()):
            tag = 'SUBTESTS'
        else:
            counts['same red' + (' (touched file)' if touched else '')] += 1
            continue
        counts[tag] += 1
        print('%-11s %s%s' % (tag, node, touched))
        if tag == 'SUBTESTS':
            print('            failing only in part 2: %s' % sorted(o_sub[node] - n_sub[node])[:6])
            print('            failing only in part 3: %s' % sorted(n_sub[node] - o_sub[node])[:6])
    moved = 0
    for head in sorted(set(o_cause) & set(n_cause)):
        if sorted(set(o_cause[head])) != sorted(set(n_cause[head])):
            moved += 1
            print('CAUSE MOVED %s\n            part 2: %s\n            part 3: %s'
                  % (head, sorted(set(o_cause[head]))[:2], sorted(set(n_cause[head]))[:2]))
    only_new = sorted(set(n_cause) - set(o_cause))
    print('failure sections only in part 3: %d %s' % (len(only_new), only_new[:10]))
    print(dict(counts), 'causes moved: %d' % moved)


if __name__ == '__main__':
    main()
