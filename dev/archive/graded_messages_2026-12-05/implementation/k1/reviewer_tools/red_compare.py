"""Reviewer 5: part 2's recorded red against red_scan.py's prediction (standard library only).

    python3 red_compare.py --predict <dir of predict_*.json> --red k1/part2_EXPECTED_RED.txt [--log part2_suite_v.log.gz]
                           [--rewritten tests/test_engine_data_space.py ...]

The red: every `tests/...::...` id found in the expected-red file (comments ignored), and, with --log, every node
with a FAILED / SUBFAIL line in a pytest -v log (plain or gzipped), its failing subtest labels kept.

Printed, node by node:
  EXPLAINED   red, and the prediction saw a refused y or weight reach the engine THROUGH THE ORACLE (part 4's);
  DIRECT      red, and the prediction saw a direct engine call refused or with weight= (part 2 should have rewritten
              it: a finding unless the test file is not part 2's, see --rewritten);
  UNEXPLAINED red, and nothing predicted (read its traceback: a red nobody can explain);
  NOT RED     predicted through the oracle, yet green (the test may catch the error, or the rule I wrote is wrong,
              or the engine accepts what the note says it refuses: read it);
and, with --log, the predicted subtests of each EXPLAINED node against its SUBFAIL labels.
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re

NODE = re.compile(r'(tests/[\w/.\-]+\.py::[\w:\[\]\-.,= ]+?)(?:\s|$)')


def read_red(path):
    out = set()
    for line in open(path):
        if line.lstrip().startswith('#'):
            continue
        m = NODE.search(line)
        if m:
            out.add(m.group(1).strip())
    return out


def read_log(path):
    opener = gzip.open if path.endswith('.gz') else open
    red, subs = set(), collections.defaultdict(set)
    with opener(path, 'rt') as fh:
        for line in fh:
            if 'SUBFAIL' in line or ' FAILED' in line or line.startswith('FAILED'):
                m = NODE.search(line)
                if not m:
                    continue
                node = m.group(1).strip()
                red.add(node)
                s = re.search(r'SUBFAIL\w*\((.*?)\) tests/', line)
                if s:
                    subs[node].add(s.group(1))
    return red, subs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--predict', required=True)
    ap.add_argument('--red', required=True)
    ap.add_argument('--log')
    ap.add_argument('--rewritten', nargs='*', default=[])
    args = ap.parse_args()
    pred = collections.defaultdict(list)
    for path in glob.glob(os.path.join(args.predict, 'predict_*.json')):
        for rec in json.load(open(path))['records']:
            pred[rec['node']].append(rec)
    red = read_red(args.red)
    subs = {}
    if args.log:
        log_red, subs = read_log(args.log)
        print('red in the list: %d; red in the log: %d; in the log not the list: %s' % (
            len(red), len(log_red), sorted(log_red - red)))
        red |= log_red
    counts = collections.Counter()
    for node in sorted(red | set(pred)):
        recs = pred.get(node, [])
        oracle = [r for r in recs if r['route'] == 'oracle']
        direct = [r for r in recs if r['route'] == 'direct']
        if node in red:
            if oracle:
                tag = 'EXPLAINED'
            elif direct:
                tag = 'DIRECT'
                if any(node.startswith(f) for f in args.rewritten):
                    tag = 'DIRECT (a file part 2 rewrites: read)'
            else:
                tag = 'UNEXPLAINED'
        else:
            if not oracle:
                continue                # a direct call part 2 rewrote (green as expected)
            tag = 'NOT RED'
        counts[tag] += 1
        first = (oracle or direct or [{}])[0]
        print('%-12s %s' % (tag, node))
        if first:
            print('             e.g. %s %s: %s' % (first.get('route'), first.get('subtests'), first['violations'][:2]))
        if node in subs and oracle:
            predicted = {s for r in oracle for s in r['subtests']}
            print('             subtests red %d, predicted %d' % (len(subs[node]), len(predicted)))
    print(dict(counts))


if __name__ == '__main__':
    main()
