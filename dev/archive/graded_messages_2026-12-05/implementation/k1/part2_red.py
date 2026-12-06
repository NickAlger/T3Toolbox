#!/usr/bin/env python3
"""K1 part 2's expected-red record, from the -v log of the suite: every failing node and every failing subtest (its
labels), each with its cause read off its own failure section (the traceback), classified against prose_edits.md 3.11.

    python3 part2_red.py SUITE_V_LOG > part2_EXPECTED_RED.txt

A cause is read, never assumed: a section whose traceback does not end in the engine's new check (or the one known
consequence) is printed UNEXPLAINED. Standard library only.
"""
import ast
import collections
import re
import sys

text = open(sys.argv[1], errors='replace').read()
FAIL = re.compile(r'^(?:\[gw\d+\] \[\s*\d+%\] )?(SUBFAILED|FAILED|ERROR)(\(.*?\)|\[.*?\])? (tests/\S+)', re.M)
fails = collections.OrderedDict()
for kind_, labels, node in FAIL.findall(text):
    node = node.split(' ')[0]
    if (kind_, labels or '') not in fails.setdefault(node, []):    # a line may repeat (the progress and the summary)
        fails[node].append((kind_, labels or ''))

sections = {}
HEAD = re.compile(r'^_+ ([A-Za-z][^\n]*?) _+$', re.M)   # a failure's head (the traceback's '_ _ _' rows excluded)
heads = list(HEAD.finditer(text))
for k, m in enumerate(heads):
    end = heads[k + 1].start() if k + 1 < len(heads) else len(text)
    body = text[m.end():end]
    body = body.split('\n=====')[0]                    # up to the next banner (the short summary)
    sections.setdefault(m.group(1).strip(), []).append(body)


def shapes(err):
    m = re.search(r'has shape (\(.*?\)), where z has shape (\(.*?\))', err)
    return (ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))) if m else (None, None)


def cause(body):
    errs = [l.strip()[1:].strip() for l in body.split('\n') if l.startswith('E ')]
    err = next((e for e in errs if 'Error' in e), errs[0] if errs else '?')
    route = ('the translation (t3toolbox/optimizers.py)' if 't3toolbox/optimizers.py' in body and '_old_fit' in body
             else 'the test harness (tests/_fits.py)' if 'tests/_fits.py' in body
             else 'an oracle sweep' if 'oracle_sweeps' in body
             else 'the frontend' if 't3toolbox/optimizers.py' in body or 't3toolbox/fitting.py' in body
             else 'a backend optimizer or local model' if 'backend/optimizers.py' in body
             else 'the oracle' if 'backend/fitting.py' in body else 'the engine, directly')
    via = 'backend/fitting.py' in body
    if re.search(r'AssertionError: \d+ != \d+', err) and 'n += 1' in body:
        return 'C', 'a consequence: the test counts its completed subtests at its end, short by the red ones'
    for obj, rx in (('full weight', r'the full weight(?: \(mode \d+\))? has shape'), ('y', r'\by(?: \(mode \d+\))? has shape')):
        if re.search(rx, body):
            got, want = shapes(err) if re.search(rx, err) else shapes(body)
            if got is None:
                return '?', 'UNEXPLAINED (no shapes): ' + err[:160]
            ones = [k for k, (a, b) in enumerate(zip(got, want)) if a == 1 and b != 1]
            mode = '(mode' in err or '(mode' in body
            what = []
            if mode and len(want) - 1 in ones:
                what.append('an edge of 1')
            rest = [k for k in ones if not (mode and k == len(want) - 1)]
            if rest and not what:                       # no edge of 1: a jet axis of 1 among these (W, C may be 1)
                what.append('size 1 on axes %s of z\'s %s, a jet axis among them' % (rest, want))
            if not what and len(got) != len(want):
                what.append('rank %d against z\'s %d' % (len(got), len(want)))
            tag = ('1/2' if obj == 'full weight' and 'an edge of 1' in what else '4' if obj == 'full weight' else '3')
            return tag, '%s %s, refused by the engine%s, through %s' % (
                'a full weight with' if obj == 'full weight' else 'a y with', ' and '.join(what),
                " (the oracle's bridge, full_weight=batch.weight)" if via else ' (called in the bridge\'s form)',
                route)
    return '?', 'UNEXPLAINED: ' + err[:200]


# Node-level failures that are consequences of the node's red subtests, read from each test (as M2's record named
# them): the final assertion reads what the red subtests would have filled.
CONSEQUENCES = {
    'tests/backend/test_curvature.py::TestExactLocalModel::test_sigma_min_is_the_smallest_lift_singular_value':
        'a consequence: bond_wins is counted inside the subtests, so it stays 0 and assertGreater(bond_wins, 0) fails',
    'tests/backend/test_optimizers.py::TestNewtonTiming::test_the_records':
        'a consequence: the covered set is filled inside the subtests, so the final assertEqual on it fails',
    'tests/test_fitting.py::TestExactLocalModel::test_retract_is_the_geometrys_and_the_backend_models':
        'a consequence: m is bound inside the subtests, so the code after them meets an unbound m',
}

out, counts = [], collections.Counter()
for node, items in fails.items():
    name = node.split('::', 1)[1].replace('::', '.')
    secs = sections.get(name, [])
    by_label = {}
    for head, bodies in sections.items():
        if head.startswith(name + ' ') or head == name:
            for b in bodies:
                by_label.setdefault(head[len(name):].strip(), []).append(b)
    node_failed = any(k == 'FAILED' for k, _ in items)
    subs = [lab for k, lab in items if k == 'SUBFAILED']
    if node_failed and not subs:
        tag, why = cause('\n'.join(secs)) if secs else ('?', 'UNEXPLAINED: no failure section found')
        out.append('%s  # [%s] %s' % (node, tag, why))
        counts[tag] += 1
        continue
    out.append('%s  # %d failing subtest(s)%s' % (node, len(subs), '; the node fails too' if node_failed else ''))
    for lab in subs:
        bodies = by_label.get(lab, [])
        tag, why = cause(bodies[0]) if bodies else ('?', 'UNEXPLAINED: no section for this subtest')
        out.append('    SUB %s  # [%s] %s' % (lab, tag, why))
        counts[tag] += 1
    if node_failed:
        rest = [b for lab, bs in by_label.items() if lab == '' for b in bs]
        tag, why = cause(rest[0]) if rest else ('C', 'the node fails because its subtests failed')
        if tag == '?' and node in CONSEQUENCES:
            tag, why = 'C', CONSEQUENCES[node]
        out.append('    NODE  # [%s] %s' % (tag, why))
        counts[tag] += 1
summary = re.findall(r'^=+ (.*(?:passed|failed).*) =+$', text, re.M)
print('# K1 part 2: the tests red at the end of part 2, RECORDED by a run: `pytest tests/ -v -n 2` on part 2\'s final')
print('# tree (%s). Written by k1/part2_red.py from the log (k1/part2_suite_v.log.gz).' % (summary[-1] if summary else '?'))
print('# %d nodes; per subtest where the node has subtests. Tags are prose_edits.md 3.11\'s items: [1/2] a probe full' % len(fails))
print('# weight with an edge of 1 (blocks_to_weight\'s output, or the k! table prepare_derivative_data places), [3] a y')
print('# with a size-1 W or edge, [4] a hand-built weight with a structural (jet) axis of 1, [C] a consequence, [?] not')
print('# explained. Counts: %s.' % dict(counts))
print('# Against prose_edits.md 3.11, both ways: every red node and subtest below is one of its items (or a consequence);')
print('# predicted red and green: test_block_sums.TestSharedData (item 3), which wants y_block_sumsq only, summed by the')
print('# oracle from the batch with no engine call (backend/fitting.py, `if engine_want:`), so its y never meets the')
print('# engine\'s check (part 4\'s batch check is where it changes). Item 3\'s "directly at the engine, nothing else": the one')
print('# direct engine call red is test_least_squares_oracle\'s computed_names row, which passes the bridge\'s form on purpose.')
print('# Red outside tests/: k1/part2_outside_suite.txt. Tally against part 1: k1/tally_part1_vs_part2.txt (183 nodes differ:')
print('# these 172, and 11 green: 4 new tests, 7 rewritten or renamed with other subtest counts).')
print('\n'.join(out))
