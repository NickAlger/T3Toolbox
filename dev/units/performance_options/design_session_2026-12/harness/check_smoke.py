"""The harness's own test: plan invariance of a results file (SPEC.md, "Local check").

    python check_smoke.py RESULTS.jsonl [--cases smoke.jsonl]

Cases of one problem (problem fields, seed, number of samples) must have the same outputs, by the 2-norm and the sum of
every array, whatever the operation that returned it, the driver, the chunks, the hooks and the backend: f, g, JtJp, Kp
and the held variables. Step cases of one contraction likewise. It also asks: no case failed or is missing; f agrees
between layouts and paddings; nothing compiled during the steady calls; float32 is near float64. Exit code 1 if not.
"""
import argparse
import collections
import json
import math
import sys

import problem
import run as runner

STEP_VARIANTS = ('backend', 'first_pair', 'carrier', 'form', 'min_time', 'min_reps', 'tag')
TOLERANCE = dict(float64=1e-9, float32=1e-4)


def difference(a, b) -> float:
    """Relative to the 2-norm: the sum of the entries can cancel, and is known only to rounding of the norm."""
    if a['size'] != b['size']:
        return math.inf
    scale = max(abs(b['norm']), 1e-300)
    worst = max(abs(a['norm'] - b['norm']) / scale, abs(a['sum'] - b['sum']) / max(scale, abs(b['sum'])))
    return worst if worst == worst else math.inf            # nan is a failure


def variant(c) -> str:
    """What sets a case apart within its problem, for the messages."""
    if 'cls' in c:
        return ' '.join(str(c[name]) for name in STEP_VARIANTS[:4])
    plan = '%s %dx%dx%d' % (c['driver'], c['n_shards'], c['n_chunks'], c['chunk']) + ('/%d' % c['inner'] if c['inner'] > 1 else '')
    hooks = ['%s=%s' % (name, c[name]) for name in ('first_pair', 'carrier', 'form', 'sites', 'backend', 'matmul_precision')
             if c[name] != problem.DEFAULTS[name]]
    return ' '.join([c['op'], plan] + hooks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results')
    parser.add_argument('--cases', help='the list that was run: every case must have a result')
    options = parser.parse_args()
    records = runner.read_results(options.results)
    if options.cases:                                       # and only its cases count
        keys = {runner.case_key(case): case for case in runner.read_cases(options.cases)}
        records = [record for record in records if record.get('key') in keys]
        missing = set(keys) - {record['key'] for record in records}
    else:
        missing = set()
    bad = ['missing: %s' % json.dumps(keys[key]) for key in sorted(missing)]
    bad += ['error: %s\n      in %s' % (record['error'][:300], json.dumps(record['case']))
            for record in records if 'error' in record]
    good = [record for record in records if 'error' not in record]

    groups, layouts = collections.OrderedDict(), collections.defaultdict(list)
    for record in good:
        c = record['case']
        if 'cls' in c:
            key = ('step',) + tuple((name, str(c[name])) for name in sorted(c) if name not in STEP_VARIANTS)
            title = 'step %s order %s K %s %s' % (c['cls'], c['order'], c['K'], c['dtype'])
        else:
            key = tuple((name, str(c[name])) for name in problem.PROBLEM_FIELDS) + (record['samples'],)
            title = '%s %s order %s %s pad %s,%s, %d samples' % (c['kind'], c['layout'], c['order'], c['dtype'],
                                                                 c['n_pad'], c['r_pad'], record['samples'])
            if 'f' in record['checksums']:
                across = tuple(pair for pair in key[:-1] if pair[0] not in ('layout', 'n_pad', 'r_pad')) + key[-1:]
                layouts[across].append((title, record))
        groups.setdefault(key, (title, []))[1].append(record)
        if record.get('steady_n_compiles') and c['backend'] != 'jax_eager':
            bad.append('%d compiles during the steady calls: %s' % (record['steady_n_compiles'], variant(c)))
        for name, error in record.get('rel_err_vs_float64', {}).items():
            if not error < 1e-3:
                bad.append('float32 against float64, %s of %s: %.1e' % (name, variant(c), error))
        if c.get('compare_float64') and c['dtype'] == 'float32' and not record.get('rel_err_vs_float64'):
            bad.append('no comparison with float64: %s' % variant(c))

    print('%-72s %5s %8s  %s' % ('problem', 'cases', 'compared', 'largest relative difference'))
    for title, members in groups.values():
        reference, worst, compared, tolerance = {}, 0.0, 0, TOLERANCE[members[0]['case']['dtype']]
        for record in members:
            for name, value in record['checksums'].items():
                if name not in reference:
                    reference[name] = (value, variant(record['case']))
                    continue
                error = difference(value, reference[name][0])
                worst, compared = max(worst, error), compared + 1
                if error > tolerance:
                    bad.append('%s: %s differs by %.1e: %s against %s' % (title, name, error, variant(record['case']),
                                                                          reference[name][1]))
        print('%-72s %5d %8d  %.1e %s' % (title, len(members), compared, worst, 'ok' if worst <= tolerance else 'FAIL'))
        if not compared:
            bad.append('%s: one case alone, nothing was compared' % title)
    for members in layouts.values():
        (title0, first), n_titles = members[0], len({title for title, _ in members})
        worst = max(difference(record['checksums']['f'], first['checksums']['f']) for _, record in members)
        ok = worst <= TOLERANCE[first['case']['dtype']]
        if n_titles > 1:
            print('%-72s %5d %8d  %.1e %s' % ('f across %d layouts/paddings: %s order %s' % (
                n_titles, first['case']['kind'], first['case']['order']), len(members), len(members) - 1, worst, 'ok' if ok else 'FAIL'))
        if not ok:
            bad.append('f differs by %.1e across layouts, from %s' % (worst, title0))
    print('\n%d results, %d errors, %d missing' % (len(records), len(records) - len(good), len(missing)))
    for line in bad:
        print('  ' + line)
    print('FAIL' if bad else 'PASS')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
