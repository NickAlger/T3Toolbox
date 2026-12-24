"""The step-level experiment: how each rule for the first pair does against the measured best.

  python analyze_steps.py RESULTS.jsonl [--tag S] [--show 12]

A step problem is one contraction at given sizes; it was timed under each of the three first pairs. A rule is scored
by the time of the pair it would take, over the time of the best pair: 1.00 is the best, and the worst case over all
problems is what a default has to be judged by.
"""
import argparse, collections, json, math, sys

PAIRS = ('01', '02', '12')


def load(path, tag):
    problems = collections.defaultdict(dict)
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        c = r['case']
        if c.get('tag') != tag or r.get('error') or c['first_pair'] not in ('pair01', 'pair02', 'pair12'):
            continue
        key = (c['cls'], c['a'], c['n'], tuple(c['order']), c['K'], c['dtype'], c['backend'], c['carrier'], c['form'])
        problems[key][c['first_pair'][4:]] = r
    return {k: v for k, v in problems.items() if len(v) == 3}


def costs_of(results):
    """The costs of the three pairs, for the largest contraction the step traced (from any of the three runs)."""
    contractions = results['01']['contractions']
    big = max(contractions, key=lambda x: max(v['first'] + v['second'] for v in x['all_costs'].values()))
    return big['all_costs']


def flops(c):
    return c['first'] + c['second']


RULES = {
    'fewest flops':               lambda cs: min(PAIRS, key=lambda p: flops(cs[p])),
    'smallest intermediate':      lambda cs: min(PAIRS, key=lambda p: (cs[p]['intermediate'], flops(cs[p]))),
    'flops, near-ties to small':  lambda cs: min([p for p in PAIRS if flops(cs[p]) <= 1.1 * min(flops(cs[q]) for q in PAIRS)],
                                                 key=lambda p: cs[p]['intermediate']),
    'small, near-ties to flops':  lambda cs: min([p for p in PAIRS if cs[p]['intermediate'] <= 1.1 * min(cs[q]['intermediate'] for q in PAIRS)],
                                                 key=lambda p: flops(cs[p])),
    'flops + 8 x intermediate':   lambda cs: min(PAIRS, key=lambda p: flops(cs[p]) + 8 * cs[p]['intermediate']),
    'flops + 32 x intermediate':  lambda cs: min(PAIRS, key=lambda p: flops(cs[p]) + 32 * cs[p]['intermediate']),
    'flops + 128 x intermediate': lambda cs: min(PAIRS, key=lambda p: flops(cs[p]) + 128 * cs[p]['intermediate']),
    'always 01':                  lambda cs: '01',
    'always 02':                  lambda cs: '02',
    'always 12':                  lambda cs: '12',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results'); ap.add_argument('--tag', default='S'); ap.add_argument('--show', type=int, default=10)
    ap.add_argument('--where', nargs='*', default=[])
    a = ap.parse_args()
    problems = load(a.results, a.tag)
    for cond in a.where:                                    # e.g. cls=sweep order=[]
        k, v = cond.split('=', 1)
        idx = dict(cls=0, a=1, n=2, order=3, K=4, dtype=5, backend=6)[k]
        problems = {key: val for key, val in problems.items() if str(key[idx]).replace(' ', '') in (v, v.replace('[', '(').replace(']', ',)').replace(',,', ','), v.replace('[', '(').replace(']', ')'))}
    print('%d step problems with all three pairs timed' % len(problems))
    if not problems:
        return
    spread = []
    score = collections.defaultdict(list)
    for key, results in problems.items():
        t = {p: results[p]['steady_median_s'] for p in PAIRS}
        best = min(t.values())
        spread.append((max(t.values()) / best, key))
        cs = costs_of(results)
        for name, rule in RULES.items():
            score[name].append((t[rule(cs)] / best, key))
    spread.sort(key=lambda x: -x[0])
    print('the slowest pair over the fastest: median %.2f, largest %.1f' % (spread[len(spread) // 2][0], spread[0][0]))
    print('\n%-28s %8s %8s %8s %10s' % ('rule', 'worst', 'mean', 'median', 'over 1.25x'))
    for name, vals in sorted(score.items(), key=lambda kv: max(v for v, _ in kv[1])):
        v = sorted(x for x, _ in vals)
        print('%-28s %8.2f %8.2f %8.2f %9d%%' % (name, v[-1], math.exp(sum(map(math.log, v)) / len(v)), v[len(v) // 2],
                                                 round(100 * sum(x > 1.25 for x in v) / len(v))))
    for name in ('fewest flops', 'smallest intermediate'):
        print('\nworst cases of "%s":  (cls, a=b, n, order, K) -> its time over the best; times of 01 / 02 / 12 in ms' % name)
        for ratio, key in sorted(score[name], key=lambda x: -x[0])[:a.show]:
            results = problems[key]
            t = [1e3 * results[p]['steady_median_s'] for p in PAIRS]
            cs = costs_of(results)
            print('  %-8s r=%-4d n=%-4d order %-6s K %-5s  %.2f   %8.2f %8.2f %8.2f   flops %s  inter %s'
                  % (key[0], key[1], key[2], list(key[3]), key[4], ratio, *t,
                     '/'.join('%.1e' % flops(cs[p]) for p in PAIRS), '/'.join('%.1e' % cs[p]['intermediate'] for p in PAIRS)))


if __name__ == '__main__':
    main()
