"""A cost model with a price per kind of contraction, fitted to the step timings at order 0 (one contraction per case).

  python analyze_model.py RESULTS.jsonl

Kinds of a pairwise contraction:  gemm     it sums an index and the two operands share no index that is kept
                                  batched  it sums an index inside a product batched over a kept shared index (the samples)
                                  outer    it sums nothing: a product batched over the shared index
Model: time = g * flops(gemm) + b * flops(batched) + o * elements(outer) + m * elements(intermediate)
"""
import collections, json, math, sys
import numpy as np
from scipy.optimize import nnls

PAIRS = ('01', '02', '12')


def kinds(step, pair, empty='PC'):
    """(kind of the first contraction, kind of the second) for the grouped step string and the first pair 'ij'.
    ``empty``: the group letters that have no axes in this case (they are not indices at all)."""
    for letter in empty:
        step = step.replace(letter, '')
    ins, out = step.replace('~', '').split('->')
    terms = [set(t) for t in ins.split(',')]
    out = set(out)
    i, j = int(pair[0]), int(pair[1]); k = 3 - i - j
    both = terms[i] | terms[j]
    inter = both & (terms[k] | out)
    def kind(x, y, result):
        summed = (x | y) - result
        shared_kept = (x & y) & result & set('PWKC')
        return 'outer' if not summed else ('batched' if shared_kept else 'gemm')
    return kind(terms[i], terms[j], inter), kind(inter, terms[k], out)


def load(path):
    problems = collections.defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        c = r['case']
        if r.get('error') or c.get('tag') != 'S' or c['order'] or c['first_pair'] not in ('pair01', 'pair02', 'pair12'):
            continue
        problems[(c['cls'], c['a'], c['n'], c['K'])][c['first_pair'][4:]] = r
    return {k: v for k, v in problems.items() if len(v) == 3}


def features(results, pair):
    x = results[pair]['contractions'][0]
    cost = x['all_costs'][pair]
    k1, k2 = kinds(x['step'], pair, 'PC' + ('' if results[pair]['case']['K'] else 'K'))
    f = dict(gemm=0.0, batched=0.0, outer=0.0, inter=float(cost['intermediate']))
    f[k1] += cost['first']; f[k2] += cost['second']
    return f, (k1, k2)


def main():
    problems = load(sys.argv[1])
    names = ('gemm', 'batched', 'outer', 'inter')
    rows, meta = [], []
    for key, results in sorted(problems.items(), key=str):
        for pair in PAIRS:
            f, ks = features(results, pair)
            t = results[pair]['steady_median_s']
            rows.append([f[n] / t for n in names]); meta.append((key, pair, t, f, ks))
    A = np.array(rows); price, _ = nnls(A, np.ones(len(A)))          # relative fit: each row predicts 1
    print('%d order-0 step problems; prices in ns per unit:' % len(problems),
          ', '.join('%s %.3g' % (n, 1e9 * p) for n, p in zip(names, price)))
    pred = A @ price
    print('fit: predicted over measured time, median %.2f, 10%% to 90%%: %.2f to %.2f' % tuple(np.quantile(pred, [0.5, 0.1, 0.9])))
    by = collections.defaultdict(dict)
    for (key, pair, t, f, ks), p in zip(meta, pred):
        by[key][pair] = (t, p * t, ks)
    regret, fl, sm = [], [], []
    for key, d in by.items():
        best = min(v[0] for v in d.values())
        regret.append((d[min(PAIRS, key=lambda q: d[q][1])][0] / best, key))
    regret.sort(key=lambda x: -x[0])
    v = [x for x, _ in regret]
    print('the model as a rule: worst %.2f, mean %.2f, over 1.25x in %d%% of problems'
          % (v[0], math.exp(np.mean(np.log(v))), round(100 * np.mean(np.array(v) > 1.25))))
    print('\nwhich kinds the fastest pair is made of (first, second contraction), by class:')
    count = collections.Counter()
    for key, d in by.items():
        count[(key[0],) + min(d.values(), key=lambda x: x[0])[2]] += 1
    for k, n in sorted(count.items()):
        print('  %-8s %-8s then %-8s  %3d' % (k + (n,)))
    print('\nthe model\'s worst misses: class r n K | its pick over the best | measured ms 01 02 12 | kinds')
    for ratio, key in regret[:8]:
        d = by[key]
        print('  %-8s r=%-4d n=%-4d K=%-5s %.2f   %s   %s' % (key[0], key[1], key[2], key[3], ratio,
              ' '.join('%7.2f' % (1e3 * d[q][0]) for q in PAIRS), ' | '.join('%s+%s' % d[q][2] for q in PAIRS)))


if __name__ == '__main__':
    main()
