"""A quick table from result lines: rows and columns by case fields, one derived value in each cell.

  python pivot.py RESULTS.jsonl [more.jsonl] --tag E1 --where op=gn kind=apply --rows r,n,d,N,order --cols chunk --value rate

Values: rate (samples per second), us (microseconds per sample), temp (XLA scratch bytes per sample),
        peak (GPU peak bytes per sample), compile (seconds), eqns, err (largest relative error against float64),
        time (steady seconds), or any numeric field of a result line.
With --best, each cell is shown relative to the best cell of its row (1.00 is the best).
"""
import argparse, json, collections


def load(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    case = r.get('case', r)
                    flat = dict(case); flat.update({k: v for k, v in r.items() if k != 'case'})
                    rows.append(flat)
    return rows


def value(r, name):
    if r.get('error'):
        return None
    t = r.get('steady_median_s')
    n = r.get('samples') or r.get('W')
    if name == 'rate':
        return None if not t or not n else n / t
    if name == 'us':
        return None if not t or not n else 1e6 * t / n
    if name == 'time':
        return t
    if name == 'temp':
        b = r.get('xla_temp_bytes')
        return None if b is None else b / (r.get('chunk') or n)
    if name == 'peak':
        b = r.get('gpu_peak_bytes')
        return None if b is None or not n else b / n
    if name == 'compile':
        return r.get('compile_s')
    if name == 'eqns':
        return r.get('n_equations')
    if name == 'err':
        e = r.get('rel_err_vs_float64')
        if isinstance(e, dict):
            e = list(e.values())
        return None if not e else max(e)
    return r.get(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results', nargs='+'); ap.add_argument('--tag'); ap.add_argument('--where', nargs='*', default=[])
    ap.add_argument('--rows', required=True); ap.add_argument('--cols', required=True)
    ap.add_argument('--value', default='rate'); ap.add_argument('--best', action='store_true')
    a = ap.parse_args()
    rows = load(a.results)
    if a.tag:
        rows = [r for r in rows if r.get('tag') == a.tag]
    for cond in a.where:
        k, v = cond.split('=', 1)
        rows = [r for r in rows if json.dumps(r.get(k)) == v or str(r.get(k)) == v]
    rk, ck = a.rows.split(','), a.cols.split(',')
    key = lambda r, ks: tuple(json.dumps(r.get(k)) for k in ks)
    table = collections.defaultdict(dict); errors = collections.Counter()
    for r in rows:
        v = value(r, a.value)
        if v is None and r.get('error'):
            errors[str(r['error'])[:60]] += 1
            table[key(r, rk)][key(r, ck)] = 'ERR'
        else:
            table[key(r, rk)][key(r, ck)] = v
    cols = sorted({c for row in table.values() for c in row}, key=lambda c: [(0, v, '') if isinstance(v, (int, float)) else (1, 0, json.dumps(v)) for v in map(json.loads, c)])
    fmt = lambda v: '   -' if v is None else (v if isinstance(v, str) else ('%.3g' % v))
    width = max([10] + [len(' '.join(c)) for c in cols]) + 1
    print(' | '.join(rk).ljust(34), ''.join(' '.join(c).rjust(width) for c in cols))
    for rkey in sorted(table):
        row = table[rkey]
        nums = [v for v in row.values() if isinstance(v, (int, float))]
        best = (max(nums) if a.value == 'rate' else min(nums)) if (a.best and nums) else None
        cells = []
        for c in cols:
            v = row.get(c)
            if best and isinstance(v, (int, float)):
                v = (v / best) if a.value != 'rate' else (v / best)
            cells.append(fmt(v).rjust(width))
        print(' '.join(rkey).ljust(34), ''.join(cells))
    for e, n in errors.items():
        print('errors: %d x %s' % (n, e))


if __name__ == '__main__':
    main()
