"""The tables of RESULTS.md from the raw lines in results/:  python3 tables.py v1|v2|v3|v4|chunks"""
import json, os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results/')
load = lambda f: [json.loads(s) for s in open(R + f)] if os.path.exists(R + f) else []
def table(head, rows):
    print('| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head))
    for r in rows: print('| ' + ' | '.join(str(c) for c in r) + ' |')
    print()
G = lambda b: '%.2f' % (b / 1e9)
what = sys.argv[1]
if what == 'v1':
    key = lambda l: (l['budget'], str(l['fraction']), l['size'], l['kind'], l['hessian'], l['layout'])
    plans, runs = ({key(l): l for l in load(f)} for f in ('v1.jsonl', 'v1.jsonl.run'))
    rows = []
    for k in sorted(plans):
        p, r = plans[k], runs.get(k)
        name = '%s %s %s %s' % (k[2], k[3], {'gauss_newton': 'GN'}.get(k[4], k[4]), k[5])
        if p['error']: rows.append(['%g' % (k[0] / 1e9), k[1], name, p['W'], 'no plan: ' + p['error'][:120]] + [''] * 11); continue
        a = p['account']
        row = ['%g' % (k[0] / 1e9), k[1], name, p['W'], p['B'], 'given up' if a['hold_given_up'] else 'kept'] + [G(a[n]) for n in ('batch', 'held', 'working', 'total')]
        if r:
            t = {int(b): v.get('median') for b, v in r['hvp_s'].items()}; B = p['B'] or 0
            rel = lambda b: '%.2f' % (t[b] / t[B]) if t.get(b) and t.get(B) else '-'
            row += [G(r['real_peak']), '%.3f' % (r['real_peak'] / a['total']), 'YES' if r['real_peak'] > k[0] else 'no', '%.1f' % (1e3 * t[B]) if t.get(B) else '-', rel(B // 2), rel(2 * B)]
        else: row += ['run failed'] + [''] * 5
        rows.append(row + ['%.0f' % p['plan_s']])
    table(['budget GB', 'batch share', 'problem', 'samples', 'B', 'hold', 'batch', 'held', 'working', 'predicted', 'real peak', 'ratio', 'over budget', 'Hp ms', 'at B/2', 'at 2B', 'plan_within s'], rows)
    for lay in ('ragged', 'uniform'):
        q = [runs[k]['real_peak'] / plans[k]['account']['total'] for k in runs if k[5] == lay]
        over = [k for k in runs if k[5] == lay and runs[k]['real_peak'] > k[0]]
        if q: print(lay, len(q), 'cases, ratio %.3f to %.3f' % (min(q), max(q)), 'over budget:', over)
if what == 'v4':
    seen = {}
    for l in load('v4.jsonl'): seen[l['ladder'], l['layout'], l['chunk'], l['level']] = l
    rows, order = [], {'small': 0, 'medium': 1, 'large': 2}
    for g in sorted({k[:3] for k in seen}, key=lambda g: (order[g[0]], g[1], g[2] != 0, -g[2])):
        ls = [seen[k] for k in sorted(seen) if k[:3] == g]; W = ls[0]['W']
        plan = 'default' if not g[2] else 'one chunk (B = W)' if g[2] == W else 'B = %d' % g[2]
        for l in ls + [None]:
            s = lambda f: sum(f(m) for m in (ls if l is None else [l]))
            rows.append([g[0], g[1], plan, 'total' if l is None else l['level'], s(lambda m: m['cold']['compiles'][0]), '%.1f' % s(lambda m: m['cold']['compiles'][1]),
                         '%.1f' % s(lambda m: m['cold']['wall']), '%.2f' % s(lambda m: m['warm']['wall']), s(lambda m: m['newton']), int(s(lambda m: m['cg'])), '' if l is None else '%.3e' % l['train'], '%.1f' % (max(m['peak'] for m in ls) / 1e9) if l is None else ''])
    if len(sys.argv) > 2: rows = [r for r in rows if r[3] == 'total']
    table(['ladder', 'layout', 'plan', 'level', 'compiles', 'compile s', 'wall s', 'steady s', 'Newton', 'CG', 'train error', 'peak GB'], rows)
if what == 'v2':
    rows = []
    for l in load('v2.jsonl'):
        w = l['fits'][1]
        rows.append([l['kind'], l['hessian'], l['W'], l['B'], l['devices'], '%.1f' % (1e3 * l['hvp_s']['median']), '%.1f' % (1e3 * l['build_gradient_s']['median']),
                     '%.2f' % (w['wall'] / len(w['rows'])), '%.2f' % w['wall'], '%.1f' % l['fits'][0]['wall'], [int(r['cg_iters'] or 0) for r in w['rows']], ', '.join(G(p) for p in l['peaks'])])
    table(['kind', 'Hessian', 'samples', 'B', 'GPUs', 'Hp ms', 'build+gradient ms', 's per Newton step', 'warm fit s', 'first fit s', 'CG', 'peak GB per GPU'], rows)
    by = {(l['kind'], l['devices']): l for l in load('v2.jsonl')}
    for k in ('apply', 'jets'):
        if (k, 1) in by and (k, 4) in by:
            f = [[r['objective'] for r in by[k, n]['fits'][1]['rows']] for n in (1, 4)]
            print(k, 'objective, 1 GPU', f[0], '\n largest relative difference %.1e' % max(abs(a - b) / abs(a) for a, b in zip(*f)),
                  ' speedup Hp %.2f' % (by[k, 1]['hvp_s']['median'] / by[k, 4]['hvp_s']['median']), 'build+gradient %.2f' % (by[k, 1]['build_gradient_s']['median'] / by[k, 4]['build_gradient_s']['median']),
                  'warm fit %.2f' % (by[k, 1]['fits'][1]['wall'] / by[k, 4]['fits'][1]['wall']))
if what == 'v3':
    for l in load('v3.jsonl'):
        print('**%s %s %s %s, W = %d, chunk %d**: default %.1f ms (again %.1f); greedy %.3f of it with %s\n' % (l['size'], l['kind'], l['hessian'], l['layout'], l['W'], l['chunk'], 1e3 * l['default'], 1e3 * l['default_again'], l['greedy_relative'], l['greedy']))
        table(['step', '(0, 1)', '(0, 2)', '(1, 2)'], [['`%s`' % s] + ['%.2f' % r[p] for p in ('(0, 1)', '(0, 2)', '(1, 2)')] for s, r in l['relative'].items()])
if what == 'chunks':
    for l in load('v1_chunks.jsonl'):
        print('**%s %s %s %s, W = %d%s**\n' % (l['size'], l['kind'], l['hessian'], l['layout'], l['W'], ', dot merger off' if l.get('xla_flags') else ''))
        table(['B', 'ms, going up', 'ms, going down', 'scratch GB'], [[b] + ['%.1f' % (1e3 * t) if t else 'failed' for t in s] + [G(l['scratch'].get(b, 0))] for b, s in l['seconds'].items()])
