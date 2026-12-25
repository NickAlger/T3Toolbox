"""The tables of RESULTS.md from the raw lines in results/:  python3 tables.py m1|m2|m3|m4|m5|m6    (yesterday's lines: results/yesterday/)"""
import json, os, re, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results/')
load = lambda f: [json.loads(s) for s in open(R + f)] if os.path.exists(R + f) else []
def table(head, rows):
    print('| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head))
    for r in rows: print('| ' + ' | '.join(str(c) for c in r) + ' |')
    print()
G = lambda b: '%.2f' % (b / 1e9)
med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2
what = sys.argv[1]
NAME = {'probe_munu': 'probe, `mu nu`', 'probe_z': 'probe, `z`', 'apply_fg': 'apply, `f g`', 'jets_fg': 'probe with jets, `f g`',
        'apply_gn': 'apply, GN product', 'jets_gn': 'probe with jets, GN product'}
if what == 'm2':
    seen = {(l['layout'], l['size'], l['case'], l['W'], l['compiled']): l for l in load('m2.jsonl')}
    ratios = {}
    rows = []
    for k in sorted({k[:4] for k in seen}, key=lambda k: (k[0], k[1] != 'medium', list(NAME).index(k[2]), k[3])):
        c, e = seen.get(k + (1,)), seen.get(k + (0,))
        bad = lambda l: l is None or 'peak' not in l
        row = [k[0], k[1], NAME[k[2]], '{:,}'.format(k[3]), G((c or e)['in_use'])]
        if bad(c) or bad(e):
            rows.append(row + ['out of memory' if bad(c) else G(c['peak']), 'out of memory' if bad(e) else G(e['peak'])] + [''] * 6); continue
        call, all_ = (c['peak'] - c['in_use']) / (e['peak'] - e['in_use']), c['peak'] / e['peak']
        ratios.setdefault(k[0], []).append((call, all_, e['time']['median'] / c['time']['median'], k))
        x = c.get('xla')
        rows.append(row + [G(c['peak']), G(e['peak']), '%.2f' % all_, '%.2f' % call, G(x['temp'] + x['output']) if x else '-',
                    '%.1f' % (1e3 * c['time']['median']), '%.1f' % (1e3 * e['time']['median']), '%.1f' % (e['time']['median'] / c['time']['median'])])
    table(['layout', 'size', 'call', 'samples', 'inputs GB', 'peak GB, compiled', 'peak GB, eager', 'ratio of peaks', "ratio, inputs taken off", "XLA's scratch + output GB",
           'ms, compiled', 'ms, eager', 'eager / compiled time'], rows)
    for lay, v in ratios.items():
        a, b, t = zip(*[r[:3] for r in v])
        print('%s, %d cases: ratio with the inputs taken off %.2f to %.2f (median %.2f); of the whole peaks %.2f to %.2f (median %.2f); eager over compiled time %.1f to %.1f (median %.1f)'
              % (lay, len(v), min(a), max(a), med(a), min(b), max(b), med(b), min(t), max(t), med(t)))
        for c in NAME:
            q = [r[0] for r in v if r[3][2] == c]
            if q: print('  %s: %s' % (c, ' '.join('%.2f' % z for z in q)))
if what == 'm3':
    order = {'small': 0, 'medium': 1, 'large': 2}; runs = {}
    for tag, f in (('yesterday', 'yesterday/v4.jsonl'), ("yesterday's library, today's machine", 'v4_old.jsonl'), ('today', 'v4.jsonl')):
        for l in load(f):
            if l['chunk']: continue
            t = tag if tag != 'today' else 'today' if l['compiled'] else 'today, `compiled=False`'
            runs.setdefault((l['ladder'], l['layout'], t), {})[l['level']] = l
    tags = ['yesterday', "yesterday's library, today's machine", 'today', 'today, `compiled=False`']
    def cells(ls):
        s = lambda f: sum(map(f, ls))
        return [s(lambda m: m['cold']['compiles'][0]), '%.1f' % s(lambda m: m['cold']['compiles'][1]), '%.1f' % s(lambda m: m['cold']['wall']),
                '%.2f' % s(lambda m: m['warm']['wall']), s(lambda m: m['newton']), int(s(lambda m: m['cg']))]
    keys = sorted(runs, key=lambda k: (order[k[0]], k[1], tags.index(k[2])))
    head = ['compiles', 'compile s', 'first fit s', 'steady s', 'Newton', 'CG']
    table(['ladder', 'layout', 'library and plan'] + head + ['peak GB'], [list(k) + cells(runs[k].values()) + ['%.1f' % (max(m['peak'] for m in runs[k].values()) / 1e9)] for k in keys])
    print('By level:\n')
    table(['ladder', 'layout', 'library and plan', 'level'] + head + ['train error'], [list(k) + [n] + cells([l]) + ['%.4e' % l['train']] for k in keys if 'library' not in k[2] for n, l in sorted(runs[k].items())])
if what == 'm4':
    key = lambda l: (l['budget'], str(l['fraction']), l['size'], l['kind'], l['hessian'], l['layout'])
    def both(folder): return ({key(l): l for l in load(folder + f)} for f in ('v1.jsonl', 'v1.jsonl.run'))
    (plans, runs), (plans0, runs0) = both(''), both('yesterday/')
    rows, ratio = [], {}
    for k in sorted(plans):
        p, r, p0, r0 = plans[k], runs.get(k), plans0.get(k), runs0.get(k)
        row = ['%g' % (k[0] / 1e9), k[1], '%s %s %s %s' % (k[2], k[3], {'gauss_newton': 'GN'}.get(k[4], k[4]), k[5]), '{:,}'.format(p['W'])]
        if p['error']: rows.append(row + ['no plan: ' + p['error'][:200]]); continue
        a = p['account']
        was = '-' if p0 is None else '%s, %s' % (p0['B'], 'given up' if p0['account']['hold_given_up'] else 'kept')
        row += ['{:,}'.format(p['B']) if p['B'] else 'all', 'given up' if a['hold_given_up'] else 'kept', was] + [G(a[n]) for n in ('batch', 'held', 'working', 'total')]
        if r:
            t = {int(b): v.get('median') for b, v in r['hvp_s'].items()}; B = p['B'] or 0
            t0 = {int(b): v.get('median') for b, v in r0['hvp_s'].items()} if r0 else {}
            rel = lambda b: '%.2f' % (t[b] / t[B]) if t.get(b) and t.get(B) else '-'
            q = r['real_peak'] / a['total']; ratio.setdefault(k[5], []).append(q)
            row += [G(r['real_peak']), '%.3f' % q, '%.3f' % (r0['real_peak'] / p0['account']['total']) if r0 else '-', 'YES' if r['real_peak'] > k[0] else 'no',
                    '%.1f' % (1e3 * t[B]) if t.get(B) else '-', '%.1f' % (1e3 * t0[p0['B'] or 0]) if t0.get(p0 and p0['B'] or 0) else '-', rel(B // 2), rel(2 * B)]
        else: row += ['run failed'] + [''] * 7
        rows.append(row + ['%.0f' % p['plan_s']])
    table(['budget GB', 'batch share', 'problem', 'samples', 'B', 'hold', 'yesterday: B, hold', 'batch', 'held', 'working', 'predicted', 'real peak', 'ratio', 'ratio yesterday',
           'over budget', 'Hp ms', 'Hp ms yesterday', 'at B/2', 'at 2B', 'plan_within s'], rows)
    for lay, q in ratio.items(): print('%s: %d cases, real peak over prediction %.3f to %.3f' % (lay, len(q), min(q), max(q)))
if what == 'm1':
    lines = load('m1.jsonl'); case = lambda l: (l['budget'], l['size'], l['kind'], l['hessian'], l['layout'], l['pairs'])
    find = lambda c, s: next((l for l in reversed(lines) if case(l) == c and l['step'] == s), None)
    rows = []
    for c in dict.fromkeys(map(case, lines)):
        s, w, m = (find(c, x) for x in ('search', 'within', 'measured'))
        if not s: continue
        A, Bb = s['within'], s['measured']
        diff = ', '.join('%s %s' % (k, Bb[k]) for k in Bb if Bb[k] != A[k] and k != 'hold') + (' longer hold' if len(Bb['hold']) > len(A['hold']) else '')
        rows.append(['%g' % (c[0] / 1e9), ' '.join(c[1:5]) + (' `pairs=True`' if c[5] else ''), '{:,}'.format(s['W']), '%.0f' % s['seconds'], s['compiles'], '%.0f' % s['compile_seconds'], A['B'], diff or 'the same'] +
                    (['%.1f' % (1e3 * w['median']), '%.1f' % (1e3 * m['median']), '%.2f' % (w['median'] / m['median']), G(w['peak']), G(m['peak'])] if w and m else ['-'] * 5))
    table(['budget GB', 'problem', 'samples', 'call s', 'compiles', 'compile s', "`plan_within`'s B", 'what the search changed', "Hp ms, `plan_within`'s", 'Hp ms, measured', 'gain', "peak GB, `plan_within`'s", 'peak GB, measured'], rows)
    for c in dict.fromkeys(map(case, lines)):
        s = find(c, 'search')
        if not s: continue
        print('**%s, %g GB%s** (start: B = %s, hold %s)\n' % (' '.join(c[1:5]), c[0] / 1e9, ', `pairs=True`' if c[5] else '', s['within']['B'], 'kept' if s['within']['hold'] else 'given up'))
        table(['setting', 'value', 'ms', 'memory GB', 'kept'], [[r['setting'], str(r['value'])[:110], '%.2f' % (1e3 * r['seconds']), G(r['memory']), 'yes' if r['kept'] else ''] for r in s['table']])
if what == 'm5':
    rows = []
    for l in sorted(load('m5.jsonl'), key=lambda l: (l['kind'], l['d'], -l['compiled'])):
        a, b, c = l['runs']
        rows.append([l['kind'], l['d'], '{:,}'.format(l['W']), bool(l['compiled']), a['compiles'], '%.1f' % a['compile_s'], '%.1f' % a['trace_s'], '%.1f' % a['wall'], '%.2f' % b['wall'], '%.2f' % c['wall'],
                     l['newton'], int(sum(r['cg_iters'] or 0 for r in l['rows'])), '%.4e' % l['rows'][-1]['objective'], G(l['peak'])])
    table(['kind', 'd', 'samples', '`compiled`', 'compiles', 'compile s', 'trace s', 'first run s', 'second run s', 'third run s', 'Newton', 'CG', 'last objective', 'peak GB'], rows)
if what == 'm6':
    rows = []
    for tag, f in (('yesterday', 'yesterday/v2.jsonl'), ('today', 'v2.jsonl')):
        by = {(l['kind'], l['devices']): l for l in load(f)}
        for (k, n), l in sorted(by.items()):
            w = l['fits'][1]
            rows.append([l['kind'], l['hessian'], '{:,}'.format(l['W']), l['B'], n, tag, '%.1f' % (1e3 * l['hvp_s']['median']), '%.1f' % (1e3 * l['build_gradient_s']['median']), '%.2f' % (w['wall'] / len(w['rows'])),
                         '%.2f' % w['wall'], '%.1f' % l['fits'][0]['wall'], [int(r['cg_iters'] or 0) for r in w['rows']], ', '.join(G(p) for p in l['peaks'])])
    table(['kind', 'Hessian', 'samples', 'B', 'GPUs', 'when', 'Hp ms', 'build+gradient ms', 's per warm Newton step', 'warm fit s', 'first fit s', 'CG', 'peak GB per GPU'], sorted(rows, key=lambda r: (r[0], r[4], r[5] != 'yesterday')))
    for tag, f in (('yesterday', 'yesterday/v2.jsonl'), ('today', 'v2.jsonl')):
        by = {(l['kind'], l['devices']): l for l in load(f)}
        for k in ('apply', 'jets'):
            if (k, 1) in by and (k, 4) in by:
                o, q = by[k, 1], by[k, 4]; f1, f4 = ([r['objective'] for r in l['fits'][1]['rows']] for l in (o, q))
                print('- %s, %s: Hp %.2f times faster on four GPUs, build+gradient %.2f, warm fit %.2f; objectives apart by at most %.1e, relative' % (tag, k, o['hvp_s']['median'] / q['hvp_s']['median'],
                      o['build_gradient_s']['median'] / q['build_gradient_s']['median'], o['fits'][1]['wall'] / q['fits'][1]['wall'], max(abs(x - y) / abs(x) for x, y in zip(f1, f4))))
