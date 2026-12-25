"""Print the history rows of runs side by side:  python show_rows.py runs.jsonl TAG [LEVEL]"""
import json, sys
tag = sys.argv[2]; level = int(sys.argv[3]) if len(sys.argv) > 3 else None
for path in sys.argv[1].split(','):
    for l in open(path):
        r = json.loads(l)
        if r['tag'] != tag or (level is not None and r['level'] != level) or 'rows' not in r:
            continue
        print('%s level %d  train %.3e val %.3e' % (r['layout'], r['level'], r['train'], r['val']))
        print('   it  objective            gnorm        eta      cg conv trunc  ls  alpha     slope        pHp          rho      step_rel')
        for i, w in enumerate(r['rows']):
            g = lambda k, fmt: ('%' + fmt) % w[k] if w[k] is not None else '-'
            print('  %3d  %s  %s  %s  %3s  %3s  %3s  %3s  %s  %s  %s  %s  %s' % (
                i, g('objective', '.12e'), g('gnorm', '.4e'), g('forcing_eta', '.2e'), g('cg_iters', '.0f'), g('cg_converged', '.0f'),
                g('cg_truncated', '.0f'), g('ls_steps', '.0f'), g('alpha', '.2e'), g('slope', '.4e'), g('pHp', '.4e'), g('rho', '.3f'), g('step_rel', '.2e')))
