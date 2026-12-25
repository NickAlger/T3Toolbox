"""Second follow-ups (2026-12-24). Writes cases/F3*, F5*, F6*.

  F3 jets_probe   loop or scan where full jets are multiplied: the probe kind
  F5 layout       ragged, uniform, uniform with sites at once: larger d, a larger chunk, the exact product
  F6 sites_large  sites at once at a large TT rank
"""
import json, os, sys
from cases import BASE

def case(tag, **changes):
    c = dict(BASE, tag=tag, N=64, n_chunks=4); c.update(changes)
    return c

G = {}
G['F3_jets_probe'] = [case('F3', kind='probe', order=o, form=form, op=op, r=r, chunk=B, count_equations=True)
                      for r, B in ((32, 4096), (32, 16384), (128, 4096)) for o in ([1], [2], [4], [8])
                      for op in ('fg', 'gn') for form in ('loop', 'scan')]
LAYOUTS = (dict(layout='ragged'), dict(layout='uniform'), dict(layout='uniform', sites='vmap'))
G['F5_layout'] = ([case('F5', d=d, order=o, op=op, chunk=16384, count_equations=True, **lay)
                   for d in (8, 16, 32) for o in ([], [2]) for op in ('fg', 'gn', 'exact') for lay in LAYOUTS]
                  + [case('F5', r=128, d=8, order=o, op=op, chunk=4096, count_equations=True, **lay)
                     for o in ([], [2]) for op in ('fg', 'gn', 'exact') for lay in LAYOUTS])
G['F6_sites_large'] = [case('F6', r=128, sites=s, op=op, chunk=B) for B in (4096, 16384) for op in ('fg', 'gn')
                       for s in ('scan', 'vmap')]

if __name__ == '__main__':
    outdir = sys.argv[1] if len(sys.argv) > 1 else 'cases'
    os.makedirs(outdir, exist_ok=True)
    for name, cases in G.items():
        with open(os.path.join(outdir, name + '.jsonl'), 'w') as f:
            for c in cases:
                f.write(json.dumps(c, sort_keys=True) + '\n')
        print('%-20s %4d cases' % (name, len(cases)))
