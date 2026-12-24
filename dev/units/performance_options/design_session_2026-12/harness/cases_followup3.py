"""F7: the knobs together, against today's defaults (2026-12-24). Writes cases/F7_plain.jsonl (default XLA flags)
and cases/F7_nomerge.jsonl (to be run with XLA's dot merger off)."""
import json, os, sys
from cases import BASE

def case(tag, **changes):
    c = dict(BASE, tag=tag, N=64, n_chunks=4); c.update(changes)
    if c['kind'] == 'entries':
        c['order'] = []
    return c

PROBLEMS = (dict(), dict(r=128), dict(r=128, n=8), dict(r=16, n=128, N=256), dict(r=8, n=8), dict(kind='probe'))
plain, nomerge = [], []
for p in PROBLEMS:
    for o in ([2], []):
        for op in ('gn', 'fg'):
            base = dict(order=o, op=op, **p)
            plain.append(case('F7a_chunk4096', chunk=4096, **base))
            plain.append(case('F7b_chunk16384', chunk=16384, **base))
            for rule in ('default', 'small', 'core_last'):
                nomerge.append(case('F7c_' + rule, chunk=16384, first_pair=rule, **base))
                nomerge.append(case('F7d_%s_vmap' % rule, chunk=16384, first_pair=rule, sites='vmap', **base))
            for rule in ('default', 'small'):
                nomerge.append(case('F7e_%s_vmap_f32' % rule, chunk=16384, first_pair=rule, sites='vmap', dtype='float32',
                                    matmul_precision='highest', **base))
outdir = sys.argv[1] if len(sys.argv) > 1 else 'cases'
os.makedirs(outdir, exist_ok=True)
for name, cases in (('F7_plain', plain), ('F7_nomerge', nomerge)):
    with open(os.path.join(outdir, name + '.jsonl'), 'w') as f:
        for c in cases:
            f.write(json.dumps(c, sort_keys=True) + '\n')
    print('%-12s %4d cases' % (name, len(cases)))
