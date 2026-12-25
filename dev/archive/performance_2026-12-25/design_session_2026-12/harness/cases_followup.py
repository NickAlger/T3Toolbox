"""Follow-up cases after the first pass (2026-12-24). Writes cases/F*.jsonl.

  F1 chunk_large   where throughput levels off: chunks up to 524288, four chunks each, mode size 64 so that the
                   sample stays small (the sweeps do not depend on the mode size)
  F1n n_chunks     the same chunk with 2, 4, 8, 16 chunks: is the drop in time and scratch at 16384 the chunk or the count?
  F2 order_large   the order rules again at a chunk of 16384
"""
import json, os, sys
from cases import BASE

def case(tag, **changes):
    c = dict(BASE, tag=tag, N=64); c.update(changes)
    return c

G = {}
PROBLEMS = (dict(r=8, n=8), dict(), dict(r=128), dict(r=128, n=8), dict(r=16, n=128, N=256))
def cap(p):                                     # the largest chunk worth trying: held variables and scratch within a card
    return 131072 if p.get('r', 32) >= 128 else (262144 if p.get('n', 16) >= 64 else 524288)
G['F1_chunk_large'] = [case('F1', chunk=B, n_chunks=4, op=op, order=o, count_equations=True, **p)
                       for p in PROBLEMS for o in ([], [2]) for op in ('fg', 'gn')
                       for B in (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288) if B <= cap(p)]
G['F1n_n_chunks'] = [case('F1n', chunk=B, n_chunks=A, op='gn', count_equations=True)
                     for B, counts in ((4096, (2, 4, 16, 64)), (16384, (2, 4, 8, 16)), (65536, (2, 4))) for A in counts]
G['F2_order_large'] = [case('F2', chunk=16384, n_chunks=4, op='gn', order=o, first_pair=rule, **p)
                       for p in PROBLEMS for o in ([], [2])
                       for rule in ('default', 'small', 'core_last', 'core_with_largest', 'pair01', 'pair02', 'pair12')]

if __name__ == '__main__':
    outdir = sys.argv[1] if len(sys.argv) > 1 else 'cases'
    os.makedirs(outdir, exist_ok=True)
    for name, cases in G.items():
        with open(os.path.join(outdir, name + '.jsonl'), 'w') as f:
            for c in cases:
                f.write(json.dumps(c, sort_keys=True) + '\n')
        print('%-20s %4d cases' % (name, len(cases)))
