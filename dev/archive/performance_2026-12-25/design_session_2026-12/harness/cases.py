"""The battery: which cases are measured, and which question each group answers. Writes one case list per group.

  python cases.py OUTDIR            writes OUTDIR/<group>.jsonl and prints the counts

The design is a base case with one dimension varied at a time, plus corners where the best choice should flip.
Nothing here is a claim about what is fast: the groups are questions.

  E1  chunk     time and scratch per sample against the chunk size            (one level of chunking)
  E1w whole     the same chunk with no scan around it                         (what the scan itself costs)
  E1b two       two levels: sweeps on a chunk, block readouts on sub-chunks   (do per-operation chunk sizes pay?)
  E2  order     the first pair and the carried jet, on whole operations       (which rule, judged by its worst case)
  E3  jets      products of jets by loop or by scan                           (time, compile time, program size)
  E4  sites     per-site maps one site at a time or all at once
  E5  layout    ragged against uniform                                        (compile time and run time)
  E6  memory    XLA's scratch figure against the real peak                    (run with preallocation off)
  E7  precision float32 against float64 as d and the jet order grow           (error, and time)
  E8  shard     one, two and four devices
  E9  hold      a Gauss-Newton product with the plain sweeps held, or recomputed
  E10 pad       padded widths above the true ranks                            (the cost curve of a padded ladder)
  S   steps     one contraction under each first pair                         (steps.py; several backends)
"""
import itertools, json, os, sys

BASE = dict(kind='apply', layout='uniform', d=8, N=256, n=16, r=32, order=[2], dtype='float64', seed=0,
            chunk=4096, n_chunks=4, n_shards=1, op='gn', driver='scan',
            first_pair='default', carrier='default', form='default', sites='scan', backend='jax')


ARGUMENT_BYTES = 4e9        # the sample and the data of one case, per device: the total sample count follows from it
MAX_SAMPLES = 131072


def bytes_per_sample(c):
    item = 8 if c['dtype'] == 'float64' else 4
    if c['kind'] == 'entries':
        return 8 * c['d'] + item
    slots = 1
    for o in c['order']:
        slots *= 2                                      # the input is a line: two slots on each jet axis
    full = 1
    for o in c['order']:
        full *= o + 1
    data = c['d'] * c['N'] * full if c['kind'] == 'probe' else full
    return item * (c['d'] * c['N'] * slots + data)


def case(tag, **changes):
    '''One case. Unless n_chunks is given, the samples per device are the same for every chunk size of a problem
    (so the chunk ladder runs one problem), as many as fit the argument budget; None if one chunk does not fit.'''
    c = dict(BASE, tag=tag)
    fixed_chunks = 'n_chunks' in changes
    c.update(changes)
    if c['kind'] == 'entries':
        c['order'] = []
    if not fixed_chunks:
        total = 256
        while total * 2 <= MAX_SAMPLES and total * 2 * bytes_per_sample(c) <= ARGUMENT_BYTES:
            total *= 2
        if c['chunk'] > total or (c['chunk'] == total and c['driver'] != 'whole'):
            return None                                 # a scan needs at least two chunks
        c['n_chunks'] = total // c['chunk']
    return c


def star(kinds=('apply', 'probe', 'entries')):
    """The base case of each kind and its one-dimension variations: a list of dicts of problem fields."""
    out = []
    for kind in kinds:
        vary = [dict()]
        vary += [dict(r=r) for r in (8, 128)]
        vary += [dict(n=n) for n in (8, 64)]
        vary += [dict(r=128, n=8), dict(r=16, n=128, N=512)]                 # corners: TT-heavy, Tucker-heavy
        if kind == 'apply':
            vary += [dict(d=d) for d in (4, 16, 32)]
            vary += [dict(N=N) for N in (64, 2048)]
            vary += [dict(order=o) for o in ([], [1], [4], [1, 1])]
        elif kind == 'probe':
            vary += [dict(d=4), dict(N=64), dict(N=2048), dict(order=[]), dict(order=[4])]
        else:
            vary += [dict(d=4), dict(d=16)]
        out += [dict(kind=kind, **v) for v in vary]
    return out


CHUNKS = (256, 1024, 4096, 16384, 65536, 262144)
REGIMES = (dict(), dict(r=128), dict(r=16, n=128, N=512), dict(r=128, n=8))    # base, TT-large, Tucker-heavy, TT-heavy
G = {}

# E1: one level of chunking. Per-sample time and scratch against the chunk size, for two operations.
G['E1_chunk'] = [case('E1', chunk=B, op=op, **p) for p in star() for op in ('fg', 'gn') for B in CHUNKS]
G['E1_chunk_exact'] = [case('E1x', chunk=B, op='exact', **p) for p in (dict(), dict(r=128), dict(kind='probe'))
                       for B in CHUNKS[:5]]
# E1w: the same batch with no scan around it.
G['E1w_whole'] = [case('E1w', chunk=B, n_chunks=1, driver='whole', op=op, **p)
                  for p in REGIMES + (dict(kind='probe'), dict(kind='entries')) for op in ('fg', 'gn')
                  for B in (1024, 16384)]
# E1b: two levels. Outer chunk B, the block readouts on B / inner.
G['E1b_two'] = [case('E1b', chunk=B, driver='scan2', inner=inner, op=op, **p)
                for p in REGIMES + (dict(kind='probe'),) for op in ('grad', 'gn')
                for B in (16384, 65536) for inner in (4, 16)]
G['E1b_two_reference'] = [case('E1b_ref', chunk=B, op=op, **p)                 # one level at the sizes E1b uses
                          for p in REGIMES + (dict(kind='probe'),) for op in ('grad', 'gn')
                          for B in (1024, 4096, 16384, 65536)]

# E2: the first pair and the carried jet, on whole operations.
PAIR_RULES = ('default', 'flops', 'small', 'flops_then_small', 'core_last', 'core_with_largest', 'core_with_smallest')
G['E2_order'] = [case('E2', first_pair=rule, op=op, order=o, chunk=B, **p)
                 for p in REGIMES for o in ([], [2]) for op in ('fg', 'gn') for B in (4096,) for rule in PAIR_RULES]
G['E2_order_probe'] = [case('E2', kind='probe', first_pair=rule, op=op, order=o)
                       for o in ([], [2]) for op in ('fg', 'gn') for rule in PAIR_RULES]
G['E2_carrier'] = [case('E2c', carrier=c, first_pair=rule, op=op, order=o, **p)
                   for p in REGIMES[:2] for o in ([2], [4]) for op in ('gn', 'exact')
                   for c in ('first', 'most_axes') for rule in ('default', 'flops')]

# E3: products of jets by loop or by scan.
G['E3_jets'] = [case('E3', form=form, order=o, op=op, count_equations=True, **p)
                for p in REGIMES[:2] for o in ([1], [2], [4], [8], [1, 1], [2, 2]) for op in ('fg', 'gn')
                for form in ('loop', 'scan')]

# E4: per-site maps one at a time or all at once.
G['E4_sites'] = [case('E4', sites=s, d=d, op=op, chunk=B, **p)
                 for p in (dict(r=8, n=8), dict()) for d in (4, 8, 16, 32) for op in ('fg', 'gn')
                 for B in (1024, 16384) for s in ('scan', 'vmap')]

# E5: ragged against uniform (compile time, program size, run time).
G['E5_layout'] = [case('E5', layout=layout, d=d, order=o, op=op, count_equations=True)
                  for d in (4, 8, 16) for o in ([], [2]) for op in ('fg', 'gn') for layout in ('uniform', 'ragged')]

# E6: XLA's scratch against the real peak. Run this list with preallocation off, one case per process.
G['E6_memory'] = [case('E6', chunk=B, op=op, **p)
                  for p in REGIMES[:2] + (dict(kind='probe'),) for op in ('fg', 'gn', 'build') for B in (1024, 4096, 16384)]

# E7: float32 against float64, as d and the jet order grow.
G['E7_precision'] = [case('E7', dtype='float32', compare_float64=True, d=d, order=o, op=op, matmul_precision=mp)
                     for d in (4, 8, 16, 32) for o in ([], [2], [4], [8]) for op in ('fg', 'gn')
                     for mp in (None, 'highest')]
G['E7_precision_probe'] = [case('E7', kind='probe', dtype='float32', compare_float64=True, d=d, order=o, op=op)
                           for d in (4, 16) for o in ([], [4]) for op in ('fg', 'gn')]
G['E7_float32_time'] = [case('E7t', dtype='float32', chunk=B, op=op, matmul_precision=mp, **p)
                        for p in REGIMES + (dict(kind='probe'), dict(kind='entries')) for op in ('fg', 'gn')
                        for B in (4096, 65536) for mp in (None, 'highest')]     # None: the A100's default, TF32

# E8: sharding. Weak scaling (the same chunks per device) and strong scaling (the same total).
G['E8_shard'] = ([case('E8weak', driver='shard', n_shards=S, n_chunks=4, chunk=16384, op=op, **p)
                  for p in REGIMES[:2] for op in ('fg', 'gn', 'build') for S in (1, 2, 4)]
                 + [case('E8strong', driver='shard', n_shards=S, n_chunks=16 // S, chunk=16384, op=op, **p)
                    for p in REGIMES[:2] for op in ('fg', 'gn') for S in (1, 2, 4)])

# E9: held or recomputed.
G['E9_hold'] = [case('E9', op=op, chunk=B, **p) for p in REGIMES[:2] + (dict(kind='probe'), dict(kind='entries'))
                for B in (4096, 16384) for op in ('gn', 'gn_nohold')]

# E10: padded widths above the true ranks.
G['E10_pad'] = [case('E10', r=r, n=r // 2, r_pad=int(r * f), n_pad=int(r // 2 * f), op=op)
                for r in (16, 32, 64) for f in (1.0, 1.25, 1.5, 2.0) for op in ('fg', 'gn')]


# S: the step-level experiment (steps.py). W is set so that one call is about `work` multiplications.
def step_cases(backend, dtype, work):
    out = []
    for cls in ('sweep', 'trunk', 'readout'):
        for r, n in itertools.product((8, 32, 128), (8, 32, 128)):
            for o in ([], [2], [4]):
                for K in ((None,) if cls == 'sweep' else (None, 8)):
                    slots = (o[0] + 1) if o else 1
                    W = int(min(max(work / (r * r * n * slots * (K or 1)), 256), 1 << 20))
                    for pair in ('pair01', 'pair02', 'pair12'):
                        out.append(dict(tag='S', cls=cls, W=W, a=r, n=n, b=r, order=o, K=K, dtype=dtype,
                                        backend=backend, first_pair=pair, carrier='default', form='default'))
                    if o and K:                                        # the carried jet, where the jets tie
                        for pair in ('pair01', 'pair02', 'pair12'):
                            out.append(dict(tag='Sc', cls=cls, W=W, a=r, n=n, b=r, order=o, K=K, dtype=dtype,
                                            backend=backend, first_pair=pair, carrier='most_axes', form='default'))
                    if o:                                              # loop or scan, at the cheapest pair by flops
                        for form in ('loop', 'scan'):
                            out.append(dict(tag='Sf', cls=cls, W=W, a=r, n=n, b=r, order=o, K=K, dtype=dtype,
                                            backend=backend, first_pair='flops', carrier='default', form=form))
    return out


G['S_steps_jax_float64'] = step_cases('jax', 'float64', 4e9)
G['S_steps_jax_float32'] = step_cases('jax', 'float32', 4e9)
G['S_steps_numpy'] = step_cases('numpy', 'float64', 4e8)

if __name__ == '__main__':
    outdir = sys.argv[1] if len(sys.argv) > 1 else 'cases'
    os.makedirs(outdir, exist_ok=True)
    total = 0
    for name, cases in G.items():
        seen, unique = set(), []
        for c in cases:
            if c is None:
                continue
            key = json.dumps(c, sort_keys=True)
            if key not in seen:
                seen.add(key); unique.append(c)
        with open(os.path.join(outdir, name + '.jsonl'), 'w') as f:
            for c in unique:
                f.write(json.dumps(c, sort_keys=True) + '\n')
        total += len(unique)
        print('%-24s %5d cases' % (name, len(unique)))
    print('%-24s %5d cases' % ('total', total))
