#!/usr/bin/env python3
"""K5, second reviewer: mutants of the uniform BACKEND on the library part T leaves unchanged (K4's, `HEAD`), run on
the base's tests and on part T's tests over the IDENTICAL library, and the kill sets compared node by node (K4's
r4_mutants.py method, on the chokepoints K5's conversions go through). Runner: K3's `r5_mutants.py` (counts
SUBFAILED; a clean run of each target set first; the file restored and its hash asserted).

    python3 r2_mutants.py list TREE
    python3 r2_mutants.py run TREE_BASE TREE_T SCRATCH --reach PA,PT [--only ID,ID] [-n N] [--keep-slow]
    python3 r2_mutants.py compare SCRATCH

R2M_KEEP=<prefix,...> (env): only the nodes under these file or node-id prefixes (a test_dispatch / test_oracle_sweep
node only when named by a node-id prefix). PA, PT: the r2_witness prefixes of the base's run and part T's (its records give the nodes that reach each site).
Path classes, as in r4_mutants.py:
  common    a path both call forms reach (the engine on a packed sample, the twins, the packer and the unpacker,
            the unscale function): a kill in the base's tests missing in T's is a LOST kill, a finding unless explained;
  removed   a path K5 deletes (the engine's packing of a ragged sample, the twins' mirror, pack_batch's re-pack):
            T is expected to lose kills there (those tests now pack themselves); each lost node read once.
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', '..', 'k4', 'reviewer_tools'))   # r4_witness (k4 has an r5_mutants too:
sys.path.insert(0, os.path.join(_HERE, '..', '..', 'k3', 'reviewer_tools'))   # K3's runner must come first)
import r5_mutants  # noqa: E402

SV, U3S, UTV = ('t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/ut3_sampling.py',
                't3toolbox/backend/utv_sampling.py')
PK, PREP, UF = 't3toolbox/backend/packing.py', 't3toolbox/backend/data_preparation.py', \
    't3toolbox/backend/uniform_fitting.py'

# (id, path class, file, old, new)
MUTANTS = [
    ('C-TWIN-SOS', 'common', U3S,
     "    held = sampling_variables.HeldVariables(Jp=c)\n"
     "    (blocks,) = sampling_variables.sampling_variables('apply', x, ww, ('JtJp',), order=order, held=held,\n"
     "                                                       sum_over_samples=sum_over_samples)\n",
     "    held = sampling_variables.HeldVariables(Jp=c)\n"
     "    (blocks,) = sampling_variables.sampling_variables('apply', x, ww, ('JtJp',), order=order, held=held,\n"
     "                                                       sum_over_samples=True)\n"),
    ('C-TWIN-C-SCALED', 'common', U3S,
     "    held = sampling_variables.HeldVariables(Jp=ut3_operations.pack_if_ragged(c, x[0].shape[-1]))\n"
     "    (blocks,) = sampling_variables.sampling_variables('probe',",
     "    held = sampling_variables.HeldVariables(Jp=1.0000001 * ut3_operations.pack_if_ragged(c, x[0].shape[-1]))\n"
     "    (blocks,) = sampling_variables.sampling_variables('probe',"),
    ('C-ENGINE-N-CHECK', 'common', SV,
     "            if np.shape(sample)[0] != d or np.shape(sample)[-1] != N:\n",
     "            if np.shape(sample)[0] != d:\n"),
    ('C-ENGINE-W-REVERSED', 'common', SV,
     "            sample = ut3_operations.pack_if_ragged(sample, N, len_P=len(order))\n",
     "            sample = ut3_operations.pack_if_ragged(sample, N, len_P=len(order))\n"
     "            sample = sample[..., ::-1, :] if np.ndim(sample) >= 3 else sample\n"),
    ('C-ENGINE-W-UNMASKED', 'common', SV,
     "            if name in _UNIFORM_MASKS:\n                values[name] = _masked(values[name], _UNIFORM_MASKS[name], masks)\n",
     "            if name in _UNIFORM_MASKS and name != 'w':\n"
     "                values[name] = _masked(values[name], _UNIFORM_MASKS[name], masks)\n"),
    ('C-ENGINE-EXIT-UNMASKED', 'common', SV,
     "        out = tuple(value if (name == 'w' and w_given) else _mask_variable(name, value, setting)\n",
     "        out = tuple(value if (name == 'w' and w_given) or name in ('JtJp', 'Kp') "
     "else _mask_variable(name, value, setting)\n"),
    ('C-UTV-NOT-REMASKED', 'common', UTV,
     "    V_tilde, H_tilde = ufv_masking.ufv_apply_variations_masks((V_tilde, H_tilde, frame_data[4], masks))\n",
     "    pass\n"),
    ('C-PACK-PAD-NONZERO', 'common', PK,
     "                      + ((0, 0),) * len(lead) + ((0, N - int(v.shape[-1])),))\n",
     "                      + ((0, 0),) * len(lead) + ((0, N - int(v.shape[-1])),), constant_values=0.5)\n"),
    ('C-UNPACK-WIDE', 'common', PK,
     "    return tuple(packed[i, ..., :n] for i, n in enumerate(sizes))\n",
     "    return tuple(packed[i, ..., :min(n + 1, N)] for i, n in enumerate(sizes))\n"),
    ('C-UNSCALE', 'common', PREP,
     "    scales_dN = ut3_operations.pack_if_ragged(scales, N)\n",
     "    scales_dN = ut3_operations.pack_if_ragged(scales, N)\n    scales_dN = scales_dN[::-1]\n"),
    ('C-PACK-BATCH-N', 'common', UF,
     "        N = (max(sizes['the sample']) if 'the sample' in sizes else int(np.shape(batch.sample)[-1]))\n",
     "        N = (max(sizes['the sample']) + 1 if 'the sample' in sizes else int(np.shape(batch.sample)[-1]) + 1)\n"),
    # -- removed by K5: expected losses (the tests that relied on the library's packing now pack themselves)
    ('R-ENGINE-PACK-LEN_P', 'removed', SV,
     "            sample = ut3_operations.pack_if_ragged(sample, N, len_P=len(order))\n",
     "            sample = ut3_operations.pack_if_ragged(sample, N, len_P=0) if isinstance(sample, (tuple, list)) "
     "and len(order) else ut3_operations.pack_if_ragged(sample, N, len_P=len(order))\n"),
    ('R-MIRROR-UNPACK', 'removed', U3S,
     '    return ut3_operations.unpack_vectors(z, x[2]) if ragged_in else z\n',
     '    return ut3_operations.unpack_vectors(z, tuple(max(n - 1, 0) for n in x[2])) if ragged_in else z\n'),
    ('R-ENGINE-Y-PACK', 'removed', SV,
     "        y = None if y is None else ut3_operations.pack_if_ragged(y, N)\n",
     "        y = None if y is None else (ut3_operations.pack_if_ragged(y, N) * 1.0000001 if isinstance(y, (tuple, list)) "
     "else y)\n"),
]

_SAMPLING_TWINS = ('ut3_', 'utv_')


def _values_reach(r, prefix):
    return any(v.split(' ', 1)[0].startswith(prefix) for v in r['values'].get('twin-in', []))


REACH = {
    'C-TWIN-SOS': lambda r: _values_reach(r, 'ut3_apply_corewise_transpose'),
    'C-TWIN-C-SCALED': lambda r: _values_reach(r, 'ut3_probe_corewise_transpose'),
    'C-ENGINE-N-CHECK': lambda r: any(f[0] == 'engine' and f[1] == 'uniform' and f[2] != 'entries' for f in r['forms']),
    'C-ENGINE-W-REVERSED': lambda r: any(f[0] == 'engine' and f[1] == 'uniform' and f[2] != 'entries'
                                         for f in r['forms']),
    'C-ENGINE-W-UNMASKED': lambda r: any(f[0] == 'engine' and f[1] == 'uniform' and f[2] != 'entries'
                                         for f in r['forms']),
    'C-ENGINE-EXIT-UNMASKED': lambda r: any(f[0] == 'engine' and f[1] == 'uniform' for f in r['forms']),
    'C-UTV-NOT-REMASKED': lambda r: _values_reach(r, 'utv_') or any(f[0] == 'method' and 'transpose' in f[1]
                                                                    for f in r['forms']),
    'C-PACK-PAD-NONZERO': lambda r: any(f[0] == 'engine' and f[1] == 'uniform' for f in r['forms'])
    or 'unpack-out' in r['values'],
    'C-UNPACK-WIDE': lambda r: 'unpack-out' in r['values'],
    'C-UNSCALE': lambda r: 'unscale-in' in r['values'],
    'C-PACK-BATCH-N': lambda r: 'pack_batch-out' in r['values'],
    'R-ENGINE-PACK-LEN_P': lambda r: any(f[0] == 'engine' and f[1] == 'uniform' and f[2] != 'entries'
                                         for f in r['forms']),
    'R-MIRROR-UNPACK': lambda r: _values_reach(r, 'ut3_probe'),
    'R-ENGINE-Y-PACK': lambda r: any(f[0] == 'engine' and f[1] == 'uniform' and f[2] == 'probe' for f in r['forms']),
}


def reach(prefixes, mid, keep_slow=False):
    import r4_witness
    nodes = set()
    for prefix in prefixes:
        for n, r in r4_witness._load(prefix).items():
            if REACH[mid](r):
                nodes.add(n.split('[')[0])
    keep = [k for k in os.environ.get('R2M_KEEP', '').split(',') if k]     # file or node-id prefixes (the files
    if keep:                                                                # part T can change: its own and the
        nodes = {n for n in nodes if any(n.startswith(k) for k in keep)}    # harnesses' users)
    if not keep_slow:
        nodes = {n for n in nodes if not n.startswith(('tests/test_dispatch.py', 'tests/test_oracle_sweep.py'))
                 or any('::' in k and n.startswith(k) for k in keep)}      # a slow node only when named
    return sorted(nodes)


def _as_r5(targets):
    return [(m[0], m[2], m[3], m[4], targets) for m in MUTANTS]


def main():
    cmd = sys.argv[1]
    if cmd == 'list':
        r5_mutants.MUTANTS[:] = _as_r5([])
        r5_mutants.listing(sys.argv[2])
    elif cmd == 'run':
        tree_a, tree_t, scratch = sys.argv[2:5]
        only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
        n = int(sys.argv[sys.argv.index('-n') + 1]) if '-n' in sys.argv else 0
        prefixes = sys.argv[sys.argv.index('--reach') + 1].split(',')
        import r4_witness
        chosen = [(m[0], m[2], m[3], m[4], reach(prefixes, m[0], '--keep-slow' in sys.argv))
                  for m in MUTANTS if not only or m[0] in only]
        for m in chosen:
            print('%-24s %d nodes' % (m[0], len(m[4])), flush=True)
        for tag, tree, prefix in (('A', tree_a, prefixes[0]), ('T', tree_t, prefixes[-1])):
            present = set(r4_witness._load(prefix))       # a node of one side only (new in T) is not run on the other
            r5_mutants.MUTANTS[:] = [m[:4] + ([n for n in m[4] if n in present],) for m in chosen]
            out = os.path.join(scratch, tag)
            os.makedirs(out, exist_ok=True)
            print('== tests of', tag, tree, flush=True)
            r5_mutants.run(tree, out, only, n)
    elif cmd == 'compare':
        scratch = sys.argv[2]
        a = json.load(open(os.path.join(scratch, 'A', 'r5_mutants.json')))
        t = json.load(open(os.path.join(scratch, 'T', 'r5_mutants.json')))
        cls = {m[0]: m[1] for m in MUTANTS}
        bad = 0
        for mid in sorted(set(a) | set(t), key=lambda k: [m[0] for m in MUTANTS].index(k) if k in cls else 99):
            sa, ka = a.get(mid, ('-', []))
            st, kt = t.get(mid, ('-', []))
            lost, gained = sorted(set(ka) - set(kt)), sorted(set(kt) - set(ka))
            flag = ''
            if lost and cls.get(mid) != 'removed':
                flag = '  <-- LOST on a path K5 keeps'
                bad += 1
            print('%-24s %-8s A %-9s %3d   T %-9s %3d   lost %d gained %d%s'
                  % (mid, cls.get(mid, '?'), sa, len(ka), st, len(kt), len(lost), len(gained), flag))
            for n_ in lost:
                print('      LOST  ', n_)
            for n_ in gained:
                print('      GAINED', n_)
        print('RESULT:', 'PASS' if not bad else 'REVIEW (%d mutants lost a kill on a kept path)' % bad)
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
