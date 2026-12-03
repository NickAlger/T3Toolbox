#!/usr/bin/env python3
"""K4, fourth reviewer: mutants of part A's library (`HEAD` b5be7453 + 59bb7b11), run on part A's tests and on part
T's tests over the IDENTICAL library, and the kill sets compared node by node. Part T must lose no kill on a path that
part R keeps. Run by K3's `r5_mutants.py` runner (it counts SUBFAILED; a clean run of each target set first; the file
restored and its hash asserted).

    python3 r4_mutants.py list TREE
    python3 r4_mutants.py run TREE_A TREE_T SCRATCH [--only ID,ID] [-n N] [--targets f1,f2 | --reach PA,PT]
    python3 r4_mutants.py compare SCRATCH

Each mutant has a PATH class, which says what a kill-set difference means:
  common    a path both forms reach (the engine, the backend twins, the uniform methods after the argument is read):
            a kill in A's tests missing in T's is a LOST kill, a finding unless explained;
  new       a path only the new form reaches (PackedVectors, the frontend batch's pack, prepare_batch's packed
            branch): T is expected to GAIN kills; a kill in A missing in T is still a finding;
  removed   a path part R deletes or refuses (the frontend's packing of a ragged batch, the mirror's way out): T is
            expected to LOSE kills there (those tests now use the new form); reported, each lost node read once.
The targets default to the files part T changed and the tests of the new code, without test_dispatch.py (jit: 19 min;
its converted nodes trace, see the plan) and test_oracle_sweep.py (5 min); --targets overrides.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k3', 'reviewer_tools'))
import r5_mutants  # noqa: E402

UT, UM, FIT = 't3toolbox/uniform_tucker_tensor_train.py', 't3toolbox/uniform_manifold.py', 't3toolbox/fitting.py'
SV, SAMP, PREP = ('t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/ut3_sampling.py',
                  't3toolbox/backend/data_preparation.py')
TARGETS = ['tests/test_uniform_probing.py', 'tests/test_frontend_sampling.py', 'tests/test_data_preparation.py',
           'tests/test_sampling_typed.py', 'tests/test_transposes_typed.py', 'tests/test_uniform_tucker_tensor_train.py',
           'tests/backend/test_uniform_fitting.py', 'tests/test_fitting.py', 'tests/test_optimizers_frontend.py',
           'tests/test_ragged_sequences.py', 'tests/test_sharing.py', 'tests/test_aligned_padded_frame_frontend.py',
           'tests/test_packed_frontend.py', 'tests/backend/test_uniform_curvature.py', 'tests/backend/test_padded_start.py']

# (id, path class, file, old, new)
MUTANTS = [
    # -- common: both forms reach these
    ('C-WRONG-MEMBER-UTT', 'common', UT,
     "        c = _accept_packed(c, 'c', 'UniformTuckerTensorTrain.probe_corewise_transpose', 'this tensor', self.shape,\n"
     "                           self.N)\n",
     "        c = _accept_packed(c, 'c', 'UniformTuckerTensorTrain.probe_corewise_transpose', 'this tensor', self.shape,\n"
     "                           self.N)\n        c = ww\n"),
    ('C-WRONG-MEMBER-UTV', 'common', UM,
     "        c = ut3._accept_packed(c, 'c', 'UT3Tangent.probe_transpose', 'the frame', frame.shape, frame.N)\n",
     "        c = ut3._accept_packed(c, 'c', 'UT3Tangent.probe_transpose', 'the frame', frame.shape, frame.N)\n"
     "        c = ww\n"),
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
    ('C-PROBE-OUT', 'common', SAMP,
     "    (z,) = sampling_variables.sampling_variables('probe', x, ww, ('z',), order=order)\n",
     "    (z,) = sampling_variables.sampling_variables('probe', x, ww, ('z',), order=order)\n    z = z * (1 + 1e-7)\n"),
    ('C-UNSCALE', 'common', PREP,
     "    scales_dN = ut3_operations.pack_if_ragged(scales, N)\n",
     "    scales_dN = ut3_operations.pack_if_ragged(scales, N)\n    scales_dN = scales_dN[::-1]\n"),
    # -- new: only the new form reaches these
    ('N-ACCEPT-NO-SIZES', 'new', UT,
     "    if isinstance(value, PackedVectors):\n        return _require_packed(value, name, who, noun, shape, N, order)\n",
     "    if isinstance(value, PackedVectors):\n        return value.array\n"),
    ('N-PACK-PAD-JUNK', 'new', UT,
     '        return cls(array, tuple(int(np.shape(v)[-1]) for v in vectors))',
     '        sizes = tuple(int(np.shape(v)[-1]) for v in vectors)\n'
     '        return cls(np.where(_real_slots(sizes, np.shape(array)[-1], np.ndim(array)), array, 7.0), sizes)'),
    ('N-UNPACK-WIDE', 'new', UT,
     '        return packing.unpack_vectors(self.array, self.mode_sizes)',
     '        return packing.unpack_vectors(self.array, tuple(min(n + 1, self.N) for n in self.mode_sizes))'),
    ('N-BATCH-PACK-IGNORES-N', 'new', FIT,
     '            b = ufit.pack_batch(self.data, N)\n',
     '            b = ufit.pack_batch(self.data, max(int(np.shape(a)[-1]) for member in ragged for a in member)\n'
     '                                if ragged else N)\n'),
    ('N-PREPARE-NO-CHECK', 'new', FIT,
     '            if check:\n                batch.check(tuple(x.shape), stack_shape=tuple(x.stack_shape))\n'
     '            return batch.data\n',
     '            return batch.data\n'),
    ('N-PROBE-OUT-SIZES', 'new', UT,
     '        z = ut3_sampling.ut3_probe(self.data, ww, order=order)\n        return PackedVectors(z, self.shape) if packed else z',
     '        z = ut3_sampling.ut3_probe(self.data, ww, order=order)\n'
     '        return PackedVectors(z, tuple(self.N for _ in self.shape)) if packed else z'),
    # -- removed by part R (or K5): expected losses
    ('R-PREPARE-PACK-N', 'removed', FIT,
     '        return ufit.pack_batch(batch, x.N)\n',
     '        return ufit.pack_batch(batch, None)\n'),
    ('R-MIRROR-UNPACK', 'removed', SAMP,
     '    return ut3_operations.unpack_vectors(z, x[2]) if ragged_in else z\n',
     '    return ut3_operations.unpack_vectors(z, tuple(max(n - 1, 0) for n in x[2])) if ragged_in else z\n'),
]


# which witness form records (r4_witness.py) reach each mutant's site: its targets are the union, over the two runs, of
# the nodes with such a record (test_dispatch / test_oracle_sweep dropped unless --keep-slow): the K3 practice of
# running a mutant on the nodes that reach it.
def _method(*names):
    return lambda f: f[0] == 'method' and f[1] in names


def _engine(kinds=('probe', 'apply', 'entries'), sample=None):
    return lambda f: (f[0] == 'engine' and f[1] == 'uniform' and f[2] in kinds
                      and (sample is None or f[3] in sample))


REACH = {
    'C-WRONG-MEMBER-UTT': _method('UniformTuckerTensorTrain.probe_corewise_transpose'),
    'C-WRONG-MEMBER-UTV': _method('UT3Tangent.probe_transpose'),
    'C-ENGINE-N-CHECK': _engine(('probe', 'apply')),
    'C-ENGINE-W-REVERSED': _engine(('probe', 'apply')),
    'C-ENGINE-W-UNMASKED': _engine(('probe', 'apply')),
    'C-PROBE-OUT': _method('UniformTuckerTensorTrain.probe'),
    'C-UNSCALE': _method('UniformTuckerTensorTrain.unscale_coordinates'),
    'N-ACCEPT-NO-SIZES': lambda f: f[0] == 'method' and 'PV' in (f[2], f[3]),
    'N-PACK-PAD-JUNK': lambda f: f[0] == 'method' and 'PV' in (f[2], f[3]),
    'N-UNPACK-WIDE': lambda f: f[0] == 'method' and 'PV' in (f[2], f[3]),
    'N-BATCH-PACK-IGNORES-N': lambda f: f[0] == 'prepare' and f[1] == 'uniform',
    'N-PREPARE-NO-CHECK': lambda f: f[0] == 'prepare' and f[1] == 'uniform',
    'N-PROBE-OUT-SIZES': _method('UniformTuckerTensorTrain.probe'),
    'R-PREPARE-PACK-N': lambda f: f[0] == 'prepare' and f[1] == 'uniform',
    'R-MIRROR-UNPACK': _engine(('probe',)),
}


def reach(prefixes, mid, keep_slow=False):
    import r4_witness
    nodes = set()
    for prefix in prefixes:
        for n, r in r4_witness._load(prefix).items():
            if any(REACH[mid](f) for f in r['forms']):
                nodes.add(n)
    if not keep_slow:
        nodes = {n for n in nodes if not n.startswith(('tests/test_dispatch.py', 'tests/test_oracle_sweep.py'))}
    return sorted(nodes)


def _as_r5(targets):
    return [(m[0], m[2], m[3], m[4], targets) for m in MUTANTS]


def main():
    cmd = sys.argv[1]
    if cmd == 'list':
        r5_mutants.MUTANTS[:] = _as_r5(TARGETS)
        r5_mutants.listing(sys.argv[2])
    elif cmd == 'run':
        tree_a, tree_t, scratch = sys.argv[2:5]
        only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
        n = int(sys.argv[sys.argv.index('-n') + 1]) if '-n' in sys.argv else 0
        targets = sys.argv[sys.argv.index('--targets') + 1].split(',') if '--targets' in sys.argv else TARGETS
        r5_mutants.MUTANTS[:] = _as_r5(targets)
        if '--reach' in sys.argv:                  # --reach WITNESS_PREFIX_A,WITNESS_PREFIX_T: per-mutant node lists
            prefixes = sys.argv[sys.argv.index('--reach') + 1].split(',')
            r5_mutants.MUTANTS[:] = [(m[0], m[2], m[3], m[4], reach(prefixes, m[0], '--keep-slow' in sys.argv))
                                     for m in MUTANTS if not only or m[0] in only]
            for m in r5_mutants.MUTANTS:
                print('%-24s %d nodes' % (m[0], len(m[4])), flush=True)
        for tag, tree in (('A', tree_a), ('T', tree_t)):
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
                flag = '  <-- LOST on a path part R keeps'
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
