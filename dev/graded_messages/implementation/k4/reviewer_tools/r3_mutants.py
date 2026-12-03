#!/usr/bin/env python3
"""K4, third reviewer: mutants of part A's new code, each with the test that must kill it, run by K3's
`r5_mutants.py` runner (it counts SUBFAILED: a subtest's failure kills; a clean target set first; the file restored
and its hash asserted). Written against the builder's steps A1 and A2 as they stood on 2026-12-03 (the class, its
helpers, the uniform methods); the frontend batch's and prepare_batch's mutants (marked REFIT) are written from the
design and fitted to the built text when it lands. `list` shows FOUND / NOT-FOUND before anything runs.

    python3 r3_mutants.py list TREE
    python3 r3_mutants.py run TREE SCRATCH [--only ID,ID] [-n N]

A mutant is KILLED when its targets fail; the report names the failing nodes, which must include the KILLER named
here (the test the note's §5.1 / §5.3 says kills it). A kill by an old test only is reported, and is a finding when
the new tests miss a mutant of the new code.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k3', 'reviewer_tools'))
import r5_mutants  # noqa: E402

UT, UM, FIT, OPT, BF = ('t3toolbox/uniform_tucker_tensor_train.py', 't3toolbox/uniform_manifold.py',
                        't3toolbox/fitting.py', 't3toolbox/optimizers.py', 't3toolbox/backend/fitting.py')
NEW = 'tests/test_packed_frontend.py'
T = [NEW]

# (id, file, old, new, targets, killer: the class of the new tests expected to kill it)
MUTANTS = [
    # the padding not zeroed on return (pack writes junk where the hand-packed oracle has zeros)
    ('A-PAD-JUNK', UT, '        return cls(array, tuple(int(np.shape(v)[-1]) for v in vectors))',
     '        sizes = tuple(int(np.shape(v)[-1]) for v in vectors)\n'
     '        return cls(np.where(_real_slots(sizes, np.shape(array)[-1], np.ndim(array)), array, 7.0), sizes)',
     T, 'TestPackedVectors'),
    # pack reads the widths from the packed array (N for every mode), the note's §5.3
    ('A-WIDTHS-FROM-ARRAY', UT, '        return cls(array, tuple(int(np.shape(v)[-1]) for v in vectors))',
     '        return cls(array, (int(np.shape(array)[-1]),) * len(vectors))', T, 'TestPackedVectors'),
    # pack ignores a given N
    ('A-PACK-IGNORES-N', UT, '            array = packing.pack_vectors(vectors, N, len(order))',
     '            array = packing.pack_vectors(vectors, None, len(order))', T, 'TestPackedVectors'),
    # unpack reads one width too many (the first padded slot joins each mode where there is one)
    ('A-UNPACK-ONE-MORE', UT, '        return packing.unpack_vectors(self.array, self.mode_sizes)',
     '        return packing.unpack_vectors(self.array, tuple(min(n + 1, self.N) for n in self.mode_sizes))',
     T, 'TestPackedVectors'),
    # validate's range check removed (§5.3)
    ('A-NO-RANGE', UT, '            if not 0 <= n <= N:', '            if False:', T, 'TestPackedVectors'),
    # allclose reads the padding
    ('A-ALLCLOSE-PADDING', UT,
     '        a = xnp.where(real, self.array[..., :width], xnp.zeros((), dtype=self.array.dtype))\n'
     '        b = xnp.where(real, other.array[..., :width], xnp.zeros((), dtype=other.array.dtype))',
     '        a = self.array[..., :width]\n        b = other.array[..., :width]', T, 'TestPackedVectors'),
    # the mode sizes dropped from the compilation key (aux carries only d; the sizes rebuilt as (N, ..., N))
    ('A-SIZES-NOT-IN-KEY', UT,
     '        lambda v: ((v.array,), v.mode_sizes),\n        lambda aux, children: PackedVectors(children[0], aux),',
     '        lambda v: ((v.array,), len(v.mode_sizes)),\n'
     '        lambda aux, children: PackedVectors(children[0], (int(children[0].shape[-1]),) * aux),',
     T, 'TestPackedVectors'),
    # the object's identity in the key: every new object a new compilation (§5.3)
    ('A-ID-IN-KEY', UT,
     '        lambda v: ((v.array,), v.mode_sizes),\n        lambda aux, children: PackedVectors(children[0], aux),',
     '        lambda v: ((v.array,), (id(v),) + v.mode_sizes),\n'
     '        lambda aux, children: PackedVectors(children[0], aux[1:]),', T, 'TestPackedVectors'),
    # the mode sizes a child, not aux (traced under jit: the static comparison fails) (§5.3)
    ('A-SIZES-A-CHILD', UT,
     '        lambda v: ((v.array,), v.mode_sizes),\n        lambda aux, children: PackedVectors(children[0], aux),',
     '        lambda v: ((v.array, v.mode_sizes), None),\n'
     '        lambda aux, children: PackedVectors(children[0], tuple(children[1])),', T, 'TestPackedVectors'),
    # U4 / U5 removed (§5.3)
    ('A-NO-U4', UT, '    if value.mode_sizes != tuple(shape):', '    if False:', T, 'TestEveryUniformMethod'),
    ('A-NO-U5', UT, '    if value.N != N:', '    if False:', T, 'TestEveryUniformMethod'),
    # a PackedVectors accepted without its check
    ('A-ACCEPT-UNCHECKED', UT, '        return _require_packed(value, name, who, noun, shape, N, order)\n    return value',
     '        return value.array\n    return value', T, 'TestEveryUniformMethod'),
    # a probe output wrapped with the wrong sizes (§5.3)
    ('A-PROBE-WRAP', UT,
     "        z = ut3_sampling.ut3_probe(self.data, ww, order=order)\n"
     "        return PackedVectors(z, self.shape) if packed else z",
     "        z = ut3_sampling.ut3_probe(self.data, ww, order=order)\n"
     "        return PackedVectors(z, (self.N,) * self.d) if packed else z", T, 'TestEveryUniformMethod'),
    ('A-TANGENT-PROBE-WRAP', UM, '        return ut3.PackedVectors(z, self.shape) if packed else z',
     '        return ut3.PackedVectors(z, (self.frame.N,) * len(self.shape)) if packed else z', T,
     'TestEveryUniformMethod'),
    # a uniform method passing the wrong member's array (ww as c, on the PackedVectors path only: same shapes at F = ())
    ('A-WRONG-MEMBER', UT,
     "        c = _accept_packed(c, 'c', 'UniformTuckerTensorTrain.probe_corewise_transpose', 'this tensor', self.shape,",
     "        c = ww if isinstance(c, PackedVectors) else _accept_packed(c, 'c', "
     "'UniformTuckerTensorTrain.probe_corewise_transpose', 'this tensor', self.shape,", T, 'TestEveryUniformMethod'),
    ('A-TANGENT-WRONG-MEMBER', UM,
     "        c = ut3._accept_packed(c, 'c', 'UT3Tangent.probe_transpose', 'the frame', frame.shape, frame.N)",
     "        c = ww if isinstance(c, ut3.PackedVectors) else ut3._accept_packed(c, 'c', 'UT3Tangent.probe_transpose', "
     "'the frame', frame.shape, frame.N)", T, 'TestEveryUniformMethod'),
    # ---- REFIT on the build (the frontend batch, prepare_batch): the old strings are placeholders until then
    ('B-DATA-METRIC-JUNK', FIT, 'REFIT: the where that selects data_metric\'s padding', 'drop it', T,
     'TestTheFrontendBatch'),
    ('B-DATA-METRIC-NO-SIZES', FIT, 'REFIT: data_metric\'s _require_packed of r', 'r.array', T, 'TestTheFrontendBatch'),
    ('B-NO-B5', FIT, 'REFIT: the construction\'s mode-size agreement', 'if False', T, 'TestTheFrontendBatch'),
    ('B-PACK-IGNORES-N', FIT, 'REFIT: pack_batch(self.data, N)', 'pack_batch(self.data, None)', T,
     'TestTheFrontendBatch'),
    ('B-TAKE-NO-SIZES', FIT, 'REFIT: take\'s rewrap with the batch\'s sizes', '(N,) * d', T, 'TestTheFrontendBatch'),
    ('B-CHECK-PACKED-SKIPPED', FIT, 'REFIT: check on a packed batch: the backend check on the unpacked members',
     'return', T, 'TestTheFrontendBatch'),
    ('B-UNPACK-INDEX', FIT, 'REFIT: unpack of the entries index', 'the array itself', T, 'TestTheFrontendBatch'),
    ('E-NO-E3', FIT, 'REFIT: prepare_batch\'s mode-size comparison', 'if False', T, 'TestTheFrontendBatch'),
    ('E-PACKED-UNCHECKED', FIT, 'REFIT: prepare_batch\'s whole check of a packed batch (F5)', 'skip', T,
     'TestTheFrontendBatch'),
    ('E-DRAW-NOT-PREPARED', OPT, 'REFIT: _frontend_draw\'s prepare_batch on the ragged layer', 'drawn', T,
     'TestTheFrontendBatch'),
    ('R-READER-WORDS', BF, 'REFIT: _read_kind_and_order\'s who in the words', "'LeastSquaresBatch'", T,
     'TestTheFrontendBatch'),
]

KILLER = {m[0]: m[5] for m in MUTANTS}
r5_mutants.MUTANTS[:] = [m[:5] for m in MUTANTS]

if __name__ == '__main__':
    if sys.argv[1] == 'list':
        r5_mutants.listing(sys.argv[2])
    else:
        only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
        n = int(sys.argv[sys.argv.index('-n') + 1]) if '-n' in sys.argv else 0
        r5_mutants.run(sys.argv[2], sys.argv[3], only, n)
        import json
        res = json.load(open(os.path.join(sys.argv[3], 'r5_mutants.json')))
        for mid, (state, nodes) in sorted(res.items()):
            named = any(KILLER[mid] in node for node in nodes)
            print('%-26s %-9s killer %-24s %s' % (mid, state, KILLER[mid], 'NAMED' if named else
                                                  ('not among the failing nodes' if state == 'KILLED' else '')))
