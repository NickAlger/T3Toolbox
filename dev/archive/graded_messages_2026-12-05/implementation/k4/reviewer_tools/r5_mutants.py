#!/usr/bin/env python3
"""K4, fifth reviewer: mutants of part R's library, each with the test class that must kill it, run by K3's
`r5_mutants.py` runner (it counts SUBFAILED; a clean target set first; the file restored and its hash asserted).
Mine, beside the builder's `k4/mutants_R.py` (17, narrow targets): written from the note's §5.3, part T's review §8.7
and my plan's list, before reading the builder's tests.

  DROP-*      a refusal dropped AT ONE SITE (generated, one per site, from the built tree): the uniform method goes
              back to taking the form part R refuses (a PackedVectors' array, or the old form as it was given):
              U at the 12 ww, the 3 probe c, scales; I at the 6 index sites; U7 at the 6 c with no edge.
  ORDER-*     two checks swapped where the table's rows differ by the order.
  OLD-*       the translation: not unpacking an old packed sample, unpacking it at the wrong widths, the validation
              batch and an old draw's batch packed at N=None (a padded start, part T's review minor 3).
  LM-*        the LocalModel's residual / jacobian / batch.
  E4-MAX      prepare_batch comparing the batch's N with max(shape), not the point's N (a padded-width fit).
  MISC        the adam warning's old words; I2 dropped (a PackedVectors index read as "anything else").

    python3 r5_mutants.py list TREE
    python3 r5_mutants.py run TREE SCRATCH [--only ID,ID] [-n N]
A KILLED row names the failing nodes; `killer` is the class expected among them (NAMED), else the row is read.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k3', 'reviewer_tools'))
import r5_mutants  # noqa: E402

UT, UM, FIT, OPT = ('t3toolbox/uniform_tucker_tensor_train.py', 't3toolbox/uniform_manifold.py',
                    't3toolbox/fitting.py', 't3toolbox/optimizers.py')
NEW = 'tests/test_packed_frontend.py'
SITE_TARGETS = [NEW, 'tests/test_frontend_sampling.py', 'tests/test_ragged_sequences.py',
                'tests/test_data_preparation.py', 'tests/backend/test_uniform_fitting.py']
FIT_TARGETS = [NEW, 'tests/test_optimizers_frontend.py', 'tests/test_fitting.py']


def _sites(tree):
    out = []
    for rel in (UT, UM):
        text = open(os.path.join(tree, rel)).read()
        for m in re.finditer(r"(\w+) = (ut3\.)?_require_packed\((\w+), '(\w+)', ('[\w.]+'|who),", text):
            var, pre, arg, name, who = m.groups()
            pv = (pre or '') + 'PackedVectors'
            new = "%s = (%s.array if isinstance(%s, %s) else %s); _ = (%s, '%s', %s," % (var, arg, arg, pv, arg, arg,
                                                                                         name, who)
            out.append(('DROP-U %s %s' % (who.strip("'"), name), rel, m.group(0), new, SITE_TARGETS, 'TestTheRefusals'))
        for m in re.finditer(r"index = (ut3\.)?_require_index_array\(index, '([\w.]+)'\)", text):
            out.append(('DROP-I %s' % m.group(2), rel, m.group(0),
                        'index = (np.asarray(index) if isinstance(index, (tuple, list)) else index)', SITE_TARGETS,
                        'TestTheRefusals'))
        for m in re.finditer(r"c = (ut3\.)?_require_no_edge\(c, 'c', '([\w.]+)'\)", text):
            out.append(('DROP-U7 %s' % m.group(2), rel, m.group(0),
                        'c = (c.array if isinstance(c, %sPackedVectors) else c)' % (m.group(1) or ''), SITE_TARGETS,
                        'TestTheRefusals'))
    return out


_U4 = ("    if value.mode_sizes != tuple(shape):\n"
       "        raise ValueError('%s: %s has the mode sizes %s, where %s has the shape %s; data of other widths are not data '\n"
       "                         'of %s' % (who, name, value.mode_sizes, noun, tuple(shape), noun))\n")
_U5 = ("    if value.N != N:\n"
       "        raise ValueError('%s: %s is packed to N = %d, where %s is padded to N = %d; repack it with '\n"
       "                         'PackedVectors.pack(%s.unpack(), N=%d)' % (who, name, value.N, noun, N, name, N))\n")

FIXED = [
    # U4 and U5 swapped: a PackedVectors of other sizes AND another N is told U5 (repack) where U4 (not this data)
    ('ORDER-U4-U5', UT, _U4 + _U5, _U5 + _U4, SITE_TARGETS, 'TestTheRefusals'),
    # newton_cg's validation batch: the kind before the type (R-D6 undone at the second site)
    ('ORDER-VAL-KIND-FIRST', OPT,
     "        handed = _fitting.prepare_batch(val_batch, x0, 'newton_cg', 'the validation batch')     # the type first\n"
     "        _same_kind_and_order(batch, val_batch, 'newton_cg: the validation batch')               # then the kind\n",
     "        _same_kind_and_order(batch, val_batch, 'newton_cg: the validation batch')               # then the kind\n"
     "        handed = _fitting.prepare_batch(val_batch, x0, 'newton_cg', 'the validation batch')     # the type first\n",
     FIT_TARGETS, 'TestWhereABatchEnters'),
    # the old form on a ragged start: a PackedVectors told T3 (the uniform start's words) before T2
    ('ORDER-T2-T3', OPT,
     '        if N is None:\n            raise TypeError',
     '        if N is None and common.is_ndarray(a):\n            raise TypeError',
     [NEW, 'tests/test_optimizers_frontend.py'], 'TestARaggedMethodGivenAPackedVectors'),
    # the translation does not unpack an old packed sample (passes the array on: B1 at the batch)
    ('OLD-NO-UNPACK', OPT,
     '        return list(ut3_operations.unpack_vectors(a, shape))',
     '        return a', [NEW, 'tests/test_optimizers_frontend.py'], 'TestTheReleasedFormOnAUniformStart'),
    # ... unpacks it with every mode at the full width N (a silent widening: the zero padding read as data)
    ('OLD-UNPACK-AT-N', OPT,
     '        return list(ut3_operations.unpack_vectors(a, shape))',
     '        return list(ut3_operations.unpack_vectors(a, (N,) * len(shape)))',
     [NEW, 'tests/test_optimizers_frontend.py'], 'TestTheReleasedFormOnAUniformStart'),
    # the validation batch packed at its own widths, not x0.N (a start padded wider: N = 8)
    ('OLD-VAL-N-NONE', OPT,
     '            val_batch = val_batch.pack(N=N)', '            val_batch = val_batch.pack()',
     [NEW, 'tests/test_optimizers_frontend.py'], 'TestTheReleasedFormOnAUniformStart'),
    # an old draw's batch packed at its own widths, not x0.N
    ('OLD-DRAW-N-NONE', OPT,
     '        return b if N is None else b.pack(N=N)', '        return b if N is None else b.pack()',
     [NEW, 'tests/test_optimizers_frontend.py'], 'TestTheReleasedFormOnAUniformStart'),
    # the jacobian not wrapped (a bare array where a PackedVectors is due)
    ('LM-JAC-BARE', FIT,
     '        return self._per_mode(self.backend.jacobian(self._coordinates(p)))',
     '        return self.backend.jacobian(self._coordinates(p))',
     FIT_TARGETS + ['tests/test_oracle_sweep.py'], 'TestTheLocalModel'),
    # residual and jacobian wrapped with N for every mode (the wrong mode sizes)
    ('LM-WRAP-N', FIT,
     '        return ut3.PackedVectors(value, tuple(self.frame.shape))',
     '        return ut3.PackedVectors(value, (int(np.shape(value)[-1]),) * len(self.frame.shape))',
     FIT_TARGETS, 'TestTheLocalModel'),
    # the model's batch rebuilt ragged-sized (no mode sizes) on the uniform layer
    ('LM-BATCH-NO-SIZES', FIT,
     "        return LeastSquaresBatch._from_data(b, tuple(self.frame.shape) if _is_uniform_frame(self.frame) else None)",
     "        return LeastSquaresBatch._from_data(b, None)",
     FIT_TARGETS, 'TestTheLocalModel'),
    # E4 against the largest mode size, not the point's padded N
    ('E4-MAX', FIT,
     '    if sizes is not None and sizes[1] != x.N:', '    if sizes is not None and sizes[1] != max(x.shape):',
     FIT_TARGETS, 'TestWhereABatchEnters'),
    # the adam warning's 2026.5.0 words back
    ('ADAM-OLD-WORDS', OPT,
     'adam on a manifold geometry is ill-advised and unsupported. ',
     'adam on a MANIFOLD geometry. ', ['tests/test_optimizers_frontend.py'], 'TestReview20260822Frontend'),
    # I2 dropped: a PackedVectors index told what any non-array is told (no "an index has no edge")
    ('I2-DROPPED', UT,
     '    if isinstance(index, PackedVectors):\n        given =',
     '    if False:\n        given =', SITE_TARGETS, 'TestTheRefusals'),
]


def build(tree):
    ms = _sites(tree) + FIXED
    r5_mutants.MUTANTS[:] = [m[:5] for m in ms]
    return {m[0]: m[5] for m in ms}


if __name__ == '__main__':
    KILLER = build(sys.argv[2])
    if sys.argv[1] == 'list':
        r5_mutants.listing(sys.argv[2])
        print('%d mutants' % len(KILLER))
    else:
        only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
        n = int(sys.argv[sys.argv.index('-n') + 1]) if '-n' in sys.argv else 0
        r5_mutants.run(sys.argv[2], sys.argv[3], only, n)
        import json
        res = json.load(open(os.path.join(sys.argv[3], 'r5_mutants.json')))
        for mid, (state, nodes) in sorted(res.items()):
            named = any(KILLER[mid] in node for node in nodes)
            print('%-58s %-9s killer %-36s %s' % (mid, state, KILLER[mid], 'NAMED' if named else
                                                  ('not among the failing nodes' if state == 'KILLED' else '')))
