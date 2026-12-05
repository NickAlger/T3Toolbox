#!/usr/bin/env python3
"""K3 part T: the tests converted to the tuple form of the entries index, on the unchanged library.

**DRAFT (the first builder, 2026-12-01 night): not yet a part T.** The CALL pairs of test_frontend_sampling are read
and right; the MADE block is GENERATED from every np.stack([... integers ...]) line and is NOT pruned: on the old
library it breaks tests whose index is also read as an array (.shape, .reshape, .astype, [:, i], np.asarray(...)[:, i],
the dense oracle's index.shape), handed to the batch's take, or shared with the uniform layer. See the K3 part T
section of K_IMPLEMENTER_CARRYOVER.md for the method and the first findings.

    python3 convert_tests.py REPO [--check]       # apply every pair to REPO/tests (each must occur exactly once)
                                                  # --check: only verify each pair's `old` occurs once (or `new`, if
                                                  #   already applied); change nothing

Every conversion is a pasted (old, new) pair, tagged:
  MADE   the index made as a tuple where it is made (all its users take the ragged form)
  CALL   tuple(...) at a ragged call (the fixture is shared with the uniform layer, which keeps the array: K4 and K5
         then need not convert it again)
  IDIOM  an array operation on the index rewritten member by member, or done on the array before tuple(...)
  STRING inside a subprocess script (the ast audit cannot see it; listed by hand)
EXPECT pairs (an expectation changes) are part A's, not here. Unchanged lines stay byte for byte; no re-flow; subTest
labels unchanged. The pairs are applied file by file in the order listed; a pair whose `old` does not occur exactly
once stops the script before anything of that file is written.
"""
import os
import sys

PAIRS = [
    # ---------------------------------------------------------------- tests/test_frontend_sampling.py
    ('tests/test_frontend_sampling.py', 'CALL',
     """                    s, kw = sample_of(kind, self.rng, order), okw(kind, order)
                    z = getattr(x, kind)(s, **kw)""",
     """                    s, kw = tuple(sample_of(kind, self.rng, order)), okw(kind, order)
                    z = getattr(x, kind)(s, **kw)"""),
    ('tests/test_frontend_sampling.py', 'CALL',
     """                    s, kw = sample_of(kind, self.rng, order), okw(kind, order)
                    Jp = getattr(v, kind)(s, **kw)""",
     """                    s, kw = tuple(sample_of(kind, self.rng, order)), okw(kind, order)
                    Jp = getattr(v, kind)(s, **kw)"""),
    ('tests/test_frontend_sampling.py', 'CALL',
     """                            ref = getattr(x, kind + name)(s, *([y.data] if args else []), **kw)""",
     """                            ref = getattr(x, kind + name)(tuple(s), *([y.data] if args else []), **kw)"""),
    ('tests/test_frontend_sampling.py', 'CALL',
     "            (self.x.entries(as_list), self.x.entries(idx)),",
     "            (self.x.entries(as_list), self.x.entries(tuple(idx))),"),
    ('tests/test_frontend_sampling.py', 'CALL',
     "            (self.v.entries(as_list), self.v.entries(idx)),",
     "            (self.v.entries(as_list), self.v.entries(tuple(idx))),"),
    ('tests/test_frontend_sampling.py', 'CALL',
     "self.x.entries_corewise_transpose(idx, c=c)),",
     "self.x.entries_corewise_transpose(tuple(idx), c=c)),"),
    ('tests/test_frontend_sampling.py', 'CALL',
     "self.x.entries_corewise_tangent(idx, self.y.data)),",
     "self.x.entries_corewise_tangent(tuple(idx), self.y.data)),"),
    ('tests/test_frontend_sampling.py', 'CALL',
     "             t3.TuckerTensorTrain.entries_ambient_transpose(idx, self.x.shape, c=c)),",
     "             t3.TuckerTensorTrain.entries_ambient_transpose(tuple(idx), self.x.shape, c=c)),"),
    ('tests/test_frontend_sampling.py', 'CALL',
     "             t3m.T3Tangent.entries_transpose(self.frame, idx, c=c).variations.data),",
     "             t3m.T3Tangent.entries_transpose(self.frame, tuple(idx), c=c).variations.data),"),
    ('tests/test_frontend_sampling.py', 'CALL',
     "             self.x.entries_corewise_hessian(idx, c, self.y.data)),",
     "             self.x.entries_corewise_hessian(tuple(idx), c, self.y.data)),"),
    # ---------------------------------------------------------------- MADE: the index made as a tuple (generated from
    #   the np.stack([... integers ...]) lines, then pruned by the runs; each kept pair read)
    ('tests/backend/test_curvature.py', 'MADE',  # tests/backend/test_curvature.py:649
     '        sample = np.stack([rng.integers(0, N, size=W) for N in shape]) if W else np.stack(',
     '        sample = tuple(rng.integers(0, N, size=W) for N in shape) if W else np.stack('),
    ('tests/backend/test_curvature.py', 'MADE',  # tests/backend/test_curvature.py:833
     '        first = np.stack([np.asarray(rng.integers(0, N, size=W)) for N in shape])    # (d,)+W',
     '        first = tuple(np.asarray(rng.integers(0, N, size=W)) for N in shape)    # (d,)+W'),
    ('tests/backend/test_curvature.py', 'MADE',  # tests/backend/test_curvature.py:1432
     "    x, other = _unit_point(struct, C), _unit_point(struct)                 # the data shared by C (size-1 C axes)\n    shape = struct[0]\n    if kind == 'entries':\n        sample = np.stack([rng.integers(0, N, size=W) for N in shape])",
     "    x, other = _unit_point(struct, C), _unit_point(struct)                 # the data shared by C (size-1 C axes)\n    shape = struct[0]\n    if kind == 'entries':\n        sample = tuple(rng.integers(0, N, size=W) for N in shape)"),
    ('tests/backend/test_optimizer_display.py', 'MADE',  # tests/backend/test_optimizer_display.py:316
     '        index = np.stack([rng.integers(0, N, W) for N in SH])',
     '        index = tuple(rng.integers(0, N, W) for N in SH)'),
    ('tests/backend/test_optimizers.py', 'MADE',  # tests/backend/test_optimizers.py:325
     '        index = np.stack([rng.integers(0, N, size=(NP, NX)) for N in SHAPE], axis=0)',
     '        index = tuple(rng.integers(0, N, size=(NP, NX)) for N in SHAPE)'),
    ('tests/backend/test_optimizers.py', 'MADE',  # tests/backend/test_optimizers.py:1482
     '        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)\n        ww = unit_vecs(20, SHAPE, self.rng)\n        index = np.stack([self.rng.integers(0, N, 20) for N in SHAPE])',
     '        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)\n        ww = unit_vecs(20, SHAPE, self.rng)\n        index = tuple(self.rng.integers(0, N, 20) for N in SHAPE)'),
    ('tests/backend/test_optimizers.py', 'MADE',  # tests/backend/test_optimizers.py:1539
     '        dirty = (tk + 1e3 * (1.0 - ones[0]), tt + 1e3 * (1.0 - ones[1]))\n        ww = unit_vecs(20, SHAPE, self.rng)\n        index = np.stack([self.rng.integers(0, N, 20) for N in SHAPE])',
     '        dirty = (tk + 1e3 * (1.0 - ones[0]), tt + 1e3 * (1.0 - ones[1]))\n        ww = unit_vecs(20, SHAPE, self.rng)\n        index = tuple(self.rng.integers(0, N, 20) for N in SHAPE)'),
    ('tests/backend/test_uniform_curvature.py', 'MADE',  # tests/backend/test_uniform_curvature.py:509
     "    s = (np.stack([rng.integers(0, N, size=W) for N in shape]) if kind == 'entries'",
     "    s = (tuple(rng.integers(0, N, size=W) for N in shape) if kind == 'entries'"),
    ('tests/backend/test_uniform_curvature.py', 'MADE',  # tests/backend/test_uniform_curvature.py:742
     "        first = (np.stack([rng.integers(0, N_, size=W) for N_ in shape]) if base == 'entries'",
     "        first = (tuple(rng.integers(0, N_, size=W) for N_ in shape) if base == 'entries'"),
    ('tests/backend/test_uniform_curvature.py', 'MADE',  # tests/backend/test_uniform_curvature.py:750
     "        sample = (np.stack([rng.integers(0, N_, size=W) for N_ in shape]) if kind == 'entries'",
     "        sample = (tuple(rng.integers(0, N_, size=W) for N_ in shape) if kind == 'entries'"),
    ('tests/backend/test_uniform_fitting.py', 'MADE',  # tests/backend/test_uniform_fitting.py:184
     '        idx = np.stack([np.random.randint(0, n, size=self.W) for n in SH], axis=0)',
     '        idx = tuple(np.random.randint(0, n, size=self.W) for n in SH)'),
    ('tests/backend/test_uniform_fitting.py', 'MADE',  # tests/backend/test_uniform_fitting.py:365
     '        index = np.stack([rng.integers(0, n, W) for n in shape])',
     '        index = tuple(rng.integers(0, n, W) for n in shape)'),
    ('tests/oracle_sweeps/o1_common.py', 'MADE',  # tests/oracle_sweeps/o1_common.py:130
     '    return np.stack([rng.randint(0, N, size=W) for N in shape], axis=0)',
     '    return tuple(rng.randint(0, N, size=W) for N in shape)'),
    ('tests/oracle_sweeps/sweep_models.py', 'MADE',  # tests/oracle_sweeps/sweep_models.py:67
     '    index = np.stack([rng.integers(0, N, size=W) for N in shape])',
     '    index = tuple(rng.integers(0, N, size=W) for N in shape)'),
    ('tests/test_block_sums.py', 'MADE',  # tests/test_block_sums.py:77
     '        return np.stack([rng.integers(0, N, size=W) for N in SHAPE])',
     '        return tuple(rng.integers(0, N, size=W) for N in SHAPE)'),
    ('tests/test_data_preparation.py', 'MADE',  # tests/test_data_preparation.py:75
     '        return np.stack([rng.integers(0, N, size=W) for N in SHAPE])',
     '        return tuple(rng.integers(0, N, size=W) for N in SHAPE)'),
    ('tests/test_data_preparation.py', 'MADE',  # tests/test_data_preparation.py:101
     "                    sample = (np.stack([rng.integers(0, N, size=W) for N in SHAPE]) if kind == 'entries'",
     "                    sample = (tuple(rng.integers(0, N, size=W) for N in SHAPE) if kind == 'entries'"),
    ('tests/test_dense_oracle.py', 'MADE',  # tests/test_dense_oracle.py:46
     '    index = np.stack([rng.integers(0, n, size=W) for n in SHAPE])',
     '    index = tuple(rng.integers(0, n, size=W) for n in SHAPE)'),
    ('tests/test_dispatch.py', 'MADE',  # tests/test_dispatch.py:1228
     '        shape, W, C = (4, 3, 5), (2, 2), (2,)\n        index = np.stack([rng.integers(0, n, size=W) for n in shape])',
     '        shape, W, C = (4, 3, 5), (2, 2), (2,)\n        index = tuple(rng.integers(0, n, size=W) for n in shape)'),
    ('tests/test_dispatch.py', 'MADE',  # tests/test_dispatch.py:1298
     '        index = np.stack([rng.integers(-n, n, size=W) for n in shape])',
     '        index = tuple(rng.integers(-n, n, size=W) for n in shape)'),
    ('tests/test_dispatch.py', 'MADE',  # tests/test_dispatch.py:3896
     '        ca = rng.standard_normal((F, W))                                       # an apply c, F + W\n        index = np.stack([rng.integers(0, n, size=W) for n in shape])',
     '        ca = rng.standard_normal((F, W))                                       # an apply c, F + W\n        index = tuple(rng.integers(0, n, size=W) for n in shape)'),
    ('tests/test_engine_data_space.py', 'MADE',  # tests/test_engine_data_space.py:87
     '        return np.stack([rng.integers(0, n, size=W) for n in SHAPE])',
     '        return tuple(rng.integers(0, n, size=W) for n in SHAPE)'),
    ('tests/test_fitting.py', 'MADE',  # tests/test_fitting.py:136
     '        sample = np.stack([np.random.randint(0, N, size=m) for N in SHAPE])   # (d,)+W',
     '        sample = tuple(np.random.randint(0, N, size=m) for N in SHAPE)   # (d,)+W'),
    ('tests/test_fitting.py', 'MADE',  # tests/test_fitting.py:391
     '        other = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)).to_dense()\n        ww = [rng.standard_normal((NW, N)) for N in shape]\n        pp = [rng.standard_normal((NW, N)) for N in shape]\n        index = np.stack([rng.integers(0, N, size=NW) for N in shape], axis=0)',
     '        other = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)).to_dense()\n        ww = [rng.standard_normal((NW, N)) for N in shape]\n        pp = [rng.standard_normal((NW, N)) for N in shape]\n        index = tuple(rng.integers(0, N, size=NW) for N in shape)'),
    ('tests/test_fitting.py', 'MADE',  # tests/test_fitting.py:431
     '        index = np.stack([rng.integers(0, N, size=NW) for N in SHAPE], axis=0)',
     '        index = tuple(rng.integers(0, N, size=NW) for N in SHAPE)'),
    ('tests/test_fitting.py', 'MADE',  # tests/test_fitting.py:551
     '        x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)))\n        ww = [rng.standard_normal((NW, N)) for N in shape]\n        pp = [rng.standard_normal((NW, N)) for N in shape]\n        index = np.stack([rng.integers(0, N, size=NW) for N in shape], axis=0)',
     '        x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)))\n        ww = [rng.standard_normal((NW, N)) for N in shape]\n        pp = [rng.standard_normal((NW, N)) for N in shape]\n        index = tuple(rng.integers(0, N, size=NW) for N in shape)'),
    ('tests/test_fitting.py', 'MADE',  # tests/test_fitting.py:1166
     '        idx = np.stack([rng.integers(0, N, size=6) for N in x.shape])',
     '        idx = tuple(rng.integers(0, N, size=6) for N in x.shape)'),
    ('tests/test_jax_absent.py', 'MADE',  # tests/test_jax_absent.py:125
     'index = np.stack([rng.integers(0, n, size=5) for n in N])',
     'index = tuple(rng.integers(0, n, size=5) for n in N)'),
    ('tests/test_jax_absent.py', 'MADE',  # tests/test_jax_absent.py:171
     'index = np.stack([rng.integers(0, n, size=W) for n in shape])',
     'index = tuple(rng.integers(0, n, size=W) for n in shape)'),
    ('tests/test_jets.py', 'MADE',  # tests/test_jets.py:577
     '        self.index = np.stack([rng.integers(0, N, size=self.W) for N in SHAPE])',
     '        self.index = tuple(rng.integers(0, N, size=self.W) for N in SHAPE)'),
    ('tests/test_jets.py', 'MADE',  # tests/test_jets.py:584
     '            return np.stack([rng.integers(0, N, size=W) for N in SHAPE]) if W else np.array([1, 2, 3])',
     '            return tuple(rng.integers(0, N, size=W) for N in SHAPE) if W else np.array([1, 2, 3])'),
    ('tests/test_least_squares_oracle.py', 'MADE',  # tests/test_least_squares_oracle.py:77
     '        return np.stack([rng.integers(0, N, size=n) for N in SHAPE])',
     '        return tuple(rng.integers(0, N, size=n) for N in SHAPE)'),
    ('tests/test_manifold.py', 'MADE',  # tests/test_manifold.py:933
     '        index = np.stack([np.random.randint(0, N, size=W) for N in shapes], axis=0)',
     '        index = tuple(np.random.randint(0, N, size=W) for N in shapes)'),
    ('tests/test_optimizers_frontend.py', 'MADE',  # tests/test_optimizers_frontend.py:889
     '        sample = np.stack([rng.integers(0, N, size=3 * W) for N in shape])',
     '        sample = tuple(rng.integers(0, N, size=3 * W) for N in shape)'),
    ('tests/test_optimizers_frontend.py', 'MADE',  # tests/test_optimizers_frontend.py:950
     '        first = np.stack([rng.integers(0, N, size=W) for N in shape])',
     '        first = tuple(rng.integers(0, N, size=W) for N in shape)'),
    ('tests/test_optimizers_frontend.py', 'MADE',  # tests/test_optimizers_frontend.py:1354
     '    index = np.stack([rng.integers(0, N, _TR_W) for N in _TR_SHAPE])',
     '    index = tuple(rng.integers(0, N, _TR_W) for N in _TR_SHAPE)'),
    ('tests/test_oracle_data_space.py', 'MADE',  # tests/test_oracle_data_space.py:83
     '        return np.stack([rng.integers(0, N, size=W) for N in SHAPE])',
     '        return tuple(rng.integers(0, N, size=W) for N in SHAPE)'),
    ('tests/test_packing.py', 'MADE',  # tests/test_packing.py:379
     '        self.index = np.stack([rng.integers(0, N, size=(7,)) for N in SHAPE])',
     '        self.index = tuple(rng.integers(0, N, size=(7,)) for N in SHAPE)'),
    ('tests/test_packing.py', 'MADE',  # tests/test_packing.py:651
     '                    sample = np.stack([rng.integers(0, N, size=RULE_W) for N in SHAPE])',
     '                    sample = tuple(rng.integers(0, N, size=RULE_W) for N in SHAPE)'),
    ('tests/test_sampling_definitions.py', 'MADE',  # tests/test_sampling_definitions.py:252
     '        self.index = np.stack([rng.integers(0, n, size=self.W) for n in shape])',
     '        self.index = tuple(rng.integers(0, n, size=self.W) for n in shape)'),
    ('tests/test_sampling_definitions.py', 'MADE',  # tests/test_sampling_definitions.py:1907
     '        self.index = np.stack([rng.integers(0, n, size=(2, 2)) for n in self.shape])',
     '        self.index = tuple(rng.integers(0, n, size=(2, 2)) for n in self.shape)'),
    ('tests/test_sampling_definitions.py', 'MADE',  # tests/test_sampling_definitions.py:2212
     '        index = np.stack([self.rng.integers(-n, n, size=(2, 3)) for n in self.shape])',
     '        index = tuple(self.rng.integers(-n, n, size=(2, 3)) for n in self.shape)'),
    ('tests/test_sampling_functions.py', 'MADE',  # tests/test_sampling_functions.py:94
     '    """The kind\'s sample: ww (input jets of the given jet shape) or an index grid."""\n    if kind == \'entries\':\n        return np.stack([rng.integers(0, N, size=W) for N in shape])',
     '    """The kind\'s sample: ww (input jets of the given jet shape) or an index grid."""\n    if kind == \'entries\':\n        return tuple(rng.integers(0, N, size=W) for N in shape)'),
    ('tests/test_sampling_functions.py', 'MADE',  # tests/test_sampling_functions.py:490
     '    """The kind\'s sample with input jets of mixed sizes per mode (a constant, a line, a full jet)."""\n    if kind == \'entries\':\n        return np.stack([rng.integers(0, N, size=W) for N in shape])',
     '    """The kind\'s sample with input jets of mixed sizes per mode (a constant, a line, a full jet)."""\n    if kind == \'entries\':\n        return tuple(rng.integers(0, N, size=W) for N in shape)'),
    ('tests/test_sampling_stacks.py', 'MADE',  # tests/test_sampling_stacks.py:82
     '            self.sample = np.stack([rng.integers(0, 2, size=W) for _ in range(d)])      # repeated indices',
     '            self.sample = tuple(rng.integers(0, 2, size=W) for _ in range(d))      # repeated indices'),
    ('tests/test_sampling_typed.py', 'MADE',  # tests/test_sampling_typed.py:122
     '            return np.stack([self.rng.integers(0, n, size=W) for n in SHAPE])',
     '            return tuple(self.rng.integers(0, n, size=W) for n in SHAPE)'),
    ('tests/test_sampling_typed.py', 'MADE',  # tests/test_sampling_typed.py:323
     '            return np.stack([self.rng.integers(0, n, size=(6,)) for n in SHAPE])',
     '            return tuple(self.rng.integers(0, n, size=(6,)) for n in SHAPE)'),
    ('tests/test_transposes_typed.py', 'MADE',  # tests/test_transposes_typed.py:109
     '            return np.stack([self.rng.integers(0, n, size=W) for n in SHAPE])',
     '            return tuple(self.rng.integers(0, n, size=W) for n in SHAPE)'),
    ('tests/test_transposes_typed.py', 'MADE',  # tests/test_transposes_typed.py:239
     '                sample = np.stack([rng.integers(0, n, size=Wn) for n in SHAPE])',
     '                sample = tuple(rng.integers(0, n, size=Wn) for n in SHAPE)'),
    ('tests/test_tucker_tensor_train.py', 'MADE',  # tests/test_tucker_tensor_train.py:3026
     '        W = (2,)\n        ww = [np.random.randn(*(W + (N,))) for N in shapes]\n        pp = [np.random.randn(*(W + (N,))) for N in shapes]\n        index = np.stack([np.random.randint(0, N, size=W) for N in shapes], axis=0)',
     '        W = (2,)\n        ww = [np.random.randn(*(W + (N,))) for N in shapes]\n        pp = [np.random.randn(*(W + (N,))) for N in shapes]\n        index = tuple(np.random.randint(0, N, size=W) for N in shapes)'),
    ('tests/test_tucker_tensor_train.py', 'MADE',  # tests/test_tucker_tensor_train.py:3069
     '        x = t3.TuckerTensorTrain.randn(shapes, (3, 4, 3), (1, 3, 2, 3))   # rR_d = 3, not 1\n        ww = [np.random.randn(*(W + (N,))) for N in shapes]\n        pp = [np.random.randn(*(W + (N,))) for N in shapes]\n        index = np.stack([np.random.randint(0, N, size=W) for N in shapes], axis=0)',
     '        x = t3.TuckerTensorTrain.randn(shapes, (3, 4, 3), (1, 3, 2, 3))   # rR_d = 3, not 1\n        ww = [np.random.randn(*(W + (N,))) for N in shapes]\n        pp = [np.random.randn(*(W + (N,))) for N in shapes]\n        index = tuple(np.random.randint(0, N, size=W) for N in shapes)'),
    ('tests/test_type_laws.py', 'MADE',  # tests/test_type_laws.py:159
     '        index = np.stack([rng.integers(0, n, size=W) for n in SHAPE])',
     '        index = tuple(rng.integers(0, n, size=W) for n in SHAPE)'),
    ('tests/test_uniform_probing.py', 'MADE',  # tests/test_uniform_probing.py:791
     '        return np.stack([np.random.randint(0, n, size=self._W) for n in shape], axis=0)',
     '        return tuple(np.random.randint(0, n, size=self._W) for n in shape)'),
]


def apply(repo, check=False):
    by_file = {}
    for path, tag, old, new in PAIRS:
        assert tag in ('MADE', 'CALL', 'IDIOM', 'STRING'), tag
        by_file.setdefault(path, []).append((tag, old, new))
    counts = {}
    for path, pairs in by_file.items():
        full = os.path.join(repo, path)
        text = open(full).read()
        for tag, old, new in pairs:
            n_old, n_new = text.count(old), text.count(new)
            if check:
                if not (n_old == 1 or (n_old == 0 and n_new >= 1)):
                    raise SystemExit('%s: %r occurs %d times' % (path, old[:80], n_old))
                continue
            if n_old != 1:
                raise SystemExit('%s: %r occurs %d times, expected once' % (path, old[:80], n_old))
            text = text.replace(old, new)
            counts[tag] = counts.get(tag, 0) + 1
        if not check:
            open(full, 'w').write(text)
    print('%s: %d pairs in %d files; %s' % ('checked' if check else 'applied', len(PAIRS), len(by_file), counts))


if __name__ == '__main__':
    apply(sys.argv[1], check='--check' in sys.argv)
