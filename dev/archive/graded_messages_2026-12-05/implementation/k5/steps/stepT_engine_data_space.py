"""K5 part T: ``tests/test_engine_data_space.py`` (7 nodes of the red list, ENG: a ragged sample, and in one node a
ragged ``y``, handed to the engine on a uniform frame).

- ``TestTheCheck.test_a_packed_object_has_the_edge_N``: every use of its sample is the uniform engine, so the sample
  is packed where it is made (to the test's ``N = max(SHAPE)``, the uniform frame's ``N``).
- ``TestAZeroWeightDeletesASample.test_f_g_and_the_gauss_newton_terms``: the same sample, data and full weights
  serve both layouts, so each layout carries its packer (the identity on ragged; ``packing.pack_vectors`` to the
  uniform frame's ``N``, ``len_P=m`` for the sample, on uniform) and the uniform calls get the packed objects.
- ``TestTheUniformEdgeOfOne``: a method ``uniform_sample`` packs a test's sample to the uniform frame's ``N``
  (``self.ufr[0].shape[-1]``), used at each uniform call; ``test_a_weight_whose_padding_would_overflow_when_squared``
  also packs its ``y`` at the uniform call (its subject is the packed full weight's padding), and
  ``test_y_and_the_weight_constant_over_the_edge`` the ``y`` beside a full weight (its subject is the full weight). The rows that hand the
  uniform engine a ragged ``y`` or full weight as their subject (``test_y_and_the_weight_constant_over_the_edge``'s
  ``('uniform', list)``, ``test_mixed_edges``' and ``test_modes_with_different_size_1_axes``' uniform rows,
  ``test_finite_junk_in_the_padding_of_y_and_the_full_weight``'s ``'ragged in'``) are left as they are: K5 changes
  their expectation (E3, E4: a ``TypeError``), so they are part R's.

    python3 -B stepT_engine_data_space.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_engine_data_space.py'
t = F[P]
t = sub(t, """import t3toolbox.uniform_frame_variations_format as ufv
import t3toolbox.backend.sampling_variables as sv
""", """import t3toolbox.uniform_frame_variations_format as ufv
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv
""")
# TestTheCheck.test_a_packed_object_has_the_edge_N
t = sub(t, """        W = (3,)
        sample = sample_of(self.rng, 'probe', (), W)
        y_N = self.rng.standard_normal((d,) + W + (2,) + (N,))
""", """        W = (3,)
        sample = packing.pack_vectors(sample_of(self.rng, 'probe', (), W), N=N)
        y_N = self.rng.standard_normal((d,) + W + (2,) + (N,))
""")
# TestAZeroWeightDeletesASample
t = sub(t, """                layouts = [('ragged', frame, (V, H))]
                if kind == 'probe':
                    pad = ufr[0].shape[-1]
                    Vu = np.stack([np.pad(v, ((0, ufr[1].shape[-2] - v.shape[0]), (0, pad - v.shape[1]))) for v in V])
                    Hu = np.stack([np.pad(h, [(0, a - b) for a, b in zip(ufr[2].shape[1:], h.shape)]) for h in H])
                    layouts.append(('uniform', ufr, (Vu, Hu)))
                for layout, fr, direction in layouts:
                    with self.subTest(kind=kind, order=repr(order), layout=layout):
                        got = sv.sampling_variables(kind, fr, sample, names, order=order, y=y,
                                                    full_weight=of_kind(kind, zeroed), variations=direction)
                        without = sv.sampling_variables(kind, fr, sample_without, names, order=order, y=y_without,
                                                        full_weight=weight_without, variations=direction)
                        close(self, got, without)
                        (f_kept,) = sv.sampling_variables(kind, fr, sample, ('f',), order=order, y=y,
                                                          full_weight=of_kind(kind, per_sample))
""", """                layouts = [('ragged', frame, (V, H), lambda v, len_P=0: v)]
                if kind == 'probe':
                    pad = ufr[0].shape[-1]
                    Vu = np.stack([np.pad(v, ((0, ufr[1].shape[-2] - v.shape[0]), (0, pad - v.shape[1]))) for v in V])
                    Hu = np.stack([np.pad(h, [(0, a - b) for a, b in zip(ufr[2].shape[1:], h.shape)]) for h in H])
                    layouts.append(('uniform', ufr, (Vu, Hu),          # the uniform calls take the packed form
                                    lambda v, len_P=0: packing.pack_vectors(v, N=pad, len_P=len_P)))
                for layout, fr, direction, pk in layouts:
                    with self.subTest(kind=kind, order=repr(order), layout=layout):
                        got = sv.sampling_variables(kind, fr, pk(sample, m), names, order=order, y=pk(y),
                                                    full_weight=pk(of_kind(kind, zeroed)), variations=direction)
                        without = sv.sampling_variables(kind, fr, pk(sample_without, m), names, order=order,
                                                        y=pk(y_without), full_weight=pk(weight_without),
                                                        variations=direction)
                        close(self, got, without)
                        (f_kept,) = sv.sampling_variables(kind, fr, pk(sample, m), ('f',), order=order, y=pk(y),
                                                          full_weight=pk(of_kind(kind, per_sample)))
""")
# TestTheUniformEdgeOfOne
t = sub(t, """    def assert_same(self, uniform, ragged):
        close(self, uniform[0], ragged[0])
""", """    def uniform_sample(self, sample, order):
        \"\"\"The sample packed to the uniform frame's ``N``, for the uniform calls.\"\"\"
        return packing.pack_vectors(sample, N=self.ufr[0].shape[-1], len_P=len(order))

    def assert_same(self, uniform, ragged):
        close(self, uniform[0], ragged[0])
""")
t = sub(t, """            w_1 = [0.5 + rng.random(F + (1,) + C + (1,)) for _ in SHAPE]
            for key, value, other in (('y', y_1, {}), ('full_weight', w_1, dict(y=y))):
                for layout, frame, form in (('ragged', self.frame, list), ('uniform', self.ufr, list),
                                            ('uniform', self.ufr, np.stack)):
                    with self.subTest(order=repr(order), object=key, layout=layout, form=form.__name__):
                        with self.assertRaises(ValueError):
                            sv.sampling_variables('probe', frame, sample, self.NAMES, order=order,
                                                  **{key: form(value)}, **other)
""", """            w_1 = [0.5 + rng.random(F + (1,) + C + (1,)) for _ in SHAPE]
            samples = dict(ragged=sample, uniform=self.uniform_sample(sample, order))
            y_of = dict(ragged=y, uniform=packing.pack_vectors(y, N=self.ufr[0].shape[-1]))  # beside a full weight
            for key, value, with_y in (('y', y_1, False), ('full_weight', w_1, True)):
                for layout, frame, form in (('ragged', self.frame, list), ('uniform', self.ufr, list),
                                            ('uniform', self.ufr, np.stack)):
                    with self.subTest(order=repr(order), object=key, layout=layout, form=form.__name__):
                        with self.assertRaises(ValueError):
                            sv.sampling_variables('probe', frame, samples[layout], self.NAMES, order=order,
                                                  **{key: form(value)}, **(dict(y=y_of[layout]) if with_y else {}))
""")
t = sub(t, """            y_full = [rng.standard_normal(F + W + C + (n,)) for n in SHAPE]
            for label, arguments in (('y', dict(y=y)), ('the full weight', dict(y=y_full, full_weight=weight))):
                for layout, frame in (('ragged', self.frame), ('uniform', self.ufr)):
                    with self.subTest(order=repr(order), object=label, layout=layout):
                        with self.assertRaises(ValueError):
                            sv.sampling_variables('probe', frame, sample, self.NAMES, order=order, **arguments)
""", """            y_full = [rng.standard_normal(F + W + C + (n,)) for n in SHAPE]
            samples = dict(ragged=sample, uniform=self.uniform_sample(sample, order))
            for label, arguments in (('y', dict(y=y)), ('the full weight', dict(y=y_full, full_weight=weight))):
                for layout, frame in (('ragged', self.frame), ('uniform', self.ufr)):
                    with self.subTest(order=repr(order), object=label, layout=layout):
                        with self.assertRaises(ValueError):
                            sv.sampling_variables('probe', frame, samples[layout], self.NAMES, order=order,
                                                  **arguments)
""")
t = sub(t, """        mixed_weight = [0.5 + rng.random(F + ((1,) if i == 0 else W) + ((1,) if i == 2 else C) + (n,))
                        for i, n in enumerate(SHAPE)]
        for label, arguments in (('y', dict(y=mixed_y)), ('the full weight', dict(y=y, full_weight=mixed_weight))):
            for layout, frame in (('ragged', self.frame), ('uniform', self.ufr)):
                with self.subTest(object=label, layout=layout):
                    with self.assertRaisesRegex(ValueError, 'np.broadcast_to'):
                        sv.sampling_variables('probe', frame, sample, self.NAMES, order=order, **arguments)
""", """        mixed_weight = [0.5 + rng.random(F + ((1,) if i == 0 else W) + ((1,) if i == 2 else C) + (n,))
                        for i, n in enumerate(SHAPE)]
        samples = dict(ragged=sample, uniform=self.uniform_sample(sample, order))
        for label, arguments in (('y', dict(y=mixed_y)), ('the full weight', dict(y=y, full_weight=mixed_weight))):
            for layout, frame in (('ragged', self.frame), ('uniform', self.ufr)):
                with self.subTest(object=label, layout=layout):
                    with self.assertRaisesRegex(ValueError, 'np.broadcast_to'):
                        sv.sampling_variables('probe', frame, samples[layout], self.NAMES, order=order, **arguments)
""")
t = sub(t, """            for form, (y_u, w_u) in (('packed, junk in the padding', (y_packed, w_packed)), ('ragged in', (y, weight))):
                with self.subTest(order=repr(order), form=form):
                    self.assert_same(sv.sampling_variables('probe', self.ufr, sample, self.NAMES, order=order, y=y_u,
                                                           block_weight=block, full_weight=w_u), ragged)
            alone = sv.sampling_variables('probe', self.frame, sample, self.NAMES, order=order, y=y, block_weight=block)
            with self.subTest(order=repr(order), form='packed y alone, junk in the padding, no full weight'):
                self.assert_same(sv.sampling_variables('probe', self.ufr, sample, self.NAMES, order=order, y=y_packed,
                                                       block_weight=block), alone)
""", """            sample_u = self.uniform_sample(sample, order)
            for form, (y_u, w_u) in (('packed, junk in the padding', (y_packed, w_packed)), ('ragged in', (y, weight))):
                with self.subTest(order=repr(order), form=form):
                    self.assert_same(sv.sampling_variables('probe', self.ufr, sample_u, self.NAMES, order=order,
                                                           y=y_u, block_weight=block, full_weight=w_u), ragged)
            alone = sv.sampling_variables('probe', self.frame, sample, self.NAMES, order=order, y=y, block_weight=block)
            with self.subTest(order=repr(order), form='packed y alone, junk in the padding, no full weight'):
                self.assert_same(sv.sampling_variables('probe', self.ufr, sample_u, self.NAMES, order=order,
                                                       y=y_packed, block_weight=block), alone)
""")
t = sub(t, """                uniform = sv.sampling_variables('probe', self.ufr, sample, self.NAMES, order=order, y=y,
                                                full_weight=packed)
""", """                uniform = sv.sampling_variables('probe', self.ufr, self.uniform_sample(sample, order), self.NAMES,
                                                order=order, y=packing.pack_vectors(y, N=N), full_weight=packed)
""")
F[P] = t
F.write()
