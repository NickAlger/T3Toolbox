"""K4 part T: ``tests/test_frontend_sampling.py``. Of the red list's 5 nodes, 2 are converted here and 1 in part,
with the masked node of the design's §5.2 (F14); 3 are left for part R (refusal and mirroring tests:
``k4/partT_LEFT_FOR_PART_R.txt``).

- ``TestEachMethodIsItsBackendFunction::test_the_uniform_classes`` (CALL-U, in part): only the case labelled
  ``packed`` is converted: the uniform call gets ``PackedVectors(su, x.shape)``, its probe result checked to be a
  ``PackedVectors`` and compared ``.unpack()`` with the ragged method. The case labelled ``ragged`` is a test of the
  old form's acceptance and stays as it was (part T's review: no label may describe a call it no longer makes); the
  node is left for part R, where that case becomes the refusal's row. The entries index is one array already.
- ``TestTheChecks::test_an_integer_order_raises_a_type_error`` (MASKED, F14): the uniform call gets a
  ``PackedVectors``, so the integer order reaches the order check (the engine's ``TypeError``), not the container's.
- ``TestTheChecks::test_a_direction_is_a_pair_of_core_sequences`` (CALL-U; its subject the direction's refusal): the
  two uniform calls get a ``PackedVectors`` ``ww``, so the direction check is reached after part R too.
- ``TestTheSumFlag::test_unsummed_sums_to_the_default`` (CALL-U): the uniform call gets ``PackedVectors`` for the
  probe and apply samples and the probe residual (shared with the ragged calls: converted at the call).

    python3 -B stepT_frontend_sampling.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_frontend_sampling.py'
t = F[P]
t = sub(t, """                for form, su in forms:
                    with self.subTest(kind=kind, order=order, sample=form):
                        for name, args in (('', ()), ('_corewise_tangent', (None,))):
                            ref = getattr(x, kind + name)(tuple(s), *([y.data] if args else []), **kw)
                            got = getattr(xu, kind + name)(su, *([yu.data[:2]] if args else []), **kw)
                            if kind == 'probe' and form == 'packed':
                                self.assertTrue(ut3o.is_packed(got))
                                got = ut3o.unpack_vectors(got, x.shape)
                            elif kind == 'probe':
                                self.assertIsInstance(got, tuple)
                            self.assertLess(relerr(got, ref), 1e-12)
""", """                for form, su in forms:
                    if form == 'packed':                     # the uniform frontend's form: a PackedVectors
                        su = ut3.PackedVectors(su, x.shape)
                    with self.subTest(kind=kind, order=order, sample=form):
                        for name, args in (('', ()), ('_corewise_tangent', (None,))):
                            ref = getattr(x, kind + name)(tuple(s), *([y.data] if args else []), **kw)
                            got = getattr(xu, kind + name)(su, *([yu.data[:2]] if args else []), **kw)
                            if kind == 'probe' and form == 'packed':
                                self.assertIsInstance(got, ut3.PackedVectors)
                                got = got.unpack()
                            elif kind == 'probe':
                                self.assertIsInstance(got, tuple)
                            self.assertLess(relerr(got, ref), 1e-12)
""")
t = sub(t, """        ww = sample_of('probe', self.rng)
        for call in (lambda: self.x.probe(ww, 2), lambda: self.x.apply(ww, 2), lambda: self.v.probe(ww, 2),
                     lambda: self.xu.probe(ww, 2)):
""", """        ww = sample_of('probe', self.rng)
        for call in (lambda: self.x.probe(ww, 2), lambda: self.x.apply(ww, 2), lambda: self.v.probe(ww, 2),
                     lambda: self.xu.probe(ut3.PackedVectors.pack(ww, N=self.xu.N), 2)):
""")
t = sub(t, """                with self.assertRaisesRegex(TypeError, r'pass y\\.data\\[:2\\]'):
                    self.xu.probe_corewise_tangent(ww, d)
        self.x.probe_corewise_tangent(ww, list(self.y.data))                  # a list pair is fine
        self.xu.probe_corewise_tangent(ww, self.yu.data[:2])
""", """                with self.assertRaisesRegex(TypeError, r'pass y\\.data\\[:2\\]'):
                    self.xu.probe_corewise_tangent(ut3.PackedVectors.pack(ww, N=self.xu.N), d)
        self.x.probe_corewise_tangent(ww, list(self.y.data))                  # a list pair is fine
        self.xu.probe_corewise_tangent(ut3.PackedVectors.pack(ww, N=self.xu.N), self.yu.data[:2])
""")
t = sub(t, """                c = residual_like(kind, self.rng, getattr(self.x, kind)(tuple(s)))
                calls = [          # (the call, the axis of W: 0 on core tuples, 1 on supercores, after d)
""", """                c = residual_like(kind, self.rng, getattr(self.x, kind)(tuple(s)))
                su = s if kind == 'entries' else ut3.PackedVectors.pack(s, N=self.xu.N)     # the uniform call's
                cu = ut3.PackedVectors.pack(c, N=self.xu.N) if kind == 'probe' else c
                calls = [          # (the call, the axis of W: 0 on core tuples, 1 on supercores, after d)
""")
t = sub(t, """                    (lambda f: getattr(self.xu, kind + '_corewise_transpose')(s, c=c, sum_over_samples=f), 1),
""", """                    (lambda f: getattr(self.xu, kind + '_corewise_transpose')(su, c=cu, sum_over_samples=f), 1),
""")
F[P] = t
F.write()
