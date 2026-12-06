"""K5 part T: ``tests/test_sampling_uniform.py``'s ``TestKpAtTTSlack`` gains its apply and entries cases (the design's
§5.1 item 6, decision 11; measured by ``k5/kp_slack.py`` on today's tree and on the prototype, and again on part T's
copy: the check passes for all three kinds, the first control bites for all three, the second for probe and apply,
not for entries).

- ``TestKpAtTTSlack`` (probe, unchanged in what it runs: its node names and bodies stay) reads its kind, jet shape and
  input jet sizes from class attributes (``KIND``, ``ORDER``, ``F_IN``: ``'probe'``, ``(2,)``, ``(2,)``).
- ``TestKpAtTTSlackApply`` (new): the same three tests at the apply kind, ``(2,)``.
- ``TestKpAtTTSlackEntries`` (new): the check and the first control at the entries kind; the second control is not
  run there (``= None``: neither unittest nor pytest collects a non-callable), since the entries index has no edge, so
  no sample mask on ``N`` exists for it to remove (with it removed and no exit mask the check still passes,
  measured); the class docstring says so.

    python3 -B stepT_kp_slack.py TREE      (after stepT_sampling_uniform.py)
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_sampling_uniform.py'
t = F[P]
t = sub(t, """    NAMES = ('Kp', 'mu_dot', 'nu_L_tilde_dot')

    def setUp(self):
        self.case = UniformCase('probe', (2,), (), True, True, (2,), (2,), '_manifold', seed=16)

    def check(self):
        got = sv.sampling_variables('probe', self.case.frame, self.case.sample, self.NAMES, **self.case.arguments())
        for name, value in zip(self.NAMES, got):
            ragged = {((), c): sv.sampling_variables('probe', self.case.ragged_frame(c), self.case.ragged_sample,
                                                     (name,), **self.case.ragged_arguments((), c))[0]
                      for c in self.case.elements}
            compare(self, self.case, name, value, ragged)
""", """    NAMES = ('Kp', 'mu_dot', 'nu_L_tilde_dot')
    KIND, ORDER, F_IN = 'probe', (2,), (2,)                     # the kind, its jet shape, its input jets' jet sizes

    def setUp(self):
        self.case = UniformCase(self.KIND, (2,), (), True, True, self.ORDER, self.F_IN, '_manifold', seed=16)

    def check(self):
        got = sv.sampling_variables(self.KIND, self.case.frame, self.case.sample, self.NAMES, **self.case.arguments())
        for name, value in zip(self.NAMES, got):
            ragged = {((), c): sv.sampling_variables(self.KIND, self.case.ragged_frame(c), self.case.ragged_sample,
                                                     (name,), **self.case.ragged_arguments((), c))[0]
                      for c in self.case.elements}
            compare(self, self.case, name, value, ragged)
""")
t = sub(t, """            with unittest.mock.patch.object(sv, '_mask_variable', lambda name, value, setting: value):
                with self.assertRaisesRegex(AssertionError, 'the padding is not zero'):
                    self.check()


class TestTheUniformStackCheck(unittest.TestCase):
""", """            with unittest.mock.patch.object(sv, '_mask_variable', lambda name, value, setting: value):
                with self.assertRaisesRegex(AssertionError, 'the padding is not zero'):
                    self.check()


class TestKpAtTTSlackApply(TestKpAtTTSlack):
    \"\"\"``TestKpAtTTSlack`` at the apply kind (decision 11): the same point, directions and jet shape ``(2,)``, the same
    check and the same two controls, each of which bites.\"\"\"

    KIND, ORDER, F_IN = 'apply', (2,), (2,)


class TestKpAtTTSlackEntries(TestKpAtTTSlack):
    \"\"\"``TestKpAtTTSlack`` at the entries kind (decision 11): the check and the first control (without the directions'
    masks and the exit mask the padding is not zero). The second control has no subject here: the entries index has no
    edge, so the engine holds no sample mask on ``N`` to remove (removed with the exit mask, the check still passes:
    measured), and the test is not run.\"\"\"

    KIND, ORDER, F_IN = 'entries', (), None
    test_without_the_sample_and_exit_masks_the_padding_is_not_zero = None        # not a test: nothing to remove


class TestTheUniformStackCheck(unittest.TestCase):
""")
F[P] = t
F.write()
