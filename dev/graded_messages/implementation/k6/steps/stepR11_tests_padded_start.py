"""K6 part R, step 11: ``tests/backend/test_padded_start.py`` (K6_DESIGN_NOTE.md §3.4, §5.1 item 7 and item 1's S1 rows;
§5.2's rows of this file; the review's n1 and n2).

- ``TestMemberTiming::test_three_elements_off_four_on`` becomes ``test_four_elements_off_and_on`` (off: the fourth
  ``None``; on: one positive float per pass; the frame, centers and movements bitwise).
- ``TestNewtonTimingAtTheSeam::test_untimed_calls_ask_for_nothing`` becomes ``test_every_call_passes_timing``;
  ``test_a_member_without_timing`` and its four classes (``_FixedSignatureMember``, ``_KwargsMember``, ``_Unreadable``,
  ``_UnreadableMember``) go with their subject (the reading of the member's signature), and three tests take its
  place: a member that reads no seconds runs timed, its passes ``None``, the run the stock member's; a member without
  ``timing`` meets Python's ``TypeError``; a member returning anything but a tuple of four is refused in the
  optimizers' words (S1, n1), through ``padded_start``, ``newton_cg(padded_from=)`` and the ``'cone'`` reference.
- ``TestThePaddedFrameCenters``: the members' returns unpacked as four.
- n2: the module docstring's sentences on the member's arity.

    python3 -B stepR11_tests_padded_start.py TREE
"""
import sys

from _edit import Files, between, sub

F = Files(sys.argv[1])
P = 'tests/backend/test_padded_start.py'
t = F[P]

t = sub(t, '''The Newton timing plan's T7 at the member level (``TestMemberTiming``): both members return three elements (the frame,
its centers -- P16 part 1 -- and the movements) without ``timing`` and four with ``timing=True``, the frame, centers and
movements bitwise those of ``timing=False``; one positive float
per pass run, every kind of pass included; ``()`` when no pass runs; the start frame synchronized before pass 1, each
''', '''The Newton timing plan's T7 at the member level (``TestMemberTiming``): both members return four elements always (the
frame, its centers -- P16 part 1 --, the movements and the seconds), the seconds ``None`` without ``timing``; with
``timing=True`` the frame, centers and movements bitwise those of ``timing=False``, and one positive float per pass
run, every kind of pass included; ``()`` when no pass runs; the start frame synchronized before pass 1, each
''', 'the module docstring: the members (n2)')
t = sub(t, '''inside their phase; the records tile the run; timing changes no number; a custom member without ``timing`` -- a fixed
signature, a ``**kwargs`` catch-all forwarding to the public loop, or an unreadable signature -- runs as without timing,
its passes ``None``.
''', '''inside their phase; the records tile the run; timing changes no number; every call passes ``timing`` (``True`` only
from a timed ``newton_cg``); a custom member that reads no seconds (``None`` there) runs timed, its passes ``None``, the
run the stock member's; a member without ``timing`` meets Python's ``TypeError``; and one that returns anything but a
tuple of four elements (2026.5.0's two, P16's three, five, a list of four) is refused in the optimizers' words, through
``padded_start``, ``newton_cg(padded_from=)`` and the ``'cone'`` reference.
''', 'the module docstring: the seam')
t = sub(t, 'import os\nimport sys\n', 'import os\nimport re\nimport sys\n', 'import re')

# ------------------------------------------------------------------------------------------------------ TestMemberTiming
t = sub(t, '''    def test_three_elements_off_four_on(self):
        """Off (the keyword absent, or False): (frame, centers, movements) (P16 part 1: the centers). On: the same
        frame, centers and movements bitwise, then one positive float per pass run."""
''', '''    def test_four_elements_off_and_on(self):
        """A tuple of four elements always: (frame, centers, movements, seconds) (P16 part 1: the centers). Off (the
        keyword absent, or False): the seconds None. On: the same frame, centers and movements bitwise, then one
        positive float per pass run."""
''', 'TestMemberTiming: four elements, the name and docstring')
t = sub(t, '''                    self.assertEqual((len(off), len(off_explicit), len(on)), (3, 3, 4))
''', '''                    self.assertTrue(all(type(out) is tuple for out in (off, off_explicit, on)))
                    self.assertEqual((len(off), len(off_explicit), len(on)), (4, 4, 4))
                    self.assertEqual((off[3], off_explicit[3]), (None, None))
''', 'TestMemberTiming: four elements off and on')

# ---------------------------------------------------------- the custom members: the old subject's four classes go
t = between(t, '''@dc.dataclass(frozen=True, eq=False)
class _FixedSignatureMember(bgeo.ManifoldGeometryOps):
''', 'class TestNewtonTimingAtTheSeam(unittest.TestCase):\n', '''\
@dc.dataclass(frozen=True, eq=False)
class _NoSecondsMember(bgeo.ManifoldGeometryOps):
    """A custom geometry whose member takes ``timing`` and reads no seconds: ``None`` there, timed or not (the
    protocol allows it)."""

    def aligned_padded_frame(self, *args, timing=False, **kwargs):
        frame, centers, movements, _ = super().aligned_padded_frame(*args, **kwargs)
        return frame, centers, movements, None


@dc.dataclass(frozen=True, eq=False)
class _WithoutTimingMember(bgeo.ManifoldGeometryOps):
    """A custom geometry written for 2026.4.0: its member has a fixed signature, without ``timing``."""

    def aligned_padded_frame(self, x0, x_old, project, hint, oversampling=5, oversampled_passes=2, max_passes=10,
                             tol=0.05, alternate=True, seed=bgeo.ZERO_FRAME_SEED, use_jit=False):
        return super().aligned_padded_frame(x0, x_old, project, hint, oversampling, oversampled_passes, max_passes,
                                            tol, alternate, seed, use_jit)[:3]


def _member_returning(cut):
    """A custom geometry, of the class ``MyGeometry``, whose member takes ``timing`` and returns ``cut`` of the stock
    member's four elements."""
    @dc.dataclass(frozen=True, eq=False)
    class MyGeometry(bgeo.ManifoldGeometryOps):
        def aligned_padded_frame(self, *args, **kwargs):
            return cut(super().aligned_padded_frame(*args, **kwargs))
    return MyGeometry()


''', 'the custom members')

# --------------------------------------------------------------------------------------------- TestNewtonTimingAtTheSeam
t = between(t, '    def test_untimed_calls_ask_for_nothing(self):\n', '\n\ndef dense_probe_gradient(ww, residual):\n', '''\
    def test_every_call_passes_timing(self):
        """Every call of the member passes ``timing``: ``False`` from padded_start, gradient_descent's cone and an
        untimed newton_cg; ``True`` from a timed newton_cg, to both its calls (padded_from, 'cone')."""
        setup, old, _, _ = fit_case('ragged')
        problem, x = setup.problem, setup.x0_cores
        real = bgeo.ManifoldGeometryOps.aligned_padded_frame
        calls = []
        absent = 'not passed'

        def member(self, *args, timing=absent, **kwargs):
            calls.append(timing)
            return real(self, *args, **kwargs) if timing is absent else real(self, *args, timing=timing, **kwargs)
        with unittest.mock.patch.object(bgeo.ManifoldGeometryOps, 'aligned_padded_frame', member):
            for name, call in (('padded_start', lambda: problem.padded_start(x, old, max_passes=2)),
                               ('gradient_descent', lambda: problem.gradient_descent(x, n_iter=1,
                                                                                  g0_reference='cone')),
                               ('newton_cg', lambda: problem.newton_cg(x, max_newton=1, padded_from=old,
                                                                    g0_reference='cone')),
                               ('newton_cg(timing=True)', lambda: problem.newton_cg(x, max_newton=1, timing=True,
                                                                                 padded_from=old, g0_reference='cone'))):
                with self.subTest(call=name):
                    calls.clear()
                    call()
                    want = {'padded_start': [False], 'gradient_descent': [False], 'newton_cg': [False, False],
                            'newton_cg(timing=True)': [True, True]}[name]
                    self.assertEqual(calls, want)

    def test_a_member_that_reads_no_seconds(self):
        """A custom member that takes ``timing`` and returns ``None`` for the seconds: the timed run succeeds, reports
        its passes ``None`` (the alignment is still timed whole), and equals the untimed run and the stock member's,
        bitwise."""
        setup, old, _, _ = fit_case('ragged')
        kw = dict(max_newton=2, padded_from=old, g0_reference='cone')
        stock = optimizer_tests.untimed(setup.problem.newton_cg(setup.x0_cores, **kw))
        problem = setup.problem.with_(geom=_NoSecondsMember())
        seen = []
        on = problem.newton_cg(setup.x0_cores, timing=True, callback=seen.append, **kw)
        optimizer_tests.check_timing(self, on[1], seen)
        record = seen[0].timing
        self.assertIsNone(record.alignment_passes)
        self.assertIsNone(record.reference_passes)
        self.assertGreater(record.alignment, 0.0)
        self.assertEqual(optimizer_tests.untimed(on), optimizer_tests.untimed(problem.newton_cg(setup.x0_cores, **kw)))
        self.assertEqual(optimizer_tests.untimed(on), stock)

    def test_a_member_without_timing_meets_python_s_type_error(self):
        """The optimizers pass ``timing`` always, so a member without it (2026.4.0's fixed signature) raises Python's
        own ``TypeError`` at its first call, timed or not (the words are Python's: the type only)."""
        setup, old, _, _ = fit_case('ragged')
        problem, x = setup.problem.with_(geom=_WithoutTimingMember()), setup.x0_cores
        for name, call in (('padded_start', lambda: problem.padded_start(x, old, max_passes=2)),
                           ('newton_cg', lambda: problem.newton_cg(x, max_newton=1, padded_from=old)),
                           ('newton_cg(timing=True)', lambda: problem.newton_cg(x, max_newton=1, padded_from=old,
                                                                                timing=True)),
                           ('gradient_descent', lambda: problem.gradient_descent(x, n_iter=1, g0_reference='cone'))):
            with self.subTest(call=name):
                with self.assertRaises(TypeError):
                    call()

    def test_the_member_s_return_is_checked(self):
        """A member that takes ``timing`` and returns anything but a tuple of four elements -- 2026.5.0's two, P16's
        three, five, or a list of four -- is refused where the optimizers call it, through ``padded_start``,
        ``newton_cg(padded_from=)`` and the ``'cone'`` reference, in the optimizers' words naming the geometry's class
        and the protocol (the whole message): a ``ValueError`` for a tuple of another length, a ``TypeError`` for
        anything else. Returning the stock member's four, each call gives the stock member's result, bitwise."""
        setup, old, _, _ = fit_case('ragged')
        x = setup.x0_cores
        protocol = ("; the Geometry protocol's member returns a tuple of four elements, (frame, centers, movements, "
                    "seconds), seconds None unless timing=True (see t3toolbox.backend.optimizers.Geometry)")
        calls = {'padded_start': lambda p: p.padded_start(x, old, max_passes=2),
                 'newton_cg(padded_from=)': lambda p: optimizer_tests.untimed(p.newton_cg(x, max_newton=1,
                                                                                          padded_from=old)),
                 "g0_reference='cone'": lambda p: p.gradient_descent(x, n_iter=1, g0_reference='cone')[0]}
        for label, cut, error, given in (('two elements (2026.5.0)', lambda out: (out[0], out[2]), ValueError,
                                          'a tuple of 2 elements'),
                                         ('three elements (P16)', lambda out: out[:3], ValueError,
                                          'a tuple of 3 elements'),
                                         ('five elements', lambda out: out + (None,), ValueError,
                                          'a tuple of 5 elements'),
                                         ('a list of four', list, TypeError, 'a list')):
            problem = setup.problem.with_(geom=_member_returning(cut))
            words = 'MyGeometry.aligned_padded_frame returned %s%s' % (given, protocol)
            for name, call in calls.items():
                with self.subTest(member=label, call=name):
                    with self.assertRaisesRegex(error, '^' + re.escape(words) + '$'):
                        call(problem)
        four = setup.problem.with_(geom=_member_returning(lambda out: out))
        for name, call in calls.items():
            with self.subTest(member='four elements', call=name):
                self.assertEqual(optimizer_tests.canonical(call(four)), optimizer_tests.canonical(call(setup.problem)))
''', 'TestNewtonTimingAtTheSeam: every call passes timing; the custom members')

# -------------------------------------------------------------------------------------------- TestThePaddedFrameCenters
t = sub(t, '''                        frame, centers, movements = aligned_by_member(layer, x_old, **kw)
''', '''                        frame, centers, movements, seconds = aligned_by_member(layer, x_old, **kw)
                        self.assertIsNone(seconds)                                  # untimed
''', 'TestThePaddedFrameCenters: four elements')
t = sub(t, '''        frame, centers, _ = geom.aligned_padded_frame(x0.data, x_old.data, tvo.tv_project_t3_onto_tangent_space,
                                                      hint.data, max_passes=3)
''', '''        frame, centers, _, _ = geom.aligned_padded_frame(x0.data, x_old.data, tvo.tv_project_t3_onto_tangent_space,
                                                         hint.data, max_passes=3)
''', 'TestThePaddedFrameCenters: four elements, ragged')
t = sub(t, '''            uframe, ucenters, _ = ugeom.aligned_padded_frame((ux0.data[0], ux0.data[1]), old,
                                                             utvo.utv_project_ut3_onto_tangent_space, uhint.data,
                                                             max_passes=3)
''', '''            uframe, ucenters, _, _ = ugeom.aligned_padded_frame((ux0.data[0], ux0.data[1]), old,
                                                                utvo.utv_project_ut3_onto_tangent_space, uhint.data,
                                                                max_passes=3)
''', 'TestThePaddedFrameCenters: four elements, uniform')
F[P] = t
F.write()
