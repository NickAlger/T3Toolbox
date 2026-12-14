"""K5 part S, step 3: the tests of part S (K5_DESIGN_NOTE.md §5.1 items 1, 2, 3, 4, 6's docstring, 11, 13; item 8's
selection half; the coordinator's point of 2026-12-03: each input's selection killed by junk in that input alone).

- ``tests/test_sampling_uniform.py``: ``junk_like`` and ``UniformCase(junk=, junk_in=)`` (the default ``'finite'``,
  today's draws); the ``'w'`` echo among the names of probe and apply; the covering design with ``'hostile'`` junk
  (always on) and value by value (the slow tier); ``TestJunkIsNeverRead`` (each input alone, and all at once: bitwise
  the call with zero padding); ``TestHeld`` with hostile junk; ``TestTheCast``; ``TestKpAtTTSlack``'s docstring (its
  controls keep finite junk); ``TestAgainstTheDenseReference``.
- ``tests/test_data_preparation.py``: ``ut3_unscale_coordinates`` with ``inf`` and ``nan`` in every padding.
- ``tests/test_dispatch.py``: ``TestTheProgramIsTheSameInD`` (the gate, both counts, d = 3 and 5) and
  ``TestTheGradientThroughTheSelection``.
- ``tests/test_sampling_variables.py``: ``TestDeclaredJetSizes.test_the_shapes_are_those_of_the_table`` calls the
  private ``_read_setting`` by position; step S2 gave it ``C`` as its third parameter, so the call passes
  ``sv.frame_stack_shape(problem.frame)`` there (decision 148; the assertions unchanged).

Spans avoid the lines part T's ``stepT_sampling_uniform.py`` changes (the ``pack_if_ragged`` lines), so this step
applies on HEAD and after part T.

    python3 -B stepS3_tests.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
NEW = pathlib.Path(__file__).parent / 'new_tests'

# ------------------------------------------------------------------------------------------------ test_sampling_uniform
SU = 'tests/test_sampling_uniform.py'
t = F[SU]
t = sub(t, '''3. **Held variables** (`TestHeld`): held variables with garbage padding give the clean result (``f`` included).
''', '''3. **Held variables** (`TestHeld`): held variables with garbage padding give the clean result (``f`` included), finite
   garbage and ``inf``, ``-inf`` and ``nan``.
''', 'module docstring: 3')
t = sub(t, '''6. **The stack check's uniform branch** (`TestTheUniformStackCheck`): a wrong ``d``, a wrong ``N``, a size-1 ``C`` on
   one supercore, each alone.
''', '''6. **The stack check's uniform branch** (`TestTheUniformStackCheck`): a wrong ``d``, a wrong ``N``, a size-1 ``C`` on
   one supercore, each alone.
7. **Junk is never read** (`TestJunkIsNeverRead`): ``+inf``, ``-inf`` and ``nan`` in the padding of each input alone,
   and of every input at once, give every output bitwise the call with zero padding; the covering design of 1 runs
   with that junk too (and, in the slow tier, with ``0``, ``1e3``, ``inf`` and ``nan`` each alone).
8. **The cast** (`TestTheCast`): a float64 ``1e200`` in the padding of the data of a float32 frame is never cast.
9. **The dense reference** (`TestAgainstTheDenseReference`): the packed data-space steps against
   ``sampling_definitions``, which shares no code with the engine.
''', 'module docstring: 7 to 9')
t = sub(t, '''from t3toolbox.backend.common import prefix_mask
''', '''import t3toolbox.backend.sampling_definitions as dense
from t3toolbox.backend.common import prefix_mask
''', 'import the dense reference')
t = sub(t, '''import unittest.mock
''', '''import unittest.mock
import warnings
''', 'import warnings')
t = sub(t, '''TOL = 1e-12
GARBAGE = 1e3
''', '''TOL = 1e-12
GARBAGE = 1e3
SLOW = os.environ.get('T3TOOLBOX_SLOW_TESTS')
''', 'SLOW')
t = sub(t, '''def ranks_of(c, varying):''', '''def junk_like(junk, rng, shape):
    """Junk for padded slots: ``'finite'`` (``GARBAGE`` times a normal draw), ``'hostile'`` (``+inf``, ``-inf`` and
    ``nan`` in different slots, by the size and sign of a normal draw), or one number everywhere. The draw is made in
    every case, so the stream after it does not depend on the junk: two cases of one seed differ only in their
    padding."""
    z = rng.standard_normal(shape)
    if isinstance(junk, str) and junk == 'finite':
        return GARBAGE * z
    if isinstance(junk, str) and junk == 'hostile':
        return np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))
    return np.full(shape, float(junk))


def ranks_of(c, varying):''', 'junk_like')
t = sub(t, '''class UniformCase:
    """A uniform call and, per element ``(k, c)``, its ragged twin: random cores of each element's ranks, padded (tight,
    or one more on every axis), the padding filled with garbage."""

    def __init__(self, kind, C, K, force_pad, varying, order, F_in, call, W=(3,), seed=0):
        rng = np.random.default_rng(seed)
''', '''class UniformCase:
    """A uniform call and, per element ``(k, c)``, its ragged twin: random cores of each element's ranks, padded (tight,
    or one more on every axis), the padding filled with garbage: ``junk`` (``junk_like``) in the inputs ``junk_in``
    (their names: ``'D'``, ``'U'``, ``'L'``, ``'R'``, ``'Vc'``, ``'V'``, ``'H'``, ``'D_dot'``, ``'L_dot'``, ``'w'``,
    ``'y'``, ``'full_weight'``; None: all), zero in the others."""

    def __init__(self, kind, C, K, force_pad, varying, order, F_in, call, W=(3,), seed=0, junk='finite', junk_in=None):
        rng = np.random.default_rng(seed)
        self.junk, self.junk_in = junk, junk_in
''', 'UniformCase: junk')
t = sub(t, '''            self.supercores[name] = self.packed(lambda k, c: self.ragged[c][name], pads[name], (), rng)
        for name in ('V', 'H', 'D_dot', 'L_dot'):
            self.supercores[name] = self.packed(lambda k, c: self.ragged[k, c][name], pads[name], K, rng)
''', '''            self.supercores[name] = self.packed(lambda k, c: self.ragged[c][name], pads[name], (), rng, name)
        for name in ('V', 'H', 'D_dot', 'L_dot'):
            self.supercores[name] = self.packed(lambda k, c: self.ragged[k, c][name], pads[name], K, rng, name)
''', 'UniformCase: the supercores by name')
t = sub(t, '''            garbage = GARBAGE * rng.standard_normal(packed.shape)
''', '''            garbage = self.junk_for('w', rng, packed.shape)
''', 'UniformCase: the sample')
t = sub(t, '''                self.y, self.weight = (self.garbage_padded(ragged, rng) for ragged in (self.ragged_y,
                                                                                       self.ragged_weight))
''', '''                self.y, self.weight = (self.garbage_padded(ragged, rng, name)
                                       for name, ragged in (('y', self.ragged_y), ('full_weight', self.ragged_weight)))
''', 'UniformCase: y and the weight by name')
t = sub(t, '''    def garbage_padded(self, ragged, rng):
        """A probe data-space object packed to ``Np``, finite garbage in the mode padding (masked by the engine)."""
''', '''    def junk_for(self, name, rng, shape):
        """The junk of the input ``name``: the case's, or zero if it is not among ``junk_in``."""
        return junk_like(self.junk if self.junk_in is None or name in self.junk_in else 0.0, rng, shape)

    def garbage_padded(self, ragged, rng, name='y'):
        """A probe data-space object packed to ``Np``, garbage in the mode padding (selected away by the engine)."""
''', 'UniformCase: junk_for')
t = sub(t, '''            packed[i, ..., N[i]:] = GARBAGE * rng.standard_normal(packed[i, ..., N[i]:].shape)
''', '''            packed[i, ..., N[i]:] = self.junk_for(name, rng, packed[i, ..., N[i]:].shape)
''', 'UniformCase: garbage_padded')
t = sub(t, '''    def packed(self, ragged_of, pad, K, rng):
        """A supercore ``(d,) + K + C + pad`` of the ragged cores, garbage in every slot they do not fill."""
        out = GARBAGE * rng.standard_normal((D_SITES,) + K + self.C + pad)
''', '''    def packed(self, ragged_of, pad, K, rng, name=None):
        """A supercore ``(d,) + K + C + pad`` of the ragged cores, garbage in every slot they do not fill."""
        out = self.junk_for(name, rng, (D_SITES,) + K + self.C + pad)
''', 'UniformCase: packed')
t = sub(t, '''    def names(self):
        return tuple(name for name in sv._names(self.kind, self.call) if name != 'w' or self.kind == 'entries')
''', '''    def names(self):
        return tuple(sv._names(self.kind, self.call))      # 'w' included: for probe and apply, the echo of the sample
''', 'UniformCase: names')
t = sub(t, '''    if name == 'w':                                 # entries' one-hot vectors: (d,) + W + (N,), no stack
''', '''    if name == 'w':                                 # the sample as read (its jet slots a prefix, zero after them:
                                                    # data) or entries' one-hot vectors: (d,) + [F_in] + W + (N,)
''', 'compare: w')
t = sub(t, '''        with test.subTest(kind=case.kind, call=case.call, C=repr(case.C), K=repr(case.K), order=repr(case.order),
                          W=repr(case.W), name=name):
''', '''        junk = {} if isinstance(case.junk, str) and case.junk == 'finite' else {'junk': repr(case.junk)}
        with test.subTest(kind=case.kind, call=case.call, C=repr(case.C), K=repr(case.K), order=repr(case.order),
                          W=repr(case.W), name=name, **junk):
''', 'run_and_compare: the junk label')
t = sub(t, '''def covering_cases():
    cases = []
    for kind in ('probe', 'apply'):
        for (s, config), (j, (order, F_in)) in itertools.product(enumerate(CONFIGS), enumerate(JET_CASES)):
            call = '_manifold' if (s + j) % 2 == 0 else '_corewise'
            cases.append(UniformCase(kind, *config, order, F_in, call, seed=100 * s + 10 * j))
    for s, config in enumerate(CONFIGS):
        cases.append(UniformCase('entries', *config, (), None, '_manifold' if s % 2 == 0 else '_corewise', seed=7 + s))
    return cases
''', '''def covering_cases(junk='finite'):
    cases = []
    for kind in ('probe', 'apply'):
        for (s, config), (j, (order, F_in)) in itertools.product(enumerate(CONFIGS), enumerate(JET_CASES)):
            call = '_manifold' if (s + j) % 2 == 0 else '_corewise'
            cases.append(UniformCase(kind, *config, order, F_in, call, seed=100 * s + 10 * j, junk=junk))
    for s, config in enumerate(CONFIGS):
        cases.append(UniformCase('entries', *config, (), None, '_manifold' if s % 2 == 0 else '_corewise', seed=7 + s,
                                 junk=junk))
    return cases
''', 'covering_cases: junk')
t = sub(t, '''    def test_the_maximal_case_of_each_kind(self):
''', '''    def test_the_covering_design_with_hostile_junk(self):
        """The covering design with ``+inf``, ``-inf`` and ``nan`` in different padded slots of every input of each
        call: the engine selects the padding away, so every real block is the ragged one and every padded slot of
        every output is exactly zero (a non-finite real block fails the tolerance)."""
        for case in covering_cases(junk='hostile'):
            run_and_compare(self, case)

    @unittest.skipUnless(SLOW, 'the junk matrix value by value: set T3TOOLBOX_SLOW_TESTS=1 (required at release)')
    def test_the_covering_design_value_by_value(self):
        """The covering design with one junk value in every padded slot of every input: ``0``, ``1e3``, ``inf``,
        ``nan``, each alone, so that a failure is told by value."""
        for junk in (0.0, 1e3, np.inf, np.nan):
            for case in covering_cases(junk=junk):
                run_and_compare(self, case)

    def test_the_maximal_case_of_each_kind(self):
''', 'TestEquivalence: the hostile runs')
t = sub(t, '''    def test_held_variables_with_garbage_padding(self):
        """Held ``mu``, ``r`` and ``z`` with garbage in their padding give the clean outputs, ``f`` included."""
        case = UniformCase('probe', (2,), (), True, False, (2,), (2,), '_manifold', seed=12)
''', '''    def test_held_variables_with_garbage_padding(self):
        """Held ``mu``, ``r`` and ``z`` with garbage in their padding give the clean outputs, ``f`` included."""
        self.check_held('finite')

    def test_held_variables_with_hostile_padding(self):
        """Held ``mu``, ``r`` and ``z``, each alone, with ``+inf``, ``-inf`` and ``nan`` in their padding: the clean
        outputs (a held variable's selection, the only one that reaches its junk)."""
        self.check_held('hostile')

    def check_held(self, junk):
        case = UniformCase('probe', (2,), (), True, False, (2,), (2,), '_manifold', seed=12)
''', 'TestHeld: hostile')
t = sub(t, '''                array[i, ..., size:] = GARBAGE * rng.standard_normal(array[i, ..., size:].shape)
''', '''                array[i, ..., size:] = junk_like(junk, rng, array[i, ..., size:].shape)
''', 'TestHeld: dirty')
t = sub(t, '''    masks the frame's padding of ``mu_dot`` is not zero; without the sample's mask on ``N``, that of ``Kp``."""

    NAMES = ('Kp', 'mu_dot', 'nu_L_tilde_dot')
''', '''    masks the frame's padding of ``mu_dot`` is not zero; without the sample's mask on ``N``, that of ``Kp``. The
    controls keep finite junk (the case's default): with ``inf`` or ``nan`` there a missing entry selection would fail
    on the junk itself, not on the padding it leaves, so the controls would test nothing of the layering."""

    NAMES = ('Kp', 'mu_dot', 'nu_L_tilde_dot')
''', 'TestKpAtTTSlack: finite junk')
t = sub(t, '''class TestTheUniformStackCheck(unittest.TestCase):''',
        (NEW / 'partS_sampling_uniform.py.txt').read_text() + '''

class TestTheUniformStackCheck(unittest.TestCase):''', 'the new classes')
F[SU] = t

# ------------------------------------------------------------------------------------------------ test_data_preparation
DP = 'tests/test_data_preparation.py'
F[DP] = sub(F[DP], '''    def test_the_method_equals_the_function_and_the_ragged_method(self):
''', (NEW / 'partS_data_preparation.py.txt').read_text() + '''
    def test_the_method_equals_the_function_and_the_ragged_method(self):
''', 'test_data_preparation: the junk test')

# ------------------------------------------------------------------------------------------------ test_dispatch
TD = 'tests/test_dispatch.py'
t = F[TD]
assert t.endswith('\n')
F[TD] = t + '\n\n' + (NEW / 'partS_dispatch.py.txt').read_text()

# ------------------------------------------------------------------------------------------------ test_sampling_variables
SV = 'tests/test_sampling_variables.py'
F[SV] = sub(F[SV], '''                setting = sv._read_setting('probe', dict(zip('DULR', problem.frame)), sample, case.order,
                                           (problem.V, problem.H), sv._PROBE_GRAPH, (problem.D_dot, problem.L_dot))
''', '''                setting = sv._read_setting('probe', dict(zip('DULR', problem.frame)),
                                           sv.frame_stack_shape(problem.frame), sample, case.order,
                                           (problem.V, problem.H), sv._PROBE_GRAPH, (problem.D_dot, problem.L_dot))
''', 'test_sampling_variables: _read_setting takes C (S2)')

F.write()
