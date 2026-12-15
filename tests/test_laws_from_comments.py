# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The transformation laws on the 78 sampling functions, with each argument and each result moved as the space of
its signature comment says (``_laws_from_comments.py``): a comment's space is tested.

The 78 are the 42 transposes of ``test_transposes_typed.py`` and the 36 forwards and tangents of
``test_sampling_typed.py``. Those two files apply the laws with every mover written by hand. Here the callables and
the arguments are theirs (each of their ``assert_law`` calls is recorded, not run), and the movers come from the
comments of the library function behind each callable:

- **the law** (`TestTheLawsFromTheComments`): move the arguments by their declared spaces, and the result moves by
  its own; and the movers so derived are the hand-written ones, argument by argument;
- **where a comment declares no space**, the space is supplied by ``SUPPLIED`` below, with the reason: that table is
  what the comments do not yet say. ``CENSUS`` holds how many of the 78 need a row, by reason; both can only change
  deliberately (`TestWhatTheCommentsDoNotSay`);
- **a wrong space fails** (`TestAWrongSpaceFails`), and one array of a per-mode space moves as the stack of its
  modes (`TestTheMoversOfOneArray`).

The movers act on the values the hand-written callables take and return: ragged arrays, which the callables pack
for the uniform layer and wrap for the frontend, and a dense tensor for the CP factors of an ambient transpose. So
what is tested of a uniform or a frontend function is its declared space, not its declared layout (that is test
mode's, ``_comment_test_mode.py``).

Homogeneity tests: necessary, not sufficient; the dense oracles stay the primary tests. numpy only.
"""
import collections
import re
import unittest
import unittest.mock

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.backend.sampling.ut3_sampling as ut3s
import t3toolbox.backend.sampling.utv_sampling as utvs
from t3toolbox.tangent_vectors import T3Frame, T3Tangent
from t3toolbox.tucker_tensor_train import TuckerTensorTrain
from t3toolbox.uniform_tangent_vectors import UT3Frame, UT3Tangent
from t3toolbox.uniform_tucker_tensor_train import UniformTuckerTensorTrain

import test_sampling_typed as forwards_by_hand
import test_transposes_typed as transposes_by_hand
from _laws_from_comments import declared_spaces, mover
from _typing_laws import InputLaw, JetLaw, law_error

KINDS = ('probe', 'apply', 'entries')
BACKEND = transposes_by_hand.BACKEND      # kind -> its backend module
CLASSES = {c.__name__: c for c in (TuckerTensorTrain, UniformTuckerTensorTrain, T3Frame, UT3Frame, T3Tangent,
                                   UT3Tangent)}

# The transposes, in the order of test_transposes_typed.families: (owner, name, base, directions). Each callable
# there takes (base, sample, c, directions): the last two columns say which parameters the base and the directions
# are (None: not an argument of this function).
TRANSPOSES = (
    (None,                     'tv_%s_transpose',           'frame', None),                # None: BACKEND[kind]
    (None,                     't3_%s_corewise_transpose',  'x',     None),
    (None,                     't3_%s_corewise_hessian',    'x',     'core_directions'),
    (utvs,                     'utv_%s_transpose',          'frame', None),
    (ut3s,                     'ut3_%s_corewise_transpose', 'x',     None),
    (ut3s,                     'ut3_%s_corewise_hessian',   'x',     'core_directions'),
    (T3Frame,                  '%s_transpose',              'self',  None),
    (UT3Frame,                 '%s_transpose',              'self',  None),
    (TuckerTensorTrain,        '%s_corewise_transpose',     'self',  None),
    (TuckerTensorTrain,        '%s_corewise_hessian',       'self',  'core_directions'),
    (UniformTuckerTensorTrain, '%s_corewise_transpose',     'self',  None),
    (UniformTuckerTensorTrain, '%s_corewise_hessian',       'self',  'core_directions'),
    (None,                     't3_%s_ambient_transpose',   None,    None),
    (TuckerTensorTrain,        '%s_ambient_transpose',      None,    None),
)

RECEIVER = 'the receiver has no comment'
FRAME = 'the frame has no space'
UNWRITTEN = 'no space is written'
PROSE = 'the space is in prose the reader cannot recover'
UNREAD = 'the return has no annotation, so its comment is not read'
REAL = 'ℝ on an entries value: it says neither measurement nor dual'

# What the comments do not say: (functions, target, declared, space, reason). A row supplies the space of a target
# (a parameter, or '->' the return) of the functions whose qualified name its pattern matches, where the comment
# declares what the third column says (None: no space).
SUPPLIED = (
    (r'(Uniform)?TuckerTensorTrain\.|U?T3(Frame|Tangent)\.', 'self',        None, 'X',      RECEIVER),
    (r'u?tv_',                                               'frame',       None, 'X',      FRAME),
    (r'utv_\w+_transpose$',                                  '->',          None, 'X*',     UNREAD),
    (r'utv_(probe|apply|entries)$',                          'coordinates', None, 'X',      PROSE),
    (r'UT3Tangent\.apply$',                                  'ww',          None, 'P⊗V_i',  PROSE),
    (r'T3(Frame|Tangent)\.',                                 'ww',          None, 'P⊗V_i',  UNWRITTEN),
    (r'U?T3Frame\.',                                         'c',           None, 'Y',      UNWRITTEN),
    (r'U?T3Frame\.',                                         '->',          None, 'X*',     UNWRITTEN),
    (r'T3Tangent\.',                                         '->',          None, 'Y*',     UNWRITTEN),
    (r'.*entries',                                           'c',           'ℝ',  'Y',      REAL),
    (r'.*entries',                                           '->',          'ℝ',  'Y*',     REAL),
)

# How many of the 78 need a row of SUPPLIED for each reason (a function may need several), and how many need none.
DERIVED = 'every mover is derived from the comments'
CENSUS = {DERIVED: 20, RECEIVER: 36, REAL: 23, FRAME: 12, UNWRITTEN: 9, PROSE: 4, UNREAD: 3}

# The hand-written tests whose assert_law calls are recorded: (module, test case, method, 0 the transposes | 1 the
# forwards and tangents, whether it is the jet law).
INPUT_TRANSPOSES = (transposes_by_hand, 'TestTheInputLaw', 'test_all_42', 0, False)
JET_TRANSPOSES = (transposes_by_hand, 'TestTheJetLaw', 'test_the_24_with_jets', 0, True)
INPUT_FORWARDS = (forwards_by_hand, 'TestTheForwardsAndTangents', 'test_the_input_law_on_all_36', 1, False)
JET_FORWARDS = (forwards_by_hand, 'TestTheForwardsAndTangents', 'test_the_jet_law_on_the_24_with_jets', 1, True)


def the_78(kind):                 # the transposes, the forwards and tangents: each [(function, targets)]
    """The library functions behind the hand-written callables of one kind, in their order, each with the parameter
    every argument of its callable is: ``(base, sample, c, directions)`` of the 14 transposes, ``(base, sample,
    direction)`` of the 12 forwards and tangents."""
    sample = 'index' if kind == 'entries' else 'ww'
    transposes = [(getattr(owner or BACKEND[kind], name % kind), (base, sample, 'c', directions))
                  for owner, name, base, directions in TRANSPOSES]
    forwards = []
    for name, base, direction, _ in forwards_by_hand.forwards_and_tangents(kind, ()):
        owner, _, method = name.rpartition('.')
        if owner:
            function, base = getattr(CLASSES[owner], method), 'self'
            direction = {None: None, 'core': 'core_directions', 'coordinates': 'self'}[direction]
        else:
            function = getattr({'ut3': ut3s, 'utv': utvs}.get(name.split('_')[0], BACKEND[kind]), name)
            base = {'point': 'x', 'frame': 'frame'}[base]
            direction = {None: None, 'core': 'core_directions', 'coordinates': 'coordinates'}[direction]
        forwards.append((function, (base, sample, direction)))
    return transposes, forwards


def spaces_of(function, targets):         # {target: space}, {target: the row of SUPPLIED that gave it}
    """The spaces of ``targets`` and of the return: declared by the function's comments, or supplied."""
    declared, spaces, supplied = declared_spaces(function), {}, {}
    for target in [t for t in targets if t is not None] + ['->']:
        rows = [row for row in SUPPLIED if re.match(row[0], function.__qualname__) and row[1] == target
                and row[2] == declared.get(target)]
        if rows:
            spaces[target], supplied[target] = rows[0][3], rows[0]
        elif target in declared:
            spaces[target] = declared[target]
    return spaces, supplied


def recorded(module, case, method, table, jets):     # [(kind, law, function, targets, f, args, moved_args, move_out)]
    """Every ``assert_law`` call of a hand-written test method, recorded and not run, with its kind, its law, and the
    library function behind its callable ``f``."""
    calls, case = [], getattr(module, case)(method)
    with unittest.mock.patch.object(module, 'assert_law', lambda test, *call, **rtol: calls.append(call)):
        case.setUp()
        getattr(case, method)()
    rows = [(kind, law) + row
            for order, ell in (module.JET_ORDERS.items() if jets else [(None, None)])
            for law in [JetLaw(order, ell) if jets else case.law]
            for kind in (('probe', 'apply') if jets else KINDS)
            for row in the_78(kind)[table] if not (jets and '_ambient_' in row[0].__name__)]     # no jets: vacuous
    if len(rows) != len(calls):
        raise AssertionError('%s records %d calls of assert_law; %d expected' % (method, len(calls), len(rows)))
    return [row + call for row, call in zip(rows, calls)]


def same(value):
    return value


def moved_by(spaces, kind, law, args, targets):     # the args moved, the mover of the result
    """``args`` (of a hand-written callable; ``targets`` says which parameter of the library function each one is)
    moved under ``law`` as ``spaces`` says, and how the result moves."""
    move = {target: mover(space, law, kind, index=args[1] if kind == 'entries' else None)
            for target, space in spaces.items()}
    return tuple(move.get(target, same)(value) for target, value in zip(targets, args)), move['->']


class TestTheLawsFromTheComments(unittest.TestCase):

    def check(self, *hand_written):
        for kind, law, function, targets, f, args, hand_moved, hand_move_out in recorded(*hand_written):
            with self.subTest(law=type(law).__name__, kind=kind, function=function.__qualname__):
                spaces, _ = spaces_of(function, targets)
                moved, move_out = moved_by(spaces, kind, law, args, targets)
                with safety.unsafe():     # a moved frame is not orthonormal; the maps are metric-free
                    out, out_of_moved = f(*args), f(*moved)
                self.assertLessEqual(law_error(same, (out,), (out_of_moved,), move_out), 1e-11)    # the law
                for target, derived, by_hand in zip(targets, moved, hand_moved):       # the hand-written movers agree
                    if target is not None:
                        self.assertLessEqual(law_error(same, (derived,), (by_hand,), same), 1e-14, target)
                self.assertLessEqual(law_error(same, (out,), (move_out(out),), hand_move_out), 1e-14, '->')

    def test_the_input_law_on_the_42_transposes(self):
        self.check(*INPUT_TRANSPOSES)

    def test_the_jet_law_on_the_24_transposes_with_jets(self):
        self.check(*JET_TRANSPOSES)

    def test_the_input_law_on_the_36_forwards_and_tangents(self):
        self.check(*INPUT_FORWARDS)

    def test_the_jet_law_on_the_24_forwards_and_tangents_with_jets(self):
        self.check(*JET_FORWARDS)


class TestWhatTheCommentsDoNotSay(unittest.TestCase):

    def test_the_78_are_the_hand_written_78(self):
        transposes, forwards = zip(*[the_78(kind) for kind in KINDS])
        self.assertEqual({function for table in transposes for function, _ in table},
                         {getattr(owner, name) for owner, name in transposes_by_hand.FORTY_TWO})
        self.assertEqual(len({function for table in forwards for function, _ in table}), 36)

    def test_the_census_and_every_row_is_needed(self):
        census, used = collections.Counter(), set()
        for kind in KINDS:
            for function, targets in sum(the_78(kind), []):
                rows = set(spaces_of(function, targets)[1].values())
                census.update({row[4] for row in rows} or {DERIVED})
                used |= rows
        self.assertEqual(dict(census), CENSUS)
        self.assertEqual(used, set(SUPPLIED))            # a row that no function needs any more is to be removed


class TestTheMoversOfOneArray(unittest.TestCase):
    """One array of a per-mode space is the stack of its modes (the uniform form), under both laws."""

    def test_the_stack_of_the_modes_moves_as_the_modes(self):
        rng = np.random.default_rng(0)
        z = [rng.standard_normal((3, 2, 5, 4)) for _ in range(3)]             # d = 3 modes, each F+W+(N,)
        for law in (JetLaw((2, 1), (0.7, 1.9)), InputLaw([0.5 + rng.random(4) for _ in range(3)])):
            for space in ('P⊗V_i*', 'P*⊗V_i', 'P*⊗V_i flipped'):
                with self.subTest(law=type(law).__name__, space=space):
                    move = mover(space, law)
                    self.assertGreater(law_error(same, (z,), (move(z),), same), 1e-3)           # it moves
                    np.testing.assert_allclose(move(np.stack(z)), np.stack(move(z)), rtol=1e-15)


class TestAWrongSpaceFails(unittest.TestCase):
    """The law fails at O(1) when one space is replaced: what a comment declares is tested."""

    WRONG = (
        (INPUT_TRANSPOSES, 't3_probe_corewise_transpose',   'c',           'P⊗V_i*'),  # c read as a measurement
        (JET_TRANSPOSES,   't3_apply_corewise_transpose',   'c',           'P'),       # a dual jet read as a jet
        (INPUT_FORWARDS,   'tv_probe',                      'coordinates', 'X*'),      # coordinates read as their dual
        (JET_FORWARDS,     't3_apply',                      '->',          'P*'),      # a jet read as a dual jet
        (INPUT_FORWARDS,   't3_probe',                      'x',           'ℝ'),       # the point not moved
        (INPUT_FORWARDS,   'tv_probe',                      'frame',       'ℝ'),       # FRAME: the frame not moved
        (INPUT_FORWARDS,   't3_entries',                    '->',          'ℝ'),       # REAL: ℝ, as it is declared
        (INPUT_TRANSPOSES, 't3_entries_corewise_transpose', 'c',           'ℝ'),       # REAL
    )

    def test_each_fails(self):
        for hand_written, name, target, space in self.WRONG:
            kind, law, function, targets, f, args = next(
                call[:6] for call in recorded(*hand_written) if call[2].__qualname__ == name)
            spaces = dict(spaces_of(function, targets)[0])
            self.assertNotEqual(spaces[target], space)
            spaces[target] = space
            moved, move_out = moved_by(spaces, kind, law, args, targets)
            with self.subTest(function=name, target=target, space=space):
                self.assertGreater(law_error(f, args, moved, move_out), 1e-3)


if __name__ == '__main__':
    unittest.main()
