# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The engine's table of variables against the dense reference's annotations.

What a sampling variable is (its form and its shape at a setting) is stated twice: by the engine's table
(``_SHAPES``, ``_KIND_SHAPES``, ``_shape``, ``_expected`` in ``backend/sampling/sampling_variables.py``) and by the
return annotation of the function of that name in ``backend/reference/sampling_definitions.py``. Here the two are held
to each other: for each kind, each public variable of the kind's graph and each setting, arrays of the shapes the
table gives are matched against the reference's return pattern, with the sizes bound from the reference's own
arguments (a frame, the raw direction for ``rG``, the boundary arguments for the open legs). The layout is ragged with
no stack ``C`` (the reference has none), the ends closed and each open, the direction in the raw form and in the
frame's form, at sizes that differ from each other. The numbers of the two are compared elsewhere
(``test_sampling_variables.py``, ``test_sampling_definitions.py``); this compares the statements.
"""
import itertools
import typing
import unittest

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sdef
import t3toolbox.backend.sampling.sampling_variables as sv
from t3toolbox.backend.base.type_patterns import _annotation_pattern, match_types, signature_patterns

# Sizes that differ from each other, so that a family read in the place of another shows. The point's bonds rG are
# rL's but at bond d, where they are rR's (rL[d] != rR[d]).
d, W = 3, (2,)
N, nD, nU = (5, 6, 7), (2, 3, 4), (3, 4, 2)
rL, rR = (2, 3, 4, 5), (3, 2, 5, 6)
rG = rL[:-1] + rR[-1:]
SIZES = dict(rL=rL, rR=rR, rG=rG, nD=nD, nU=nU, N=N)
JETS = {'probe': ((1,), ((2,), (1,), (3,))), 'apply': ((1,), ((2,), (1,), (3,))), 'entries': ((), ((),) * d)}
LEGS = {'closed': (), 'left open': (('L', rL[0]),), 'right open': (('R', rR[d]),),
        'both open': (('L', rL[0]), ('R', rR[d]))}
FORMS = {'raw direction': False, "the frame's direction": True}     # the table's frame_dot: no core_directions

# The table's public names that are not compared, and why.
NOT_COMPARED = {
    'nu_dot': "a corewise point's name: the reference's corewise point is the frame (B, G, G, G), under the "
              "manifold names",
    'eta_dot': 'as nu_dot',
    'nu_tilde_dot': 'as nu_dot',
    'eta_tilde_dot': 'as nu_dot',
}
TYPE_OF_Z = ('z', 'r', 'w_tilde', 'Jp', 'JtJp_seed')                         # a value: its form goes by the kind
SUMS_AND_PAIRS = ('f', 'r_block_norm_sq', 'Jp_norm_sq', 'y_norm_sq', 'y_block_norm_sq', 'g', 'JtJp', 'Kp')   # beside the table


def _table_names():
    """Every public name the table states a shape of."""
    rows = set(sv._SHAPES) | {name for table in sv._KIND_SHAPES.values() for name in table}
    return {name for name in rows if not name.startswith('_')} | set(SUMS_AND_PAIRS)


def _compared(kind):
    """The names compared for a kind: the public variables of its graph on a manifold frame. ``'w'`` is the sample
    (the entries kind's one-hot vectors), which the table has no row of."""
    return [name for name in sv._names(kind, '_manifold') if name != 'w' and name not in NOT_COMPARED]


def _zeros(shapes):
    """Arrays of the shapes ``_expected`` gives: a shape, or nested tuples of shapes."""
    if all(isinstance(n, int) for n in shapes):
        return np.zeros(shapes)
    return tuple(_zeros(s) for s in shapes)


class TestTheTableAgainstTheReference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.frame = ([np.zeros((nD[i], N[i])) for i in range(d)],
                     [np.zeros((rL[i], nU[i], rR[i + 1])) for i in range(d)],
                     [np.zeros((rL[i], nD[i], rL[i + 1])) for i in range(d)],
                     [np.zeros((rR[i], nD[i], rR[i + 1])) for i in range(d)])
        cls.core_directions = ([np.zeros((nD[i], N[i])) for i in range(d)],
                               [np.zeros((rG[i], nD[i], rG[i + 1])) for i in range(d)])     # binds rG

    def test_every_name_of_the_table_is_compared_or_listed(self):
        compared = set().union(*(_compared(kind) for kind in sv._KINDS))
        self.assertEqual(_table_names() - compared, set(NOT_COMPARED))
        self.assertFalse(compared - _table_names())

    def test_the_shapes_of_the_table_fit_the_reference(self):
        for kind, (legs_name, legs), (form, frame_dot) in itertools.product(sv._KINDS, LEGS.items(), FORMS.items()):
            order, F_in = JETS[kind]
            F = tuple(n + 1 for n in order)
            setting = sv._Setting(d=d, order=order, box=F, F_in=F_in, W=W, C=(), sizes=SIZES, kind=kind,
                                  frame_dot=frame_dot, legs=legs)
            given = dict(F=F, W=W, F_leaf=tuple(tuple(map(min, a, F)) for a in F_in))
            given['D'] = (d,) if kind == 'probe' else ()        # the block sums: one row of slots for each mode
            if kind != 'probe':
                given['edge'] = ()                  # the reference's one array of apply and entries has no edge
            for name in _compared(kind):
                with self.subTest(kind=kind, legs=legs_name, form=form, name=name):
                    function = getattr(sdef, name)
                    returned = typing.get_type_hints(function, include_extras=True)['return']
                    parameters = signature_patterns(function)
                    s = match_types(
                        'the table against sampling_definitions.%s' % name, given=given,
                        frame=(self.frame, parameters['frame']),
                        core_directions=(self.core_directions, parameters['core_directions']),
                        incoming_left=('open' if 'L' in dict(legs) else 'ones', parameters['incoming_left']),
                        incoming_right=('open' if 'R' in dict(legs) else 'ones', parameters['incoming_right']),
                        table=(_zeros(sv._expected(name, setting)), _annotation_pattern(returned, vars(sdef))))
                    if name in TYPE_OF_Z:               # the reference's note: probe d arrays, apply and entries one
                        self.assertEqual(s.took['table'].startswith('len=d,'), kind == 'probe', s.took['table'])
                    if name == 'nu_L_dot':              # its note: q[d] by the form of the direction
                        self.assertEqual(s['q'][1:], rL[1:-1] + ((rL if frame_dot else rR)[-1],))


if __name__ == '__main__':
    unittest.main()
