# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``backend.sampling.sampling_variables`` on a corewise point ``(B, G)``: one basis on each edge.

1. **By definition** (`TestByDefinition`): every name a corewise call accepts against the reference module on the
   frame ``(B, G, G, G)``, through the table of ``SAMPLE_VARIABLES.md`` section 9 (``nu`` is the reference's ``nu_L``,
   ``eta_dot`` its ``eta_D_dot``, ...), with ``K = ()`` and, element by element, ``K = (2,)``; and ``JtJp`` equals ``g``
   with ``Jp`` held as ``r``.
2. **Against the manifold call** (`TestAgainstTheManifoldCall`): at the point's cores (``fv_point_cores``), the corewise
   ``nu`` is the manifold ``nu_L``, ``eta`` is ``eta_D``, and ``z``, ``mu`` and ``Kp`` are the manifold call's.
3. **The derived graph** (`TestTheDerivedGraph`): the rename table (in the docstring too); no corewise row reads ``U``,
   ``R``, ``V``, ``H``, ``Vc`` or a frame node, or needs ``coordinates``; the two import-time assertions (a rename that
   would land on a surviving name raises; every public name is reachable); the names a corewise call accepts are
   section 9's, and a name with a basis is unknown there; ``coordinates`` raises.
4. **Each sweep once** (`TestEachSweepOnce`): the step counts of ``('z', 'g')`` and ``('Kp',)``, derived by hand.
5. **Held variables** (`TestHeld`): a held ``nu`` of the corewise sizes passes, one of the manifold ``nu``'s sizes
   (the ``R`` cores) raises.

numpy only.
"""
import os
import re
import sys
import unittest

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sdef
import t3toolbox.backend.sampling.sampling_variables as sv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sampling_definitions as defs
import test_sampling_graph as tsg
import test_sampling_variables as tsv

TOL = 1e-10
SECTION_9 = {'nu': 'nu_L', 'eta': 'eta_D', 'nu_tilde': 'nu_L_tilde', 'eta_tilde': 'eta_D_tilde', 'nu_dot': 'nu_L_dot',
             'eta_dot': 'eta_D_dot', 'nu_tilde_dot': 'nu_L_tilde_dot', 'eta_tilde_dot': 'eta_D_tilde_dot'}
NAMES = ('xi', 'mu', 'nu', 'eta', 'z', 'r', 'f', 'r_block_norm_sq', 'y_norm_sq', 'y_block_norm_sq', 'w_tilde',
         'xi_tilde', 'mu_tilde', 'nu_tilde', 'eta_tilde', 'V_tilde', 'H_tilde', 'g', 'xi_dot', 'mu_dot', 'nu_dot',
         'eta_dot', 'Jp', 'Jp_norm_sq',
         'xi_tilde_dot', 'mu_tilde_dot', 'nu_tilde_dot', 'eta_tilde_dot', 'V_tilde_dot', 'H_tilde_dot', 'Kp',
         'JtJp_seed', 'JtJp')
WITH_K = ('xi_dot', 'mu_dot', 'nu_dot', 'eta_dot', 'Jp', 'Jp_norm_sq', 'xi_tilde_dot', 'mu_tilde_dot', 'nu_tilde_dot',
          'eta_tilde_dot', 'V_tilde_dot', 'H_tilde_dot', 'Kp', 'JtJp_seed', 'JtJp')


def corewise(problem, case, names, core_directions=None, **extra):
    y, block = problem.blocks('probe', case)
    core_directions = (problem.D_dot, problem.G_dot) if core_directions is None else core_directions
    return sv.sampling_variables('probe', (problem.D, problem.G), problem.input_jets(case), names, order=case.order,
                                 y=y, block_weight=block, core_directions=core_directions, **extra)


def reference(problem, case, name, core_directions):
    """The reference on the frame ``(B, G, G, G)``: the frame's form of a direction there is its raw form."""
    y, _ = problem.data('probe', case)
    block = problem.block_weight('probe', case)             # the reference takes the blocks themselves
    B, G = problem.D, problem.G
    return getattr(sdef, SECTION_9.get(name, name))('probe', (B, G, G, G), problem.input_jets(case), None, case.order,
                                                     y=y, block_weight=block, coordinates=core_directions,
                                                     core_directions=core_directions, centers=(B, G))


def element(name, value, k, lead):
    if name not in WITH_K:
        return value
    return tsv.element(name, value, k, lead)


class TestByDefinition(unittest.TestCase):

    def test_every_name_against_the_reference(self):
        self.assertEqual(sv._public(sv._PROBE_COREWISE_GRAPH), NAMES)
        for problem_name, make in tsv.PROBLEMS:
            problem = make()
            for label, core_directions in (('K=()', (problem.D_dot, problem.G_dot)),
                                           ('K=(2,)', tsv.stacked_core_directions(problem))):
                stacked = label != 'K=()'
                for case in defs.JET_CASES:
                    got = dict(zip(NAMES, corewise(problem, case, NAMES, core_directions)))
                    lead = case.m + len(problem.W)
                    for k in (range(2) if stacked else (0,)):
                        direction = tsv.direction(core_directions, k) if stacked else core_directions
                        for name in NAMES:
                            expected = reference(problem, case, name, direction)
                            value = element(name, got[name], k, lead) if stacked else got[name]
                            with self.subTest(problem=problem_name, K=label, jets=case.label, k=k, name=name):
                                for a, b in zip(tsv.arrays_of(value), tsv.arrays_of(expected)):
                                    self.assertLessEqual(defs.relative_error(a, b), TOL)

    def test_JtJp_is_g_with_Jp_held_as_r(self):
        """The corewise twins are derived through the rename: ``JtJp[k]`` is the corewise ``g`` with ``Jp[k]`` held
        as ``r``, per element of a stack of two directions."""
        for problem_name, make in tsv.PROBLEMS:
            problem = make()
            core_directions = tsv.stacked_core_directions(problem)
            for case in defs.JET_CASES:
                Jp, JtJp = corewise(problem, case, ('Jp', 'JtJp'), core_directions)
                lead = case.m + len(problem.W)
                for k in range(2):
                    _, block = problem.blocks('probe', case)
                    (g,) = sv.sampling_variables('probe', (problem.D, problem.G), problem.input_jets(case), ('g',),
                                                 order=case.order, block_weight=block,
                                                 held=sv.HeldVariables(r=tsv.element('Jp', Jp, k, lead)))
                    with self.subTest(problem=problem_name, jets=case.label, k=k):
                        for a, b in zip(tsv.arrays_of(g), tsv.arrays_of(tsv.element('JtJp', JtJp, k, lead))):
                            self.assertLessEqual(defs.relative_error(a, b), TOL)


class TestAgainstTheManifoldCall(unittest.TestCase):

    def test_at_the_base_point(self):
        """At a frame of a Tucker tensor train with its centers (``t3_orthogonal_representations``), the corewise
        point ``(D, G)`` is the frame's base point: the corewise ``nu`` is the manifold ``nu_L``, ``eta`` is ``eta_D``;
        ``mu`` (but at bond ``d``, which the frame's sweep reaches through ``L[d-1]``), ``z`` (through ``Vc`` on the
        frame, through ``D`` on the point) and ``Kp`` (a raw direction at the base point, in both) are the same."""
        import t3toolbox.tucker_tensor_train as t3
        import t3toolbox.backend.algebra.fv_conversions as fvc
        import t3toolbox.backend.algebra.fv_operations as fvo
        pairs = (('nu', 'nu_L'), ('eta', 'eta_D'), ('mu', 'mu'), ('z', 'z'), ('Kp', 'Kp'), ('nu_dot', 'nu_L_dot'),
                 ('eta_tilde', 'eta_D_tilde'))
        for problem_name, make in tsv.PROBLEMS:
            problem = make()
            rng = np.random.default_rng(3)
            np.random.seed(3)
            ranks = tuple(A.shape[0] for A in problem.L) + (problem.L[-1].shape[-1],)
            x = t3.TuckerTensorTrain.randn(problem.shape, tuple(B.shape[0] for B in problem.D), ranks) * 7.0
            frame, centers = fvc.t3_orthogonal_representations(x.data, left_boundary=None, right_boundary=None)
            point = fvo.fv_point_cores(frame, centers)
            directions = tuple(tuple(rng.standard_normal(A.shape) for A in cores) for cores in point)
            for case in defs.JET_CASES:
                y, block = problem.blocks('probe', case)
                sample = problem.input_jets(case)
                arguments = dict(order=case.order, y=y, block_weight=block, core_directions=directions)
                got = sv.sampling_variables('probe', point, sample, [a for a, _ in pairs], **arguments)
                manifold = sv.sampling_variables('probe', frame, sample, [b for _, b in pairs], centers=centers,
                                                 **arguments)
                for (name, _), a, b in zip(pairs, got, manifold):
                    if name == 'mu':
                        a, b = a[:-1], b[:-1]
                    with self.subTest(problem=problem_name, jets=case.label, name=name):
                        for x_, y_ in zip(tsv.arrays_of(a), tsv.arrays_of(b)):
                            self.assertLessEqual(defs.relative_error(x_, y_), 1e-9)

    def test_a_point_stands_for_the_frame_B_G_G_G(self):
        """A corewise point ``(B, G)`` is a short way of writing the frame ``(B, G, G, G)`` with the centers
        ``(B, G)``: the call at that frame, the direction given as ``coordinates``, gives the same variables (end bonds
        wider than 1, both closed with ones and open). So the arguments of a corewise call have a frame's types, and a
        refusal names what the caller wrote: the point's ``frame.G``, never a store it did not pass."""
        import t3toolbox.tucker_tensor_train as t3
        rng = np.random.default_rng(5)
        np.random.seed(5)
        shape = (4, 5, 6)
        B, G = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (2, 2, 3, 2)).data
        ww = [rng.standard_normal((3, N)) for N in shape]
        y = [rng.standard_normal((3, N)) for N in shape]
        dB, dG = (tuple(rng.standard_normal(A.shape) for A in cores) for cores in (B, G))
        names = ('z', 'mu', 'nu', 'eta', 'Jp', 'g', 'JtJp')
        got = sv.sampling_variables('probe', (B, G), ww, names, y=y, core_directions=(dB, dG))
        want = sv.sampling_variables('probe', (B, G, G, G), ww, names, y=y, coordinates=(dB, dG), centers=(B, G))
        for name, a, b in zip(names, got, want):
            with self.subTest(name=name):
                for x_, y_ in zip(tsv.arrays_of(a), tsv.arrays_of(b)):
                    self.assertLessEqual(defs.relative_error(x_, y_), 1e-13)
        legs = dict(left_boundary=None, right_boundary=None)
        (z,) = sv.sampling_variables('probe', (B, G), ww, ('z',), **legs)
        (z_frame,) = sv.sampling_variables('probe', (B, G, G, G), ww, ('z',), centers=(B, G), **legs)
        for a, b in zip(z, z_frame):
            self.assertLessEqual(defs.relative_error(a, b), 1e-13)
        with self.assertRaisesRegex(ValueError, r'right_boundary and frame\.G\[2\] disagree on rL\[3\]'):
            sv.sampling_variables('probe', (B, G), ww, ('z',), right_boundary=np.ones(3))
        wide = dG[:2] + (np.concatenate([dG[2], dG[2][..., :1]], axis=-1),)     # bond d of G_dot, one more
        with self.assertRaisesRegex(ValueError, r"core_directions\.G_dot\[2\] has shape \(3, 2, 3\), where the point's "
                                                r'TT core G\[2\] has the axes \(3, 2, 2\)$'):
            sv.sampling_variables('probe', (B, G), ww, ('Jp',), core_directions=(dB, wide))


class TestTheDerivedGraph(unittest.TestCase):

    def test_the_rename_table(self):
        rows = tsg.doc_table('| On a manifold frame | On a corewise point |')
        self.assertEqual({tsg.names_of(a)[0]: tsg.names_of(b)[0] for a, b in rows}, sv._COREWISE_RENAME)
        made = set(sv._made(sv._PROBE_COREWISE_GRAPH))
        for rule in sv._PROBE_COREWISE_GRAPH:
            with self.subTest(name=rule.name):
                self.assertFalse(set(rule.reads) & {'U', 'R', 'V', 'H', 'Vc'})
                self.assertFalse(any(read.startswith('_frame.') for read in rule.reads))
                self.assertNotIn('coordinates', rule.needs)
                self.assertNotIn('_manifold', rule.needs)
                self.assertNotIn('centers', rule.needs)                             # a point is given its cores
                self.assertNotIn(rule.name, sv._COREWISE_RENAME)                     # every name renamed
                self.assertTrue(set(rule.reads) <= made | {'D', 'L', 'G'} | sv._ARGUMENTS)
        self.assertEqual({r.name for r in sv._PROBE_COREWISE_GRAPH if r.name.startswith('_Jp.')} | {'JtJp_seed'},
                         {sv._twin(n) for n in sv._JP_PATHS['probe', '_corewise']})
        jtjp = [r for r in sv._PROBE_COREWISE_GRAPH if r.name == 'JtJp']
        # the direction's route, then the routes from a held Jp and from a held JtJp_seed
        self.assertEqual([r.needs for r in jtjp], [frozenset({'core_directions'}), frozenset({sv._HELD_JP}),
                                                   frozenset({sv._HELD_SEED})])

    def test_the_import_time_assertions(self):
        """A rename that would land on a name a surviving row keeps raises; every public name is reachable with
        ``core_directions`` and data (asserted at import, and again here)."""
        colliding = sv._PROBE_ROWS + (sv.Rule('nu', ('right', 'nu_step'), ('L', 'xi'), sv._NONE, False,
                                                ('b_right',)),)
        with self.assertRaisesRegex(RuntimeError, "the corewise rename of 'nu_L' lands on the surviving 'nu'"):
            sv._corewise(colliding, 'probe')
        # no surviving probe row needs coordinates today; a later one (a route reading only D, L and data) must come
        # out needing core_directions, the one form of a direction at a corewise point
        later = sv._PROBE_ROWS + (sv.Rule('later', ('whole', 'identity_step'), ('z',), sv._VAR, True),)
        self.assertEqual([r.needs for r in sv._corewise(later, 'probe') if r.name == 'later'], [sv._COR])
        for name in sv._public(sv._PROBE_COREWISE_GRAPH):
            with self.subTest(name=name):
                sv._closure('probe', (name,), frozenset(), frozenset({'_corewise', 'y', 'core_directions'}))

    def test_a_name_with_a_basis_is_unknown_and_coordinates_raises(self):
        problem = defs.small()
        for name in ('nu_L', 'eta_D', 'nu_L_dot', 'eta_D_tilde_dot', 'xi_U_dot', 'mu_R_dot', 'nu_L_tilde'):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, r"unknown variable %r for the probe kind on a corewise call"
                                            % name):
                    sv.sampling_variables('probe', (problem.D, problem.G), problem.ww, (name,))
        with self.assertRaisesRegex(ValueError, 'a corewise point has one form of a direction'):
            sv.sampling_variables('probe', (problem.D, problem.G), problem.ww, ('z',),
                                  coordinates=(problem.D_dot, problem.G_dot))


class TestEachSweepOnce(unittest.TestCase):

    def test_the_step_counts(self):
        """Derived by hand from the corewise graph: one sweep of each family (``nu_step`` makes the one ``nu``)."""
        problem = defs.small()
        d = problem.d
        plain = {'xi_step': d, 'mu_step': d, 'nu_step': d, 'eta_step': d, 'z_step': d, 'r_step': 1}
        adjoint = dict(plain, w_tilde_step=1, xi_tilde_step=d, mu_tilde_step=d, nu_tilde_step=d)
        expected = {
            ('z', 'g'): dict(adjoint, eta_tilde_top_step=d, V_tilde_step=d, H_tilde_step=d, g_step=1),
            ('Kp',): dict(adjoint, xi_dot_step=d, mu_dot_step=d, nu_dot_step=d, eta_dot_step=d, xi_tilde_dot_step=d,
                          mu_tilde_dot_step=d, nu_tilde_dot_step=d, eta_tilde_dot_top_step=d, V_tilde_dot_step=d,
                          H_tilde_dot_step=d, g_step=1),
        }
        for want, counts in expected.items():
            with self.subTest(want=want):
                with tsg.CountingSteps() as steps:
                    corewise(problem, defs.LINE_1, want)
                self.assertEqual(steps.counts(), counts)


class TestHeld(unittest.TestCase):

    def test_a_held_nu_has_the_corewise_sizes(self):
        """On a frame whose ``L`` and ``R`` bonds differ, the corewise ``nu`` has the ``L`` (= ``G``) sizes: one of
        those passes, and the manifold ``nu`` (the ``R`` sizes) raises."""
        problem = tsv.tails_one_axis()
        nu_L, nu = sv.sampling_variables('probe', problem.frame, problem.ww, ('nu_L', 'nu'), centers=problem.centers)
        (eta,) = sv.sampling_variables('probe', (problem.D, problem.G), problem.ww, ('eta',),
                                       held=sv.HeldVariables(nu=nu_L))
        (eta_D,) = sv.sampling_variables('probe', problem.frame, problem.ww, ('eta_D',), centers=problem.centers)
        for a, b in zip(eta, eta_D):
            self.assertLessEqual(defs.relative_error(a, b), TOL)
        with self.assertRaisesRegex(ValueError, re.escape('the held nu[0] has shape (3, 3); expected (3, 2)')):
            sv.sampling_variables('probe', (problem.D, problem.G), problem.ww, ('eta',), held=sv.HeldVariables(nu=nu))


if __name__ == '__main__':
    unittest.main()
