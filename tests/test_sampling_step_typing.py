"""The sampling engine's steps are well typed: every row of every graph, statically, against the declared legs.

A row runs a step at site ``i``; a step's terms are contraction strings. ``_step_typing`` reads the strings, gives each
operand the legs the engine's tables declare for the name the row reads, and checks that every summed letter joins a
``-`` leg with a ``+`` leg of one edge in one basis, that the result has the legs declared for what the row makes, and
that each term is linear in the seed and in the direction as the result is. Nothing is run: the check reads the graphs
(plain data) and the source of the steps.
"""
import unittest

import t3toolbox.backend.sampling.sampling_variables as sv

import _step_typing as st

# The steps that are not a contraction, so a row running one is not typed. A row with any other step is typed.
NOT_A_CONTRACTION = {
    'identity_step':      'a route: the value another node makes, unchanged',
    'r_step':             'z - y, a difference',
    'w_tilde_step':       'the data metric M: Y* -> Y and the flip, elementwise',
    'f_step':             'a weighted sum of squares, <r, M r>',
    'r_block_norm_sq_step': 'a weighted sum of squares per block',
    'y_norm_sq_step':     'a weighted sum of squares, <y, M y>',
    'Jp_norm_sq_step':    'a weighted sum of squares, <Jp, M Jp>',
    'g_step':             'the pair of the two families of blocks',
    'close_step':         'bond d closed by b_right, a product and a sum; b_right has no declared legs',
    'close_moving_step':  'two such closings, one with the direction on each side of bond d',
    'mu_close_step':      'mu_step through G[d-1] = Hc[d-1], closed by b_right: the last site only, and b_right has '
                          'no declared legs',
    'xi_gather_step':     "a gather of the core's columns at the grid points; index has no legs",
    'V_scatter_step':     'a scatter-add into the columns at the grid points; index has no legs',
    'w_one_hot_step':     'the one-hot vectors of index',
}

STEPS = st.read_steps()


def is_typed(rule: sv.Rule) -> bool:
    return bool(STEPS[rule.step[1]][1])


class TestEveryRow(unittest.TestCase):

    def test_every_row_is_typed_or_listed(self):
        for (kind, call), graph in sv._GRAPHS.items():
            typed = [rule for rule in graph if is_typed(rule)]
            listed = [rule for rule in graph if rule.step[1] in NOT_A_CONTRACTION]
            with self.subTest(kind=kind, call=call):
                self.assertEqual(len(typed) + len(listed), len(graph))
                self.assertFalse(set(typed) & set(listed))

    def test_the_list_holds_only_steps_with_no_contraction_that_a_row_runs(self):
        used = {rule.step[1] for graph in sv._GRAPHS.values() for rule in graph}
        for step in NOT_A_CONTRACTION:
            with self.subTest(step=step):
                self.assertEqual(STEPS[step][1], ())
                self.assertIn(step, used)

    def test_every_typed_row_is_well_typed(self):
        for (kind, call), graph in sv._GRAPHS.items():
            with self.subTest(kind=kind, call=call):
                errors = [e for rule in graph if is_typed(rule) for e in st.row_errors(kind, call, rule, STEPS)]
                self.assertEqual(errors, [])


R, NONE, COORDINATES = sv.Rule, frozenset(), frozenset({'coordinates'})

# Wrong rows on the probe kind's manifold graph: (what is wrong, the row, a fragment of the message that catches it).
WRONG_ROWS = (
    ('nu_L read where nu is due',
     R('eta', ('site', 'eta_step'), ('mu', 'U', 'nu_L'), NONE, False),
     'letter b joins bond i+1 in R + (U) with bond i+1 in L + (nu_L)'),
    ('mu swept through an R core, the other basis',
     R('mu_tilde', ('left', 'mu_tilde_step'), ('R', 'mu', 'xi', 'xi_tilde'), NONE, False, 'zeros'),
     'letter a joins bond i in L - (mu_tilde) with bond i in R - (R)'),
    ('L and R swapped in the frame dot of eta_D',
     R('_frame.eta_D_dot', ('site', 'eta_dot_step'), ('mu_R_dot', 'L', 'mu', 'H', 'R', '_frame.nu_L_dot', 'nu'),
       COORDINATES, True),
     'letter a joins bond i in R + (mu_R_dot) with bond i in L + (L)'),
    ("the frame's eta, in U, read for z through D",
     R('z', ('site', 'z_step'), ('eta', 'D'), NONE, False),
     'letter i joins Tucker edge i in U - (eta) with Tucker edge i in D - (D)'),
    ('a summed letter joined on two + legs: the trunk eta_D swept where the leaf xi belongs',
     R('mu', ('left', 'mu_step'), ('L', 'eta_D'), NONE, False, ('b_left',)),
     'letter i joins Tucker edge i in D + (L) with Tucker edge i in D + (eta_D)'),
    ('a value where a seed is due: the residual put back without the data metric',
     R('xi_tilde', ('site', 'xi_tilde_step'), ('D', 'r'), NONE, False),
     'letter o joins mode edge i in N + (r) with mode edge i in N + (D)'),
    ('the seed read where the input is due',
     R('V_tilde', ('site', 'V_tilde_step'), ('_eta_tilde_top', 'eta', 'w_tilde', 'w_tilde'), NONE, False),
     'the operands (_eta_tilde_top, w_tilde) are 2 tilde and 0 dot; V_tilde is 1 and 0'),
    ('a tilde where the plain variable belongs',
     R('H_tilde', ('site', 'H_tilde_step'), ('mu_tilde', 'mu_tilde', 'xi_tilde', 'xi', 'nu_tilde', 'nu'), NONE, False),
     'the operands (mu_tilde, xi, nu_tilde) are 2 tilde and 0 dot'),
    ('the result declared in the wrong basis: eta made through U, declared eta_D',
     R('eta_D', ('site', 'eta_step'), ('mu', 'U', 'nu'), NONE, False),
     'the result has legs [Tucker edge i in U -]; [Tucker edge i in D +] are declared'),
    ("the result declared in the wrong basis: a frame's H block made from nu_L",
     R('H_tilde', ('site', 'H_tilde_step'), ('mu_tilde', 'mu', 'xi_tilde', 'xi', 'nu_L_tilde', 'nu_L'), NONE, False),
     'the result has legs [bond i in L -, Tucker edge i in D -, bond i+1 in L +]'),
    ('the frame leaf made from D, not V',
     R('xi_U_dot', ('site', 'xi_dot_step'), ('D', 'w'), COORDINATES, True),
     'the result has legs [Tucker edge i in D -]; [Tucker edge i in U +] are declared'),
)

# Wrong step strings: (what is wrong, the step, the text in its source, the wrong text, a fragment of the message).
WRONG_STRINGS = (
    ('mu_step joins the carry on its output leg', 'mu_step',
     "'PWCa,Caib,P~WCi->PWCb', mu_PWCa", "'PWCb,Caib,P~WCi->PWCa', mu_PWCa",
     'letter b joins bond i in L - (mu) with bond i+1 in L - (L)'),
    ('mu_dot_step: the direction term through the core of the other basis, R not U', 'mu_dot_step',
     "'PWCa,Caib,P~WKCi->PWKCb', mu_PWCa, G_up_Caib", "'PWCa,Caib,P~WKCi->PWKCb', mu_PWCa, G_Caib",
     'letter a joins bond i in L - (mu) with bond i in R - (R)'),
    ('nu_tilde_step: the seed term joins xi_tilde on the wrong leg of the core', 'nu_tilde_step',
     "'Caib,PWKCi,PWCb->PWKCa', G_Caib, xi_tilde_PWCi", "'Caib,PWKCa,PWCb->PWKCi', G_Caib, xi_tilde_PWCi",
     'letter a joins bond i in R - (R) with Tucker edge i in D - (xi_tilde)'),
)


class TestSeededMistakesAreCaught(unittest.TestCase):

    def test_a_wrong_row_is_caught(self):
        for label, rule, fragment in WRONG_ROWS:
            with self.subTest(label):
                errors = st.row_errors('probe', '_manifold', rule, STEPS)
                self.assertTrue(any(fragment in e for e in errors), errors)
                self.assertTrue(all(e.startswith('probe/_manifold row %s (' % rule.name) for e in errors))

    def test_a_wrong_step_string_is_caught(self):
        for label, step, text, wrong, fragment in WRONG_STRINGS:
            with self.subTest(label):
                self.assertEqual(st.STEPS_SOURCE.count(text), 1)
                steps = st.read_steps(st.STEPS_SOURCE.replace(text, wrong))
                errors = [e for (kind, call), graph in sv._GRAPHS.items() for rule in graph if rule.step[1] == step
                          for e in st.row_errors(kind, call, rule, steps)]
                self.assertTrue(any(fragment in e for e in errors), errors)


if __name__ == '__main__':
    unittest.main()
