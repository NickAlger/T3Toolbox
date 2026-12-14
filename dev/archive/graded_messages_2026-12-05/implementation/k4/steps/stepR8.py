"""K4 part R, step R8: the review's fixes (K4_partR_REVIEW_r2.md; after R7).

- Finding 1 (``tests/test_packed_frontend.py``): a row in ``TestWhereABatchEnters.test_the_rows``, "E1 before the kind
  and order of the validation batch": ``newton_cg`` given a backend batch of another order as its validation batch
  refuses it with E1's ``TypeError`` (its type read first, R-D6), not with the kind check's ``ValueError``. The draw's
  twin is the row above it. Its mutant (the two lines swapped) is ``k4/mutants_R.py``'s "the validation batch: the
  kind before the type".
- The minor (round 1's Q3, both rounds): ``_old_fit``'s signature had two comment columns in one group (the plain
  arguments' and the two defaulted ones'); a blank line now makes ``stack_shape`` and ``N`` their own group
  (``docs/contributor/signature_style.md``, "Aligning the comment column"). No other line of the function changes.

    python3 -B stepR8.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
O, P = 't3toolbox/optimizers.py', 'tests/test_packed_frontend.py'
assert 'E1 before the kind and order of the validation batch' not in F[P], 'built already'

# ---- finding 1: the validation batch's type before its kind
draw_row = ("            ('E1 before the kind and order of a draw', TypeError, "
            "E1_WORDS % ('adam', 'the batch a draw returned'),\n"
            "             lambda: topt.adam(t3m.COREWISE, o, rg, x, rng(0), 8, "
            "draw=self.draw_of(other_order), max_iter=1)),\n")
F[P] = sub(F[P], draw_row,
           draw_row +
           "            ('E1 before the kind and order of the validation batch', TypeError,\n"
           "             E1_WORDS % ('newton_cg', 'the validation batch'),\n"
           "             lambda: topt.newton_cg(t3m.MANIFOLD, o, rg, x, val_batch=other_order, max_newton=1)),\n",
           'finding 1, the row')

# ---- the minor: _old_fit's comment columns, by group
who = "        who:          str,\n"
stack = "        stack_shape:  typ.Tuple[int, ...] = (),   # the point's stack C (the old data are shared by it)\n"
F[O] = sub(F[O], who + stack, who + "\n" + stack, "the minor, _old_fit's groups")
F.write()
