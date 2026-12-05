"""K4 part T: ``tests/test_ragged_sequences.py`` (3 nodes of the red list; 1 converted here, 2 left for part R).

- ``TestAFitOfAnIndexWithListMembers::test_newton_cg`` (CALL-B): its batch serves only the frontend ``newton_cg`` call,
  so it is made as the frontend batch where it is made (``fitting.LeastSquaresBatch``, the same arguments: the ragged
  index with array members and with list members).
- Left for part R: ``TestTheUniformLayer::test_the_frontend_takes_either_form`` (I1 mirroring: the uniform
  ``entries`` given a tuple and a nested list; the design's §5.2 list) and
  ``TestTheUniformLayer::test_a_dtype_that_is_not_an_integer_one_is_refused`` (its subtest ``'newton_cg, a packed
  batch (not checked by the frontend)'`` hands a packed backend batch to the frontend, to reach the engine's dtype
  refusal through a path the frontend does not check; a frontend batch is checked at entry (decision 118 (d)), and
  that check refuses the bool and the float index first, in ``unpack_index``'s words (measured: ``ValueError:
  unpack_index: index must be an integer array; got dtype bool``), so the subtest's expectation changes with K4:
  part R's, by the design's M3 rule).

    python3 -B stepT_ragged_sequences.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_ragged_sequences.py'
t = F[P]
t = sub(t, """            for form, sample in (('arrays', tuple(index)), ('lists', tuple(m.tolist() for m in index))):
                with warnings_ignored():
                    fits[form] = topt.newton_cg(t3m.MANIFOLD, LeastSquaresOracle(),
                                                LeastSquaresBatch('entries', (), sample, data), x0, use_jit=use_jit,
                                                max_newton=3)
""", """            for form, sample in (('arrays', tuple(index)), ('lists', tuple(m.tolist() for m in index))):
                with warnings_ignored():
                    fits[form] = topt.newton_cg(t3m.MANIFOLD, LeastSquaresOracle(),
                                                fitting.LeastSquaresBatch('entries', (), sample, data), x0,
                                                use_jit=use_jit, max_newton=3)
""")
t = sub(t, """import t3toolbox.optimizers as topt
""", """import t3toolbox.optimizers as topt
import t3toolbox.fitting as fitting
""")
F[P] = t
F.write()
