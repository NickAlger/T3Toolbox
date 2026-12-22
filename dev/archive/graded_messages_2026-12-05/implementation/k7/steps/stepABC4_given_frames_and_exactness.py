"""K7 part ABC, step 4 (decision 186, from the build reviewer's preparation, after part ABC's scratch-copy proof): the
registry file and the page only; no library line.

1. **Rows for a frame supplied by the caller**: ``fitting.local_model(..., frame=)`` and ``newton_cg(...,
   start_frame=)`` with the model's frame copied and junked like the trial tangent's (``check_given_frame`` reads it:
   code of the same kind as the guard part D fixed). The trial tangent's frame and the given frame are made by one
   helper, ``_junked_frame``, so the landing test that checks the one checks the other.
2. **Every row compares at least one array**: ``leaves()`` returns nothing for an output type it does not know, so a
   row returning one would compare nothing; ``run_case`` asserts it.
3. **The page's sentence on the outputs' padding** made exact, as the registry's docstring has it: zero where a row
   names its output's padding; the engine's and the oracle's rows name none (``k7/prose_edits.md`` §2.2, marked as
   changed after the sign-off).

    python3 -B stepABC4_given_frames_and_exactness.py TREE       (after ABC1 to ABC3)
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ------------------------------------------------------------------ tests/test_junk_coverage.py
P = 'tests/test_junk_coverage.py'
t = F[P]
t = sub(t, '''def _trial(e):
    """A trial tangent at the model's frame, as a user builds it: the model's frame with the env's junk kind written
    into its padding (a copy: clean, a copy of the same values), and the gradient's variations likewise."""
    m = _model(e)
    F_, g = m.frame, m.gradient
    real = e.real['frame']
    stores = [np.array(a, copy=True) for a in F_.data[:4]]
    if e.cores is not None:
        stores = [dirty(a, r, np.random.default_rng(7), e.cores) for a, r in zip(stores, real)]
        e.trial_landed = [('trial.frame.' + k, a, r) for k, a, r in zip('DULR', stores, real)]
    frame = dataclasses.replace(F_, down_tucker_supercore=stores[0], up_tt_supercore=stores[1],
                                left_tt_supercore=stores[2], right_tt_supercore=stores[3])
    V, H = (np.array(a, copy=True) for a in g.variations.data[:2])
''', '''def _junked_frame(e, F_):
    """A frame as a user supplies it (a trial tangent's, ``local_model(frame=)``, ``newton_cg(start_frame=)``): a copy
    of ``F_`` with the env's junk kind written into its padding (clean: a copy of the same values)."""
    real = e.real['frame']
    stores = [np.array(a, copy=True) for a in F_.data[:4]]
    if e.cores is not None:
        stores = [dirty(a, r, np.random.default_rng(7), e.cores) for a, r in zip(stores, real)]
        e.trial_landed = [('trial.frame.' + k, a, r) for k, a, r in zip('DULR', stores, real)]
    return dataclasses.replace(F_, down_tucker_supercore=stores[0], up_tt_supercore=stores[1],
                               left_tt_supercore=stores[2], right_tt_supercore=stores[3])


def _trial(e):
    """A trial tangent at the model's frame, as a user builds it: the model's frame junked (``_junked_frame``), and
    the gradient's variations likewise."""
    m = _model(e)
    g = m.gradient
    frame = _junked_frame(e, m.frame)
    V, H = (np.array(a, copy=True) for a in g.variations.data[:2])
''', '_junked_frame')
t = sub(t, '''    'LocalModel.objective_value': [case(lambda e: _model(e).objective_value, cores=F)],
''', '''    'LocalModel.objective_value': [case(lambda e: _model(e).objective_value, cores=F)],
    'fitting.local_model (a user\\'s frame)': [case(lambda e: fitting.local_model(
        um.UNIFORM_MANIFOLD, LeastSquaresOracle(), e.fbatch, e.ux, frame=_junked_frame(e, _model(e).frame)).gradient,
        'tangent', cores=F)],
''', 'the given frame of local_model')
t = sub(t, '''        case(lambda e: _frontend_opt(e, fopt.newton_cg, um.UNIFORM_MANIFOLD, max_newton=2), 'point', cores=F),
''', '''        case(lambda e: _frontend_opt(e, fopt.newton_cg, um.UNIFORM_MANIFOLD, max_newton=2), 'point', cores=F),
        case(lambda e: _frontend_opt(e, fopt.newton_cg, um.UNIFORM_MANIFOLD, max_newton=2,
                                     start_frame=_junked_frame(e, _model(e).frame)), 'point', cores=F),
''', 'the start frame of newton_cg')
t = sub(t, '''    la, lb = leaves(a), leaves(b)
    test.assertEqual(len(la), len(lb))
''', '''    la, lb = leaves(a), leaves(b)
    test.assertEqual(len(la), len(lb))
    test.assertGreater(len(la), 0, name + ': the row compares no array (an output type leaves() does not know)')
''', 'every row compares an array')
F[P] = t

# ------------------------------------------------------------------ docs/contributor/testing_strategy.md
P = 'docs/contributor/testing_strategy.md'
t = F[P]
t = sub(t, '''   selection; finite junk in the cores of code that masks by a product), and asserts the outputs bitwise equal,
   finite, and zero in their padding, judged by real regions derived from the ragged inputs. A case that does not
   hold yet is a *known* row, with its reason, its fix and its owner.
''', '''   selection; finite junk in the cores of code that masks by a product), and asserts the outputs bitwise equal and
   finite, and, where the row names its output's padding, that padding exactly zero (the engine's and the oracle's
   rows name none: their outputs are held equal to the clean run's); every real region is derived from the ragged
   inputs. A case that does not hold yet is a *known* row, with its reason, its fix and its owner.
''', 'the page')
F[P] = t
F.write()
