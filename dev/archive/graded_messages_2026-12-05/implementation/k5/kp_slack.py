# K5 part T's question (decision 11): TestKpAtTTSlack for the apply and entries kinds, on a tree, with its two
# negative controls; prints for each kind whether the check passes and whether each control bites.
import sys, unittest, unittest.mock
sys.path.insert(0, 'tests')
import test_sampling_uniform as T
sv = T.sv
for kind, order, F_in in (('probe', (2,), (2,)), ('apply', (2,), (2,)), ('entries', (), None)):
    case = T.UniformCase(kind, (2,), (), True, True, order, F_in, '_manifold', seed=16)
    names = ('Kp', 'mu_dot', 'nu_L_tilde_dot')
    tc = unittest.TestCase()
    def check():
        got = sv.sampling_variables(kind, case.frame, case.sample, names, **case.arguments())
        for name, value in zip(names, got):
            ragged = {((), c): sv.sampling_variables(kind, case.ragged_frame(c), case.ragged_sample, (name,),
                                                     **case.ragged_arguments((), c))[0] for c in case.elements}
            T.compare(tc, case, name, value, ragged)
    def bites(f):
        try:
            f(); return 'NO (passes)'
        except AssertionError as e:
            return 'yes' if 'padding is not zero' in str(e) else 'other: ' + str(e)[:80]
    try:
        check(); ok = 'passes'
    except AssertionError as e:
        ok = 'FAILS ' + str(e)[:100]
    identity = lambda name, value, setting: value
    with unittest.mock.patch.object(sv, '_mask_variable', identity):
        entry_alone = bites(check)
        with unittest.mock.patch.object(sv, '_UNIFORM_MASKS', dict(sv._UNIFORM_MASKS, D_dot=(), L_dot=())):
            c1 = bites(check)
    with unittest.mock.patch.object(sv, '_UNIFORM_MASKS', dict(sv._UNIFORM_MASKS, w=())):
        exit_alone = bites(check)
        with unittest.mock.patch.object(sv, '_mask_variable', identity):
            c2 = bites(check)
    print(kind, '| check:', ok, '| entry masks alone suffice:', entry_alone, '| control 1 (no direction masks, no exit) bites:', c1,
          '| exit alone suffices:', exit_alone, '| control 2 (no sample mask, no exit) bites:', c2)
