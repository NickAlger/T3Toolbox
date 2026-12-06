"""K6, part R's reviewer (Claude), 2026-12-04: the geometry member and the optimizers' one call of it, on any tree
(before part A or after part R), recorded so that two trees can be compared.

    cd <tree> && PYTHONPATH=<tree>:<tree>/tests:<tree>/tests/backend .../python -B c_member.py record OUT.pkl
    .../python -B c_member.py compare OLD.pkl NEW.pkl
    cd <tree> && PYTHONPATH=... .../python -B c_member.py arity          # part R only: the custom members' verdicts

record: (1) the stock members (ragged, uniform, shared ragged, shared uniform), from x_old and from the zero tensor,
timing off and on: the first three elements (frame, centers, movements) as (dtype, shape, bytes); the length returned
and the type of a fourth. (2) The optimizers on the same fits: padded_start; newton_cg(padded_from=x_old,
g0_reference='cone') untimed and timed (the untimed parts of the timed run); gradient_descent(g0_reference='cone');
uniform newton_cg with use_jit=True and padded_from. Everything canonical (bitwise, NaN included, the clock dropped).
compare: every key of OLD present in NEW and equal; the member rows compare the first three elements only.

arity (part R): custom members (a tuple of 2, 3, 5; a list of four; None; a generator; a namedtuple of four; a member
without timing; a member taking **kwargs and returning four; a member raising inside) through padded_start,
newton_cg(padded_from=) untimed and timed, and gradient_descent's cone: the exception type and the whole message, or
RUN with whether the result equals the stock member's.
"""
import collections
import dataclasses as dc
import pickle
import sys
import warnings

import numpy as np

import t3toolbox.backend.geometry as bgeo
import t3toolbox.backend.optimizers as bopt
import test_padded_start as tps
import test_optimizers as optimizer_tests

warnings.simplefilter('ignore')
SHARING = ((5, 6, 6, 5), (0, 1, 1, 0))
MEMBER_OPTS = dict(max_passes=3)


def untimed_gd(run):
    """gradient_descent's (x, stats) without any clock field (it has no 'history')."""
    x, stats = run
    return optimizer_tests.canonical((x, {k: v for k, v in stats.items() if 'time' not in k}))


def cases():
    for layer in tps.LAYERS:
        yield layer, tps.fit_case(layer)
        shape, sharing = SHARING
        yield 'shared-' + layer, tps.fit_case(layer, shape=shape, sharing=sharing, M=60)


def record(out_path):
    rec = collections.OrderedDict()
    for name, (setup, old, _, _) in cases():
        problem, x = setup.problem, setup.x0_cores
        project = bopt._alignment_projector(problem.geom, problem.oracle)
        for which, x_old in (('old', old), ('zero', None)):
            for timing in (None, False, True):
                kw = {} if timing is None else dict(timing=timing)
                try:
                    r = problem.geom.aligned_padded_frame(x, x_old, project, problem.batch, **kw, **MEMBER_OPTS)
                    rec['member/%s/%s/timing=%s' % (name, which, timing)] = dict(
                        len=len(r), fourth=type(r[3]).__name__ if len(r) > 3 else '-',
                        first3=optimizer_tests.canonical(tuple(r[:3])))
                except Exception as e:                       # noqa: BLE001
                    rec['member/%s/%s/timing=%s' % (name, which, timing)] = ('RAISE', type(e).__name__, str(e))
        runs = {
            'padded_start': lambda: problem.padded_start(x, old, max_passes=3),
            'newton_cg': lambda: optimizer_tests.untimed(problem.newton_cg(
                x, max_newton=2, padded_from=old, g0_reference='cone', padded_max_passes=3, cone_max_passes=3)),
            'newton_cg_timed': lambda: optimizer_tests.untimed(problem.newton_cg(
                x, max_newton=2, padded_from=old, g0_reference='cone', padded_max_passes=3, cone_max_passes=3,
                timing=True)),
            'gradient_descent_cone': lambda: untimed_gd(problem.gradient_descent(
                x, n_iter=2, g0_reference='cone', cone_max_passes=3)),
        }
        if name == 'uniform':
            runs['newton_cg_jit'] = lambda: optimizer_tests.untimed(problem.newton_cg(
                x, max_newton=2, padded_from=old, g0_reference='cone', padded_max_passes=3, cone_max_passes=3,
                use_jit=True))
        for rid, run in runs.items():
            try:
                rec['opt/%s/%s' % (name, rid)] = optimizer_tests.canonical(run())
            except Exception as e:                           # noqa: BLE001
                rec['opt/%s/%s' % (name, rid)] = ('RAISE', type(e).__name__, str(e))
        print(name, 'recorded', flush=True)
    pickle.dump(rec, open(out_path, 'wb'))
    for k, v in rec.items():
        if isinstance(v, tuple) and v and v[0] == 'RAISE':
            print('RAISE', k, v[1], v[2][:200])
        elif k.startswith('member/'):
            print(k, 'len=%d fourth=%s' % (v['len'], v['fourth']))


def compare(old_path, new_path):
    a, b = pickle.load(open(old_path, 'rb')), pickle.load(open(new_path, 'rb'))
    same = differ = 0
    for k, v in a.items():
        w = b.get(k, 'MISSING')
        if k.startswith('member/') and isinstance(v, dict) and isinstance(w, dict):
            ok = v['first3'] == w['first3']
        else:
            ok = v == w
        same += ok
        differ += not ok
        if not ok:
            print('DIFFER', k)
    print('compared %d: same %d, differ %d; only in new: %s' % (len(a), same, differ, sorted(set(b) - set(a))))


def geometry_returning(cut, base=bgeo.ManifoldGeometryOps):
    @dc.dataclass(frozen=True, eq=False)
    class MyGeometry(base):
        def aligned_padded_frame(self, *args, **kwargs):
            return cut(super().aligned_padded_frame(*args, **kwargs))
    return MyGeometry()


@dc.dataclass(frozen=True, eq=False)
class NoTiming(bgeo.ManifoldGeometryOps):
    def aligned_padded_frame(self, x0, x_old, project, hint, oversampling=5, oversampled_passes=2, max_passes=10,
                             tol=0.05, alternate=True, seed=0, use_jit=False):
        raise AssertionError('never reached')


@dc.dataclass(frozen=True, eq=False)
class Raising(bgeo.ManifoldGeometryOps):
    def aligned_padded_frame(self, *args, **kwargs):
        raise RuntimeError('raised inside the member')


Four = collections.namedtuple('Four', 'frame centers movements seconds')


def arity():
    setup, old, _, _ = tps.fit_case('ragged')
    x = setup.x0_cores
    calls = {'padded_start': lambda p: p.padded_start(x, old, max_passes=2),
             'newton_cg': lambda p: optimizer_tests.untimed(p.newton_cg(x, max_newton=1, padded_from=old)),
             'newton_cg_timed': lambda p: optimizer_tests.untimed(p.newton_cg(x, max_newton=1, padded_from=old,
                                                                             timing=True)),
             'cone': lambda p: untimed_gd(p.gradient_descent(x, n_iter=1, g0_reference='cone'))}
    stock = {n: optimizer_tests.canonical(c(setup.problem)) for n, c in calls.items()}
    members = {
        'two': geometry_returning(lambda o: (o[0], o[2])),
        'three': geometry_returning(lambda o: o[:3]),
        'five': geometry_returning(lambda o: o + (None,)),
        'list4': geometry_returning(list),
        'None': geometry_returning(lambda o: None),
        'generator': geometry_returning(lambda o: (e for e in o)),
        'namedtuple4': geometry_returning(lambda o: Four(*o)),
        'kwargs4': geometry_returning(lambda o: o),
        'no_timing': NoTiming(),
        'raising': Raising(),
    }
    for mname, geom in members.items():
        problem = setup.problem.with_(geom=geom)
        for cname, call in calls.items():
            try:
                r = optimizer_tests.canonical(call(problem))
                print('%-12s %-16s RUN  equal to stock: %s' % (mname, cname, r == stock[cname]))
            except Exception as e:                           # noqa: BLE001
                print('%-12s %-16s %s: %s' % (mname, cname, type(e).__name__, e))


if __name__ == '__main__':
    if sys.argv[1] == 'record':
        record(sys.argv[2])
    elif sys.argv[1] == 'compare':
        compare(sys.argv[2], sys.argv[3])
    else:
        arity()
