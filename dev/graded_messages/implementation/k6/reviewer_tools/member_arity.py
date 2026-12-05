"""K6 reviewer: custom aligned_padded_frame members of the wrong arity or form, through padded_start and
newton_cg(padded_from=). Run from a tree: cd <tree> && PYTHONPATH=$PWD:$PWD/tests:$PWD/tests/backend python -B member_arity.py"""
import dataclasses as dc, numpy as np
import t3toolbox.backend.geometry as bgeo, t3toolbox.backend.optimizers as bopt
import test_padded_start as tps

@dc.dataclass(frozen=True, eq=False)
class Three(bgeo.ManifoldGeometryOps):          # takes timing, returns the P16 three
    def aligned_padded_frame(self, *a, timing=False, **k):
        return super().aligned_padded_frame(*a, timing=timing, **k)[:3]

@dc.dataclass(frozen=True, eq=False)
class Two(bgeo.ManifoldGeometryOps):            # 2026.5.0's (frame, movements), takes timing
    def aligned_padded_frame(self, *a, timing=False, **k):
        r = super().aligned_padded_frame(*a, timing=timing, **k); return r[0], r[2]

setup, old, _, _ = tps.fit_case('ragged')
p, x = setup.problem, setup.x0_cores
for cls in (Three, Two, tps._FixedSignatureMember, tps._KwargsMember):
    geom = cls()
    try:
        r = bopt.padded_start(geom, p.oracle, p.batch, x, old, max_passes=2)
        print(cls.__name__, 'padded_start RUN len', len(r), [type(e).__name__ for e in r])
    except Exception as e:
        print(cls.__name__, 'padded_start RAISE', type(e).__name__, str(e)[:150])
    try:
        bopt.newton_cg(geom, p.oracle, p.batch, x, max_newton=1, padded_from=old)
        print(cls.__name__, 'newton_cg RUN')
    except Exception as e:
        print(cls.__name__, 'newton_cg RAISE', type(e).__name__, str(e)[:150])

@dc.dataclass(frozen=True, eq=False)
class ListFour(bgeo.ManifoldGeometryOps):
    def aligned_padded_frame(self, *a, timing=False, **k):
        return list(super().aligned_padded_frame(*a, timing=timing, **k))
@dc.dataclass(frozen=True, eq=False)
class Five(bgeo.ManifoldGeometryOps):
    def aligned_padded_frame(self, *a, timing=False, **k):
        return super().aligned_padded_frame(*a, timing=timing, **k) + (None,)
for cls in (ListFour, Five):
    try:
        r = bopt.padded_start(cls(), p.oracle, p.batch, x, old, max_passes=2); print(cls.__name__, 'RUN', len(r))
    except Exception as e:
        print(cls.__name__, 'RAISE', type(e).__name__, str(e)[:260])
r = bopt.padded_start(bgeo.ManifoldGeometryOps(), p.oracle, p.batch, x, old, max_passes=2); print('stock', len(r))
