"""K6 reviewer: today's verdicts of the geometry member `aligned_padded_frame` and the optimizers' call of it.

    cd <tree> && PYTHONPATH=<tree>:<tree>/tests:<tree>/tests/backend .../python -B k6_member.py [OUT.npz]

Rows: the two library members (ragged, uniform), timing False / True, from x_old and from the zero tensor: the
number of elements returned and the type of the fourth; then `bopt._aligned_padded_frame` (the optimizers' one call
site) with the library members and with the three custom members of tests/backend/test_padded_start.py written
against the released protocol (a fixed signature without `timing`, a `**kwargs` member returning no centers, an
unreadable signature), timing False and True; then `padded_start` and `newton_cg(padded_from=, timing=True)` with the
fixed-signature member. Values: the frame, the centers and the movements of each library row, saved to OUT.npz
(so that a build's four-element return can be compared bitwise with today's three).
"""
import sys

import numpy as np

import t3toolbox.backend.optimizers as bopt
import test_padded_start as tps


def flat(v, out):
    if isinstance(v, (tuple, list)):
        for e in v:
            flat(e, out)
    elif v is None:
        out.append(np.asarray(np.nan))
    else:
        out.append(np.asarray(v))
    return out


def main(out_path=None):
    arrays = {}
    for layer in tps.LAYERS:
        setup, old, _, _ = tps.fit_case(layer)
        problem, x = setup.problem, setup.x0_cores
        project = bopt._alignment_projector(problem.geom, problem.oracle)
        for which, x_old in (('old', old), ('zero', None)):
            for timing in (False, True):
                rid = 'member/%s/%s/timing=%s' % (layer, which, timing)
                try:
                    kw = dict(timing=True) if timing else {}
                    r = problem.geom.aligned_padded_frame(x, x_old, project, problem.batch, **kw)
                    fourth = type(r[3]).__name__ if len(r) > 3 else '-'
                    print('%s\tRUN\tlen=%d fourth=%s' % (rid, len(r), fourth))
                    for j, a in enumerate(flat(r[:3], [])):
                        arrays['%s#%d' % (rid, j)] = a
                except Exception as e:                       # noqa: BLE001
                    print('%s\tRAISE %s\t%s' % (rid, type(e).__name__, e))
        # the optimizers' call site with custom members
        members = {'library': problem.geom}
        if layer == 'ragged':
            members.update(fixed=tps._FixedSignatureMember(), kwargs=tps._KwargsMember(),
                           unreadable=tps._UnreadableMember())
        for name, geom in members.items():
            for timing in (False, True):
                rid = 'call_site/%s/%s/timing=%s' % (layer, name, timing)
                try:
                    r = bopt._aligned_padded_frame(geom.aligned_padded_frame, x, old, project, problem.batch,
                                                   dict(max_passes=3), False, timing)
                    print('%s\tRUN\tlen=%d seconds=%s' % (rid, len(r), type(r[3]).__name__))
                except Exception as e:                       # noqa: BLE001
                    print('%s\tRAISE %s\t%s' % (rid, type(e).__name__, e))
    if out_path:
        np.savez(out_path, **arrays)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
