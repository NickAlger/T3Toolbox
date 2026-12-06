#!/usr/bin/env python3
"""Reviewer 6, K1 part 2: weighted fits through `LeastSquaresOracle().query` by hand, on two trees.

    PYTHONPATH=<tree> python -B bridge_by_hand.py OUT.npz        # on HEAD (e13699e5, before part 2) and on part 2
    python bridge_by_hand.py --compare A.npz B.npz

Each case: (kind, order, frame layout, C, the weight as the one-weight batch holds it). Runs `query` for
('f', 'g', 'r', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution') (+ Jp, JtJp, Kp with a direction off uniform), on the
whole batch and on `take([0, 2, 5])`; records every output or 'raises <type>'. Reuses battery.py's problem and frames.
The comparison: every case that runs on both trees must be bitwise equal; a case may only be refused on part 2.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import battery as bat                                                   # noqa: E402


def _cases():
    """(name, kind, order, which, C, weight-maker(kind, order, y, block, full, jets)) -> weight or None."""
    btw = lambda k, o, y, b, f, jets: jets.blocks_to_weight(k, o, b, y)
    full = lambda k, o, y, b, f, jets: f
    # a full-form weight obeying the new rule: W and C of 1 (constant over the samples), exact elsewhere
    def w_of_1(k, o, y, b, f, jets):
        if k == 'probe':
            return [a[..., :1, :] if a.ndim == len(o) + 2 else a[..., :1, :, :] for a in f]  # F+(1,)+C1+(n,)
        return f[(slice(None),) * len(o) + (slice(0, 1),)]
    # an old-legal, new-illegal form: a jet axis of 1 (apply) / an edge of 1 (probe; blocks_to_weight's form)
    def jet_axis_1(k, o, y, b, f, jets):
        return f[:1] if k == 'apply' and o else None
    out = []
    for kind, order in bat.CASES:
        for which in ('manifold', 'corewise', 'uniform'):
            for C in ((), (2,)):
                if which == 'uniform' and C:
                    continue
                for wname, maker in (('btw', btw), ('full', full), ('W1', w_of_1), ('jet1', jet_axis_1)):
                    if wname == 'jet1' and not (kind == 'apply' and order):
                        continue
                    out.append(('%s%s/%s/C%d/%s' % (kind, order, which, len(C), wname), kind, order, which, C, maker))
    return out


def record(path):
    import t3toolbox.backend.fitting as bfit
    import t3toolbox.backend.jets as jets
    import t3toolbox.backend.uniform_fitting as uf
    rec = {}
    want_all = ('f', 'g', 'r', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution')
    for name, kind, order, which, C, maker in _cases():
        try:
            rng, x, sample, y, block, full = bat._problem(53, kind, order, C)
            frame = bat._frame_data(x, which)
            w = maker(kind, order, y, block, full, jets)
            batch = bfit.LeastSquaresBatch(kind, order, sample, y, weight=w)
            oracle = bfit.LeastSquaresOracle()
            want, extra = want_all, {}
            if which == 'uniform':
                batch = uf.pack_batch(batch, max(bat.SHAPE))
            else:
                extra = bat._directions(rng, frame, which)
                want = want_all + ('Jp', 'Kp') + (('JtJp',) if which == 'manifold' else ())
            for tag, b in (('full', batch), ('drawn', batch.take(np.array([0, 2, 5])))):
                values, _ = oracle.query(frame, b, want, **extra)
                for vname, v in zip(want, values):
                    for i, leaf in enumerate(_leaves(v)):
                        rec['%s/%s/%s/%d' % (name, tag, vname, i)] = np.asarray(leaf)
            rec[name + '/status'] = np.asarray('ok')
        except Exception as exc:
            rec[name + '/status'] = np.asarray('raises %s' % type(exc).__name__)
    # one jitted apply query with a blocks_to_weight weight (the battery's jit row is probe, refused)
    try:
        import jax
        import jax.numpy as jnp
        rng, x, sample, y, block, full = bat._problem(59, 'apply', (2,))
        frame = jax.tree_util.tree_map(jnp.asarray, bat._frame_data(x, 'manifold'))
        b = bfit.LeastSquaresBatch('apply', (2,), sample, y, weight=jets.blocks_to_weight('apply', (2,), block, y))
        b = jax.tree_util.tree_map(jnp.asarray, b)
        oracle = bfit.LeastSquaresOracle()
        q = jax.jit(lambda fr, bb: oracle.query(fr, bb, ('f', 'g'))[0])
        f, g = q(frame, b)
        for i, leaf in enumerate([f] + _leaves(g)):
            rec['jit/apply(2,)/btw/%d' % i] = np.asarray(leaf)
        rec['jit/apply(2,)/btw/status'] = np.asarray('ok')
    except Exception as exc:
        rec['jit/apply(2,)/btw/status'] = np.asarray('raises %s' % type(exc).__name__)
    np.savez_compressed(path, **rec)
    statuses = {k: str(v) for k, v in rec.items() if k.endswith('/status')}
    print('%s: %d cases, %d raise' % (path, len(statuses), sum(s.startswith('raises') for s in statuses.values())))


def _leaves(v):
    if isinstance(v, (tuple, list)):
        return [leaf for item in v for leaf in _leaves(item)]
    return [v]


def compare(a, b):
    za, zb = np.load(a), np.load(b)
    bad, same, refused, both_raise = [], 0, [], []
    for key in sorted(k for k in za.files if k.endswith('/status')):
        case = key[:-len('/status')]
        sa, sb = str(za[key]), str(zb[key])
        if sa != 'ok' and sb != 'ok':
            both_raise.append((case, sa, sb))
            continue
        if sa == 'ok' and sb != 'ok':
            refused.append((case, sb))
            continue
        if sa != 'ok':
            bad.append('%s: runs on part 2 only (%s on HEAD)' % (case, sa))
            continue
        ka = {k for k in za.files if k.startswith(case + '/') and not k.endswith('/status')}
        kb = {k for k in zb.files if k.startswith(case + '/') and not k.endswith('/status')}
        if ka != kb or not ka:
            bad.append('%s: keys differ or empty' % case)
            continue
        diffs = [k for k in ka if not (za[k].dtype == zb[k].dtype and za[k].shape == zb[k].shape
                                       and za[k].tobytes() == zb[k].tobytes())]
        if diffs:
            bad.append('%s: %d arrays differ, e.g. %s' % (case, len(diffs), sorted(diffs)[:3]))
        else:
            same += 1
    print('cases bitwise the same: %d' % same)
    print('refused on part 2 only: %d' % len(refused))
    for c, s in refused:
        print('  REFUSED', c, s)
    print('raise on both: %d' % len(both_raise))
    for c in both_raise:
        print('  BOTH', c)
    for line in bad:
        print('BAD', line)
    print('RESULT:', 'PASS' if not bad else 'FAIL')


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        compare(sys.argv[2], sys.argv[3])
    else:
        record(sys.argv[1])
