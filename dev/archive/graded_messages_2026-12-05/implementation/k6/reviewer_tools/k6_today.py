"""K6 reviewer's record of today's verdicts and values (written before the design note).

Usage (from any directory):
    PYTHONPATH=<tree> /home/nick/miniconda3/envs/t3toolbox/bin/python -B k6_today.py record OUT_PREFIX
    PYTHONPATH=<tree> .../python -B k6_today.py compare OLD_PREFIX NEW_PREFIX     # values only, bitwise

`record` writes OUT_PREFIX.txt (one row per call: RUN or the exception type and its whole message) and
OUT_PREFIX.npz (the arrays of every call that runs). The calls go through `CALLS`, a table of
(row id, function name, thunk). On a tree after K6 the old names are gone: `record` then marks those rows
`GONE` (AttributeError on the name lookup), and the new names are looked up through `NEW` (the plan's names,
section 5), so the same inputs reach the new functions; `compare` then pairs old row values with new row values
by the row id's stem (`<stem>.old` against `<stem>.new`), bitwise (dtype included).

Every input is built from fixed seeds and never mutated, so a record on another tree is comparable.
"""
import sys
import traceback
import typing as typ

import numpy as np

import t3toolbox as t3
import t3toolbox.backend.jets as jets
import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.packing as packing
import t3toolbox.fitting as fitting

try:
    from t3toolbox.uniform_tucker_tensor_train import PackedVectors
except ImportError:                                   # pragma: no cover
    PackedVectors = None

try:
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
except ImportError:                                   # pragma: no cover
    jax = jnp = None


def _r(seed, *shape):
    return np.random.RandomState(seed).randn(*shape)


SHAPE = (4, 5, 6)
D = len(SHAPE)
W = (7,)


def fixtures():
    """The inputs: ragged and packed forms of samples and data, at order () and (2,) and (1, 2)."""
    fx = {}
    for order in [(), (2,), (1, 2)]:
        F = tuple(n + 1 for n in order)
        key = 'o' + ''.join(map(str, order)) if order else 'o'
        # probe data y: len=d, F+W+(Ni,)
        y = tuple(_r(10 + i, *(F + W + (N,))) for i, N in enumerate(SHAPE))
        fx[key, 'probe_y'] = y
        fx[key, 'apply_y'] = _r(20, *(F + W))
        # input jets: F_in_i = F (a jet in every mode), F_in for order () is ()
        ww = tuple(_r(30 + i, *(F + W + (N,))) for i, N in enumerate(SHAPE))
        fx[key, 'ww'] = ww
    fx['entries_y'] = _r(40, *W)
    fx['scales'] = tuple(10.0 ** _r(50 + i, N) for i, N in enumerate(SHAPE))
    return fx


FX = fixtures()


def F_of(order):
    return tuple(n + 1 for n in order)


def key_of(order):
    return 'o' + ''.join(map(str, order)) if order else 'o'


def packed(v, N=None, len_P=0):
    return packing.pack_vectors(list(v), N=N, len_P=len_P)


def pv(v, N=None, order=()):
    return PackedVectors.pack(list(v), N=N, order=order)


# The plan's new names (PACKING_PLAN.md section 5): (old name, kind) -> (module, new name, drops kind, drops order)
NEW = {
    ('derivatives_to_taylor', 'probe'): (jets, 'probe_derivatives_to_taylor'),
    ('derivatives_to_taylor', 'apply'): (jets, 'apply_derivatives_to_taylor'),
    ('taylor_to_derivatives', 'probe'): (jets, 'probe_taylor_to_derivatives'),
    ('taylor_to_derivatives', 'apply'): (jets, 'apply_taylor_to_derivatives'),
    ('data_block_norms', 'probe'): (prep, 'probe_data_block_norms'),
    ('data_block_norms', 'apply'): (prep, 'apply_data_block_norms'),
    ('data_block_norms', 'entries'): (prep, 'entries_data_block_norms'),
    ('rescale_direction', 'probe'): (prep, 'probe_rescale_direction'),
    ('rescale_direction', 'apply'): (prep, 'apply_rescale_direction'),
    ('rescale_coordinates', 'probe'): (prep, 'probe_rescale_coordinates'),
    ('rescale_coordinates', 'apply'): (prep, 'apply_rescale_coordinates'),
    ('fitting.rescale_coordinates', 'probe'): (fitting, 'probe_rescale_coordinates'),
    ('fitting.rescale_coordinates', 'apply'): (fitting, 'apply_rescale_coordinates'),
}

OLD_MODULE = {'derivatives_to_taylor': jets, 'taylor_to_derivatives': jets, 'data_block_norms': prep,
              'rescale_direction': prep, 'rescale_coordinates': prep, 'fitting.rescale_coordinates': fitting}


def old_call(name, kind, order, *args):
    """The call of today's kind-switched function (`GONE` if the name no longer exists)."""
    mod = OLD_MODULE[name]
    fn = getattr(mod, name.split('.')[-1])
    return fn(kind, order, *args)


def new_call(name, kind, order, *args):
    """The same call on the plan's new function (`GONE` if it does not exist yet). entries_data_block_norms takes no
    order."""
    mod, new = NEW[(name, kind)]
    fn = getattr(mod, new)
    if new == 'entries_data_block_norms':
        return fn(*args)
    return fn(order, *args)


CALLS: typ.List[typ.Tuple[str, typ.Callable]] = []


def add(rid, thunk):
    CALLS.append((rid, thunk))


def pair(stem, name, kind, order, *args):
    """A call recorded twice: on today's function (`.old`) and on the plan's new one (`.new`)."""
    add(stem + '.old', lambda: old_call(name, kind, order, *args))
    if (name, kind) in NEW:
        add(stem + '.new', lambda: new_call(name, kind, order, *args))


def build_calls():
    for order in [(), (2,), (1, 2)]:
        k = key_of(order)
        F = F_of(order)
        yp, ya, ww = FX[k, 'probe_y'], FX[k, 'apply_y'], FX[k, 'ww']
        # --- derivatives <-> taylor
        for name in ('derivatives_to_taylor', 'taylor_to_derivatives'):
            s = '%s/%s' % (name, k)
            pair(s + '/probe/tuple', name, 'probe', order, yp)
            pair(s + '/probe/list', name, 'probe', order, list(yp))
            pair(s + '/probe/packed', name, 'probe', order, packed(yp))
            pair(s + '/probe/PackedVectors', name, 'probe', order, pv(yp))
            pair(s + '/probe/one_mode_array', name, 'probe', order, yp[0])
            pair(s + '/probe/int', name, 'probe', order, tuple(a.astype(int) for a in yp))
            pair(s + '/probe/f32', name, 'probe', order, tuple(a.astype(np.float32) for a in yp))
            pair(s + '/apply/array', name, 'apply', order, ya)
            pair(s + '/apply/tuple', name, 'apply', order, (ya,))
            pair(s + '/apply/PackedVectors', name, 'apply', order, pv(yp))
            pair(s + '/apply/number', name, 'apply', order, 3.0)
            pair(s + '/apply/int', name, 'apply', order, ya.astype(int))
            if order:
                pair(s + '/apply/missing_F', name, 'apply', order, ya[0])          # F axis dropped
                pair(s + '/apply/F_too_small', name, 'apply', order, ya[:1])       # first jet axis of size 1
                pair(s + '/probe/missing_F', name, 'probe', order, tuple(a[0] for a in yp))
                pair(s + '/probe/F_too_big', name, 'probe', order,
                     tuple(np.concatenate([a, a[:1]]) for a in yp))
            else:
                pair(s + '/entries/array', name, 'entries', order, FX['entries_y'])
            if order == (2,):
                pair(s + '/entries/order2', name, 'entries', order, FX['entries_y'])
                pair(s + '/badkind', name, 'nope', order, ya)
                pair(s + '/order_int', name, 'apply', 2, ya)
                if jnp is not None:
                    pair(s + '/probe/jax', name, 'probe', order, tuple(jnp.asarray(a) for a in yp))
        # --- block norms
        s = 'data_block_norms/%s' % k
        pair(s + '/probe/tuple', 'data_block_norms', 'probe', order, yp)
        pair(s + '/probe/list', 'data_block_norms', 'probe', order, list(yp))
        pair(s + '/probe/packed', 'data_block_norms', 'probe', order, packed(yp))
        pair(s + '/probe/PackedVectors', 'data_block_norms', 'probe', order, pv(yp))
        pair(s + '/probe/f32', 'data_block_norms', 'probe', order, tuple(a.astype(np.float32) for a in yp))
        pair(s + '/probe/int', 'data_block_norms', 'probe', order, tuple(a.astype(int) for a in yp))
        pair(s + '/apply/array', 'data_block_norms', 'apply', order, ya)
        pair(s + '/apply/tuple', 'data_block_norms', 'apply', order, (ya,))
        pair(s + '/apply/PackedVectors', 'data_block_norms', 'apply', order, pv(yp))
        pair(s + '/apply/number', 'data_block_norms', 'apply', order, 3.0)
        if order:
            pair(s + '/apply/missing_F', 'data_block_norms', 'apply', order, ya[0])
            pair(s + '/apply/F_too_small', 'data_block_norms', 'apply', order, ya[:1])
            pair(s + '/probe/missing_F', 'data_block_norms', 'probe', order, tuple(a[0] for a in yp))
            pair(s + '/probe/no_edge', 'data_block_norms', 'probe', order, tuple(a[..., 0] for a in yp))
        else:
            pair(s + '/entries/array', 'data_block_norms', 'entries', order, FX['entries_y'])
            pair(s + '/entries/tuple', 'data_block_norms', 'entries', order, (FX['entries_y'],))
            pair(s + '/entries/number', 'data_block_norms', 'entries', order, 2.0)
            pair(s + '/probe/empty', 'data_block_norms', 'probe', order, ())
        if order == (2,):
            pair(s + '/entries/order2', 'data_block_norms', 'entries', order, FX['entries_y'])
            if jnp is not None:
                pair(s + '/apply/jax', 'data_block_norms', 'apply', order, jnp.asarray(ya))
        # --- rescale_direction (needs a jet variable)
        s = 'rescale_direction/%s' % k
        L = 10.0 if len(order) <= 1 else (2.0, 10.0)
        pair(s + '/probe/tuple', 'rescale_direction', 'probe', order, ww, yp, L)
        pair(s + '/probe/list', 'rescale_direction', 'probe', order, list(ww), list(yp), L)
        pair(s + '/probe/packed_both', 'rescale_direction', 'probe', order, packed(ww, len_P=len(order)),
             packed(yp), L)
        pair(s + '/probe/packed_y', 'rescale_direction', 'probe', order, ww, packed(yp), L)
        pair(s + '/probe/packed_sample', 'rescale_direction', 'probe', order, packed(ww, len_P=len(order)), yp, L)
        pair(s + '/probe/PV_both', 'rescale_direction', 'probe', order, pv(ww, order=order), pv(yp), L)
        pair(s + '/apply/array', 'rescale_direction', 'apply', order, ww, ya, L)
        pair(s + '/apply/packed_sample', 'rescale_direction', 'apply', order, packed(ww, len_P=len(order)), ya, L)
        pair(s + '/apply/PV_sample', 'rescale_direction', 'apply', order, pv(ww, order=order), ya, L)
        pair(s + '/apply/y_tuple', 'rescale_direction', 'apply', order, ww, (ya,), L)
        pair(s + '/probe/wrong_count', 'rescale_direction', 'probe', order, ww, yp[:2], L)
        pair(s + '/apply/bad_length', 'rescale_direction', 'apply', order, ww, ya, (1.0, 2.0, 3.0))
        if order:
            pair(s + '/apply/y_missing_F', 'rescale_direction', 'apply', order, ww, ya[0], L)
            pair(s + '/probe/sample_no_jet', 'rescale_direction', 'probe', order, tuple(w[0] for w in ww), yp, L)
            pair(s + '/apply/len_array', 'rescale_direction', 'apply', order, ww, ya, np.asarray(L))
        if order == (2,):
            pair(s + '/entries', 'rescale_direction', 'entries', order, ww, ya, L)
            pair(s + '/probe/f32', 'rescale_direction', 'probe', order, tuple(w.astype(np.float32) for w in ww),
                 tuple(a.astype(np.float32) for a in yp), L)
            pair(s + '/probe/int', 'rescale_direction', 'probe', order, tuple(w.astype(int) for w in ww),
                 tuple(a.astype(int) for a in yp), 2)
            if jnp is not None:
                pair(s + '/apply/jax_length', 'rescale_direction', 'apply', order, ww, ya, jnp.asarray(10.0))
        # --- rescale_coordinates, backend and frontend
        sc = FX['scales']
        for name in ('rescale_coordinates', 'fitting.rescale_coordinates'):
            s = '%s/%s' % (name, k)
            pair(s + '/probe/tuple', name, 'probe', order, ww, yp, sc)
            pair(s + '/probe/list', name, 'probe', order, list(ww), list(yp), list(sc))
            pair(s + '/apply/array', name, 'apply', order, ww, ya, sc)
            pair(s + '/probe/packed_sample', name, 'probe', order, packed(ww, len_P=len(order)), yp, sc)
            pair(s + '/probe/packed_y', name, 'probe', order, ww, packed(yp), sc)
            pair(s + '/probe/packed_scales', name, 'probe', order, ww, yp, packed(sc))
            pair(s + '/probe/PV_scales', name, 'probe', order, ww, yp, pv(sc))
            pair(s + '/probe/PV_sample', name, 'probe', order, pv(ww, order=order), yp, sc)
            pair(s + '/apply/packed_sample', name, 'apply', order, packed(ww, len_P=len(order)), ya, sc)
            pair(s + '/apply/y_tuple', name, 'apply', order, ww, (ya,), sc)
            pair(s + '/probe/scales_short', name, 'probe', order, ww, yp, sc[:2])
            pair(s + '/probe/scales_len1', name, 'probe', order, ww, yp, tuple(np.ones(1) for _ in sc))
            pair(s + '/probe/scales_number', name, 'probe', order, ww, yp, (2.0, 3.0, 4.0))
            pair(s + '/probe/y_short', name, 'probe', order, ww, yp[:2], sc)
            pair(s + '/probe/sample_short', name, 'probe', order, ww[:2], yp, sc)
            pair(s + '/apply/scales_short', name, 'apply', order, ww, ya, sc[:2])
            pair(s + '/probe/y_wrong_edge', name, 'probe', order, ww, tuple(a[..., :-1] for a in yp), sc)
            if order:
                pair(s + '/apply/y_missing_F', name, 'apply', order, ww, ya[0], sc)
                pair(s + '/probe/y_missing_F', name, 'probe', order, ww, tuple(a[0] for a in yp), sc)
            if order == ():
                pair(s + '/entries', name, 'entries', order, ww, FX['entries_y'], sc)
                pair(s + '/probe/f32_scales', name, 'probe', order, ww, yp, tuple(a.astype(np.float32) for a in sc))
                pair(s + '/probe/zero_scale', name, 'probe', order, ww, yp,
                     (np.zeros(SHAPE[0]),) + tuple(sc[1:]))
                if jnp is not None:
                    pair(s + '/probe/jax_scales', name, 'probe', order, ww, yp, tuple(jnp.asarray(a) for a in sc))
    # --- check_coordinate_scales and the unscale functions (not renamed: recorded once)
    sc = FX['scales']
    for case, value in [('tuple', sc), ('list', list(sc)), ('packed', packed(sc)), ('PV', pv(sc)),
                        ('short', sc[:2]), ('len1', tuple(np.ones(1) for _ in sc)),
                        ('member_list', (list(sc[0]),) + tuple(sc[1:])), ('number', 3.0), ('dict', {0: 1}),
                        ('member_2d', (sc[0][None],) + tuple(sc[1:])), ('member_number', (2.0,) + tuple(sc[1:])),
                        ('generator', (s_ for s_ in sc))]:
        add('check_coordinate_scales/%s' % case, (lambda v: lambda: prep.check_coordinate_scales(v, SHAPE))(value))
    x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1)) if False else None
    np.random.seed(0)
    x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
    ux = t3.UniformTuckerTensorTrain.from_t3(x)
    for case, value in [('tuple', sc), ('packed', packed(sc)), ('PV', pv(sc)), ('short', sc[:2]),
                        ('len1', tuple(np.ones(1) for _ in sc))]:
        add('t3_unscale_coordinates/%s' % case, (lambda v: lambda: prep.t3_unscale_coordinates(x.data, v))(value))
        add('T3.unscale_coordinates/%s' % case, (lambda v: lambda: x.unscale_coordinates(v).data)(value))
        add('UT3.unscale_coordinates/%s' % case, (lambda v: lambda: ux.unscale_coordinates(v).data[:2])(value))
    add('t3_unscale_coordinates/uniform_x', lambda: prep.t3_unscale_coordinates(ux.data, sc))
    # --- the carried refusals: a PackedVectors to the probe metric and the preparation of derivative data
    for order in [(), (2,)]:
        k = key_of(order)
        yp, ya = FX[k, 'probe_y'], FX[k, 'apply_y']
        add('probe_data_metric/%s/PV' % k, (lambda o, v: lambda: jets.probe_data_metric(o, v, None, None, None))(
            order, pv(yp)))
        add('probe_data_metric/%s/packed' % k, (lambda o, v: lambda: jets.probe_data_metric(o, v, None, None, None))(
            order, packed(yp)))
        add('probe_data_metric/%s/full_PV' % k, (lambda o, v: lambda: jets.probe_data_metric(o, yp, None, v, None))(
            order, pv(yp)))
        add('apply_data_metric/%s/PV' % k, (lambda o, v: lambda: jets.apply_data_metric(o, v, None, None, None))(
            order, pv(yp)))
        add('entries_data_metric/PV', lambda: jets.entries_data_metric(pv(FX['o', 'probe_y']), None, None, None))
        add('prepare_probe_derivative_data/%s/PV' % k,
            (lambda o, v: lambda: jets.prepare_probe_derivative_data(o, v))(order, pv(yp)))
        add('prepare_probe_derivative_data/%s/packed' % k,
            (lambda o, v: lambda: jets.prepare_probe_derivative_data(o, v))(order, packed(yp)))
        add('prepare_probe_derivative_data/%s/validation_PV' % k,
            (lambda o, v: lambda: jets.prepare_probe_derivative_data(o, yp, None, v))(order, pv(yp)))
        add('prepare_apply_derivative_data/%s/PV' % k,
            (lambda o, v: lambda: jets.prepare_apply_derivative_data(o, v))(order, pv(yp)))
        add('probe_jet_to_dual_jet/%s/PV' % k,
            (lambda o, v: lambda: jets.probe_jet_to_dual_jet(o, v, None, None))(order, pv(yp)))
        add('probe_dual_jet_to_jet/%s/PV' % k,
            (lambda o, v: lambda: jets.probe_dual_jet_to_jet(o, v, None, None))(order, pv(yp)))
        add('apply_jet_to_dual_jet/%s/PV' % k,
            (lambda o, v: lambda: jets.apply_jet_to_dual_jet(o, v, None, None))(order, pv(yp)))
    add('affine_jet/PV', lambda: jets.affine_jet(pv(FX['o', 'ww']), pv(FX['o', 'ww'])))
    add('equalizing_weight/PV', lambda: prep.equalizing_weight(pv(FX['o', 'ww'])))
    add('index_to_one_hot/PV', lambda: jets.index_to_one_hot(
        PackedVectors(np.zeros((3, 7), dtype=int), (1, 1, 1)) if PackedVectors else None, SHAPE))


def describe(result):
    """The arrays of a result, flattened in order (tuples of tuples included)."""
    out = []

    def walk(v):
        if isinstance(v, (tuple, list)):
            for e in v:
                walk(e)
        elif v is None or isinstance(v, (str, int, float)) and not isinstance(v, bool):
            out.append(np.asarray(np.nan if v is None else v))
        else:
            out.append(np.asarray(v))
    walk(result)
    return out


def record(prefix):
    build_calls()
    rows, arrays = [], {}
    for rid, thunk in CALLS:
        try:
            result = thunk()
        except AttributeError as e:
            if "has no attribute" in str(e) and ('module' in str(e)):
                rows.append('%s\tGONE\t%s' % (rid, e))
                continue
            rows.append('%s\tRAISE AttributeError\t%s' % (rid, ' '.join(str(e).split())))
            continue
        except Exception as e:                                         # noqa: BLE001 -- the record is the point
            rows.append('%s\tRAISE %s\t%s' % (rid, type(e).__name__, ' '.join(str(e).split())))
            continue
        arrs = describe(result)
        kind = type(result).__name__
        shapes = [tuple(a.shape) for a in arrs]
        dtypes = sorted({str(a.dtype) for a in arrs})
        rows.append('%s\tRUN\t%s n=%d shapes=%s dtypes=%s' % (rid, kind, len(arrs), shapes if len(shapes) < 7 else
                                                              str(shapes[:6]) + '...', dtypes))
        for j, a in enumerate(arrs):
            arrays['%s#%d' % (rid, j)] = a
    with open(prefix + '.txt', 'w') as f:
        f.write('\n'.join(rows) + '\n')
    np.savez(prefix + '.npz', **arrays)
    n_run = sum('\tRUN\t' in r for r in rows)
    n_gone = sum('\tGONE\t' in r for r in rows)
    print('%d rows: %d run, %d raise, %d gone' % (len(rows), n_run, len(rows) - n_run - n_gone, n_gone))


def compare(old_prefix, new_prefix):
    """Every array of an `.old` row of OLD against the same stem's `.new` row of NEW, bitwise and dtype."""
    A, B = np.load(old_prefix + '.npz'), np.load(new_prefix + '.npz')
    bit = differ = missing = 0
    for key in sorted(A.files):
        rid, j = key.rsplit('#', 1)
        if not rid.endswith('.old'):
            continue
        new_key = rid[:-4] + '.new#' + j
        if new_key not in B.files:
            missing += 1
            continue
        a, b = A[key], B[new_key]
        if a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc'):
            bit += 1
        else:
            differ += 1
            print('DIFFER', key, a.dtype, b.dtype, a.shape, b.shape)
    print('bitwise %d, differ %d, no new row %d' % (bit, differ, missing))


if __name__ == '__main__':
    if sys.argv[1] == 'record':
        record(sys.argv[2])
    elif sys.argv[1] == 'compare':
        compare(sys.argv[2], sys.argv[3])
