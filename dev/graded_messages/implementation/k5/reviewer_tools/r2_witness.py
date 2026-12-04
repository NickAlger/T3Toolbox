"""K5, second reviewer (Claude), 2026-12-03: the values witness for K5's builds. K4's `r5_witness.py` (itself
`r4_witness.py`: the values at the uniform chokepoints normalized to the real modes, the forms, the raises, the RNGs
seeded by node id) with the chokepoints K5's conversions go through, which are BACKEND calls:

  twin-in / twin-in-raw / twin-out   every function of ut3_sampling.__all__ and utv_sampling.__all__: the per-mode
                                     arguments (ww, a probe c) normalized as r4 does at the point's or frame's N (a
                                     tuple packed exactly as the engine's pack_if_ragged, a bare array as it is, the
                                     padding zeroed by the mode sizes; raw beside), an index as one int64 array; the
                                     rest of the arguments hashed as they are; a probe-type RESULT (ut3_probe,
                                     ut3_probe_corewise_tangent, utv_probe) read as its d real modes (a ragged tuple
                                     as it is, one packed array sliced by the shape), everything else as it is.
  unpack-out   (a SET)               packing.unpack_vectors' result (also reached as ut3_operations.unpack_vectors,
                                     the same function object): in the tree before K5 a twin unpacks a probe result
                                     for a ragged caller; a converted test must unpack it itself, at the same sizes.
                                     A test that stops unpacking (compares a packed array, padding included) or
                                     unpacks at other sizes shows here. A set: the number of unpacks may change.
  pack_batch-out (a SET)             uniform_fitting.pack_batch's return (sample, y, full weight, block weight, as
                                     they are): packing a packed batch again returns it as it is today, so a set.
  forms: pack_batch                  the members already packed when pack_batch is called (B1), and who called it
  raised                             r5's raise sites plus the twins, pack_vectors, unpack_vectors, pack_index,
                                     pack_batch (a test whose subject is a later check, now answered by the packer
                                     the conversion put in front of it, shows as a changed RAISED set).

    R4W=<prefix> PYTHONPATH=<tree>:<this dir>:<k4 tools dir> python -B -m pytest <files> -p r2_witness [-n 2]
    python3 r2_witness.py compare <prefixA> <prefixB> [--map MAP] [--files f1,f2]
Runs beside `-p k5_ragged_witness` (its wrappers carry __wrapped__, so the signatures bind).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', '..', 'k4', 'reviewer_tools'))
sys.path.insert(0, _HERE)
import r5_witness as _r5  # noqa: E402
_w = _r5._w

_SET_SITES = ('unpack-out', 'pack_batch-out')
_PROBE_TWINS = {'ut3_probe', 'ut3_probe_corewise_tangent', 'utv_probe'}
_C_PER_MODE = {'ut3_probe_corewise_transpose', 'ut3_probe_corewise_hessian', 'utv_probe_transpose'}
_r5_install = _w._install
_w._RAW['twin-in'] = 'twin-in-raw'           # a difference in twin-in-raw alone is PADDING-ONLY, as r4's raw sites


def _k5w_caller():
    '''k5_ragged_witness's _caller, skipping this witness's frames too (else the caller is r4_witness.py).'''
    import traceback
    for fr in reversed(traceback.extract_stack()[:-3]):
        f = fr.filename
        if '/t3toolbox/backend/' in f or f.endswith(('k5_ragged_witness.py', 'r4_witness.py', 'r2_witness.py')):
            continue
        return '%s:%d' % (os.path.relpath(f) if not f.startswith('<') else f, fr.lineno)
    return '?'


def _install():
    _r5_install()
    import inspect
    import numpy as np
    import t3toolbox.backend.ut3_sampling as ut3s
    import t3toolbox.backend.utv_sampling as utvs
    import t3toolbox.backend.packing as packing
    import t3toolbox.backend.uniform_fitting as uf
    for mod in (ut3s, utvs):
        for name in mod.__all__:
            _w._RAISES[name] = 1
    for name in ('pack_vectors', 'unpack_vectors', 'pack_index', 'pack_batch'):
        _w._RAISES[name] = 1

    def geometry(obj):
        # a point (B, G, shape, masks) or a frame (D, U, L, R, shape, masks): the shape is [-2], N off the first array
        return tuple(obj[-2]), int(np.shape(obj[0])[-1])

    for mod in (ut3s, utvs):
        for name in mod.__all__:
            original = getattr(mod, name)
            try:
                params = list(inspect.signature(original).parameters)
            except (TypeError, ValueError):
                continue
            first = params[0]

            def before(b, _name=name, _first=first):
                obj = b.get(_first)
                shape, N = geometry(obj)
                order = b.get('order', ())
                len_P = len(order) if isinstance(order, tuple) else 0
                ins, raws = [], []
                for key in sorted(b):
                    v = b[key]
                    if key == 'ww':
                        m, r = _w._per_mode(v, shape, N, len_P)
                    elif key == 'index':
                        m = r = _w._index(v)
                    elif key == 'c' and _name in _C_PER_MODE:
                        m, r = _w._per_mode(v, shape, N)
                    else:
                        m = r = _w._h(v)
                    ins.append('%s=%s' % (key, m))
                    raws.append('%s=%s' % (key, r))
                _w._val('twin-in', '%s %s' % (_name, ' '.join(ins)))
                _w._val('twin-in-raw', '%s %s' % (_name, ' '.join(raws)))

            def after(out, b, _name=name, _first=first):
                if _name in _PROBE_TWINS:
                    shape, _ = geometry(b.get(_first))
                    out = _w._real_modes(out, shape)
                _w._val('twin-out', '%s %s' % (_name, _w._h(out)))
            _w._wrap(mod, name, before, after)

    _w._wrap(packing, 'unpack_vectors', lambda b: None,
             lambda out, b: _w._val('unpack-out', _w._h(out)))
    for name in ('pack_vectors', 'pack_index'):
        _w._wrap(packing, name, lambda b: None)

    def batch_out(out, b):
        _w._val('pack_batch-out', '%s %s' % (getattr(out, 'kind', '?'), _w._h(
            tuple(getattr(out, n, None) for n in ('sample', 'y', 'full_weight', 'block_weight')))))
    def batch_in(b):                              # B1's form: a member already packed (K5 refuses it)
        batch = b.get('batch')
        packed = [n for n in ('sample', 'y', 'full_weight')
                  if _w._form(getattr(batch, n, None)) == 'array' and getattr(batch, 'kind', None) != 'entries'
                  and not (n != 'sample' and getattr(batch, 'kind', None) != 'probe')]
        if getattr(batch, 'kind', None) == 'entries' and _w._form(getattr(batch, 'sample', None)) == 'array':
            packed.append('index')
        _w._forms[('pack_batch', ','.join(packed) or '-', _w._via(3))] += 1
    _w._wrap(uf, 'pack_batch', batch_in, batch_out)
    _w._rebind_aliases()


_w._install = _install
_r4_teardown = _w.pytest_runtest_teardown


def pytest_configure(config):
    k5w = sys.modules.get('k5_ragged_witness')
    if k5w is not None:
        k5w._caller = _k5w_caller
    _w.pytest_configure(config)


def pytest_runtest_setup(item):
    _w.pytest_runtest_setup(item)


def pytest_runtest_teardown(item):
    for site in _SET_SITES:                       # sets: a count of unpacks or of repacks is not a value
        if site in _w._values:
            _w._values[site] = sorted(set(_w._values[site]))
    _r4_teardown(item)


if __name__ == '__main__':
    args = sys.argv[1:]
    mp = _r5._mapping(args[args.index('--map') + 1]) if '--map' in args else {}
    fl = args[args.index('--files') + 1].split(',') if '--files' in args else None
    if args and args[0] == 'compare':
        _r5.compare(args[1], args[2], mp, fl)
    elif args and args[0] == 'raised':
        _r5.raised(args[1], args[2], mp)
    else:
        print(__doc__)
