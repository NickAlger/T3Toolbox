"""K7 design: the census of today's hostile coverage (a pytest plugin; ``-p k7_census``; nothing is changed).

For every call of the engine on a uniform frame or point, of ``ut3_unscale_coordinates`` and of the oracle's query on
a uniform frame, it records which public entry of the library the call came through (the outermost frame of the call
stack in a module of the surface: a twin, a frontend method, the oracle, an optimizer, ...) and whether any input
reached the engine with something other than zero in its padding (finite junk; nonfinite junk), and the test that
made the call. Written to ``K7_OUT/census_<pid>.json``: {entry: {test: [calls, calls with finite junk, calls with
nonfinite junk]}}. The padding is read as in ``k7_shim.py`` (this folder's own table, never the engine's).
"""
import functools
import inspect
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k7_shim as ks      # noqa: E402  (its helpers only; its mode is 'off' unless K7_MODE is set)

OUT = os.environ.get('K7_OUT', '.')
REC = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
SURFACE = ('t3toolbox/backend/ut3_sampling.py', 't3toolbox/backend/utv_sampling.py',
           't3toolbox/backend/fitting.py', 't3toolbox/backend/optimizers.py', 't3toolbox/backend/data_preparation.py',
           't3toolbox/backend/geometry.py', 't3toolbox/backend/uniform_fitting.py',
           't3toolbox/uniform_tucker_tensor_train.py', 't3toolbox/uniform_manifold.py', 't3toolbox/fitting.py',
           't3toolbox/optimizers.py', 't3toolbox/backend/sampling_variables.py')


def _entry():
    """The outermost frame of the stack in a surface module, called from outside the library (a test)."""
    f = sys._getframe(2)
    outer = None
    while f is not None:
        path = f.f_code.co_filename.replace(os.sep, '/')
        if any(path.endswith(s) for s in SURFACE):
            outer = '%s.%s' % (path.rsplit('/', 1)[1][:-3], f.f_code.co_name)
        elif '/tests/' in path:
            break
        f = f.f_back
    return outer or '?'


def _status(values):
    worst = 0
    for x, real in values:
        s = ks._had_junk(x, real)
        if s == 'nonfinite':
            worst = 2
        elif s == 'finite':
            worst = max(worst, 1)
    return worst


def _engine_inputs(b):
    frame = b['frame']
    if not (isinstance(frame, (tuple, list)) and hasattr(frame[0], 'shape') and not isinstance(frame[0], tuple)):
        return None
    fam = ks._families(frame)
    names = ('down_tucker', 'up_tt', 'left_tt', 'right_tt') if len(frame) == 6 else ('down_tucker', 'left_tt')
    vals = [(frame[k], ks._real(frame[k].shape, ks.SPEC[n], fam)) for k, n in enumerate(names)]
    kind = b['kind']
    if kind != 'entries' and hasattr(b['sample'], 'shape'):
        vals.append((b['sample'], ks._edge_real(b['sample'].shape, fam)))
    if kind == 'probe':
        for name in ('y', 'full_weight'):
            v = b.get(name)
            if v is not None and hasattr(v, 'shape') and np.ndim(v) >= 2:
                vals.append((v, ks._edge_real(v.shape, fam)))
    var = b.get('variations')
    if var is not None and all(hasattr(a, 'shape') for a in var):
        vals += [(var[0], ks._real(var[0].shape, ks.SPEC['tucker_var'], fam)),
                 (var[1], ks._real(var[1].shape, ks.SPEC['tt_var'], fam))]
    cd = b.get('core_directions')
    if cd is not None and all(hasattr(a, 'shape') for a in cd):
        vals += [(cd[0], ks._real(cd[0].shape, ks.SPEC['down_tucker'], fam)),
                 (cd[1], ks._real(cd[1].shape, ks.SPEC['left_tt'], fam))]
    held = b.get('held')
    if held is not None and kind == 'probe':
        for name in held.keys():
            v = held[name]
            if name in ('Jp', 'r', 'z') and hasattr(v, 'shape'):
                vals.append((v, ks._edge_real(v.shape, fam)))
    return vals


def install():
    import t3toolbox.backend.sampling_variables as sv
    orig = sv.sampling_variables
    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def engine(*args, **kwargs):
        try:
            b = sig.bind(*args, **kwargs)
            b.apply_defaults()
            frame = b.arguments['frame']
            if isinstance(frame, (tuple, list)) and frame:           # the stores' containers (the carried refusal)
                n = {6: 4, 4: 2 if hasattr(frame[0], 'shape') and not isinstance(frame[0], tuple) else 4,
                     2: 2}.get(len(frame), 0)
                uniform = hasattr(frame[0], 'shape') and not isinstance(frame[0], (tuple, list))
                mixed = [k for k, s in enumerate(frame[1:n], 1)
                         if (isinstance(s, (tuple, list)) if uniform else not isinstance(s, (tuple, list)))]
                if mixed:
                    test = os.environ.get('PYTEST_CURRENT_TEST', '?').rsplit(' (', 1)[0]
                    REC['MIXED-STORES'][test][0] += 1
            vals = _engine_inputs(dict(b.arguments))
            if vals is not None:
                rec = REC[_entry()][os.environ.get('PYTEST_CURRENT_TEST', '?').rsplit(' (', 1)[0]]
                rec[0] += 1
                s = _status(vals)
                if s:
                    rec[s] += 1
        except Exception:
            pass
        return orig(*args, **kwargs)
    sv.sampling_variables = engine


def pytest_configure(config):
    install()


def pytest_unconfigure(config):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'census_%d.json' % os.getpid()), 'w') as fh:
        json.dump({k: dict(v) for k, v in REC.items()}, fh, indent=1, sort_keys=True)
