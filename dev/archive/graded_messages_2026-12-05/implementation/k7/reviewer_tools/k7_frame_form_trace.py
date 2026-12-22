"""K7 reviewer: a trace of every caller of ``sampling_variables.frame_form`` (O2), as a pytest plugin.

``-p k7_frame_form_trace``, ``K7F_OUT=<file>``: records, per call, the immediate caller (module.function), the layout
returned, and whether any store other than the first is in the other container (what F1 to F4 would refuse).
"""
import collections
import json
import os
import sys

CALLS = collections.Counter()
MIXED = collections.Counter()


def pytest_configure(config):
    import t3toolbox.backend.sampling_variables as sv
    orig = sv.frame_form

    def frame_form(frame, *a, **k):
        out = orig(frame, *a, **k)
        f = sys._getframe(1)
        caller = '%s.%s' % (os.path.basename(f.f_code.co_filename)[:-3], f.f_code.co_name)
        CALLS[(caller, out[0] if isinstance(out, tuple) else str(out))] += 1
        try:
            first = isinstance(frame[0], (tuple, list))
            n = 2 if len(frame) in (2, 4) and not first or len(frame) == 2 else 4
            others = frame[1:n]
            if any(isinstance(s, (tuple, list)) != first for s in others):
                MIXED[caller] += 1
        except Exception:
            pass
        return out
    for name, mod in list(sys.modules.items()):
        if name.startswith('t3toolbox') and mod is not None:
            for key, value in list(vars(mod).items()):
                if value is orig:
                    setattr(mod, key, frame_form)


def pytest_unconfigure(config):
    with open(os.environ.get('K7F_OUT', 'frame_form_trace.json'), 'w') as fh:
        json.dump({'calls': [[c, l, n] for (c, l), n in CALLS.items()], 'mixed': dict(MIXED)}, fh, indent=1)
