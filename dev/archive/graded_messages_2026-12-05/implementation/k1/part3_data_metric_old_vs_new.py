#!/usr/bin/env python3
"""P3-1's condition: jets.data_metric of the working tree against part 2's (git a6167bdb), bitwise, dtype included, on
every pairing of r (int64, float32, float64), the weight (none, int64, float32, float64) and the scale (none, a float,
a float32, a 0-d array), plain and ragged. Run from the repository root: PYTHONPATH=$PWD python -B <this file>."""
import importlib.util, itertools, subprocess, tempfile
import numpy as np
import t3toolbox.backend.jets as new
with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as handle:
    handle.write(subprocess.run(['git', 'show', 'a6167bdb:t3toolbox/backend/jets.py'], capture_output=True,
                                text=True, check=True).stdout)
spec = importlib.util.spec_from_file_location('old_jets', handle.name)
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
rng, n = np.random.default_rng(1), 0
for rd, wd, g in itertools.product(['int64', 'float32', 'float64'], [None, 'int64', 'float32', 'float64'],
                                   [None, 0.5, np.float32(0.5), np.array(2.0)]):
    r = (rng.standard_normal((3, 4)) * 5).astype(rd)
    w = None if wd is None else (rng.random((3, 1)) * 3 + 1).astype(wd)
    for rr, ww in ((r, w), ([r, r[:2]], None if w is None else [w, w[:2]])):
        a, b = old.data_metric(rr, ww, g), new.data_metric(rr, ww, g)
        for x, y in zip(a if isinstance(a, tuple) else [a], b if isinstance(b, tuple) else [b]):
            assert x.dtype == y.dtype and np.array_equal(x, y), (rd, wd, g)
            n += 1
print('data_metric, part 2 against part 3: %d arrays bitwise, dtype included' % n)
