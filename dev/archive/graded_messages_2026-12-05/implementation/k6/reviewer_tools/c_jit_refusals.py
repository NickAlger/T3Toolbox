"""K6, part R's reviewer (Claude), 2026-12-04: the designer's refusal table (k6/refusals.py) run again inside
`jax.jit`, the table's arrays traced.

    PYTHONPATH=<tree> .../python -B c_jit_refusals.py

refusals.py is executed without its final `main()`; its module-level arrays (the data, the sample, the scales, their
packed forms, the tensors) are then replaced, for the duration of one trace, by the tracers of a jitted function, and
each row's call is made inside that trace. A refusal must be raised while tracing with the table's type and whole
message (a structural check never reads a traced value). The S1 rows (the geometry member, called eagerly by the
optimizers) are skipped. Rows whose lambdas bound an array as a default argument (J4's `value=`) see numpy constants
in the trace: counted apart as CONST.
"""
import os
import sys

import numpy as np
import jax

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'refusals.py')
TRACED = ('y', 'ya', 'ww', 'scales', 'packed_y', 'pv_y', 'packed_ww', 'pv_ww', 'packed_s', 'pv_s', 'x', 'hostile_y',
          'full', 'ww0', 'ux_data')


def main():
    text = open(SRC).read()
    assert text.rstrip().endswith('main()')
    ns = {'__name__': 'refusals_rows', '__file__': SRC}
    exec(compile(text.rstrip()[:-len('main()')], SRC, 'exec'), ns)
    names = [n for n in TRACED if n in ns]
    values = {n: ns[n] for n in names}
    counts = dict(PASS=0, FAIL=0, SKIP=0)
    for rid, call, error, words, fix, reference in ns['ROWS']:
        if rid.startswith('S1'):
            counts['SKIP'] += 1
            continue
        const = any(isinstance(d, (list, tuple, np.ndarray)) for d in (call.__defaults__ or ()))

        def traced(*arrays):
            ns.update(zip(names, arrays))
            try:
                call()
            finally:
                ns.update(values)
            return 0.0

        try:
            jax.jit(traced)(*[values[n] for n in names])
            got = 'no error'
        except Exception as e:                                             # noqa: BLE001
            got = (type(e), str(e))
        ok = got == (error, words)
        counts['PASS' if ok else 'FAIL'] += 1
        tag = ('PASS' if ok else 'FAIL') + (' CONST' if const else '')
        print('%-10s %s%s' % (tag, rid, '' if ok else '\n      expected %s: %s\n      got      %s' % (
            error.__name__, words, got if got == 'no error' else '%s: %s' % (got[0].__name__, got[1][:300]))))
    print('under jit: %(PASS)d pass, %(FAIL)d fail, %(SKIP)d skipped (S1)' % counts)


main()
