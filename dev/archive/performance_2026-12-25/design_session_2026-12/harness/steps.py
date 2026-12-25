"""Time one three-operand contraction under each first pair (SPEC.md, "The step-level experiment").

    python steps.py --cases FILE.jsonl --out RESULTS.jsonl      a whole list in this process; resumes
    python steps.py --case '{"cls": "sweep", "a": 32}'          one case

The device is the one the process sees (set CUDA_VISIBLE_DEVICES and JAX_PLATFORMS); run.py runs a step list too, one
process per case. In a list the library's and jax's caches are cleared between cases, because the hooks are read when a
contraction is traced and are not part of any cache key.
"""
import argparse
import gc
import time
from typing import Any, Dict

import numpy as np

import measure
import rules
import run as runner

DEFAULTS = dict(cls='sweep', W=1024, a=8, n=8, b=8, order=[], leaf_slots=None, K=None, dtype='float64', seed=0,
                backend='jax', first_pair='default', carrier='default', form='default', min_time=0.5, min_reps=5, tag=None)
STRINGS = dict(sweep='PWCa,Caib,P~WCi->PWCb', trunk='PWCa,Caib,PWKCb->PWKCi', readout='PWKCa,P~WCi,PWCb->KCaib')
CHOICES = dict(cls=tuple(STRINGS), dtype=('float64', 'float32'), backend=('jax', 'numpy'),
               first_pair=('default',) + tuple(rules.FIRST_PAIR_RULES), carrier=('default',) + tuple(rules.CARRIER_RULES),
               form=('default', 'loop', 'scan'))


def operands(c):
    """The three arrays. A full jet has the slots of the box F = order + 1, a leaf its own."""
    F, leaf, W, K = tuple(k + 1 for k in c['order']), tuple(c['leaf_slots']), (c['W'],), () if c['K'] is None else (c['K'],)
    a, n, b = c['a'], c['n'], c['b']
    shapes = dict(sweep=(F + W + (a,), (a, n, b), leaf + W + (n,)),
                  trunk=(F + W + (a,), (a, n, b), F + W + K + (b,)),
                  readout=(F + W + K + (a,), leaf + W + (n,), F + W + (b,)))[c['cls']]
    rng = np.random.default_rng(c['seed'])
    return tuple(rng.standard_normal(shape).astype(c['dtype']) for shape in shapes)


def clear_caches():
    """Every lru cache of the contraction module (roles, scan bodies, paths) and jax's own."""
    import jax
    import t3toolbox.backend.base.contractions as contractions
    for value in vars(contractions).values():
        if callable(getattr(value, 'cache_clear', None)):
            value.cache_clear()
    jax.clear_caches()
    gc.collect()


def measure_step(given: Dict[str, Any], record: Dict[str, Any], phase) -> None:
    phase('case')
    import jax
    import t3toolbox.backend.base.contractions as contractions
    c = measure.problem_module.filled(given, DEFAULTS, CHOICES)
    c['order'] = list(c['order'])
    c['leaf_slots'] = [2] * len(c['order']) if c['leaf_slots'] is None else list(c['leaf_slots'])
    if len(c['leaf_slots']) != len(c['order']):
        raise ValueError('leaf_slots needs one entry per jet axis')
    if c['cls'] == 'sweep' and c['K'] is not None:
        raise ValueError("cls 'sweep' has no K")
    record['case'] = c
    clear_caches()
    rules.set_hooks(c['first_pair'], c['carrier'], c['form'])
    rule, traced = contractions.PROTO_FIRST_PAIR, []

    def logged(grouped, expanded, shapes):                  # the rule, its answers noted; None is today's behaviour
        pair = None if rule is None else rule(grouped, expanded, shapes)
        traced.append((grouped, expanded, shapes, pair))
        return pair
    contractions.PROTO_FIRST_PAIR = logged
    contractions.PROTO_LOG.clear()
    phase('environment')
    record['env'] = measure.environment()

    phase('operands')
    arrays = operands(c)
    lens = contractions.GroupLengths(P=len(c['order']), W=1, K=0 if c['K'] is None else 1, C=0)
    form = 'scan' if c['form'] == 'default' else c['form']               # the uniform layout's

    def fn(*arrays):
        return contractions.jet_contract(STRINGS[c['cls']], *arrays, lens=lens, order=tuple(c['order']), over_orders=form)
    compiles = len(measure.COMPILES)
    if c['backend'] == 'jax':
        arrays = jax.device_put(arrays)
    phase('compile')
    call = measure.compiled_function(fn, arrays, record, c['backend'] == 'jax')
    phase('calls')
    if c['backend'] == 'numpy':                             # traced by one call, and then the plain rule for the timing
        call(*arrays)
    seen, log = list(traced), list(contractions.PROTO_LOG)
    contractions.PROTO_FIRST_PAIR = rule
    out = measure.time_calls(call, arrays, record, c['min_time'], c['min_reps'])
    stats = measure.memory_stats()
    record.update(gpu_peak_bytes=stats['peak'], gpu_bytes_in_use=stats['in_use'],      # the peak: of the process so far
                  n_compiles=len(measure.COMPILES) - compiles)
    phase('checksums')
    record['checksums'] = dict(out=measure.checksum(out))
    record['proto_log'] = [dict(step=step, shapes=shapes, pair=pair) for step, shapes, pair in log]
    record['contractions'] = []
    for grouped, expanded, shapes, pair in seen:            # pair None: the library's or jax's own choice, not visible
        costs = {'%d%d' % p: cost for p, cost in rules.pair_costs(expanded, shapes).items()}
        record['contractions'].append(dict(step=grouped, shapes=shapes, pair=pair,
                                           cost=None if pair is None else costs['%d%d' % tuple(sorted(pair))],
                                           all_costs=costs))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument('--case', help='one case, a JSON object')
    which.add_argument('--cases', help='a list of cases, one JSON object per line')
    parser.add_argument('--out', help='the record (--case; default: print it) or the results file (--cases)')
    options = parser.parse_args()
    measure.start_jax()
    if options.case is not None:
        return measure.write_one(measure_step, options.case, options.out)
    if options.out is None:
        parser.error('--cases needs --out')
    cases = runner.read_cases(options.cases)
    todo = runner.pending(cases, options.out)
    print('%d cases, %d to run' % (len(cases), len(todo)), flush=True)
    for i, (key, case) in enumerate(todo):
        t0 = time.time()
        record = dict(measure.run(measure_step, case), key=key)
        record['wall_s'] = time.time() - t0
        runner.append_result(options.out, record)
        print('[%d/%d] %s %5.1f s  %s' % (i + 1, len(todo), key, record['wall_s'], runner.summary(record)), flush=True)


if __name__ == '__main__':
    main()
