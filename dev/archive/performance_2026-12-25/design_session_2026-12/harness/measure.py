"""Measure one engine case in this process and write one JSON record (SPEC.md, "What one case records").

    python measure.py --case '{"kind": "apply", "op": "fg"}' [--out FILE]

The record is filled as the measurement goes: a failure adds ``error`` and ``error_phase`` and keeps what came before.
``run.py`` calls this with the environment of the case (devices, flags, PYTHONPATH).
"""
import argparse
import gc
import json
import os
import platform
import time
import traceback
from typing import Any, Callable, Dict

import numpy as np

import kernels
import problem as problem_module
import rules

COMPILE_EVENT = '/jax/core/compile/backend_compile_duration'
COMPILES = []                                               # seconds of every backend compile of this process


def start_jax():
    """64-bit on, and every backend compile counted from here. Once per process."""
    import jax
    import jax.monitoring
    jax.config.update('jax_enable_x64', True)
    jax.monitoring.register_event_duration_secs_listener(
        lambda event, seconds, **_: COMPILES.append(seconds) if event == COMPILE_EVENT else None)


def environment() -> Dict[str, Any]:
    import jax
    import t3toolbox
    devices = jax.devices()
    return dict(jax=jax.__version__, numpy=np.__version__, platform=devices[0].platform, device=devices[0].device_kind,
                n_devices=len(devices), host=platform.node(), time=time.strftime('%Y-%m-%dT%H:%M:%S'),
                library=os.path.dirname(t3toolbox.__file__), xla_flags=os.environ.get('XLA_FLAGS', ''),
                preallocate=os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE', 'default'))


def count_equations(jaxpr) -> int:                          # scan bodies counted once
    from jax.extend.core import jaxprs_in_params
    return sum(1 + sum(count_equations(sub) for sub in jaxprs_in_params(eqn.params)) for eqn in jaxpr.eqns)


def memory_stats() -> Dict[str, Any]:
    """The largest peak and the largest use over this process's devices; None where the platform has no count (cpu)."""
    import jax
    stats = [device.memory_stats() or {} for device in jax.local_devices()]

    def largest(key):
        return max((s[key] for s in stats if key in s), default=None)
    return dict(peak=largest('peak_bytes_in_use'), in_use=largest('bytes_in_use'))


def checksum(a) -> Dict[str, Any]:
    """The 2-norm and the sum of an array, summed in float64 on the host (on the device it could run out of memory)."""
    a = np.asarray(a).reshape(-1)
    return dict(size=a.size, norm=float(np.sqrt(np.einsum('i,i->', a, a, dtype=np.float64))),
                sum=float(np.sum(a, dtype=np.float64)))


def wait(out):
    import jax
    return jax.block_until_ready(out)                       # numpy arrays pass through


def compiled_function(fn: Callable, args, record: Dict[str, Any], jit: bool) -> Callable:
    """fn compiled for args, the compile timed and XLA's own count of its memory recorded; fn itself if not jit."""
    if not jit:
        return fn
    import jax
    t0 = time.perf_counter()
    lowered = jax.jit(fn).lower(*args)
    t1 = time.perf_counter()
    compiled = lowered.compile()
    t2 = time.perf_counter()
    record.update(compile_s=t2 - t0, lower_s=t1 - t0)       # lower_s: the part of compile_s that is Python and tracing
    try:
        memory = compiled.memory_analysis()
    except Exception:                                       # not offered on every platform
        memory = None
    for ours, theirs in (('xla_temp_bytes', 'temp_size_in_bytes'), ('xla_argument_bytes', 'argument_size_in_bytes'),
                         ('xla_output_bytes', 'output_size_in_bytes')):
        record[ours] = getattr(memory, theirs, None)        # of one device, on a sharded case
    return compiled


def time_calls(fn: Callable, args, record: Dict[str, Any], min_time: float, min_reps: int):
    """The first call, then repeated calls, each ended by block_until_ready. Returns the last output."""
    t0 = time.perf_counter()
    out = wait(fn(*args))
    record['first_call_s'] = time.perf_counter() - t0
    before, times = len(COMPILES), []
    while sum(times) < min_time or len(times) < max(1, min_reps):
        out = None                                          # freed before the next call makes its own
        t0 = time.perf_counter()
        out = wait(fn(*args))
        times.append(time.perf_counter() - t0)
    record.update(steady_median_s=float(np.median(times)), steady_min_s=min(times), steady_reps=len(times),
                  steady_n_compiles=len(COMPILES) - before)              # should be 0: a compile would spoil the times
    return out


def named_outputs(c, out) -> Dict[str, Any]:
    """The arrays of a driver's output by name: 'f', 'g.0', 'xi', and on ragged 'g.0.3' (a mode's block)."""
    sums, kept = out
    named = {}

    def add(name, value):
        if isinstance(value, (tuple, list)):
            for i, part in enumerate(value):
                add('%s.%d' % (name, i), part)
        else:
            named[name] = value
    for name, value in list(zip(kernels.WANT[c['op']], sums)) + sorted(kept.items()):
        add(name, value)
    return named


def prepare(c, record, phase):
    """(the function to time, its arguments), the held variables of the operation computed."""
    phase('problem')
    problem = problem_module.make_problem(c)
    record.update(problem.facts)
    mesh = kernels.make_mesh(c)
    point, chunk = kernels.place(c, problem, mesh)
    static, jit = problem.static, c['backend'] == 'jax'
    del problem
    if c['op'] in problem_module.NEEDS_HELD:
        phase('held')
        build = kernels.make_driver(dict(c, op='build', driver='scan' if c['driver'] == 'scan2' else c['driver']),
                                    static, mesh)
        _, chunk['held'] = wait(compiled_function(build, (point, chunk), {}, jit)(point, chunk))
    return kernels.make_driver(c, static, mesh), (point, chunk)


def measure(given: Dict[str, Any], record: Dict[str, Any], phase: Callable[[str], None]) -> None:
    """Fill the record of the case. ``phase`` is told the name of each part before it runs."""
    phase('case')
    c = problem_module.full_case(given)
    record['case'] = c
    start_jax()
    import jax
    rules.set_hooks(c['first_pair'], c['carrier'], c['form'], c['sites'])
    if c['matmul_precision'] is not None:
        jax.config.update('jax_default_matmul_precision', c['matmul_precision'])
    phase('environment')
    record['env'] = environment()

    fn, args = prepare(c, record, phase)
    record['gpu_peak_before_bytes'] = memory_stats()['peak']     # a peak no larger than this one is not the operation's
    phase('compile')
    if c['count_equations']:
        record['n_equations'] = count_equations(jax.make_jaxpr(fn)(*args).jaxpr) if c['backend'] == 'jax' else None
    from t3toolbox.backend.base import contractions
    contractions.PROTO_LOG.clear()
    call = compiled_function(fn, args, record, c['backend'] == 'jax')
    record['first_pairs'] = {pair: sum(('%d%d' % taken) == pair for _, _, taken in contractions.PROTO_LOG)
                             for pair in ('01', '02', '12')}             # of the contractions traced; zeros: no rule set
    phase('calls')
    try:
        out = time_calls(call, args, record, c['min_time'], c['min_reps'])
    finally:
        stats = memory_stats()
        record.update(gpu_peak_bytes=stats['peak'], gpu_bytes_in_use=stats['in_use'],
                      n_compiles=len(COMPILES), compile_events_s=sum(COMPILES))
    phase('checksums')
    outputs = {name: np.asarray(a) for name, a in named_outputs(c, out).items()}
    out = None
    record['checksums'] = {name: checksum(a) for name, a in outputs.items()}

    if c['compare_float64'] and c['dtype'] == 'float32':    # after every measurement: it takes memory and compiles
        fn = args = call = None
        gc.collect()
        c64 = dict(c, dtype='float64')
        fn, args = prepare(c64, {}, lambda name: phase('compare_float64: ' + name))
        phase('compare_float64')
        exact = wait(compiled_function(fn, args, {}, c['backend'] == 'jax')(*args))
        errors = {}
        for name, a in named_outputs(c64, exact).items():
            a = np.asarray(a)
            errors[name] = float(np.max(np.abs(outputs[name] - a)) / max(float(np.max(np.abs(a))), 1e-300))
        record['rel_err_vs_float64'] = errors


def run(measure_fn: Callable, given: Dict[str, Any]) -> Dict[str, Any]:
    """The record of a case, an exception recorded as a result."""
    record, now = {'case': given, 'tag': given.get('tag')}, ['']

    def phase(name):
        now[0] = name
    try:
        measure_fn(given, record, phase)
    except Exception as e:                                  # out of memory is one of the results looked for
        record.update(error='%s: %s' % (type(e).__name__, str(e)[:2000]), error_phase=now[0],
                      traceback=traceback.format_exc()[-3000:])
    return record


def write_one(measure_fn: Callable, case: str, out: str) -> None:
    text = json.dumps(run(measure_fn, json.loads(case)))
    if out is None:
        print(text)
    else:
        with open(out, 'w') as f:
            f.write(text + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--case', required=True, help='the case, a JSON object')
    parser.add_argument('--out', help='write the record here; default: print it')
    options = parser.parse_args()
    write_one(measure, options.case, options.out)
