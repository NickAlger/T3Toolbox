"""Run a list of cases, one process per case, one JSON line per result.

    python run.py --cases FILE.jsonl --out RESULTS.jsonl --device gpu:0 | gpu:0,1,2,3 | cpu
                  [--timeout SECONDS] [--no-preallocate] [--lib DIR]

A case with a field ``cls`` is a step case (steps.py), any other an engine case (measure.py). A case whose key is in the
output already is skipped, failed ones included, so a stopped run resumes: delete a line to run its case again. What is
wrong with the machine or the command, and not with the case, is not recorded: no usable device (the run stops), or fewer
devices than shards.
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


# ---- the case and result files, shared with steps.py ----------------------------------------------------------------
def case_key(case) -> str:
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def read_cases(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip() and not line.lstrip().startswith('#')]


def read_results(path):
    """The records of a results file; a line cut short by a crash is dropped, and its case runs again."""
    records = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
    return records


def append_result(path, record):
    """One line, on the disk when this returns; on a line of its own even after a line cut short."""
    with open(path, 'ab+') as f:
        if f.seek(0, os.SEEK_END) > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b'\n':
                f.write(b'\n')
        f.write((json.dumps(record) + '\n').encode())
        f.flush()
        os.fsync(f.fileno())


def pending(cases, out):
    """(key, case) of the cases with no result yet, each once."""
    done = {record.get('key') for record in read_results(out)}
    todo = {case_key(case): case for case in cases}
    return [(key, case) for key, case in todo.items() if key not in done]


def summary(record) -> str:
    if 'error' in record:
        return 'ERROR (%s) %s' % (record.get('error_phase', '?'), record['error'].splitlines()[0][:150])
    compile_s = record.get('compile_s')
    return 'ok  %scall %.3g s' % ('' if compile_s is None else 'compile %.2f s  ' % compile_s, record['steady_median_s'])


# ---- one case in a process of its own --------------------------------------------------------------------------------
def case_environment(case, device, lib, preallocate):
    env = dict(os.environ)
    for name in ('JAX_COMPILATION_CACHE_DIR', 'JAX_ENABLE_COMPILATION_CACHE'):
        env.pop(name, None)                                 # no persistent cache: compile time is measured
    env['PYTHONPATH'] = os.pathsep.join([lib] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    shards = int(case.get('n_shards', 1))
    if device == 'cpu':
        env.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
        if shards > 1:
            env['XLA_FLAGS'] = (env.get('XLA_FLAGS', '') + ' --xla_force_host_platform_device_count=%d' % shards).strip()
    else:
        ids = device[len('gpu:'):].split(',')
        if shards > len(ids):
            raise ValueError('n_shards = %d, and --device %s has %d' % (shards, device, len(ids)))
        # JAX_PLATFORMS: a GPU that jax cannot use is an error, never a silent run on the cpu
        env.update(JAX_PLATFORMS='cuda', CUDA_VISIBLE_DEVICES=','.join(ids if shards > 1 else ids[:1]))
        if not preallocate:
            env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    return env


def kill(process):
    """The process and all it started."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_case(case, options):
    script = os.path.join(HERE, 'steps.py' if 'cls' in case else 'measure.py')
    with tempfile.TemporaryDirectory() as folder:
        result, log = os.path.join(folder, 'result.json'), os.path.join(folder, 'log.txt')
        try:
            env = case_environment(case, options.device, options.lib, options.preallocate)
        except ValueError as e:
            return dict(case=case, tag=case.get('tag'), error='ValueError: %s' % e, error_phase='runner')
        with open(log, 'wb') as f:
            process = subprocess.Popen([sys.executable, script, '--case', json.dumps(case), '--out', result],
                                       env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        error = None
        try:
            process.wait(timeout=options.timeout)
        except subprocess.TimeoutExpired:
            error = 'Timeout: no result after %g s' % options.timeout
        finally:                                            # also when the runner itself is stopped: free the GPU
            kill(process)
        records = read_results(result)
        if error is None and records:
            return records[0]
        with open(log, errors='replace') as f:              # killed or crashed: what it last printed
            tail = f.read()[-3000:]
        return dict(case=case, tag=case.get('tag'), error=error or 'process ended with code %s and no result' %
                    process.returncode, error_phase='process', log_tail=tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cases', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', required=True, help='cpu, gpu:K, or gpu:K,L,... for sharded cases')
    parser.add_argument('--timeout', type=float, default=600.0, help='seconds for one case (default 600)')
    parser.add_argument('--no-preallocate', dest='preallocate', action='store_false',
                        help='XLA_PYTHON_CLIENT_PREALLOCATE=false, for the cases where peak memory is the point')
    parser.add_argument('--lib', default=os.path.join(os.path.dirname(HERE), 'proto_lib'), help='the library to import')
    options = parser.parse_args()
    ids = options.device[len('gpu:'):].split(',') if options.device.startswith('gpu:') else []
    if options.device != 'cpu' and not (ids and all(i.isdigit() for i in ids)):
        parser.error('--device is cpu, gpu:K or gpu:K,L,...')
    if not os.path.isdir(os.path.join(options.lib, 't3toolbox')):
        parser.error('no t3toolbox in --lib %s' % options.lib)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))             # so that run_case's finally kills the case

    cases = read_cases(options.cases)
    todo = pending(cases, options.out)
    print('%d cases, %d to run' % (len(cases), len(todo)), flush=True)
    failed = 0
    for i, (key, case) in enumerate(todo):
        t0 = time.time()
        record = dict(run_case(case, options), key=key, device_arg=options.device)
        record['wall_s'] = time.time() - t0
        failed += 'error' in record
        if record.get('error_phase') == 'environment':      # jax or its device is not usable: no case would run
            sys.exit('stopped, nothing recorded for this case: %s\n%s' % (record['error'], record.get('traceback', '')))
        if record.get('error_phase') == 'runner':           # too few devices given: not a result either
            print('not recorded: %s' % record['error'], flush=True)
            continue
        append_result(options.out, record)
        print('[%d/%d] %s %5.1f s  %s' % (i + 1, len(todo), key, record['wall_s'], summary(record)), flush=True)
    print('done: %d run, %d with an error' % (len(todo), failed))


if __name__ == '__main__':
    main()
