"""Reviewer 5: mutations of K1 part 2's built text, each run against my tools and (optionally) the part's tests.

    python part2_review_mutants.py REPO SCRATCH [--tests tests/test_engine_data_space.py ...] [--only M1,M3]

Each mutant: a fresh copy of REPO's t3toolbox/ and tests/ in SCRATCH/m, one exact text replaced (it must occur once),
then engine_dense_pins.py --api new, engine_refusals.py --api new, metric_dtype_matrix.py --api new, and the given
tests with -x -n 2 -q, all with python -B. CAUGHT if any of them fails.
"""
import argparse, os, shutil, subprocess, sys

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
HERE = os.path.dirname(os.path.abspath(__file__))
SV, ST, JE = 't3toolbox/backend/sampling_variables.py', 't3toolbox/backend/sampling_steps.py', 't3toolbox/backend/jets.py'
PACK = ("    if uniform and kind == 'probe':                     # y and the full weight packed, once checked (their modes agree)\n"
        "        y = None if y is None else ut3_operations.pack_if_ragged(y, N)\n"
        "        full_weight = None if full_weight is None else ut3_operations.pack_if_ragged(full_weight, N)\n")
MUTANTS = {
    'M1 block row right-aligned (numpy broadcasting)': (JE,
        'squared = xnp.reshape(block_X * block_X, block_X.shape + (1,) * (r_X.ndim - block_X.ndim))',
        'squared = block_X * block_X'),
    'M2 block weight applied after the flip in w_tilde_step': (ST,
        'seed = [jets._flipped(jets._metric(array, block, full, None, xnp), lens.P)',
        'seed = [jets._metric(jets._flipped(jets._metric(array, None, full, None, xnp), lens.P), block, None, None, xnp)'),
    'M3 a full weight\'s size-1 W axis read as exact': (SV,
        'loose = tuple(range(first, first + len(setting.W) + len(setting.C)))     # the W and C axes: 1 or their size',
        'loose = tuple(range(first + len(setting.W), first + len(setting.W) + len(setting.C)))'),
    'M4 the full weight unmasked on uniform': (SV,
        "            if name == 'full_weight' and values[name] is None:",
        "            if name == 'full_weight':"),
    'M5 the block weight masked on uniform (as the old weight)': (SV,
        "    'w': (('N', None),), 'y': (('N', None),),", "    'w': (('N', None),), 'y': (('N', None),), 'block_weight': (('N', None),),"),
    'M6 _with_K skipped': (ST, '    if full_weight is None or lens.K == 0:', '    if True:'),
    'M7 the packing moved before the checks': (SV, PACK, ''),
    'M8 _metric dtype from r_X alone': (JE, 'dtype = _lowest_precision_dtype(xnp, r_X, block_X, full_X)',
        'dtype = _lowest_precision_dtype(xnp, r_X)'),
    'M9 every mode reads mode 0\'s block row': (ST,
        'None if block_weight is None else block_weight[i],', 'None if block_weight is None else block_weight[0],'),
    'M10 the modes of a probe full weight not compared': (SV,
        "            raise ValueError('sampling_variables: the d arrays of a probe full weight have one pattern",
        "            pass  # raise ValueError('sampling_variables: the d arrays of a probe full weight have one pattern"),
    'M11 y allowed a size-1 W': (SV,
        "    loose = tuple(range(first, first + len(setting.C)))             # the C axes: 1 or C's size",
        "    loose = tuple(range(first - len(setting.W), first + len(setting.C)))"),
    'M12 the block weight squared only (b**2 f) for both': (JE,
        'squared = full_X * full_X if squared is None else squared * (full_X * full_X)',
        'squared = full_X * full_X if squared is None else squared * full_X'),
    # added by reviewer 6 (2026-12-01)
    'M13 the block weight\'s check skipped': (SV,
        '        _check_block_weight(setting, block_weight)', '        pass'),
    'M14 the modes of a probe y not compared': (SV,
        "        if pattern != patterns[0]:\n            raise ValueError('sampling_variables: the d arrays of a probe y",
        "        if False:\n            raise ValueError('sampling_variables: the d arrays of a probe y"),
    'M15 a block weight given as a tuple accepted': (SV,
        '    if isinstance(block_weight, (tuple, list)):', '    if False:'),
    'M16 _with_K places K before W': (ST, '        at = lead + lens.P + lens.W', '        at = lead + lens.P'),
    'M17 Jp_norm_sq_step drops the block weight': (ST,
        '_weighted_sum(kind, Jp, block_weight, _with_K', '_weighted_sum(kind, Jp, None, _with_K'),
    'M18 r_block_sumsq_step drops the full weight': (ST,
        'jets._metric(r_FWCo, block, full, None, xnp)', 'jets._metric(r_FWCo, block, None, None, xnp)'),
    'M19 the full weight\'s jet axes loose': (SV,
        "    first = len(setting.box) if setting.kind != 'entries' else 0", '    first = 0'),
    'M20 y unmasked on uniform': (SV,
        "    'w': (('N', None),), 'y': (('N', None),), 'full_weight'", "    'w': (('N', None),), 'full_weight'"),
    'M21 a ragged y on uniform checked against the padded N': (SV,
        '                edges = tuple(frame[-2])                # the real mode sizes',
        '                edges = (np.shape(frame[0])[-1],) * setting.d'),
    'M22 f_step drops the full weight': (ST,
        'total = _weighted_sum(kind, r, block_weight, full_weight, lens.P + lens.W, xnp)',
        'total = _weighted_sum(kind, r, block_weight, None, lens.P + lens.W, xnp)'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('repo'); ap.add_argument('scratch')
    ap.add_argument('--tests', nargs='*', default=[])
    ap.add_argument('--only')
    a = ap.parse_args()
    for name, (path, old, new) in MUTANTS.items():
        if a.only and name.split()[0] not in a.only.split(','):
            continue
        m = os.path.join(a.scratch, 'm')
        shutil.rmtree(m, ignore_errors=True)
        for d in ('t3toolbox', 'tests'):
            shutil.copytree(os.path.join(a.repo, d), os.path.join(m, d))
        if name.startswith('M10'):              # comment out the whole raise statement (3 lines)
            p = os.path.join(m, path); s = open(p).read()
            i = s.index("raise ValueError('sampling_variables: the d arrays of a probe full weight")
            j = s.index("np.broadcast_to' % (patterns[0], i, pattern))", i) + len("np.broadcast_to' % (patterns[0], i, pattern))")
            s = s[:i] + 'pass' + s[j:]; open(p, 'w').write(s)
        else:
            p = os.path.join(m, path); s = open(p).read()
            assert s.count(old) == 1, (name, s.count(old)); open(p, 'w').write(s.replace(old, new))
            if name.startswith('M7'):           # the packing before the checks
                s = open(p).read()
                anchor = '    for checker, given in ((_check_y, y), (_check_full_weight, full_weight)):\n'
                assert s.count(anchor) == 1
                open(p, 'w').write(s.replace(anchor, PACK + anchor))
        env = dict(os.environ, PYTHONPATH=m + os.pathsep + HERE)
        results = []
        for tool in ('engine_dense_pins.py', 'engine_refusals.py', 'metric_dtype_matrix.py'):
            r = subprocess.run([PY, '-B', os.path.join(HERE, tool), '--api', 'new'], env=env, cwd=a.scratch,
                               capture_output=True, text=True, timeout=900)
            last = (r.stdout.strip().splitlines() or ['?'])[-1]
            results.append('%s: %s' % (tool.split('.')[0], last if r.returncode == 0 or 'checks' in last or 'rows' in last
                                       else 'CRASH ' + r.stderr.strip().splitlines()[-1][:120]))
        if a.tests:
            r = subprocess.run([PY, '-B', '-m', 'pytest', '-x', '-q', '-n', '2', '-p', 'no:cacheprovider'] + a.tests,
                               env=env, cwd=m, capture_output=True, text=True, timeout=3000)
            results.append('tests: %s' % (r.stdout.strip().splitlines() or ['?'])[-1][:150])
        print('== %s\n   %s' % (name, '\n   '.join(results)), flush=True)
    shutil.rmtree(os.path.join(a.scratch, 'm'), ignore_errors=True)


if __name__ == '__main__':
    main()
