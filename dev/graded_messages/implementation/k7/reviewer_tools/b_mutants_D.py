"""K7 build reviewer (Claude), 2026-12-05: part D's mutants, one per change (and the carried items), each in a fresh
copy of a frozen tree, each edit asserted to apply exactly once; each run against its named tests.

    python -B b_mutants_D.py list
    python -B b_mutants_D.py run TREE OUT [ID ...]        (OUT/mutants_D.tsv: id, failed nodes, pytest's last line)

The targets (pytest node ids or files, `-k` allowed through B7M_K_<ID>) are written for part D's tests as the handover
names them: set B7M_TARGETS_<ID> to override a mutant's target, B7M_TARGETS to override all. Single process; refuses
below 4 GB available. A mutant that SURVIVES its named tests is then run against the whole of its files to tell a
weak named test from an unpinned change.
"""
import os
import re
import shutil
import subprocess
import sys

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
FIT, SV, JETS, PREP = 't3toolbox/fitting.py', 't3toolbox/backend/sampling_variables.py', 't3toolbox/backend/jets.py', \
    't3toolbox/backend/data_preparation.py'
GUARD_T = 'tests/test_fitting.py tests/test_optimizers_frontend.py tests/test_junk_coverage.py'
STORE_T = 'tests/test_ragged_sequences.py'
MEMBER_T = 'tests/test_data_preparation.py tests/test_ragged_sequences.py tests/test_jets.py'
TEXT_T = 'tests/test_ragged_sequences.py tests/test_packed_frontend.py tests/test_jets.py'

# id: (what, file, old, new, occurrence (None = exactly one), default targets)
MUTANTS = {
    'G1-unmasked': ('the guard compares the frames unmasked', FIT,
                    'a, b = ufv_masking.ufv_apply_frame_masks(frame.data), ufv_masking.ufv_apply_frame_masks(p.frame.data)',
                    'a, b = frame.data[:4], p.frame.data[:4]', None, GUARD_T),
    'G1-one-masked': ("the guard masks the model's frame only", FIT,
                      'ufv_masking.ufv_apply_frame_masks(p.frame.data)', 'p.frame.data[:4]', None, GUARD_T),
    'G1-self': ("the masked compare reads the model's frame twice", FIT,
                ', ufv_masking.ufv_apply_frame_masks(p.frame.data)', ', ufv_masking.ufv_apply_frame_masks(frame.data)',
                None, GUARD_T),
    'G1-no-masks': ('no rank-mask compare', FIT, ' or p.frame.masks != frame.masks', '', None, GUARD_T),
    'G1-no-sizes': ('no mode-size compare', FIT, 'same_shapes and (tuple(p.frame.shape) != tuple(frame.shape)', 'same_shapes and (False', None, GUARD_T),
    'G1-safe-only': ('the structural compare in safe mode only (skipped under unsafe/jit)', FIT,
                     'if p.frame is not frame and same_shapes and (',
                     'if p.frame is not frame and same_shapes and safety.checks_active(frame.data) and (',
                     None, GUARD_T),
    'D11-no-shapes-first': ('the mask/size compare also when the supercore shapes differ (decision 182 q1)', FIT,
                            'if p.frame is not frame and same_shapes and (', 'if p.frame is not frame and (', None,
                            GUARD_T),
    'D11-no-number': ("the reader without its number check (decision 182 q2)", SV,
                      '            if np.ndim(w) == 0:                         # a number',
                      '            if False:                         # a number', None, MEMBER_T),
    'F14-no-uniform': ("frame_form without the uniform layout's check (F1, F2)", SV,
                       'if uniform and not is_ndarray(store):', 'if False:', None, STORE_T),
    'F14-no-ragged': ("frame_form without the ragged layout's check (F3, F4)", SV,
                      'if not uniform and not isinstance(store, (tuple, list)):', 'if False:', None, STORE_T),
    'F14-second-only': ('frame_form checks the second store only (U or G)', SV,
                        'zip(names[1:], frame[1:len(names)])', 'zip(names[1:2], frame[1:2])', None, STORE_T),
    'F5-front': ('the frontend rescalings without the member check', FIT,
                 '    backend_jets._require_sample_members(sample, name)\n', '', None, MEMBER_T),
    'F5b-1': ('backend face 1 without the member check', PREP, '    _require_sample_members(sample, name)\n', '', 0,
              MEMBER_T),
    'F5b-2': ('backend face 2 without the member check', PREP, '    _require_sample_members(sample, name)\n', '', 1,
              MEMBER_T),
    'F5b-3': ('backend face 3 without the member check', PREP, '    _require_sample_members(sample, name)\n', '', 2,
              MEMBER_T),
    'F5b-4': ('backend face 4 without the member check', PREP, '    _require_sample_members(sample, name)\n', '', 3,
              MEMBER_T),
    'F5c-no-number': ('the member reader without the number check', JETS, '        if np.ndim(w_PWo) == 0:\n',
                      '        if False:\n', None, MEMBER_T),
    'F6-gone': ('no member check in the ragged engine sample reader', SV,
                "    if kind != 'entries':                               # the input jets' members",
                "    if False:                               # the input jets' members", None, MEMBER_T),
    'F6-entries-too': ('the member check on the entries index too (its members may be lists, K3)', SV,
                       "    if kind != 'entries':                               # the input jets' members",
                       "    if True:                               # the input jets' members", None,
                       'tests/test_ragged_sequences.py tests/test_sampling_typed.py tests/test_entries.py'),
    'X12-widths-swapped': ('_read_setting reads rL and rR off the other store (K5 S, decision 153)', SV,
                           "        sizes = dict(rL=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),\n"
                           "                     rR=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),",
                           "        sizes = dict(rL=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),\n"
                           "                     rR=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),", None,
                           'tests/test_sampling_uniform.py tests/test_ragged_sequences.py'),
    'masked-float': ('_masked without dtype=bool (a 0/1 float mask)', SV,
                     'mask = np.asarray(masks[family], dtype=bool)', 'mask = np.asarray(masks[family])', None,
                     'tests/test_sampling_uniform.py'),
}
# Texts: the old words put back (E7, E8, E9, C3, C4c, C8); the build's exact lines are read at run time (TEXTS below
# are patterns of the NEW words, each replaced by the OLD).
TEXTS = {
    'E7-old': (SV, "'the held %s has no mode axis; a PackedVectors holds a per-mode object' % where",
               "'an apply or entries c has no mode axis: its .array is not one either'", TEXT_T),
    'C3-old': (JETS, "'(its .unpack() is the ragged form)'", "'(its .unpack() is the ragged form, its .array the packed one)'",
               TEXT_T),
    'C8-old': (JETS, "'PackedVectors (its .unpack() is the ragged form)'",
               "'PackedVectors (its .unpack() is the ragged form, its .array the packed one)'", TEXT_T),
    # E8/E9: the prose's code (prose_edits.md 1.3); if the build words it otherwise the tool says EDIT NOT APPLIED and
    # the pattern is rewritten from the built text
    'E8E9-no-widths': (SV, "converts ragged variations at this frame\\'s widths'", "converts ragged variations'", TEXT_T),
    'E8-rL-rR-swapped': (SV, "rL=np.shape(frame[2 if manifold else 1])[-3], rR=np.shape(frame[3 if manifold else 1])[-3]",
                         "rL=np.shape(frame[3 if manifold else 1])[-3], rR=np.shape(frame[2 if manifold else 1])[-3]",
                         TEXT_T),
    'E8-nD-nU-swapped': (SV, "nD=np.shape(frame[0])[-2], nU=np.shape(frame[1 if manifold else 0])[-2]",
                         "nD=np.shape(frame[1 if manifold else 0])[-2], nU=np.shape(frame[0])[-2]", TEXT_T),
    'C4c-old': (JETS, '.array is the packed array, whose padding must be finite: this function holds no masks)',
                '.array is the packed array)', TEXT_T),
}


def apply_edit(tree, path, old, new, occurrence):
    p = os.path.join(tree, path)
    s = open(p).read()
    n = s.count(old)
    if occurrence is None:
        if n != 1:
            return 'EDIT NOT APPLIED (%d occurrences)' % n
        s = s.replace(old, new)
    else:
        idx = [m.start() for m in re.finditer(re.escape(old), s)]
        if len(idx) <= occurrence:
            return 'EDIT NOT APPLIED (%d occurrences)' % n
        at = idx[occurrence]
        s = s[:at] + new + s[at + len(old):]
    open(p, 'w').write(s)
    return None


def available_mb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable'):
            return int(line.split()[1]) // 1024
    return 0


def run(tree, out, ids):
    os.makedirs(out, exist_ok=True)
    table = open(os.path.join(out, 'mutants_D.tsv'), 'a')
    items = {k: v for k, v in MUTANTS.items()}
    items.update({k: (k, v[0], v[1], v[2], 'ALL', v[3]) for k, v in TEXTS.items()})
    for mid in ids or list(items):
        what, path, old, new, occ, targets = items[mid]
        targets = os.environ.get('B7M_TARGETS_' + mid.replace('-', '_'), os.environ.get('B7M_TARGETS', targets))
        if available_mb() < 4096:
            print('refused: below 4 GB available'); return
        work = os.path.join(out, 'tree')
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(tree, work, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache'))
        if occ == 'ALL':
            p = os.path.join(work, path)
            s = open(p).read()
            err = None if s.count(old) >= 1 else 'EDIT NOT APPLIED (0 occurrences)'
            if err is None:
                open(p, 'w').write(s.replace(old, new))
        else:
            err = apply_edit(work, path, old, new, occ)
        if err:
            table.write('%s\t%s\n' % (mid, err)); table.flush(); print(mid, err); continue
        log = os.path.join(out, mid + '.txt')
        k = os.environ.get('B7M_K_' + mid.replace('-', '_'))
        cmd = [PY, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider'] + targets.split() + (['-k', k] if k else [])
        env = dict(os.environ, PYTHONPATH=work)
        with open(log, 'w') as f:
            subprocess.run(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=3000)
        text = open(log).read().splitlines()
        failed = [line for line in text if line.startswith(('FAILED', 'SUBFAILED', 'ERROR'))]
        table.write('%s\t%d\t%s\t%s\n' % (mid, len(failed), text[-1] if text else '', ' | '.join(
            sorted({f.split(' ')[1].split('[')[0] if ' ' in f else f for f in failed})[:6])))
        table.flush()
        print(mid, len(failed), text[-1] if text else '')
    shutil.rmtree(os.path.join(out, 'tree'), ignore_errors=True)


if sys.argv[1] == 'list':
    for k, v in MUTANTS.items():
        print('%-20s %s  [%s]' % (k, v[0], v[5]))
    for k, v in TEXTS.items():
        print('%-20s the old words put back in %s  [%s]' % (k, v[0], v[3]))
else:
    run(sys.argv[2], sys.argv[3], sys.argv[4:])
