#!/usr/bin/env python3
"""K5, fourth reviewer (Claude), 2026-12-04: my mutants of part R, each meant to be killed by a test, beside the
builder's `k5/mutants_R.py` (which deletes each refusal, M10, and each twin's layer check, M11). Mine change what a
refusal reads, what it says, or what a twin passes on, which a test that only asks "does it raise" would not notice.

    python3 -B r4_mutants.py list TREE                    # every anchor found exactly once in TREE?
    python3 -B r4_mutants.py run TREE PYTHON [NAME ...]   # TREE is mutated in place, one mutant at a time, restored

A run: tier 1, the test files named with the mutant; if nothing fails there, tier 2, the broad set (the files that
reach the uniform backend). KILLED only when a test fails ("failed" in pytest's summary); a run that errors without
a failure is ERROR. The test-mutant H pairs a mutant of the twins-with-junk test (its reference made the uniform
result itself) with a library mutant that the real test kills: it must SURVIVE (the test's oracle is what kills).

Families: B (a twin converts one ragged argument itself, so the engine's refusal never fires: 21, one per twin and
per-mode argument); C (a refusal reads the wrong argument); D (one row's words changed after its first ';', or a
fix's N); E (frame_padded_width reading the wrong store); F (ut3_unscale_coordinates' checks loosened by one axis);
G (a deleted name restored); H (the test-mutant pair).
"""
import os
import pathlib
import re
import subprocess
import sys

SV, PK, DP, UF, FI = ('t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/packing.py',
                      't3toolbox/backend/data_preparation.py', 't3toolbox/backend/uniform_fitting.py',
                      't3toolbox/backend/fitting.py')
US, UV, UO = 't3toolbox/backend/ut3_sampling.py', 't3toolbox/backend/utv_sampling.py', 't3toolbox/backend/ut3_operations.py'
RS = 'tests/test_ragged_sequences.py'
BROAD = ['tests/test_ragged_sequences.py', 'tests/test_sampling_typed.py', 'tests/test_transposes_typed.py',
         'tests/test_packing.py', 'tests/test_data_preparation.py', 'tests/test_oracle_data_space.py',
         'tests/backend/test_uniform_fitting.py', 'tests/test_engine_data_space.py', 'tests/test_packed_frontend.py',
         'tests/test_import_graph.py', 'tests/test_sampling_variables.py', 'tests/test_uniform_probing.py',
         'tests/test_least_squares_oracle.py', 'tests/test_frontend_sampling.py', 'tests/test_sampling_functions.py',
         'tests/test_sampling_graph.py', 'tests/test_sampling_apply.py']
PKG = "__import__('t3toolbox.backend.packing', fromlist=['_']).%s"

MUTANTS = []   # (name, [(file, old, new), ...], tier-1 files)

# B: a twin converts one ragged argument itself (the mirror back, on one argument of one twin)
TWIN_ARGS = [   # (module, twin, its ragged twin, the point's name, [per-mode args])
    (US, 'ut3_entries', 'entries.t3_entries', 'x', ['index']),
    (US, 'ut3_apply', 'apply.t3_apply', 'x', ['ww']),
    (US, 'ut3_probe', 'probing.t3_probe', 'x', ['ww']),
    (US, 'ut3_apply_corewise_tangent', 'apply.t3_apply_corewise_tangent', 'x', ['ww']),
    (US, 'ut3_apply_corewise_transpose', 'apply.t3_apply_corewise_transpose', 'x', ['ww']),
    (US, 'ut3_entries_corewise_tangent', 'entries.t3_entries_corewise_tangent', 'x', ['index']),
    (US, 'ut3_entries_corewise_transpose', 'entries.t3_entries_corewise_transpose', 'x', ['index']),
    (US, 'ut3_probe_corewise_tangent', 'probing.t3_probe_corewise_tangent', 'x', ['ww']),
    (US, 'ut3_probe_corewise_transpose', 'probing.t3_probe_corewise_transpose', 'x', ['ww', 'c']),
    (US, 'ut3_probe_corewise_hessian', 'probing.t3_probe_corewise_hessian', 'x', ['ww', 'c']),
    (US, 'ut3_apply_corewise_hessian', 'apply.t3_apply_corewise_hessian', 'x', ['ww']),
    (US, 'ut3_entries_corewise_hessian', 'entries.t3_entries_corewise_hessian', 'x', ['index']),
    (UV, 'utv_probe', 'probing.tv_probe', 'frame', ['ww']),
    (UV, 'utv_apply', 'apply.tv_apply', 'frame', ['ww']),
    (UV, 'utv_entries', 'entries.tv_entries', 'frame', ['index']),
    (UV, 'utv_probe_transpose', 'probing.tv_probe_transpose', 'frame', ['ww', 'c']),
    (UV, 'utv_apply_transpose', 'apply.tv_apply_transpose', 'frame', ['ww']),
    (UV, 'utv_entries_transpose', 'entries.tv_entries_transpose', 'frame', ['index']),
]
for mod, tw, twin, pt, args in TWIN_ARGS:
    anchor = "'%s')\n" % twin
    for a in args:
        if a == 'index':
            conv = '%s = %s(%s)' % (a, PKG % 'pack_index', a)
        elif a == 'ww':
            conv = '%s = %s(%s, N=%s[0].shape[-1], len_P=len(order))' % (a, PKG % 'pack_vectors', a, pt)
        else:
            conv = '%s = %s(%s, N=%s[0].shape[-1])' % (a, PKG % 'pack_vectors', a, pt)
        new = anchor + '    if isinstance(%s, (tuple, list)): %s\n' % (a, conv)
        MUTANTS.append(('B %s converts a ragged %s' % (tw, a), [(mod, anchor, new)], [RS]))

# C: a refusal reads the wrong argument
MUTANTS += [
    ('C1 E4 reads y for the full weight', [(SV, "(('y', 'y', y), ('the full weight', 'full_weight', full_weight)):",
                                           "(('y', 'y', y), ('the full weight', 'full_weight', y)):")], [RS]),
    ('C2 E5 reads y in place of the held variable', [(SV, "if _per(name, kind) == 'mode' and packing._form(held[name]) "
                                                      "!= 'packed':", "if _per(name, kind) == 'mode' and "
                                                      "packing._form(sample) != 'packed':")], [RS]),
    ('C3 E8/E9 read the first supercore of a pair only', [(SV, 'for name, supercore in zip(names, () if given is None '
                                                           'else given):', 'for name, supercore in zip(names[:1], () '
                                                           'if given is None else given):')], [RS]),
    ('C4 E10 reads the sample for Vc', [(SV, "if Vc is not None and packing._form(Vc) != 'packed':",
                                         "if Vc is not None and packing._form(sample) != 'packed':")], [RS]),
    ('C5 O1 checks y only', [(FI, "        if value is not None and packing._form(value) != 'packed':",
                              "        if what == 'the data y' and value is not None and packing._form(value) != "
                              "'packed':")], [RS, 'tests/test_oracle_data_space.py']),
    ('C6 O2 only for probe and apply', [(FI, '                sampling_variables._require_uniform_engine_arguments(',
                                         "                if batch.kind != 'entries': "
                                         'sampling_variables._require_uniform_engine_arguments(')], [RS]),
    ('C7 B1 checks the first member only', [(UF, '    for name, value in ragged:                              # a '
                                             'ragged batch, packed once', '    for name, value in ragged[:1]:')],
     [RS, 'tests/backend/test_uniform_fitting.py']),
    ('C8 E1 checks the sample only when no y is given', [(SV, "    if packing._form(sample) != 'packed':\n        if kind"
                                                          " == 'entries':", "    if y is None and packing._form(sample) "
                                                          "!= 'packed':\n        if kind == 'entries':")], [RS]),
]

# D: one row's words changed (after the first ';', or the N a fix names)
MUTANTS += [
    ('D1 E1 names N + 1', [(SV, "% (N, ', len_P=%d' % m if order else '')))", "% (N + 1, ', len_P=%d' % m if order "
                                                                               "else '')))")], [RS]),
    ('D2 E1 drops len_P', [(SV, "% (N, ', len_P=%d' % m if order else '')))", "% (N, '')))")], [RS]),
    ('D3 E3 and E4 both name y', [(SV, "% (name, N))))", "% ('y', N))))")], [RS]),
    ('D4 E5 names the held variable, not c', [(SV, "word = 'c' if name in ('Jp', 'r') else name", 'word = name')],
     [RS]),
    ('D5 S2 names N = d', [(DP, "'pack it with packing.pack_vectors(scales, N=%d)'\n                                     "
                                "                          % N", "'pack it with packing.pack_vectors(scales, N=%d)'"
                                " % d")], [RS, 'tests/test_data_preparation.py']),
    ('D6 O1 names N - 1', [(FI, "pack_batch(batch, N=%d)' % N)", "pack_batch(batch, N=%d)' % (N - 1))")],
     [RS, 'tests/test_oracle_data_space.py']),
    ('D7 ut3_apply names the wrong ragged twin', [(US, "'ut3_apply', 'apply.t3_apply')",
                                                   "'ut3_apply', 'apply.t3_apply_corewise_tangent')")], [RS]),
    ('D8 E7 endings swapped', [(SV, "'its .array is the packed array' if per is not None else",
                                "'its .array is the packed array' if per is None else")], [RS]),
    ('D9 E8 H core label', [(SV, "'H': '(rL,nD,rR)'", "'H': '(rL,nD,rL)'")], [RS]),
    ('D10 S5 TT mask named x[3][0]', [(DP, "('x[3][1] (the TT edge mask)'", "('x[3][0] (the TT edge mask)'")],
     [RS, 'tests/test_data_preparation.py']),
    ('D11 B1 says packed, not packed already', [(UF, "'one array (packed already)' if is_ndarray(value)",
                                                 "'one array (packed)' if is_ndarray(value)")],
     [RS, 'tests/backend/test_uniform_fitting.py']),
    ('D12 F1 says not packed', [(SV, 'tuples or lists of d arrays, never packed); got a ragged one',
                                 'tuples or lists of d arrays, not packed); got a ragged one')], [RS]),
    ('D13 the end helper: PackedVectors told nothing', [(PK, "        return '; got a PackedVectors (its .array is the "
                                                             "packed array)'", "        return '; got a PackedVectors'")],
     [RS]),
    ('D14 E1 entries fix names pack_vectors', [(SV, "pack numpy's multi-index with packing.pack_index(index)",
                                                "pack numpy's multi-index with packing.pack_vectors(index)")], [RS]),
]

# E: frame_padded_width reading the wrong store or axis
MUTANTS += [
    ('E1 width off the second store (U of a frame, G of a point)', [(SV, '    return int(np.shape(frame[0])[-1])',
                                                                     '    return int(np.shape(frame[1])[-1])')],
     [RS, 'tests/test_sampling_variables.py', 'tests/test_packing.py']),
    ('E2 width off the Tucker supercore rank axis', [(SV, '    return int(np.shape(frame[0])[-1])',
                                                      '    return int(np.shape(frame[0])[-2])')],
     [RS, 'tests/test_sampling_variables.py', 'tests/test_packing.py']),
    ('E3 width off the store before the shape', [(SV, '    return int(np.shape(frame[0])[-1])',
                                                  '    return int(np.shape(frame[-3])[-1])')],
     [RS, 'tests/test_sampling_variables.py', 'tests/test_packing.py']),
]

# F: ut3_unscale_coordinates' checks loosened by one axis
MUTANTS += [
    ('F1 scales: N not checked', [(DP, '    if tuple(np.shape(scales)) != (d, N):',
                                   '    if tuple(np.shape(scales))[:1] != (d,):')],
     [RS, 'tests/test_data_preparation.py']),
    ('F2 scales: d not checked', [(DP, '    if tuple(np.shape(scales)) != (d, N):',
                                   '    if tuple(np.shape(scales))[1:] != (N,):')],
     [RS, 'tests/test_data_preparation.py']),
    ('F3 the TT supercore: d not checked', [(DP, "            ('x[1] (the TT supercore)', G_shape, '(d,)+C+(r,n,r)', "
                                             '(d,) + C + (r, n, r)),', "            ('x[1] (the TT supercore)', "
                                             "G_shape[1:], '(d,)+C+(r,n,r)', C + (r, n, r)),")],
     [RS, 'tests/test_data_preparation.py']),
    ('F4 the Tucker mask: n not checked', [(DP, "tuple(np.shape(masks[0])), '(d,)+C+(n,)', (d,) + C + (n,)),",
                                            "tuple(np.shape(masks[0]))[:-1], '(d,)+C+(n,)', (d,) + C),")],
     [RS, 'tests/test_data_preparation.py']),
    ('F5 the TT mask: d+1 not checked', [(DP, "tuple(np.shape(masks[1])), '(d+1,)+C+(r,)', (d + 1,) + C + (r,))):",
                                          "tuple(np.shape(masks[1]))[1:], '(d+1,)+C+(r,)', C + (r,))):")],
     [RS, 'tests/test_data_preparation.py']),
]

# G: a deleted name restored
MUTANTS += [
    ('G1 is_packed restored', [(UO, '__all__ = [', "def is_packed(vectors):\n    return not isinstance(vectors, "
                                                  "(list, tuple))\n\n\n__all__ = [\n    'is_packed',")],
     [RS, 'tests/test_packing.py']),
    ('G2 pack_sample restored', [(UF, '__all__ = [', "def pack_sample(kind, order, sample, N):\n    return sample\n\n\n"
                                                    "__all__ = [\n    'pack_sample',")],
     [RS, 'tests/backend/test_uniform_fitting.py']),
    ('G3 the re-export of pack_vectors restored', [(UO, '__all__ = [', 'from t3toolbox.backend.packing import '
                                                    "pack_vectors\n\n__all__ = [\n    'pack_vectors',")],
     [RS, 'tests/test_packing.py']),
]

# H: the twins-with-junk test made to compare the uniform result with itself, with a library mutant the real test
#    kills (ut3_probe doubling its result: finite, so only the reference can see it): the pair must SURVIVE, and the
#    control (the real test with the same library mutant) must be KILLED. (_masked as a product is no good here: its
#    nan fails the self-referential test too.)
H_TEST = ('tests/test_sampling_typed.py', '                got, want = uniform(), ragged()',
          '                got = uniform(); want = got if form != "probe" else '
          '__import__("t3toolbox.backend.packing", fromlist=["_"]).unpack_vectors(got, S)')
MUTANTS.append(('H the junk test self-referential, with ut3_probe doubling its result (must SURVIVE)',
                [H_TEST, (US, "    return z\n\n\ndef ut3_full_sum(", "    return z * 2\n\n\ndef ut3_full_sum(")],
                ['tests/test_sampling_typed.py::TestTheTwinsWithJunk']))
MUTANTS.append(('Hc control: the real junk test, with ut3_probe doubling its result (must be KILLED)',
                [(US, "    return z\n\n\ndef ut3_full_sum(", "    return z * 2\n\n\ndef ut3_full_sum(")],
                ['tests/test_sampling_typed.py::TestTheTwinsWithJunk']))


def edits_of(name, edits, root):
    out = []
    for f, old, new in edits:
        text = (root / f).read_text()
        n = text.count(old)
        if n != 1:
            raise SystemExit('anchor of %r found %d times in %s' % (name, n, f))
        out.append((f, text, text.replace(old, new)))
    return out


def run_tests(root, python, files):
    cmd = [python, '-B', '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider', '-n', '2'] + files
    p = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(root)))
    last = [l for l in p.stdout.splitlines() if l.strip()][-1:] or ['(no output)']
    return p.returncode, last[0]


def main():
    mode, root = sys.argv[1], pathlib.Path(sys.argv[2])
    if mode == 'list':
        for name, edits, _ in MUTANTS:
            edits_of(name, edits, root)
            print('ok  ', name)
        print('%d mutants, every anchor found once' % len(MUTANTS))
        return
    python, only = sys.argv[3], sys.argv[4:]
    for name, edits, tier1 in MUTANTS:
        if only and not any(name.startswith(o) for o in only):
            continue
        applied = edits_of(name, edits, root)
        extra = []
        try:
            for f, _, new in applied + extra:
                (root / f).write_text(new)
            code, line = run_tests(root, python, tier1)
            tier = 1
            if 'failed' not in line and not name.startswith(('H ', 'Hc ')):
                code, line = run_tests(root, python, BROAD)
                tier = 2
        finally:
            for f, old, _ in applied + extra:
                (root / f).write_text(old)
        verdict = 'KILLED' if 'failed' in line else ('ERROR' if code not in (0, 5) else 'SURVIVED')
        print('%-70s %-8s tier %d  (%s)' % (name, verdict, tier, line.strip()[:90]), flush=True)


if __name__ == '__main__':
    main()
