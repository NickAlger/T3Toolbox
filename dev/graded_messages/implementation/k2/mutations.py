#!/usr/bin/env python3
"""K2's mutations (K2_DESIGN_NOTE.md §6.3, plus the member test dropped and numbers refused, the orchestrator's): each
a textual change of the built code in a scratch copy, and the tests that must catch it.

    python3 mutations.py SCRATCH [LABEL_PART]

SCRATCH is a copy of the working tree's `t3toolbox/` and `tests/` (made by the caller). Each mutant is applied, the
named tests are run (`python -B -m pytest -q -x -p no:cacheprovider`, no xdist), and the file is restored byte for
byte. A mutant is CAUGHT when the run fails. Exit 1 if one survives or a mutation does not apply.
"""
import pathlib
import subprocess
import sys

PY = '/home/nick/miniconda3/envs/t3toolbox/bin/python'
P = 't3toolbox/backend/packing.py'
J = 't3toolbox/backend/jets.py'
SV = 't3toolbox/backend/sampling_variables.py'
CM = 't3toolbox/backend/common.py'
T = 'tests/test_packing.py::'

MUTANTS = [
    ('form_of reads a list as packed', P, [("    if isinstance(value, (tuple, list)):\n        return 'ragged'\n",
                                            "    if isinstance(value, tuple):\n        return 'ragged'\n"
                                            "    if isinstance(value, list):\n        return 'packed'\n")],
     [T + 'TestFormOf']),
    ('pack_vectors pads with ones', P, [("+ ((0, 0),) * len(lead) + ((0, N - int(v.shape[-1])),))",
                                         "+ ((0, 0),) * len(lead) + ((0, N - int(v.shape[-1])),), constant_values=1)")],
     [T + 'TestPackVectors']),
    ('pack_vectors pads the jet axes on the left', P, [("tuple((0, a - int(b)) for a, b in zip(F_in, v.shape[:len_P]))",
                                                        "tuple((a - int(b), 0) for a, b in zip(F_in, v.shape[:len_P]))")],
     [T + 'TestPackVectors']),
    ('pack_vectors takes N = min(N_i)', P, [("        N = max(widths)\n", "        N = min(widths)\n")],
     [T + 'TestPackVectors']),
    ('pack_vectors skips the lead check', P, [("        if tuple(v.shape[len_P:-1]) != lead:", "        if False:")],
     [T + 'TestPackVectors']),
    ('pack_vectors returns a view for d = 1', P, [("    return xnp.stack(padded)\n",
                                                   "    return xnp.asarray(arrays[0])[None] if len(arrays) == 1 and not "
                                                   "len_P and N == widths[0] else xnp.stack(padded)\n")],
     [T + 'TestPackVectors']),
    ('unpack_vectors slices :N', P, [("    return tuple(packed[i, ..., :n] for i, n in enumerate(sizes))",
                                      "    return tuple(packed[i, ..., :N] for i, n in enumerate(sizes))")],
     [T + 'TestUnpackVectors']),
    ('unpack_vectors drops the length check', P, [("    if len(sizes) != d:", "    if False:")],
     [T + 'TestUnpackVectors']),
    ('unpack_vectors accepts no mode', P, [("    if d == 0:\n        raise ValueError('unpack_vectors",
                                            "    if False:\n        raise ValueError('unpack_vectors")],
     [T + 'TestUnpackVectors']),
    ('pack_index broadcasts its members', P, [("        if shape != shapes[0]:", "        if False:"),
                                              ("    return xnp.stack([xnp.asarray(m) for m in index])",
                                               "    return xnp.stack(np.broadcast_arrays(*[np.asarray(m) for m in index]))")],
     [T + 'TestPackIndex']),
    ('pack_index skips the dtype check', P, [("        if not np.issubdtype(dtype, np.integer):", "        if False:")],
     [T + 'TestPackIndex']),
    ('pack_index leaks numpy\'s message for an uneven list', P, [(
        "    except (TypeError, ValueError):                         # numpy 2: a nested list of uneven lengths\n"
        "        raise ValueError(", "    except (TypeError, ValueError):                         # numpy 2: a nested "
        "list of uneven lengths\n        raise\n        raise ValueError(")],
     [T + 'TestPackIndex']),
    ('check_vectors accepts a packed array', P, [("    if _form(vectors) != 'ragged':\n        raise TypeError('%s must be",
                                                  "    if _form(vectors) is None:\n        raise TypeError('%s must be")],
     [T + 'TestCheckVectors']),
    ('the sample reader reads W before the jet axes', P, [("    W = tuple(np.shape(vectors[0])[m:-1])",
                                                           "    W = tuple(np.shape(vectors[0])[:-1])")],
     [T + 'TestCheckVectors', T + 'TestCheckData']),
    ('_check_data puts W into loose for y', P, [("    start = first if 'W' in size_one else first + len(W)\n"
                                                 "    _check_against_z(", "    start = first\n    _check_against_z(")],
     [T + 'TestTheRuleAgreesWithTheEngine']),
    ('the core drops the modes\' pattern check', P, [("        if pattern != patterns[0]:", "        if False:")],
     [T + 'TestCheckData']),
    ('_check_data reads the count off y', P, [("        d = len(sample)\n        if len(value) != d:",
                                               "        d = len(value)\n        if len(value) != d:")],
     [T + 'TestCheckData']),
    ('frame_stack_shape slices [1:-1] on uniform', SV, [("np.shape(frame[0])[1:-2])\n    return tuple(int(n) for n in "
                                                         "np.shape(frame[0][0])[:-2])",
                                                         "np.shape(frame[0])[1:-1])\n    return tuple(int(n) for n in "
                                                         "np.shape(frame[0][0])[:-2])")],
     [T + 'TestFrameStackShape']),
    ('xcat returns y on an empty x', CM, [("    return tuple(x) + tuple(y)\n",
                                           "    return y if len(x) == 0 else tuple(x) + tuple(y)\n")],
     [T + 'TestRaggedOrPacked']),
    ('affine_jet returns ww at m = 0', J, [("        return ww if is_ndarray(ww) else tuple(ww)\n", "        return ww\n")],
     [T + 'TestRaggedOrPacked', 'tests/test_sampling_definitions.py::TestInputJets']),
    ('affine_jet\'s mixed form back to a ValueError', J, [(
        "                raise TypeError('affine_jet: direction %d must be packed like ww, one array",
        "                raise ValueError('affine_jet: direction %d must be packed like ww, one array")],
     [T + 'TestRaggedOrPacked', 'tests/test_sampling_definitions.py::TestInputJets']),
    ('affine_jet\'s member check dropped', J, [("                if not packing._is_member(a):", "                if False:")],
     [T + 'TestRaggedOrPacked']),
    ('the member check dropped in the sample reader', P, [(
        "        if not _is_member(v):\n            raise TypeError('%s[%d] must be one array",
        "        if False:\n            raise TypeError('%s[%d] must be one array")],
     [T + 'TestCheckVectors']),
    ('the member check dropped for a probe mode', P, [("            if not _is_member(array):", "            if False:")],
     [T + 'TestCheckData']),
    ('the member check dropped for an apply or entries y', P, [("        if not _is_member(value):", "        if False:")],
     [T + 'TestCheckData']),
    ('the member check dropped in pack_vectors', P, [(
        "        if not _is_member(v):\n            raise TypeError('pack_vectors",
        "        if False:\n            raise TypeError('pack_vectors")],
     [T + 'TestPackVectors']),
    ('the member test dropped (any object a member)', P, [(
        "    return is_ndarray(value) or isinstance(value, (numbers.Number, np.number, np.bool_))", "    return True")],
     [T + 'TestCheckData', T + 'TestCheckVectors', T + 'TestPackVectors']),
    ('numbers refused (arrays only)', P, [(
        "    return is_ndarray(value) or isinstance(value, (numbers.Number, np.number, np.bool_))",
        "    return is_ndarray(value)")],
     [T + 'TestCheckData']),
    ('np.str_ a number (np.generic)', P, [("isinstance(value, (numbers.Number, np.number, np.bool_))",
                                           "isinstance(value, (numbers.Number, np.generic))")],
     [T + 'TestCheckData']),
    ('a caller lets form_of raise (B1)', P, [("    if _form(vectors) != 'ragged':\n        raise TypeError('pack_vectors",
                                              "    if form_of(vectors) != 'ragged':\n        raise TypeError('pack_vectors")],
     [T + 'TestNeitherForm']),
    ('check_vectors accepts a shape of no mode', P, [("    if not sizes:", "    if False:")],
     [T + 'TestCheckVectors']),
    ('a data checker reads W off its sample unchecked (F2)', P, [(
        "            W = _require_input_jets(sample, None, m, 'sample')",
        "            W = tuple(int(n) for n in np.shape(sample[0])[m:-1])")],
     [T + 'TestCheckData']),
]


def main():
    scratch = pathlib.Path(sys.argv[1])
    only = sys.argv[2] if len(sys.argv) > 2 else ''
    survived = []
    for label, path, edits, tests in MUTANTS:
        if only and only not in label:
            continue
        target = scratch / path
        original = target.read_text()
        text = original
        for old, new in edits:
            if text.count(old) != 1:
                print('NOT APPLIED  %s (%d occurrences of %r)' % (label, text.count(old), old[:60]))
                survived.append(label)
                break
            text = text.replace(old, new)
        else:
            target.write_text(text)
            try:
                run = subprocess.run([PY, '-B', '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider'] + tests,
                                     cwd=scratch, capture_output=True, text=True, env={'PYTHONPATH': str(scratch),
                                                                                       'PATH': '/usr/bin:/bin'})
            finally:
                target.write_text(original)
            caught = run.returncode != 0
            tail = [l for l in run.stdout.splitlines() if l.startswith('FAILED') or 'passed' in l or 'failed' in l]
            print('%-8s %-55s %s' % ('CAUGHT' if caught else 'SURVIVED', label, (tail[0] if tail else '')[:110]))
            if not caught:
                survived.append(label)
    print('%d mutants, %d survived' % (sum(1 for m in MUTANTS if not only or only in m[0]), len(survived)))
    return not survived


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
