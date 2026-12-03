"""K4 part R, step R6: the fifth reviewer's Q1 to Q5 (part R's closer; taken before the final suite run).

- Q1 ``optimizers.py``: the old call form on a uniform start checks its batch (and its validation batch) with the
  batch's checker before packing it at ``x0.N``, so that a malformed old-form call is refused in the checker's words,
  as on part T's tree (``vectors[2] has the mode size 5; expected N_2 = 6``), not in the words of ``pack`` or of
  ``prepare_batch``'s E3, which the user never called. A ragged start is checked where the batch enters, as before.
- Q2 ``uniform_tucker_tensor_train.py``: the apply and entries Hessians read ``c`` before the directions, as the probe
  Hessian does (the arguments' order: the sample, ``c``, the directions).
- Q3 the signature columns: ``_old_fit``'s ``N`` comment under ``stack_shape``'s; ``_require_no_edge``'s ``value`` its
  own blank-line group, as ``_require_packed``'s (prose §1, N-3).
- Q4 ``docs/uniform_equivalence_contract.md``: the opening of "The vector I/O boundary" says which layer mirrors (the
  backend's uniform functions) and which takes the packed form only (the frontend, a ``PackedVectors``).
- Tests (``tests/test_packed_frontend.py``): Q1's rows and Q5's (the old call form on a start padded wider, with
  ``draw=`` and with a validation batch, against the tight width) in ``TestTheReleasedFormOnAUniformStart``; Q2's row
  in ``TestTheRefusals``. Text: ``new_tests/partR_review5.py.txt``.

    python3 -B stepR6.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
O, U, P = 't3toolbox/optimizers.py', 't3toolbox/uniform_tucker_tensor_train.py', 'tests/test_packed_frontend.py'
PAGE = 'docs/uniform_equivalence_contract.md'
assert 'batch.check(shape, stack_shape=stack)' not in F[O], 'built already'

# ---- Q1
t = F[O]
t = sub(t, "    if N is not None:\n        batch = batch.pack(N=N)\n",
        "    if N is not None:                                # checked in the checker's words before it is packed (a ragged\n"
        "        batch.check(shape, stack_shape=stack)        #   start's batch is checked where it enters)\n"
        "        batch = batch.pack(N=N)\n", 'Q1, the batch')
t = sub(t, "        if N is not None:\n            val_batch = val_batch.pack(N=N)\n",
        "        if N is not None:\n"
        "            val_batch.check(shape, stack_shape=stack)\n"
        "            val_batch = val_batch.pack(N=N)\n", 'Q1, the validation batch')
# ---- Q3, _old_fit's N
t = sub(t, "        N:            typ.Optional[int] = None,  # a uniform point's padded width (an old packed sample's)\n",
        "        N:            typ.Optional[int] = None,   # a uniform point's padded width (an old packed sample's)\n",
        "Q3, _old_fit's N")
F[O] = t

# ---- Q2, Q3 in the uniform tensor
t = F[U]
for name in ('apply_corewise_hessian', 'entries_corewise_hessian'):
    t = sub(t, "        t3._check_core_directions(core_directions, uniform=True)\n"
            "        c = _require_no_edge(c, 'c', 'UniformTuckerTensorTrain.%s')\n" % name,
            "        c = _require_no_edge(c, 'c', 'UniformTuckerTensorTrain.%s')\n"
            "        t3._check_core_directions(core_directions, uniform=True)\n" % name, 'Q2, %s' % name)
t = sub(t, "        value:  typ.Union[NDArray, PackedVectors],   # what was given where one array with no mode axis is due\n"
        "        name:   str,                        # its parameter: 'c'\n",
        "        value:  typ.Union[NDArray, PackedVectors],   # what was given where one array with no mode axis is due\n"
        "\n"
        "        name:   str,                        # its parameter: 'c'\n", "Q3, _require_no_edge's value")
F[U] = t

# ---- Q4
F[PAGE] = sub(F[PAGE], """ragged/uniform seam, and `probe` returns them too. These can be carried two ways, and the uniform ops
**infer the input's packedness and mirror it in the output** (the same "infer, don't flag" rule as
numpy/jax and ragged/uniform dispatch):

- **ragged in → ragged out** — a `len=d` sequence of real-width vectors. Here the contract holds as
  written: `op_uniform(ragged) == op_ragged`.
- **packed in → packed out** — one supercore-shaped `(d,)+…+(N,)` array (each mode zero-padded to the
  common width `N`). Here the contract holds *after unpacking*: `unpack(op_uniform(packed)) == op_ragged`,
  equivalently `op_uniform(packed) == pack(op_ragged)`.
""", """ragged/uniform seam, and `probe` returns them too. These can be carried two ways. The **backend's** uniform
functions **infer the input's packedness and mirror it in the output** (the same "infer, don't flag" rule as
numpy/jax and ragged/uniform dispatch); the uniform **frontend** takes the packed form only:

- **ragged in → ragged out** (the backend's uniform functions) — a `len=d` sequence of real-width vectors.
  Here the contract holds as written: `op_uniform(ragged) == op_ragged`.
- **packed in → packed out** (the backend's, and the frontend's as a `PackedVectors`, the array with its mode
  sizes) — one supercore-shaped `(d,)+…+(N,)` array (each mode zero-padded to the common width `N`). Here the
  contract holds *after unpacking*: `unpack(op_uniform(packed)) == op_ragged`, equivalently
  `op_uniform(packed) == pack(op_ragged)`.
""", 'Q4, the opening of the vector I/O boundary')

# ---- the tests
HERE = pathlib.Path(__file__).resolve().parent / 'new_tests'
text = (HERE / 'partR_review5.py.txt').read_text()
released, refusals = text.split('# ==== TestTheRefusals\n')
released = released.split('# ==== TestTheReleasedFormOnAUniformStart\n')[1]
t = F[P]
t = sub(t, '    def test_adam_on_a_manifold_geometry_runs_and_descends(self):\n',
        released + '\n    def test_adam_on_a_manifold_geometry_runs_and_descends(self):\n', 'Q1, Q5 rows')
t = sub(t, '\n\nclass _UserBatch:', '\n' + refusals.rstrip('\n') + '\n\n\nclass _UserBatch:', 'Q2 row')
F[P] = t
F.write()
