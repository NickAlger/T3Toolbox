"""K6 part R, step 10: the other test files (K6_DESIGN_NOTE.md §5.1 items 7, 8, 9; §5.2's rows of ``test_dispatch``
and ``test_jax_absent``; the review's n2; decision 165).

- ``tests/test_dispatch.py``: ``_jets_and_preparation_cases`` loses its two "a packed probe array" converter cases
  (F7's acceptance, pinned: the kind-first converters refuse a packed array, raised while tracing, in
  ``test_the_kind_first_probe_functions_refuse_a_packed_array_while_tracing``); ``TestPaddedStartSeam`` and
  ``TestAlignmentTiming`` unpack four from the member, the fourth ``None`` untimed (n2: the docstring's "third element"
  and the comment); the frontend's docstring names its two functions.
- ``tests/test_jax_absent.py``: the script's converters without the entries kind's branch (no successor).
- Decision 165, the texts that name an old function: ``tests/_derivative_data.py``, ``test_frontend_sampling.py``,
  ``test_type_laws.py``, ``test_sampling_typed.py``, ``test_block_sums.py``.

    python3 -B stepR10_tests_texts.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ------------------------------------------------------------------------------------------------------ test_dispatch
P = 'tests/test_dispatch.py'
t = F[P]
t = sub(t, '''                ('derivatives_to_taylor' + tag, lambda y, order=order: jets.derivatives_to_taylor('probe', order, y), (packed,)),
                ('taylor_to_derivatives' + tag, lambda y, order=order: jets.taylor_to_derivatives('probe', order, y), (packed,)),
''', '', 'dispatch: the packed probe array of the two converters (refused now, while tracing: a test of its own)')
t = sub(t, '''        """``fitting.rescale_coordinates`` under ``jax.jit``: the check of the scales is structural and shapes are
        static, so it is made on tracers too (a wrong count, a wrong length for a mode and a length-1 scale raise
        while the function is traced, also inside ``safety.unsafe()``); on good input the numbers are the backend's
        on numpy."""
''', '''        """``fitting.probe_rescale_coordinates`` and ``fitting.apply_rescale_coordinates`` under ``jax.jit``: the check
        of the scales is structural and shapes are static, so it is made on tracers too (a wrong count, a wrong length
        for a mode and a length-1 scale raise while the function is traced, also inside ``safety.unsafe()``); on good
        input the numbers are the backend's on numpy."""
''', 'dispatch: the frontend under jit, the docstring')
t = sub(t, '''        """numpy in -> numpy out, jax in -> jax out, the same movements; and (the Newton timing plan's T7, eager jax)
        the member with timing=True on jax: its frame, centers (P16 part 1) and movements those of the untimed call,
        bitwise, then one positive float per pass. The member's centers are jax too."""
''', '''        """numpy in -> numpy out, jax in -> jax out, the same movements; and (the Newton timing plan's T7, eager jax)
        the member's four elements, the seconds None untimed, and with timing=True on jax its frame, centers (P16
        part 1) and movements those of the untimed call, bitwise, then one positive float per pass. The member's
        centers are jax too."""
''', 'dispatch: TestPaddedStartSeam, the docstring')
t = sub(t, '''                        F, centers, m = geom.aligned_padded_frame(jx, jold, bopt._alignment_projector(jproblem.geom, jproblem.oracle), jproblem.batch,
                                                                  max_passes=2, tol=0.0)
''', '''                        F, centers, m, seconds = geom.aligned_padded_frame(
                            jx, jold, bopt._alignment_projector(jproblem.geom, jproblem.oracle), jproblem.batch,
                            max_passes=2, tol=0.0)
                        self.assertIsNone(seconds)                                  # untimed: four, the fourth None
''', 'dispatch: TestPaddedStartSeam, four elements')
t = sub(t, '''        movements are equal. The caches are cleared first, so the untimed run's compiles prove the member uses that
        very program. The uniform member's third element is None (the whole loop is one program); the ragged member's
        is one positive float per pass (a host loop around the jitted step)."""
''', '''        movements are equal. The caches are cleared first, so the untimed run's compiles prove the member uses that
        very program. Both runs return four elements, the untimed one's fourth None; the timed uniform member's fourth
        is None too (the whole loop is one program), the ragged member's one positive float per pass (a host loop
        around the jitted step)."""
''', 'dispatch: TestAlignmentTiming, the docstring (n2)')
t = sub(t, '''                self.assertEqual((len(off), len(on)), (3, 4))                 # (frame, centers, movements[, seconds])
''', '''                self.assertEqual((len(off), len(on)), (4, 4))                 # (frame, centers, movements, seconds)
                self.assertIsNone(off[3])
''', 'dispatch: TestAlignmentTiming, four elements (n2)')
F[P] = t

# ----------------------------------------------------------------------------------------------------- test_jax_absent
P = 'tests/test_jax_absent.py'
F[P] = sub(F[P], '''        if kind == 'entries':                                                   # the converters: no successor
            on_numpy(jets.taylor_to_derivatives(kind, order, jets.derivatives_to_taylor(kind, order, y)))
        else:
            on_numpy({'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}[kind](
''', '''        if kind != 'entries':                                                   # the converters (entries: none)
            on_numpy({'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}[kind](
''', 'jax_absent: the converters, no entries branch')

# ------------------------------------------------------------------------------------- decision 165: the texts of tests
P = 'tests/_derivative_data.py'
t = F[P]
t = sub(t, '''- ``taylor_to_derivatives`` gives the derivatives (slot ``t`` times ``t!``).
''', '''- ``probe_taylor_to_derivatives`` or ``apply_taylor_to_derivatives`` gives the derivatives (slot ``t`` times ``t!``).
''', '_derivative_data: the docstring')
t = sub(t, '''``t`` multiplied by ``t!``: ``taylor_to_derivatives`` again. A packed (uniform) vector keeps its form.
''', '''``t`` multiplied by ``t!``: the same converters again. A packed (uniform) vector keeps its form.
''', '_derivative_data: the docstring, the transposes')
F[P] = t
P = 'tests/test_frontend_sampling.py'
F[P] = sub(F[P], '''    against a reference that uses neither ``affine_jet`` nor ``taylor_to_derivatives`` and outlives P20: the ``t``-th
    derivative in ``s`` of ``x`` contracted with ``w_j + s p_j`` (every mode for apply; all but mode ``i`` for probe),
    by an exact polynomial fit in ``s`` (degree at most ``d``) on ``d + 1`` points, times ``t!``."""
''', '''    against a reference that uses neither ``affine_jet`` nor the ``*_taylor_to_derivatives`` converters and outlives
    P20: the ``t``-th derivative in ``s`` of ``x`` contracted with ``w_j + s p_j`` (every mode for apply; all but mode
    ``i`` for probe), by an exact polynomial fit in ``s`` (degree at most ``d``) on ``d + 1`` points, times ``t!``."""
''', 'frontend_sampling: the docstring')
P = 'tests/test_type_laws.py'
F[P] = sub(F[P], '''3. **The rescalings are the laws** (`TestRescalings`): ``rescale_direction`` is the jet law on the sample and the
   data, and the forwards at its sample are the data's law; ``rescale_coordinates`` and ``t3_unscale_coordinates``
   are the input law, and the probe forward at the moved point and sample is the measurement's law.
''', '''3. **The rescalings are the laws** (`TestRescalings`): ``probe_`` and ``apply_rescale_direction`` are the jet law on
   the sample and the data, and the forwards at its sample are the data's law; ``probe_`` and
   ``apply_rescale_coordinates`` and ``t3_unscale_coordinates`` are the input law, and the probe forward at the moved
   point and sample is the measurement's law.
''', 'type_laws: the docstring')
P = 'tests/test_sampling_typed.py'
t = F[P]
t = sub(t, '''  the pairing is invariant, which tells ``k!`` from ``1/k!``); the weight converter keeps ``f``; ``data_block_norms``
  is ``P`` per block, ``equalizing_weight`` ``P`` to ``P*``, and the recipe's weight leaves ``f`` invariant.
''', '''  the pairing is invariant, which tells ``k!`` from ``1/k!``); the weight converter keeps ``f``; the
  ``*_data_block_norms`` are ``P`` per block, ``equalizing_weight`` ``P`` to ``P*``, and the recipe's weight leaves
  ``f`` invariant.
''', 'sampling_typed: the module docstring')
t = sub(t, '''                # c Taylor -> derivative by derivatives_to_taylor (Y): <c_d, r_d> = <c_t, r_t>
''', '''                # c Taylor -> derivative by the *_derivatives_to_taylor (Y): <c_d, r_d> = <c_t, r_t>
''', 'sampling_typed: the comment')
t = sub(t, '''        """``data_block_norms``: ``P`` per block; ``equalizing_weight``: ``P`` per block to ``P*`` per block (no block
        at the floor); so the recipe's block weight moves by ``P*`` and the misfit ``<r, M r>`` (through the kind's
        metric, and equal to its sum by hand) is invariant."""
''', '''        """``probe_`` and ``apply_data_block_norms``: ``P`` per block; ``equalizing_weight``: ``P`` per block to ``P*``
        per block (no block at the floor); so the recipe's block weight moves by ``P*`` and the misfit ``<r, M r>``
        (through the kind's metric, and equal to its sum by hand) is invariant."""
''', 'sampling_typed: the test docstring')
F[P] = t
P = 'tests/test_block_sums.py'
F[P] = sub(F[P], '''  bitwise; ``y_block_sumsq`` unweighted on a full ``y`` is ``data_block_norms(y)**2``.
''', '''  bitwise; ``y_block_sumsq`` unweighted on a full ``y`` is the square of the ``*_data_block_norms``.
''', 'block_sums: the docstring')
F.write()
