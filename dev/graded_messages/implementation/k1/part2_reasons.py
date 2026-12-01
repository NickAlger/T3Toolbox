"""Write k1/full_weight_reasons_part2.tsv for part 2 from the audit's NOREASON / BTW-UNPAIRED lines and a hand-written
reason per site. Run: python3 part2_reasons.py AUDIT_TXT OUT_TSV (keys on scope, keyword and expression)."""
import re, sys
audit = open(sys.argv[1]).read().splitlines()
BLOCKS = 'the blocks of Problem.blocks, (d,)+F / F / (): the engine took blocks_to_weight of them (problem.data) before'
R = {
 # removals of blocks_to_weight with no block_weight= of the same value (BTW)
 ('TestTheCheck.test_other_forms_raise', 'removed', '0.5 + self.rng.random((d,) + F)'): ('probe', 'the test re-ruled (note 6.2): its placed "good" weight is a refused form now; the block weights of the right shape and the refusals of every other are test_the_block_weight_has_the_block_shape_exactly'),
 ('Problem.data', 'removed', 'blocks'): ('all three', 'ruling 38: the reference\'s tests place the blocks by a loop of their own (the same values and shape), no jets.blocks_to_weight'),
 # block weights
 ('engine_weight', 'block_weight', "np.reshape(weight, ((len(SHAPE),) if kind == 'probe' else ()) + tuple((n + 1 for n in order)))"): ('all three', 'the per-block pattern: its blocks read off the placed blocks_to_weight array (its other axes are 1); the dense oracle keeps the placed form'),
 ('TestDispatch.fn', 'block_weight', 'case.block_weight'): ('probe', 'the uniform Case\'s block weight (new, drawn last), beside its per-entry full weight'),
 ('TestTheCheck.test_the_block_weight_has_the_block_shape_exactly', 'block_weight', 'block'): ('all three', 'the right shape passes: a random table (d,)+F / F / ()'),
 ('TestTheCheck.test_the_block_weight_has_the_block_shape_exactly', 'block_weight', 'value'): ('all three', 'the refusal tables: wrong shapes (ValueError) and sequences (TypeError)'),
 ('TestTheCheck.test_the_block_weight_has_the_block_shape_exactly', 'block_weight', '0.5'): ('entries', 'a Python number passes for entries'),
 ('TestTheCheck.test_the_block_weight_has_the_block_shape_exactly', 'block_weight', '0.5 + self.rng.random((d,))'): ('apply', 'the E3b coincidence: a (d,) table at order (d-1,) is one per slot for apply'),
 ('TestAZeroBlockDeletesTheBlock.test_f_g_and_the_gauss_newton_terms', 'block_weight', 'zero'): ('all three', 'the new law: a random table with one block zero'),
 ('TestAZeroBlockDeletesTheBlock.test_f_g_and_the_gauss_newton_terms', 'block_weight', 'restored'): ('all three', 'the reference side of the law: the same table, the zeroed block given any value (its entries are deleted by the full weight)'),
 ('TestAZeroBlockDeletesTheBlock.test_f_g_and_the_gauss_newton_terms', 'block_weight', 'block'): ('all three', 'the visibility check: the table with the block nonzero'),
 ('TestStackedDataAreSeparateFits.test_element_by_element', 'block_weight', 'block'): ('all three', 'a block weight added beside the per-entry full weight: one table for every element of C (it has no C), left-aligned in front of W and C'),
 ('TestTheUniformEdgeOfOne.test_finite_junk_in_the_padding_of_y_and_the_full_weight', 'block_weight', 'block'): ('probe', 'the new junk test: a random table (d,)+F, the whole table against the packed residual'),
 ('TestIdentities.test_the_direction_per_element', 'block_weight', 'block'): ('apply/entries', BLOCKS + '; the identity\'s expectation reads the same blocks placed by Problem.data\'s loop'),
 ('apply_call', 'block_weight', 'block'): ('apply', BLOCKS),
 ('TestByDefinition.test_JtJp_is_g_with_Jp_held_as_r', 'block_weight', 'block'): ('probe', BLOCKS),
 ('TestAgainstTheManifoldCall.test_at_the_base_point', 'block_weight', 'block'): ('probe', BLOCKS),
 ('corewise', 'block_weight', 'block'): ('probe', BLOCKS),
 ('TestAgainstApply.test_entries_is_apply_at_the_unit_vectors', 'block_weight', 'block'): ('entries and apply', BLOCKS + ' (the number; apply at order () has the block shape () too)'),
 ('TestEachSweepOnce.test_the_step_counts', 'block_weight', 'block'): ('entries', BLOCKS),
 ('TestByDefinition.test_every_name', 'block_weight', 'block'): ('entries', BLOCKS + '; the reference already took them (part 1)'),
 ('TestClosure.test_one_variable_runs_only_the_steps_it_reads', 'block_weight', 'self.block'): ('probe', BLOCKS),
 ('TestHeld.test_a_held_variable_is_used', 'block_weight', 'self.block'): ('probe', BLOCKS),
 ('TestHeld.call', 'block_weight', 'self.block'): ('probe', BLOCKS),
 ('TestGradient.test_g_is_the_derivative_of_f', 'block_weight', 'block'): ('probe', BLOCKS + '; the difference quotient reads them placed by Problem.data\'s loop'),
 ('TestTheDirection.test_the_identities_per_direction', 'block_weight', 'block'): ('probe', BLOCKS + '; the identity\'s expectation reads them placed by Problem.data\'s loop'),
 ('Case.arguments', 'block_weight', 'self.block_weight'): ('all three', 'the stacked Case\'s block weight (new, drawn last), beside its per-entry full weight; checked stacked vs element by element and against the reference'),
 ('TestTheReferenceAnchor.test_against_the_reference', 'block_weight', 'case.block_weight'): ('probe', 'the same block weight passed to the reference as to the engine (the anchor)'),
 ('TestTheDtypeMatrix.outputs', 'block_weight', 'block'): ('probe', 'the Case\'s block weight, cast with the other arrays of the dtype row'),
 ('UniformCase.arguments', 'block_weight', 'self.block_weight'): ('all three', 'the uniform Case\'s block weight (new, drawn last): the same object on both layouts'),
 ('UniformCase.ragged_arguments', 'block_weight', 'self.block_weight'): ('all three', 'the uniform Case\'s block weight, the same object on the ragged twin'),
 ('TestResultDtype.test_float32_anywhere_read_gives_float32', 'block_weight', 'b'): ('probe', 'the blocks of Problem.blocks in float64, or float32 (the new row: a float32 block weight gives float32)'),
 ('TestNoSafetyMode.test_the_same_numbers_under_jit', 'block_weight', 'block'): ('probe', BLOCKS),
 ('engine', 'block_weight', 'block'): ('probe', BLOCKS),
 # full weights
 ('engine_weight', 'full_weight', "written_out(kind, order, weight, C, 'WC')"): ('all three', 'the per-entry and per-sample patterns written out on the jet axes and the edge (np.broadcast_to), W and C kept; the same values the dense oracle reads'),
 ('TestNoWeight.test_none_ones_and_blocks_of_ones_are_the_sum_of_squares', 'full_weight', 'of_type(kind, [np.ones(s) for s in full])'): ('all three', 'the old full-form ones, z\'s shape (renamed)'),
 ('TestTheEngineShardsOverW.test_g_and_Kp_shard_over_W', 'full_weight', 'weight'): ('probe', 'the uniform Case\'s per-entry full weight, sharded over W (the old weight, renamed)'),
 ('TestTheEngineShardsOverW.test_g_and_Kp_shard_over_W', 'full_weight', 'list(a[2 * d:])'): ('probe', 'the ragged per-entry full weight, sharded over W (the old weight, renamed)'),
 ('TestDispatch.fn', 'full_weight', 'case.weight'): ('probe', 'the uniform Case\'s per-entry full weight (the old weight, renamed)'),
 ('TestDispatch.test_an_eager_uniform_call_twice_compiles_nothing_the_second_time', 'full_weight', 'jnp.asarray(case.weight)'): ('apply', 'the uniform Case\'s per-entry full weight (the old weight, renamed)'),
 ('TestTheCheck.test_other_forms_raise', 'full_weight', 'value'): ('all three', 'the table of legal and refused full weights (note 4.2), cell by cell'),
 ('TestTheCheck.test_the_modes_of_a_probe_object_agree_in_everything_but_the_edge', 'full_weight', 'mixed_W'): ('probe', 'the refusal of modes disagreeing in their W of 1 (ruling 39)'),
 ('TestTheCheck.test_the_modes_of_a_probe_object_agree_in_everything_but_the_edge', 'full_weight', 'mixed_C'): ('probe', 'the refusal of modes disagreeing in their C of 1'),
 ('TestTheCheck.test_the_modes_of_a_probe_object_agree_in_everything_but_the_edge', 'full_weight', '[0.5 + self.rng.random(F + WC_W + (n,)) for n in SHAPE]'): ('probe', 'one mode\'s W/C pattern in every mode passes'),
 ('TestTheCheck.test_the_modes_of_a_probe_object_agree_in_everything_but_the_edge', 'full_weight', '[0.5 + self.rng.random(F + WC_C + (n,)) for n in SHAPE]'): ('probe', 'one mode\'s W/C pattern in every mode passes'),
 ('TestTheCheck.test_a_packed_object_has_the_edge_N', 'full_weight', 'value'): ('probe', 'a packed full weight of edge 1, N, N-1: only N passes'),
 ('TestAZeroWeightDeletesASample.test_f_g_and_the_gauss_newton_terms', 'full_weight', 'of_kind(kind, zeroed)'): ('all three', 'M2\'s per-sample weight, written out on the jet axes and the edge (np.broadcast_to): the same values, a zero sample'),
 ('TestAZeroWeightDeletesASample.test_f_g_and_the_gauss_newton_terms', 'full_weight', 'weight_without'): ('all three', 'the same per-sample full weight with the sample deleted'),
 ('TestAZeroWeightDeletesASample.test_f_g_and_the_gauss_newton_terms', 'full_weight', 'of_kind(kind, per_sample)'): ('all three', 'the same per-sample full weight, no zero (visibility)'),
 ('TestAZeroBlockDeletesTheBlock.test_f_g_and_the_gauss_newton_terms', 'full_weight', 'of_kind(kind, mask)'): ('all three', 'the reference side of the law: zero on the deleted block\'s entries, one elsewhere, z\'s shape'),
 ('TestStackedDataAreSeparateFits.test_element_by_element', 'full_weight', 'weight'): ('all three', 'per entry and per element of C (the old weight, renamed)'),
 ('TestStackedDataAreSeparateFits.test_element_by_element', 'full_weight', 'at(weight)'): ('all three', 'element c of the per-entry weight (the old weight, renamed)'),
 ('TestStackedDataAreSeparateFits.test_element_by_element', 'full_weight', 'None'): ('all three', 'no full weight (the old weight=None, renamed); the block weight kept'),
 ('TestTheUniformEdgeOfOne.test_mixed_edges', 'full_weight', 'weight'): ('probe', 'M2\'s mixed edges, now refused (note 6.2)'),
 ('TestTheUniformEdgeOfOne.test_modes_with_different_size_1_axes', 'full_weight', 'mixed_weight'): ('probe', 'modes legal alone, disagreeing in W/C of 1: refused naming np.broadcast_to (note 6.2)'),
 ('TestTheUniformEdgeOfOne.test_finite_junk_in_the_padding_of_y_and_the_full_weight', 'full_weight', 'weight'): ('probe', 'per slot, element of C and entry, W of 1: the ragged side'),
 ('TestTheUniformEdgeOfOne.test_finite_junk_in_the_padding_of_y_and_the_full_weight', 'full_weight', 'w_u'): ('probe', 'the same packed with junk in the padding, or ragged'),
 ('TestTheUniformEdgeOfOne.test_a_weight_whose_padding_would_overflow_when_squared', 'full_weight', 'weight'): ('probe', 'M2\'s weight, W full, C of 1, the edge full (legal; renamed)'),
 ('TestTheUniformEdgeOfOne.test_a_weight_whose_padding_would_overflow_when_squared', 'full_weight', 'packed'): ('probe', 'the same packed, 1e200 in the padding (renamed)'),
 ('TestTheLaws.function', 'full_weight', 'weight'): ('probe and apply', 'per entry, z\'s shape (the old weight, renamed)'),
 ('TestTheEngineAdditions.test_computed_names_is_what_the_engine_runs', 'full_weight', 'b.weight'): ('all three', 'the bridge\'s form: the batch\'s one weight as the full weight, as the oracle passes it until part 4'),
 ('TestTheEngineAdditions.test_the_oracle_holds_what_is_free', 'full_weight', 'b.weight'): ('all three', 'the bridge\'s form, as the oracle passes it until part 4'),
 ('TestQuery.test_each_output_against_the_engine', 'full_weight', 'b.weight'): ('all three', 'the bridge\'s form, as the oracle passes it until part 4'),
 ('TestTheCorewiseDirection.test_the_three_cases', 'full_weight', 'b.weight'): ('apply', 'the bridge\'s form, as the oracle passes it until part 4'),
 ('Case.arguments', 'full_weight', "self.flat(weight, 'y') if flat else weight"): ('all three', 'per entry and per element of C (the old weight, renamed)'),
 ('TestTheDtypeMatrix.outputs', 'full_weight', 'weight'): ('probe', 'the Case\'s per-entry weight (renamed)'),
 ('TestTheEngineTypeColumn.run', 'full_weight', 'weight'): ('all three', 'jax_free_like(y): one per entry, y\'s structure (renamed)'),
 ('UniformCase.arguments', 'full_weight', 'self.weight'): ('all three', 'per entry, packed with finite garbage in the padding (renamed)'),
 ('UniformCase.ragged_arguments', 'full_weight', 'self.at_element(self.ragged_weight, c)'): ('all three', 'element c of the per-entry weight (renamed)'),
 ('TestResultDtype.test_float32_anywhere_read_gives_float32', 'full_weight', 'w'): ('probe', 'per entry, float64 or float32 (the new row: a float32 full weight gives float32)'),
}
out = ['# K1 part 2: the reason of every new full_weight= (and every new block_weight= that is not a blocks_to_weight',
       '# table of its scope, and every blocks_to_weight removed with no block_weight= of it), one line per site:',
       '# file, scope, callee, keyword, expression, kind, reason.']
rx = re.compile(r'^([BF])-NOREASON (\S+?):\d+ (\S+): (.*?)\((block_weight|full_weight)=(.*)\), first argument .*$')
rb = re.compile(r'^BTW-UNPAIRED (\S+) (\S+): blocks_to_weight\(\.\., (.*), \.\.\) removed')
missing, used = 0, set()
for line in audit:
    mm, mb = rx.match(line), rb.match(line)
    if mm:
        bf, path, scope, callee, kw, expr = mm.groups()
        key, cols = (scope, kw, expr), [path, scope, callee, kw, expr]
    elif mb:
        path, scope, expr = mb.groups()
        key, cols = (scope, 'removed', expr), [path, scope, 'blocks_to_weight', 'removed', expr]
    else:
        continue
    if key not in R:
        print('NO REASON WRITTEN', line); missing += 1; continue
    used.add(key)
    kind, why = R[key]
    line_out = '\t'.join(cols + [kind, why])
    if line_out not in out:
        out.append(line_out)
for key in sorted(set(R) - used):
    print('UNUSED REASON', key)
open(sys.argv[2], 'w').write('\n'.join(out) + '\n')
print(len(out) - 3, 'lines;', missing, 'missing')
