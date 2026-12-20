"""K1's per-test count comparison (from k0/tally.py) of two `pytest -v` logs (xdist or not).

    python tally.py BASELINE_LOG NEW_LOG [--part=1]       # --part: whose renames to read (default 0)

For every test node: its outcome and its number of passed (and failed) subtests. Prints the totals of each log and
every node whose counts differ, or that is in one log only (the tests K1 renames are read under their new names).
After a part the differences are the renamed tests (read under their new names), the new tests, and the
subtests of the tests the part edits; each one is accounted for in the part's handover.
"""
import collections
import re
import sys

LINE = re.compile(r'^(?:\[gw\d+\] \[\s*\d+%\] )?(SUBPASSED|SUBFAILED|SUBSKIPPED|PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)'
                  r'(?:\[.*?\])?(?: ?\(.*?\))? (tests/\S+)')
LINE_NOXDIST = re.compile(r'^(tests/\S+) (?:\(.*?\) |\[.*?\] )?(SUBPASSED|SUBFAILED|SUBSKIPPED|PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)')


def tally(path):
    per = collections.defaultdict(collections.Counter)
    for line in open(path, errors='replace'):
        m = LINE.match(line)
        if m:
            per[m.group(2)][m.group(1)] += 1
            continue
        m = LINE_NOXDIST.match(line)
        if m:
            per[m.group(1)][m.group(2)] += 1
    return per


def totals(per):
    t = collections.Counter()
    for c in per.values():
        t.update(c)
    return dict(sorted(t.items()))


RENAMED = {  # K1 part 0's renames: old node name -> new
    'TestTheBatch::test_check_batch': 'TestTheBatch::test_check',
    'TestFrontendOnlyAndUserOracles::test_a_user_oracle_without_a_draw':
        'TestFrontendOnlyAndUserOracles::test_a_user_batch_without_a_draw',
    'TestTheOracle::test_order_is_required_and_entries_has_no_jets':
        'TestTheBatchConstructor::test_the_kind_and_the_order'}

RENAMED_BY_PART = {'0': RENAMED, '1': {  # K1 part 1's rename of the reference's pin class
    'TestTheWeightIsOfTheTypeOfZ::' + t: 'TestTheTwoWeights::' + t
    for t in ('test_against_brute_force', 'test_a_weight_of_another_form_raises',
              'test_an_object_larger_than_z_where_z_has_a_size_of_one_raises', 'test_data_of_another_form_raises')},
    '2': {  # K1 part 2's rename of the packed-edge test (an edge of 1 is refused now)
    'TestTheCheck::test_a_packed_object_has_an_edge_of_1_or_N': 'TestTheCheck::test_a_packed_object_has_the_edge_N'},
    '4': {  # K1 part 4's renames: check_weight's rows on the batch's check; the batch method's two tests
    'TestCheckers::test_check_weight_passes_the_full_form_and_none':
        'TestCheckers::test_the_batch_check_passes_each_good_weight_and_none',
    'TestCheckers::test_check_weight_raises_on_every_other_shape':
        'TestCheckers::test_the_batch_check_raises_on_every_other_full_weight',
    'TestCheckers::test_check_weight_cannot_see_a_transposed_square_weight':
        'TestCheckers::test_the_batch_check_cannot_see_a_transposed_square_full_weight',
    'TestBatchMethod::test_it_is_data_metric_with_the_batch_s_weight_and_scale':
        'TestBatchMethod::test_it_is_the_metric_of_its_kind_with_the_batch_s_two_weights_and_scale',
    'TestBatchMethod::test_a_batch_with_a_weight_per_block_raises_by_rank':
        'TestBatchMethod::test_a_batch_with_a_block_weight_of_another_shape_raises'},
    '5': {  # K1 part 5's renames: the re-based tests whose subject was renamed with them
    'TestStructure::test_both_factors_are_required': 'TestTheThreeMetrics::test_every_argument_is_required',
    'TestBlocksToWeight::test_through_the_metric_it_is_the_old_block_weighting_bitwise':
        'TestTheBlockWeighting::test_through_the_metric_it_is_the_old_block_weighting_bitwise',
    'TestDispatch::test_jit_data_metric_and_blocks_to_weight': 'TestDispatch::test_jit_the_three_data_metrics',
    'TestDataMetric::test_blocks_to_weight_and_the_batch_method': 'TestDataMetric::test_the_batch_method',
    'TestTheHelpers::test_the_weight_converter_and_prepare_derivative_data':
        'TestTheHelpers::test_the_block_weight_converter_and_the_prepare_functions'},
    'k2': {},  # K2 renames no test
    'k3': {  # K3 part A: test_jets' TestCheckers loses its 13 tests of the deleted checkers; the two kept are renamed
    'TestCheckers::test_the_validators_of_pp_are_gone': 'TestTheModule::test_the_validators_of_pp_are_gone',
    'TestCheckers::test_every_public_function_has_a_doctest': 'TestTheModule::test_every_public_function_has_a_doctest'},
    'k4R': {  # K4 part R (build notes R-D9): the mirroring tests replaced by the new law; two nodes renamed
    'TestUniformSamplingMirror::test_probe_mirrors_and_agrees':
        'TestUniformSamplingTakesPackedVectors::test_probe_takes_packed_vectors_and_agrees',
    'TestUniformSamplingMirror::test_apply_accepts_both': 'TestUniformSamplingTakesPackedVectors::test_apply_takes_packed_vectors',
    'TestUniformSamplingMirror::test_probe_derivatives_mirrors_and_agrees':
        'TestUniformSamplingTakesPackedVectors::test_probe_derivatives_take_packed_vectors_and_agree',
    'TestTheUniformLayer::test_the_frontend_takes_either_form': 'TestTheUniformLayer::test_the_frontend_takes_one_array',
    'TestReview4aChecks::test_the_batch_is_checked_unless_packed_for_a_uniform_point':
        'TestReview4aChecks::test_the_batch_is_checked_where_it_enters'}}
PART = next((arg.split('=')[1] for arg in sys.argv if arg.startswith('--part=')), '0')
sys.argv = [arg for arg in sys.argv if not arg.startswith('--part=')]
RENAMED = RENAMED_BY_PART[PART]


def renamed(node):
    for old, new in RENAMED.items():
        if node.endswith('::' + old) or ('::' + old + '[') in node:
            return node.replace('::' + old, '::' + new)
    return node


a, b = tally(sys.argv[1]), tally(sys.argv[2])
a = {renamed(node): c for node, c in a.items()}      # the tests the part renames, under their new names

print('baseline:', len(a), 'nodes', totals(a))
print('new:     ', len(b), 'nodes', totals(b))
diff = 0
for node in sorted(set(a) | set(b)):
    if a.get(node) != b.get(node):
        diff += 1
        print('  %s\n      baseline %s\n      new      %s' % (node, dict(a.get(node, {})), dict(b.get(node, {}))))
print('%d nodes differ' % diff)
