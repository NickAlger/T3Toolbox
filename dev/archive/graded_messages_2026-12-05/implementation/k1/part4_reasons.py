"""Write k1/full_weight_reasons_part4.tsv for part 4 from the audit's NOREASON / BTW-UNPAIRED lines, by rules: the first
rule whose (file suffix, scope pattern, keyword, expression pattern) matches a site gives its kind and reason. Run:
    python3 k1/diff_audit.py 914ee32d --part 4 --out AUDIT_TXT        # without reasons: the sites
    python3 k1/part4_reasons.py AUDIT_TXT k1/full_weight_reasons_part4.tsv
    python3 k1/diff_audit.py 914ee32d --part 4 --reasons k1/full_weight_reasons_part4.tsv --out k1/part4_audit.txt
Every rule must be used; a site no rule matches is printed and counted (the run then fails)."""
import re, sys
audit = open(sys.argv[1]).read().splitlines()
D5 = 'a block table, renamed from weight= (D5): the harness / helper keyword, the same table, one value per block'
HB = 'the harness passes it straight in (fit) or through prepare_{probe,apply}_derivative_data (derivative_fit)'
ENG = 'the batch\'s two fields passed to the engine as the oracle passes them (sec. 8.1.9)'
PER_ENTRY = 'one value per measured number, z\'s shape (was the one weight, per entry; apply/entries: a per-entry ' \
            'array, never a block table, read by hand)'
WO = 'K1 part 4: an old size-1 pattern written out on the structural axes (np.broadcast_to, the values identical), ' \
     'W and C axes kept'
NEW = 'a new test of part 4 (note 6.3)'
R = [  # (file suffix, scope regex, keyword or 'removed', expression regex, kind, reason)
 # the harness and its old vocabulary
 ('_fits.py', r'^(fit|derivative_fit) ', 'block_weight', r'^block$', 'all three', HB),
 ('_fits.py', r'^fit ', 'full_weight', r'^full_weight$', 'all three', 'the harness\'s new keyword, passed straight in'),
 ('_fits.py', r'^(shared_over|at_element) ', 'full_weight', r'.', 'all three', 'shared_over / at_element place and '
  'pick C on y and the full weight only (a block weight has no C)'),
 ('_fits.py', r'^old_vocabulary ', 'block_weight', r'.', 'all three', 'the 2026.5.0 weight is one value per block: the '
  'block weight (plain probe (d,), a derivative kind (n+1,) broadcast to (d, n+1) for probe)'),
 ('_fits.py', r'^(fit|derivative_fit) ', 'removed', r'np\.asarray\(weight\)', 'all three', 'the placement is gone: the '
  'blocks are the batch\'s block weight (fit) or prepare_*_derivative_data\'s third argument (derivative_fit)'),
 # the library's doctests and the pages
 ('backend/fitting.py', r'^doc:', '', r'.', 'apply', 'the docstring examples of sec. 8.1.3-8.1.6 as approved (pasted)'),
 ('uniform_fitting.py', r'^doc:', 'full_weight', r'.', 'probe', 'pack_batch\'s docstring example (sec. 8.2.4): a full '
  'weight with a W of 1, packed'),
 ('.md', r'^page:', '', r'.', 'probe', 'the page\'s batch built by hand (sec. 8.9): the blocks as the block weight'),
 ('jets.py', r'^doc:check_weight', 'removed', r'.', 'probe', 'check_weight is deleted with its doctest (sec. 8.4.5)'),
 ('.md', r'^page:', 'removed', r'.', 'probe', 'the page\'s blocks given as the block weight (sec. 8.9; its variable '
  'is named block there)'),
 ('test_optimizer_display.py', r'^_batch', 'removed', r'.', 'all three', 'the helper\'s table, renamed block_weight '
  '(D5), passed as the block weight'),
 ('test_optimizers_frontend.py', r'_fit_body', 'removed', r'.', 'probe', 'the blocks given to '
  'prepare_probe_derivative_data, which returns k! times them as the block weight'),
 ('test_optimizers_frontend.py', r'(test_each_old_form|test_the_old_plain_probe)', 'removed', r'.', 'all three',
  'the assertion on the translation\'s batch: batch.block_weight equals these blocks, and its full weight is None'),
 # renamed helpers of the tests (D5)
 ('test_curvature.py', r'.', 'block_weight', r'.', 'all three', D5),
 ('test_uniform_curvature.py', r'.', 'block_weight', r'.', 'all three', D5),
 ('test_optimizers.py', r'_(Bare|MethodCount|FloatCount)Batch', '', r'^b\.', 'probe', 'a test subclass of the batch '
  'built from a batch\'s two fields'),
 ('test_optimizers.py', r'.', 'block_weight', r'.', 'all three', D5),
 ('test_zero_reference.py', r'.', 'block_weight', r'.', 'probe', D5),
 ('test_uniform_fitting.py', r'TestPackSampleAndData', 'block_weight', r'.', 'probe', 'the same ones table, now the '
  'block weight (pack_batch passes it through, asserted)'),
 ('test_uniform_fitting.py', r'.', 'block_weight', r'.', 'all three', D5),
 ('test_dispatch.py', r'TestDispatch\.check', '', r'.', 'all three', 'the jitted checkers: the batch\'s '
  'check with a block table and a full weight per sample (W of 1), each also given a wrong shape'),
 ('test_dispatch.py', r'build_on_W', '', r'.', 'probe', 'the structure test: the block weight\'s numbers given as a '
  'full weight written out full on W (the block weight None): a new program, the same numbers'),
 ('test_dispatch.py', r'.', 'block_weight', r'.', 'all three', D5),
 ('test_fitting.py', r'TestPerModeWeightRowCount', 'block_weight', r'.', 'probe', 'the rows per mode: a table of '
  'another row count than d, the block weight\'s refusal (the same subject)'),
 ('test_optimizer_display.py', r'_batch', 'block_weight', r'.', 'all three', D5),
 ('test_optimizer_display.py', r'test_a_validation_block_weight', 'block_weight', r'.', 'probe', NEW + ': a (n+1,) '
  'table on a d = n+1 probe batch, refused by the oracle\'s own sums'),
 ('test_optimizer_display.py', r'test_a_zero_weighted_outlier', 'full_weight', r'.', 'all three', 'a weight per sample '
  'with a zero (apply: (40,), as before); probe: ' + WO),
 ('test_optimizer_display.py', r'test_each_table_is_under', 'full_weight', r'.', 'apply and probe', 'one weight per '
  'sample (apply as before); probe: the edge of 1 written out (np.broadcast_to, the same values)'),
 ('test_optimizer_display.py', r'test_no_unwt_figure', 'full_weight', r'.', 'apply', 'a weight per sample (W full), '
  'unchanged values'),
 ('test_optimizers_frontend.py', r'.', 'block_weight', r'.', 'probe', 'prepare_probe_derivative_data\'s block weight '
  '(k! times the blocks): the frontend-only fit'),
 ('test_least_squares_oracle.py', r'.', '', r'^b\.(block|full)_weight$', 'all three', ENG),
 ('test_least_squares_oracle.py', r'test_float32', 'block_weight', r'.', 'apply', 'the fixture\'s block table in '
  'float32 (was its placed form)'),
 ('test_least_squares_oracle.py', r'test_check', '', r'.', 'all three', NEW + ': check\'s refusal of each weight, and '
  'both weights of their shapes passing'),
 ('test_least_squares_oracle.py', r'test_the_pytree_round_trip', 'full_weight', r'.', 'probe', NEW + ': a full '
  'weight per entry beside the fixture\'s block weight: both leaves round trip'),
 ('test_least_squares_oracle.py', r'test_the_fields_after_y_are_keywords', '', r'.', 'apply', 'the keyword-only '
  'fields: a number as the block weight of apply at (), a per-sample full weight'),
 ('test_data_metric.py', r'.', '', r'.', 'all three', NEW + ': the batch method against two_weight_loop, and the '
  'refusal of a block weight of another shape'),
 ('test_data_metric.py', r'.', 'removed', r'.', 'probe', 'the method test rewritten for the two weights (the same '
  'blocks given as the block weight in the new test)'),
 ('test_jets.py', r'.', 'full_weight', r'.', 'all three', 'the rows of the deleted check_weight, each weight given as '
  'the batch\'s full weight and re-ruled (sec. 8.11 b)'),
 ('test_jets.py', r'.', 'removed', r'.', 'all three', 'the old placed form tested as a full weight (legal for apply '
  'and entries, refused for probe), the blocks themselves as the block weight'),
 ('test_type_laws.py', r'.', 'removed', r'.', 'probe and apply', 'the law on the block weight directly (P* blocks)'),
 ('test_block_sums.py', r'TestSharedData', 'full_weight', r'.', 'all three', 'the count by |W| kept for a full weight '
  'with a W of 1 (y ones of z\'s shape); a y shared by the samples is refused'),
 ('test_block_sums.py', r'TestTheScale', 'full_weight', r'.', 'all three', 'per sample: ' + WO),
 ('test_sampling_typed.py', r'.', 'full_weight', r'.', 'all three', PER_ENTRY),
 ('test_transposes_typed.py', r'.', 'full_weight', r'.', 'all three', PER_ENTRY),
 ('test_oracle_data_space.py', r'TestCheckBatch\.test_the_stack', 'full_weight', r'.', 'all three', 'the old weight '
  'per element of C (or of another C), z\'s shape: the stack rule of the full weight'),
 ('test_oracle_data_space.py', r'TestCheckBatch\.test_each_part', '', r'.', 'all three', NEW + ': both weights and '
  'each refusal'),
 ('test_oracle_data_space.py', r'TestTake', 'full_weight', r'.', 'all three', 'the old weight, its W pattern kept: '
  + WO),
 ('test_oracle_data_space.py', r'TestTake', 'block_weight', r'.', 'all three', NEW + ': a block table beside, passed '
  'through take (asserted the same object)'),
 ('test_oracle_data_space.py', r'TestPacking', 'full_weight', r'.', 'probe and apply', 'pack_batch of a full weight '
  '(per entry, W and C of 1), against loops; the garbage test\'s weights: ' + WO),
 ('test_oracle_data_space.py', r'TestPacking', 'block_weight', r'.', 'all three', NEW + ': a block table, passed '
  'through pack_batch (asserted), or beside the full weight in the garbage test'),
 ('test_oracle_data_space.py', r'TestFResolution', '', r'.', 'all three', 'trials 0-3: the old weight (W and C '
  'pattern kept, ' + WO + '); trial 4: both weights (new)'),
 ('test_oracle_data_space.py', r'TestTheOraclesOwnSums', '', r'.', 'probe', NEW + ': the oracle\'s own sums '
  '(inf/nan in the padding; the refusals when the engine is not asked)'),
 ('test_oracle_data_space.py', r'TestAZeroWeightDeletesASample', 'full_weight', r'.', 'all three', 'per sample with '
  'a zero: ' + WO),
 ('test_oracle_data_space.py', r'TestAZeroWeightDeletesASample', 'block_weight', r'.', 'all three', NEW + ': the law '
  'with a block table beside (None, then a table)'),
 ('test_oracle_data_space.py', r'TestStackedDataAreSeparateFits', 'full_weight', r'.', 'all three', 'per entry, per '
  'element of C: the old weight, z\'s shape'),
 ('test_oracle_data_space.py', r'TestStackedDataAreSeparateFits', 'block_weight', r'.', 'all three', NEW + ': a '
  'block table beside, one for every element'),
 ('test_oracle_data_space.py', r'TestUnbiasedOverEverySubset', 'full_weight', r'.', 'all three', 'full on W\'s axis 0, '
  'W\'s axis 1 of 1 kept: ' + WO),
 ('test_oracle_data_space.py', r'TestUnbiasedOverEverySubset', 'block_weight', r'.', 'all three', NEW + ': unbiased '
  'with a block weight per slot (None, then a table)'),
]
out = ['# K1 part 4: the reason of every new full_weight= (and every new block_weight= that is not a blocks_to_weight',
       '# table of its scope, and every blocks_to_weight removed with no block_weight= of it), one line per site:',
       '# file, scope, callee, keyword, expression, kind, reason. Written by k1/part4_reasons.py (rules).']
rx = re.compile(r'^([BF])-NOREASON (\S+?):\d+ (\S+): (.*?)\((block_weight|full_weight)=(.*)\), first argument .*$')
rb = re.compile(r'^BTW-UNPAIRED (\S+) (\S+): blocks_to_weight\(\.\., (.*), \.\.\) removed')
missing, used = 0, set()
for line in audit:
    mm, mb = rx.match(line), rb.match(line)
    if mm:
        bf, path, scope, callee, kw, expr = mm.groups()
        cols = [path, scope, callee, kw, expr]
    elif mb:
        path, scope, expr = mb.groups()
        kw, cols = 'removed', [path, scope, 'blocks_to_weight', 'removed', expr]
    else:
        continue
    for i, (suffix, srx, rkw, erx, kind, why) in enumerate(R):
        if path.endswith(suffix) and re.search(srx, scope + ' ' + cols[2]) and (rkw == kw or (rkw == '' and kw != 'removed')) \
                and re.search(erx, expr):
            used.add(i)
            break
    else:
        print('NO REASON WRITTEN', line); missing += 1; continue
    line_out = '\t'.join(cols + [kind, why])
    if line_out not in out:
        out.append(line_out)
for i in sorted(set(range(len(R))) - used):
    print('UNUSED RULE', R[i][:4])
open(sys.argv[2], 'w').write('\n'.join(out) + '\n')
print(len(out) - 3, 'lines;', missing, 'missing')
