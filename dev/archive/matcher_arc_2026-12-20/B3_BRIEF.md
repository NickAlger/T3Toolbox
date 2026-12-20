# Stage B3: chains and T3s parse their arguments

_2026-12-15, by the orchestrator, for the implementers of stage B3. Read first what `B2_BRIEF.md` lists under
"Read first", then `B2_BRIEF.md` itself (its rules and its way of working apply here unless this page says
otherwise), then the commit of stage B2 (`git show 12cd4e40 -- t3toolbox/backend/base/linalg.py`) as the model of
a converted file, then this page._

## The goal

Every public function of the chain and T3 algebra that has implicit type constraints opens with a parse of its
arguments by `match_types` and uses what the parse returns; its signature comments are canonical and true; a
wrong input is refused by name. Then the frontend class `TuckerTensorTrain` parses too, under its own names
(`PLAN.md` P8), so that the outermost function refuses first and in its caller's terms.

The slice is done in three parts, one implementer each, in this order. Each part ends with its own report and is
committed before the next starts.

| Part | Files | Notes |
|---|---|---|
| B3a | `backend/algebra/tt_operations.py`, `tt_orthogonalization.py`, `t3_constructors.py`, `t3_conversions.py`, `t3_operations.py`, `stacking.py` | worked examples 1 (`t3_zeros`) and 4 (the zipper) are here; the boundary helpers; "closed and wider than 1" |
| B3b | `backend/algebra/t3_linalg.py`, `t3_orthogonalization.py`, `t3_svd.py`, `ranks.py`, `sharing.py` | the rank and sharing arguments; `t3svd` |
| B3c | `t3toolbox/tucker_tensor_train.py` | the frontend parses under its own names; parameters that only carry a caller's name into a backend message (`who`, `caller`, `needs`) can go, case by case |

The uniform twins (`ut3_*`) are stage B5 and are not converted here. Where a function of this slice is shared by
both layers (it is handed supercores as well as tuples of cores: `tt_reverse`, the zippers), its pattern says
`ragged or uniform` and the function must keep working for both; do not change a uniform caller.

## Rules beyond those of `B2_BRIEF.md`

1. **Rule 7 of B2 has four classes, not three** (settled with the maintainer after B2). For each input a
   function accepts today beyond what its comment says:
   - (i) the function's mathematics has it: write it into the pattern;
   - (ii) a looser container for the same value: it stays accepted;
   - (iii) no meaning can be given to it and it is not clearly a mistake: leave it accepted, list it for the
     maintainer;
   - (iv) the function's meaning excludes it, so it is a mistake the caller would want to hear about (ranks one
     short; two parts of one object with different stacks): refuse it, and list it in the report with what the
     old code did with it.
   Every newly refused input is on a list in your report. If a test, an example, a doctest or a docs page relies
   on an input you would put in class (iv), it is not class (iv): stop and report it.
2. **Named patterns** exist for this slice in `backend/algebra/algebra_types.py`: `T3`, `TT_CHAIN`,
   `MODE_SIZES`, `TUCKER_RANKS`, `TT_RANKS`, `T3_WEIGHTS`, `T3_LEFT_BOUNDARY`, `T3_RIGHT_BOUNDARY`. Use them in
   calls (`T3.renamed(n='nx', r='rx')` for a second operand); add one there only if several functions need it.
   Comments spell the shapes out.
3. **Boundary arguments** (`PLAN.md` 3.4, 3.5; read `docs/boundary_legs.md` and
   `docs/contributor/boundary_internals.md` before touching one). `left_boundary` and `right_boundary` are
   passed to the parse under those names, which sets the tags `left_open`, `right_open`; a bracketed leg in a
   return comment reads them. A boundary vector must be one of the forms its pattern lists. Never close, squash
   or force a leg to size 1 inside a function to make a caller work, and change nothing about what the default
   environment is.
4. **"Closed and wider than 1 is refused"** is not a form of the language. One small function taking plain
   values from the caller's parse and the reason as words replaces `tt_require_open_or_size_one` here (and, in
   B4, `fv_require_legs_open_or_size_one`): see `WORKED_EXAMPLES.md` 10. Put it where both slices can import it.
5. **An integer argument that carries sizes** gets a `value=` pattern (`WORKED_EXAMPLES.md` 1). "A number or a
   sequence of `d` of them" (the rank caps of `t3svd`) is two alternatives of different sorts; if the language as
   built cannot state it (`A1_DESIGN.md` section 6 left this unbuilt), say exactly what is missing and leave
   those arguments unparsed, listed in `UNPARSED`. Do not add a form.
6. **Sharing labels**: the check that labels are consistent depends on values and stays a helper
   (`PLAN.md` section 7).

## Findings already known in this slice

From `PLAN.md` section 12 and `a2_findings/report.md`; each is to be resolved or reported:

- the return comments of `t3_zeros` and `t3_corewise_randn` write one rank family as `rL` and `rR`;
- three statements of "weights fit a T3" disagree (`t3_weights_consistent`, `_require_t3_weights_consistent`,
  `t3_absorb_weights`): one pattern replaces them, with the weights' stack `C` or none (class (i));
- the boundary helpers `tt_boundary_is_open`, `tt_boundary_vector` name neither the function nor the argument
  in their refusals;
- `_tt_squash_tails_ragged`'s return reuses the input's leg sizes although a closed end becomes size 1;
- `tt_reverse` and the zippers are commented ragged and are handed supercores; the zipper is also handed a
  tuple and a supercore together (from `ut3_linalg.py:465`): mixed forms are refused by the pattern, so that
  call path must be reported, not broken: leave the zipper accepting it for now if repairing the caller is not
  in your files, and list it (the repair is stage B5's);
- `t3_inner_product_corewise_hessian_from_sweep` returns one array where its comment says `d`;
- `edge_condition_numbers` returns lists whose lengths disagree with its comments: find out why and report;
- about 150 boundary comments name neither `'ones'` nor `None`; about 24 rank and sharing comments do not name
  `None` or a plain integer;
- the `zip` truncations (a short sequence silently drops modes) and `randn`'s rank lengths, from the open
  findings of `dev/howdoi/LIBRARY_FINDINGS.md`: closed by the parse; say which.

## Checks at the end of each part

As in `B2_BRIEF.md`, with these additions: `python tools/signature_comments.py check-findings FOLDER` after the
whole-suite run under test mode, and `write-findings FOLDER` when findings have gone (the list only shrinks:
a finding your part adds is a defect in your part); the how-do-I guard
(`python docs/howdoi/check_howdoi.py docs/howdoi/*.md`, read its usage first) since refusals change what docs
pages show. B3c ends with the whole gate:
`tools/run_gate.sh -n 4 -l LOGS suite doctest-modules doctest-quickstart doctest-pages docs-check examples`.

## The final message of each part

As in `B2_BRIEF.md`: the slice's report in markdown, with the class (iii) and class (iv) lists as tables.
