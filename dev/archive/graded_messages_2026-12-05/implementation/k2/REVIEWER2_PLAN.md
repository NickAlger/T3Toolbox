# K2, second reviewer: the plan of the build review

Reviewer (Claude), 2026-12-01, prepared on `graded-messages` at `d9da37c9` (library identical to `6229d101`), before
the build exists. Scratch: `scratchpad/k2_reviewer2/` (`base/` = `git archive 6229d101`; `proto/` = the same plus
`k2/proto_edit.py`, with `packing.py` the draft as revised by the builder at about 14:00, B1 to B9 and R2-1 folded in).

## 0. What I read and traced

The briefs; `CLAUDE.md`; the plan §1, §2.2, §3, §4.1, §7 K0 to K7, §8; the note; `prose_edits.md` §2; the draft (both
revisions); the reviews r1 (findings), r2, the build notes, decisions 84 to 90 and the maintainer's instructions.
Traced: `TuckerTensorTrain.probe` / `entries` / `apply` (`jets.check_sample`, `_as_index`) → `probing.t3_probe` →
`sampling_variables` (`frame_form`, `frame_shape`, the uniform `pack_if_ragged` at `:1956`, `:1974`);
`TuckerTensorTrain.__add__` (to `t3_linalg`); the uniform `probe` → `ut3_sampling.ut3_probe` (the mirror);
`ut3_operations`' four packing functions; `jets._require_input_jets`, `check_sample`, `_check_of_type_of_z`,
`_check_against_z`, `affine_jet`, `probe_data_metric`; `fitting._stack_of_frame`, `_check_data_space`, `_selected`;
`common` (`NDArray`, `is_ndarray`, the joiners, `tree_contains_jax`).

## 1. My tools (`k2/reviewer_tools/r2_*.py`) and what they showed on the prototype

| tool | what | result on `proto/` (current env; floor where said) |
|---|---|---|
| `r2_edges.py [--messages F]` | packers against `np.ndindex` loops (d 1/3, widths incl. 0, W `()`/`(0,)`/`(2,3)`, `len_P` 0-2 by-mode jets, N default/max/wider, 5 dtype mixes; bitwise, `+0` padding, no shared memory, inputs untouched; `unpack(pack)`; views); index; jax, mixed, jit, checkers on tracers; R2-1's numbers rows and fake `.shape` rows; 62 refusal rows with type; 11 non-forms x 19 argument slots | 2,188 ok, **4 FAIL = finding F2**; floor (`tttt`) the same |
| `r2_core_verbatim.py <tree>` | `_check_against_z`'s header and body byte for byte against `jets.py@6229d101`; the docstring not the placeholder; callers repointed | header and body IDENTICAL; FAIL only on the placeholder docstring (the build replaces it) |
| `r2_message_witness.py OUT` / `--diff` | r10's cases + 26 form rows through `check_data`, the batch's `check`, the oracle's sums (ragged, uniform), the engine as control; `type: message` per outcome | 1,159 outcomes (229 distinct), **0 differ** base vs proto |
| `r2_usage.py` | A: the batch's `check` composed of the new checkers vs today's, 172 cases; the ragged frontend's two lines; B: a `PackedVectors` model and the custom-loss walk; C: a backend user with a frame (four forms x three `C`) | PASS; observations in §3 |
| `r2_raggedorpacked.py` | the five functions on tuple / list / array / mixed / empty / jax; the `TypeVar`; `get_type_hints` | PASS (the two list changes seen; annotations absent from the proto: the build's) |
| `r2_mutants.py <tree> <scratch> [--edges]` | 15 mutants of my own (texts checked to apply once on the draft) | to run on the build |

The predecessor's tools, run by me on `proto/` (current env): `k2_packers_dense.py` 4,916 PASS, `--jax` 4,616 PASS
(the R2-1 row now passes), `k2_under_jit.py` PASS, `k2_rule_table.py --full-checker` 376 PASS, `k2_old_vs_new.py`
145 rows PASS, `k2_import_graph.py` PASS (packing → common, contractions), `k2_surface.py` diff: exactly packing's 13,
`frame_stack_shape`, `RaggedOrPacked`, the two re-exports re-homed with renamed parameters (no keyword caller of
the old parameter names in the repo or in T3Polynomial). On `base/`: `--api old` 4,860 PASS, rule table and
old-vs-new old columns PASS. K1's `r10_rule_table.py` on `proto/`: 1,308 PASS. What they do not cover: messages
(the witness does), the five annotations (the surface diff will, on the build), Sphinx.

## 2. Findings prepared (to confirm on the build)

- **F1 (should fix: a silent broken link).** `ut3_operations.py:207`, `pack_if_ragged`'s docstring, has the relative
  role `:py:func:`pack_vectors``. Today it links (`docs/_build/html/.../ut3_operations/pack_if_ragged.html` links
  `pack_vectors.html`); after the move autoapi documents no re-export, so it resolves to nothing, silently under
  `-W`. The note's step-6 grep names the full path `ut3_operations.pack_vectors` and misses a relative role. Fix:
  the role names `~t3toolbox.backend.packing.pack_vectors`; widen the grep to bare `pack_vectors` / `unpack_vectors`
  roles inside `ut3_operations`. Check: the built HTML of `pack_if_ragged` has the link.
- **F2 (minor: the error rule).** The data checkers read the sample without checking its members: a probe sample of
  Python floats or numpy scalars gives `IndexError: tuple index out of range` from `check_probe_data` and
  `check_probe_full_weight` (`np.shape(w)[-1]` on a 0-d member); a sample of objects with a fake `.shape` passes
  `check_apply_data` and gives a misleading shape message for probe. Documented precondition ("a good sample"), but
  the module's rule is "TypeError or ValueError". Fix: `_check_data` applies the member test and the minimum rank to
  the sample (a few lines), or the docstrings say what an unchecked sample does.
- **F3 (minor: a message).** `pack_index([[1, [2, 3]], ...])` on numpy 2 raises numpy's own `ValueError: setting an
  array element with a sequence ...` (no `pack_index:`, no `index[i]`); on numpy 1.22 the module's "got dtype
  object". `_index_member` could catch numpy's error and say `index[i]`.
- **F4 (nit).** `_is_member` accepts any `np.generic`, so `np.str_('a')` passes as an apply `y` at `W = ()`.
  `numbers.Number` already covers numpy's numeric scalars (registered); `np.generic` adds only `str_`, `bytes_`,
  `bool_`, `void`, `datetime64`. Consistent with "shapes, not values" (an array of strings passes too), so a nit.
- **F5 (nit).** `unpack_vectors(np.zeros((0, 5)), ())` and `unpack_index(np.zeros((0,), int))` return `()`, where the
  packers refuse no mode. `xcat` accepts any `Sequence` (a `range`) while annotated `RaggedOrPacked`.
- Carried from round 2: R2-2 (`affine_jet` with a list member: `AttributeError`) still present in the proto; the
  response may leave it to K3 or K7.

## 3. The module in use (observations for the orchestrator; not K2 findings)

- **K3:** the batch's `check` composes cleanly (172 cases agree with today's, a three-way branch on the kind, since
  the entries checkers take no `order`). The two ragged frontend lines work as written.
- **K4:** `PackedVectors.pack` must read the widths itself (`pack_vectors` returns the array only); read them after
  the call, so the member test runs first. Its `order` maps to `len_P=len(order)`.
- **A backend user with a uniform frame** has `frame_shape` and `frame_stack_shape` but no reader for the frame's
  `N` (`np.shape(frame[0])[-1]`); `pack_vectors(ww)` with its default `N` against `from_t3(x, N=8)` is refused by
  the engine with a clear message ("the packed sample must have the frame's d and N"). The frontend has `ux.N`.

## 4. The build review, in order

Long runs first, detached, one at a time (13 GB; never Sphinx beside tests):

1. `git status`, `git diff --stat`; the mtimes of the changed files (for the validity of every later log).
2. **Suite `-v` at `-n 2`**, detached (`PYTHONPATH=$PWD python -m pytest tests/ -v -n 2 -p no:cacheprovider`, under
   `nohup`, gzipped into `k2/reviewer_tools/r2_suite_v.log.gz`). While it runs, static checks (5 to 9).
3. Then **Sphinx `-W --keep-going`** (`run_gate.sh --detach -l <dir> sphinx`); read `common`'s page
   (`RaggedOrPacked`'s entry: no "Type :" line), `xcat`'s and `affine_jet`'s signatures and parameter fields (B8),
   `packing`'s pages, `pack_if_ragged`'s link (F1), `jets`' six roles now linking to `packing`. Delete the HTML after.
4. The examples and the pages, from the builder's logs after checking their times; rerun any whose time is older
   than the last library edit.
5. **The surface**: `k2_surface.py` on the build vs `surf_base.json`: exactly the new names; now also the five
   annotations; the tally of the suite against `k1/part5_suite_v.log.gz` and
   `k1/reviewer_tools/r10_part5_suite_v.log.gz` (`k0/reviewer2_tools/tally2.py`): only `test_packing`'s nodes,
   `test_dispatch`'s and `test_jax_absent`'s new tests, and the three edited nodes.
6. **The move**: `r2_core_verbatim.py <repo>` PASS (body and header identical, docstring prose §2.4);
   `r2_message_witness.py` on the build, `--diff` against `wit_base.json`: empty. `r10_rule_table.py` 1,308.
7. **My tools and my predecessor's** on the build: `r2_edges.py` (F2 rows decide), `r2_usage.py`,
   `r2_raggedorpacked.py`, `k2_packers_dense.py [--jax]`, `k2_under_jit.py`, `k2_rule_table.py --full-checker`,
   `k2_old_vs_new.py`, `k2_import_graph.py`; the module doctests of the seven modules.
8. **Read the code against the draft**: `diff k2/packing_draft.py t3toolbox/backend/packing.py` (the draft pasted,
   the core's docstring the only expected difference); the other modules against `prose_edits.md` §2 and the note;
   signature columns and the blank line before every doctest in edited docstrings; `RaggedOrPacked`'s docstring's
   first line has no colon.
9. **Greps**: no `:py:` role, full or relative, to the old homes of the two moved functions (F1); no new code or text
   naming `ut3_operations.pack_vectors`; no `_stack_of_frame` left; nothing in `t3toolbox/backend/` calling a
   `packing.check_*` (also pinned by `test_jets`); the `typ.Any`s: `probe_data_metric`'s three gone, the privates
   left (B7: six, each with its reason) and `_check_against_z`'s `value` (the alias's, O6).
10. **Mutations**: `r2_mutants.py <repo> <scratch> --edges` (15 of mine); the note's §6.3 list as the builder ran it
    (read its record; rerun two survivors if any).
11. **The tests read**: each class of `tests/test_packing.py` against an independent oracle (loops, the written-out
    tables, the engine on a ragged frame only); no test compares packing with a helper that calls it; `subTest`
    labels builtins; the rule table written out, not imported from `dev/`.
12. **The floor** (`tttt`, serial): `tests/test_packing.py`, the five edited test files (`test_dispatch` by `-k` on
    the new test), the doctests of `common`, `packing`, `jets`; `r2_edges.py` there too.
13. Leave nothing running; delete `scratchpad/k2_reviewer2/` copies except the JSON records.
