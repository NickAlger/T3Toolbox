# Archived 2026-12-20: the matcher arc

This folder is history: the working notes of the matcher arc (planned 2026-12-03, built 2026-12-14 to 12-20 on the branch
`matcher-arc`), moved here whole from `dev/validator/`, with four briefs of its last days that were at the top of `dev/`.
Nothing here is kept up to date. **Read first:** `REPORT_matcher_arc_2026-12-19.html` (what was built and why), then
`workshop_2026-12-14/OUTCOMES.md` (the maintainer's decisions, in his words, dated).

What the arc built:

- A type language: a `Spec` (name, space, tags, shape, len, elm_shape, value) beside Python's type in an `Annotated`
  (`docs/type_patterns.md`, `docs/reading_signatures.md`).
- A parser, `match_types(f, locals())`, the first statement of about 680 functions: it checks the arguments against
  their annotations and each other and returns the sizes. Every folder is converted; `+ - *` are `typing.overload` cases;
  returned objects state their ranks.
- A test mode (`T3TOOLBOX_TYPE_TEST_MODE`, a CI leg) that checks every call of the suite, returns included; its list of
  known mismatches (`tests/comment_test_mode_findings.json`) is empty.
- The engine's entry parses its call in one `match_types` call; a corewise point `(B, G)` is read as the frame `(B, G, G, G)`.
- Silent wrong answers and false signatures found and corrected; after an audit, what was kept only to match old behaviour
  was removed (`52cb1c95`); the padded start rebuilt as one design at three layers (`11493cc8`); six follow-up items
  (`94a5a713`); the frontend rescale functions made re-exports (`b9b711a0`).
- Tentative guidance on what a signature says: `dev/GUIDANCE_tentative_what_a_signature_says.md` (on trial). The rule of
  check-in 2 for inputs outside the stated type is withdrawn; that page stands in its place, tentatively (the maintainer,
  2026-12-20).

**Where what was left open went:** into the unit pages under `dev/units/` (`fitting_layers`, `annotations`,
`docs_corrections`, `bugs`, `boundary_conventions`, `engine_boundaries`, `packed_layout`, `api_surface`, `degenerate_chains`);
`dev/HANDOFF.md` lists them. The live top of `OPEN_QUESTION_extension_surface.md` was copied into
`dev/units/fitting_layers/carried_over.md`; the question it asked is answered by the maintainer's framing of 2026-12-19.

**Paths.** These files were written under `dev/validator/` (and `dev/` for the four briefs). Read
`dev/archive/matcher_arc_2026-12-20/` for `dev/validator/`. Scripts here hard-code the old paths and are not expected to
run. `tools/signature_comments.py` no longer writes into this folder (`a2_findings/`, `a3_findings.md` are its old output).
