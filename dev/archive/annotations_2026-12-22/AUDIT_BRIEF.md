# The signature audit: the brief for one share of the files

**The goal.** Every signature says what the function's arguments and returns are, truly and completely, so that a mathematician who
does not know the library can read what is required at a glance, and later work can build on it. Three kinds of repair: typing that is
missing, typing that is wrong, and requirements that are not the function's own.

**Read first**, in this order: `CLAUDE.md` ("Objects, tiers, preconditions, and limitations", "Types in signatures"),
`docs/type_patterns.md` (section 7 has the property words), `docs/contributor/signature_style.md`. Then the rulings below, and your files.

## Rulings (the maintainer's, with their reasons)

- **A function does not close a wide boundary leg unless the user asks** (very firm). If the function makes sense with the legs open, it keeps them
  open. The user calls `squash_tails` afterwards, if at all. Where the output is squashed, that is a property of the return. Judgement: squashing that *is* the function's meaning is right
  (`squash_tails`), and so is squashing done inside, on the way to an answer that is correct for the open input too, as
  `MANIFOLD.inner` gauges its operands. The test is whether a user could tell from the results.
- **`left_boundary=` and `right_boundary=` are not commands to squash.** They state data about the network around the T3 that cannot be seen from the T3
  alone: `'ones'` says that to the left of the left leg there is a vector of ones, an array says which vector, `None` that the leg is open. It is
  the intended pattern, and encouraged. So a function that has them and computes the answer in the stated environment is right, and is no finding. Do not
  add them to more functions in this audit; that may come later. A function that has no such argument and assumes an environment anyway
  is a finding, also where it only says in its docstring that it reads the legs against ones.
- **Augmenting** a point gives the same tensor with more ranks: the point's own frame in the leading slots, not reduced. Ranks that no manifold has are
  lowered, with a warning.
- **Stacks.** A stack letter names what the stack is a collection of (`W` samples, `K` tangents, `C` points), and the signature decides what happens, never the
  sizes. Different letters are independent, and the output has both. One letter on two arguments means equal sizes, matched one to one, never a product.
  The parts of one object have exactly one stack. One thing used for a whole stack is allowed where the type declares it, `~C`, as an axis of size
  1 in the call. A function that takes an operand with no stack beside a stacked one, without declaring it, is a finding; so is one whose meaning depends
  on a coincidence of sizes.
- **A signature states the needs about numbers too** (`orthonormal frame`, `tied`, ...), also in the backend, which checks none of them (very firm).
  "The signature states the mathematical definition", and in the backend it is all a user has to go by. State it beside the raw data:
  `Annotated[Tuple[...], Spec(properties='orthonormal frame')]`.
- **Parts that do not fit are refused, on raw data too.** Two vectors of one space have the same shapes; nothing is repeated because numpy would (2026-12-22).
- **The tolerance of a check follows the precision of the numbers** (`rtol_double`, `rtol_single`), not numpy or jax.
- **One number per sample** has the space `Y` or `Y*`, not `ℝ`: it says whether it is a measurement or a covector.
- **Preconditions and limitations.** A property is what the mathematics needs; a limitation is what only this implementation needs, in the same words
  (`limitations='squashed'`). No stack is a shape without `C`, with the comment `no stack: a limitation`.
- **`tied`** of a T3, a frame or a point: the Tucker factors (a frame's down cores) are equal within each group; on the uniform layer their real slots are also in the same
  places. Equal up to rounding is tied, and a function that uses the tie makes it exact before anything that rounding could turn.
- **No result depends on where the real slots are.** Masks may have gaps, as after `x + y`, unless `prefix masks` is stated.
- **One object has one padding** for each kind of edge; two objects may have two, wherever the function works that way.
- **A property of a return is stated for arguments that are what their own types say.**

## For each function, private ones included

1. **First principles.** From its name and the first line of its docstring, say in a line which mathematical function it computes. Ask
   what that needs of its arguments: which spaces, which stacks (`W`, `K`, `C`), which ranks are shared and which are free, open or
   wide boundary legs, non-minimal ranks, a stack. Only then read the signature and the body.
2. **Compare** with what the signature says, what the body checks or silently assumes, and what comments and the docstring say.
3. **The twin.** Run the ragged and the uniform function of one name on the same inputs, good and bad: wide legs, a stack beside none,
   non-minimal ranks, gaps in the masks, a list for a tuple. Most of the pilot's bugs came from this. They should ask for the same
   things and promise the same things. Compare the represented tensor, not only the properties, and do it for every flag that skips work or claims something
   (`assume_...`, `already_...`), on masks with gaps, and with factors tied only to rounding (1e-13): that found the worst bugs. A difference is a finding, unless it is on `tests/ragged_twin_differences.json` with a good reason.

What to look for:

- no annotation, or `Any`, `Tuple`, `Callable`, `dict` where more is known; a return with no type; a comment that says what the language
  can say (a shape, a space, a name, a property, `no stack`);
- a shape, letter or space that is false or too narrow: two arguments under one letter that need not agree (two objects may be padded
  differently, or have other ranks), or two letters for what must agree;
- a property a return has and does not state (`orthonormal frame`, `orthogonal(tt[i])`, `tied`, `gauged`, `minimal ranks`,
  `prefix masks`, `squashed`; `... if x` where it is inherited);
- a requirement, stated or checked by hand, that the mathematics does not need: remove it (send back), or it is a `limitation`;
- a requirement the mathematics has that is neither stated nor checked: a wrong answer waiting to happen;
- a hand-written check that the signature already makes.

**Evidence settles it.** Do not claim that something is needed, not needed, or promised without running it: break the condition, on small
random inputs with sizes that differ from each other, stacks, wide legs and non-minimal ranks, and compare with a dense calculation of
your own (`to_dense`, a hand-written `einsum`). Many plausible claims about this library were false when run.

## What you change, and what you send back

**Change** (the obvious): types that are missing or wrong; comments that become types; properties of returns that you measured; a need about
numbers that the docstring states and the type does not (in the backend; on the frontend a stated need is checked, so send it back); a
limitation that is already enforced, in this function or in the one it calls, and not stated. The numbers a function returns do not change, and no
call that works is refused afterwards.

**Send back**, unchanged in the code, whatever changes which calls are accepted or what a message says to do: removing, adding or
relabelling a requirement; a bug; a type the language cannot state, or that would need a new word; a function whose purpose you cannot state
in a line; two readings that are both defensible. **Never add a requirement that the function did not have.** Do not extend the type language, and do
not edit files outside your share, except for a test's committed list that your change makes stale (`tests/*.json`), new tests of your own, and the wording that an
existing test pins, where a check you may make now refuses in other words. A need about numbers that only a measurement shows may be stated in the backend, with the
measurement in the report. If the checking tool is wrong, say so in the report and leave its finding unlisted.

Known traps. A tree of objects (`stack`, `unstack`) stays a comment. A class's bare name on a return claims the sizes of `self`: write the shapes out
where they differ. A class whose fields other files use, and its field types, belong to the share that has its file: send back what you
would change. `test_comment_checks.py` compares a stated space with the shape, so it has to be true of the whole object. A letter that is both a padded width and a family is read as neither. The language cannot say "gauged if both are", or a property of
one argument inherited from another kind of object: leave a comment.

A docstring that is false may be corrected, once you have run the case that shows it. A function that raises on a wide leg, or refuses what its
twin takes, is sent back, not excused. A need that depends on a field of an argument (`tied` if a holder carries a sharing) has no words
yet: leave a comment. A `Spec` is true of what it stands beside whether or not the function calls `match_types`, so state it in a small private function too, but do
not add a `match_types` call to one that has none on a hot path (inside a `scan` body).

Do not rename, reformat or rewrite code. Comments and alignment carry meaning: read your diff.

## Checking

The machine is shared and small: one test file at a time, no `-n`, no full suite. Slow files: the curvature tests, `test_dispatch.py`,
`test_sampling_definitions.py`, `test_boundary_rule_frames.py`, `test_optimizers.py`, `test_optimizers_frontend.py` (one to three minutes each; choose cases with `-k` while you work). Others should not be.
At the end run:

    tests/test_comment_checks.py tests/test_ragged_twins.py tests/test_what_functions_ask.py tests/test_signature_comment_ratchet.py
    python tools/check_signature_columns.py
    the doctests of your files (pytest --doctest-modules FILE)

and once more the tests of your files in test mode, which checks what functions return against what their signatures say, properties
included: `T3TOOLBOX_TYPE_TEST_MODE=FOLDER pytest FILE`, a folder for each test file, then `python tools/signature_comments.py
check-findings FOLDER`. "Not checkable" on one of your functions means that what you stated was never compared: look into it.

The committed lists have commands: `python tests/test_what_functions_ask.py`; `python tools/signature_comments.py write-baseline` and
`write-check-findings` (then fill in the reasons of new entries by hand). Other agents edit these lists too: change only your entries.

Commit in your own checkout, in small commits with plain messages. Do not push and do not merge.

## The report

Your final message is the report, and nothing else of yours is read. Plain words, no preamble:

1. **Coverage**: files, the number of functions looked at, and any you did not get to.
2. **Changed**: one row for each kind of change, with counts and one example each; the commits, and the path of your checkout.
3. **Sent back**: one row for each case: function (`file:line`) | what it says or does now | what the mathematics needs | evidence (what you
   ran, what came out) | what you would do | how sure you are. Merge cases with one cause into one row, and say how many functions it covers. Put a wrong
   answer first.
4. **Principles**: at most five questions that would settle many of the rows at once.
5. **About this brief**: what was unclear, wasteful or missing in it.
