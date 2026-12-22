# The signature audit: the brief for one share of the files

**The goal.** Every signature says what the function's arguments and returns are, truly and completely, so that a mathematician who
does not know the library can read what is required at a glance, and later work can build on it. Three kinds of repair: typing that is
missing, typing that is wrong, and requirements that are not the function's own.

**Read first**, in this order: `CLAUDE.md` ("Objects, tiers, preconditions, and limitations", "Types in signatures"),
`docs/type_patterns.md`, `docs/contributor/signature_style.md`, `dev/units/annotations/PRECONDITIONS_proposal.md` ("Agreed"). Then your files.

## For each function, private ones included

1. **First principles.** From its name and the first line of its docstring, say in a line which mathematical function it computes. Ask
   what that needs of its arguments: which spaces, which stacks (`W`, `K`, `C`), which ranks are shared and which are free, open or
   wide boundary legs, non-minimal ranks, a stack. Only then read the signature and the body.
2. **Compare** with what the signature says, what the body checks or silently assumes, and what comments and the docstring say.
3. **The twin.** The ragged and the uniform function of one name should ask for the same things and promise the same things. A
   difference is a finding, unless it is on `tests/ragged_twin_differences.json` with a good reason.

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

**Change** (the obvious): types that are missing or wrong, comments that become types, properties of returns that you measured. The
numbers a function returns do not change, and no call that works is refused afterwards.

**Send back**, unchanged in the code, whatever changes which calls are accepted or what a message says to do: removing, adding or
relabelling a requirement; a bug; a type the language cannot state, or that would need a new word; a function whose purpose you cannot state
in a line; two readings that are both defensible. **Never add a precondition or a limitation.** Do not extend the type language, and do
not edit files outside your share, except for a test's committed list that your change makes stale (`tests/*.json`) and new tests of your own.

Do not rename, reformat or rewrite code. Comments and alignment carry meaning: read your diff.

## Checking

Run the tests of your files, one test file at a time, each under two minutes; the machine is shared and small, so no full suite, no `-n`, and no
long scripts. Always run at the end:

    tests/test_comment_checks.py tests/test_ragged_twins.py tests/test_what_functions_ask.py tests/test_signature_comment_ratchet.py
    python tools/check_signature_columns.py
    the doctests of your files (pytest --doctest-modules FILE)

and once more the tests of your files in test mode, which checks what functions return against what their signatures say:
`T3TOOLBOX_TYPE_TEST_MODE=FOLDER pytest ...`, then `python tools/signature_comments.py check-findings FOLDER`.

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
