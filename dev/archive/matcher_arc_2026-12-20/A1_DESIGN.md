# Stage A1: the details the plan left open

_2026-12-14, by the orchestrator. For the implementer and the reviewer of stage A1. `PLAN.md` (sections 3, 4, 6)
and `WORKED_EXAMPLES.md` are the design; this page settles what they mark *(A1)*, so that one design is built.
Where this page and the plan disagree, say so; do not pick one silently. Everything here is shown to the
maintainer at check-in 1, and names are his: keep each name in one place so that a rename is cheap._

## 1. What A1 delivers

| File | Holds |
|---|---|
| `t3toolbox/backend/base/type_patterns.py` | the reader of a type pattern, `match_types`, the result record, the vocabulary. Imports numpy and nothing of the library |
| `t3toolbox/backend/algebra/algebra_types.py` | the named patterns of a T3, a chain, a frame, centers, coordinates, weights, the boundary arguments, the integer arguments, and the uniform twins |
| `t3toolbox/backend/sampling/sampling_types.py` | the named patterns of the input jets, an index, the values of `z` per kind, the data, the weights |
| `tests/test_type_patterns.py` | the matcher on arrays made in the test (no library objects) |
| `tests/test_type_patterns_named.py` | each named pattern on real library objects, and a refusal for each |
| `tests/test_dispatch.py` | one new case: `match_types` on jax arrays, under `jit` and under `vmap` |
| `tests/test_import_graph.py` | a pin: `type_patterns.py` imports nothing of the library; the two declaration modules import only it |
| `docs/type_patterns.md` | the language's page, drafted, wired into the docs so that `docs-check` passes |
| `dev/validator/demo_worked_examples.py`, `.out.txt` | the ten worked examples: each parsed on real objects with what was deduced printed, and one refusal each |

No call site: no existing function of the library calls `match_types` in A1, no existing signature comment is
rewritten, `contract` is not changed. The matcher does not read source comments; the tools that do (and the
older spellings of `PLAN.md` 3.8) are stage A2 and live in `tests/` and `tools/`.

## 2. Public names of `type_patterns.py`

| Name | What |
|---|---|
| `match_types(who, /, *, given=None, notes=None, **arguments)` | the parser. `who` is the calling function's name, for messages. Each argument is `name=(value, pattern)`, the pattern a string or a `TypePattern`. So `given` and `notes` cannot be argument names |
| `TypeMatch` | the frozen record it returns (section 5) |
| `TypePattern` | one parsed pattern: immutable, hashable, with `.text` (its canonical spelling, used in messages), `.name`, `.space`, `.tags`, `.note` and the body as plain named tuples, for the tools of A2 and A3; and `.renamed(**letters)` |
| `type_pattern(text)` | a `TypePattern` from a string (cached by text) |
| `tuple_pattern(**parts)` | a `TypePattern` for a tuple of named parts, each part a string or a `TypePattern` (parts may nest). For tuples whose parts are of different sorts (a uniform T3's data); the string form of `PLAN.md` 3.2 covers the homogeneous case and parses to the same structure |
| the vocabulary (section 7) | module-level plain data |

No other public names without a reason. No convenience methods on the record.

## 3. The grammar, exactly

A pattern is the text of a canonical signature comment (`PLAN.md` 3.1):

    pattern  :=  [name ':'] [space ','] [tags ','] body [';' note]

Read in this order: the note is what follows the first `;` outside brackets and quotes; the name is what
precedes the first `:` outside brackets and quotes; the rest is split on top-level commas (commas inside `( )`
and `[ ]` do not split, and the comma-separated expressions after `elm_shapes` and after `lens` belong to those
keywords).

- **space**: a first field every `⊗`-factor of which is a declared space (section 7), each optionally followed
  by `*`; optionally the word `flipped` after it. The matcher stores it and does not use it. To use a declared
  space's letter as a group, write the keyword `shape=`.
- **tags**: words among `HOST`, `bool`, `int`, `float`, `uniform`, and the phrase `ragged or uniform`. A
  per-mode body with neither form is ragged (section 8).
- **body**: one of

  | Body | Matches |
  |---|---|
  | `shape=` expr, or a bare expr | one array (a Python number is an array of shape `()`) |
  | `len=` L `, elm_shape=` expr | a sequence of arrays; with the uniform form, one array (section 8) |
  | `(` names `)`, `each len=` L or `lens` L `,` L ..., `elm_shapes` expr `,` expr ... | a tuple of named parts, each a sequence of arrays |
  | `value=` expr | a sequence of integers, matched as a shape would be |
  | `len=` L `, elm_value=` expr | a sequence of integer sequences |
  | `len=` L | a sequence of anything; only its length is read |
  | `NAME =` prose | documentation of a `given` (`F = order+1`); as a pattern passed to `match_types` it is a declaration error (the value goes in `given`) |
  | body `\|` body ... | alternatives; a member may be `None` or a quoted string `'ones'` |

  L is `d`, `d+1`, `d-1`, an integer, or another name with an optional offset.

- **expr** (`PLAN.md` 3.3):

      expr   :=  term ('+' term)*
      term   :=  GROUP | '~' GROUP | GROUP '[i]' | '(' axis (',' axis)* [','] ')' | '()' | whole
              |  '[' term ']'                       only a leg: one bond-family axis at index 0 or d
              |  '[' term ' if ' ['not '] NAME ']'  a guarded term
      axis   :=  NAME | INT | NAME '[' index ']'    index := i | i+1 | i-1 | 0 | d | d-1 | INT
      whole  :=  '(' NAME '[0],...,' NAME '[d-1])'  |  '(' NAME '[0],...,' NAME '[d])'

  A term outside parentheses is a group; a name inside parentheses is one axis. `GROUP[i]` is a group per mode
  (`F_in[i]`). The index `i` is the position in the enclosing sequence, so `[i]` outside a per-mode body is a
  declaration error; fixed indices (`r[0]`, `r[d]`) are allowed anywhere. A whole family contributes `d` or
  `d+1` axes. Spaces around tokens are free.

- **Declaration errors** are raised when the pattern is read (so at import for a named pattern), as
  `SyntaxError` naming the pattern's text and the token: an unreadable token; a bracket with no guard that is
  not a leg; `[i]` outside a per-mode body; alternatives that cannot be told apart (section 6); the anonymous
  `...`, `*G`, the tag `broadcast`, the glued families `Ni`, `r(i+1)`.

## 4. What `match_types` does, in order

1. **Flatten** the arguments to leaves along tuple patterns. A leaf's path is how a person would write it:
   `x.tucker_cores[1]`, `left_boundary`. A tuple of the wrong container or count is a `TypeError` naming the
   parts expected.
2. **Tags** (section 6): from the boundary arguments, the booleans in `given`, and the containers. After this
   step every bracketed term is in or out and every alternative is chosen or awaiting only numbers of axes.
3. **Numbers of axes.** One exact linear system over the lengths of the groups and `d`: each array leaf gives
   `ndim = fixed axes + sum of its groups' lengths (+ d or d+1 for a whole family)`; each sequence gives its
   `len`; a group given by value gives its length; all jet blocks of the call share one length (section 7).
   Solved by the matcher's own elimination (the prototype's `_solve_lengths` is the model). Never from sizes.
   - An inconsistent system is refused, blaming the first leaf that breaks it (the prototype's
     `_blame_lengths`).
   - A run of adjacent groups that appears in the same order wherever any of them appears, and whose total is
     determined though the split is not, is carried as one block (`W+K+C`). Any other undetermined length is
     refused, and the message says which `given` would settle it.
4. **Alternatives by number of axes**, now that the lengths are known (section 6).
5. **Sizes.** The first sighting of a name binds it and records where; later sightings are compared. `~G`
   occurrences are compared after `G` is bound: each axis `G`'s size or 1; if no plain occurrence of `G` binds
   it, `G` is the elementwise maximum of its `~` occurrences, which must agree up to 1. Literal integers are
   compared. dtype and `HOST` tags are checked on each array.
6. **The record** (section 5).

It reads containers, `.shape`, `.dtype`, integers, `None` and strings; never an array's values. Sequences are
accepted as `tuple` or `list` (P9); a numpy integer array is accepted for a `value=` pattern. A traced value
where a Python integer is due is a `TypeError` that says the value must be static.

**The cache.** Keyed on the patterns' identities, the leaves' shapes, lengths, dtype kinds and integer values,
and `given`; bounded with eviction (least recently used); a call that cannot be keyed takes the slow path.
Refusals are not cached. Measure and report the two ratios of `PLAN.md` section 4 (repeated shapes; new sizes)
against a hand-written check of the same facts.

## 5. The result record

    @dataclasses.dataclass(frozen=True)
    class TypeMatch:
        sizes:  Mapping     # 'd': 3; 'C': (2,); 'N': (4, 5, 6); 'r': (1, 3, 3, 1); 'i': 4; 'F_in': ((2,), (2,), (1,));
                            #   an unsplit block under its whole name, 'W+K+C': (7, 2)
        tags:   Mapping     # 'left_open': True; 'right_open': False; 'form': 'ragged' | 'uniform'; each flag given
        pads:   Mapping     # for uniform arguments: argument name -> {family: padded width}   (provisional, section 8)
        took:   Mapping     # for an argument with alternatives: argument path -> the text of the alternative it took

- The mappings are read-only (`types.MappingProxyType` over plain dicts); values are Python integers, strings,
  booleans and tuples of them.
- `s[name]` reads `sizes`, then `tags`. A pattern may not use a tag's name as a size (a declaration error at
  the call). The other two mappings are read by attribute.
- A family's value is a tuple over its members: `d` for a mode family, `d+1` for a bond family. Which it is
  follows from how the call's patterns index it (`[i+1]` or `[d]` anywhere makes it a bond family). A member
  that no argument shows is `None`.
- `s['W']` when `W` is inside an unsplit block raises a `ValueError` that names the block and says the function's
  arguments do not determine the split (`PLAN.md` P1). `s.unsplit` is not a field: the tool of A2 that lists
  such functions reads the keys of `sizes` that contain `+`.
- A size that no leaf binds is absent, and asking for it is a `KeyError` whose message lists what was bound.

## 6. Tags, guards and alternatives

**Sources of tags**, all evaluated before any shape is matched:

| Tag | Source |
|---|---|
| `left_open`, `right_open` | an argument named `left_boundary` (`right_boundary`) in the call: open if and only if its value is `None`. Otherwise a boolean of that name in `given` |
| a flag | a boolean in `given`, under the flag's own name: `given={'sum_over_samples': True}` |
| `form` | the containers of the arguments whose pattern says `ragged or uniform` (section 8) |

**Guards.** `[term if NAME]` and `[term if not NAME]` read the tag `NAME`. A bracketed leg with no guard reads
its end's tag through the leg table of the vocabulary:

| The end's state | The object's own leg (`r[0]`, `rL[0]` on the left; `r[d]`, `rR[d]` on the right) | The far leg of a frame (`rR[0]` on the left; `rL[d]` on the right) |
|---|---|---|
| open | present | absent (closed with zero today) |
| closed | absent | absent |

The table is data, keyed by the state and by whether the family is far at that end (`FAR_LEGS`). A pattern that
has a guard whose tag the call does not supply is refused with a message that names the missing boundary
argument or `given`; this is a mistake in the calling function, not in its caller, and the message says so.

**Alternatives** are resolved by sort, then by number of axes:

1. `None` takes the alternative `None`; a string takes the quoted string equal to it. If the pattern lists
   neither, the refusal lists what it does accept.
2. A sequence takes the `len=` or `value=` alternative; an array or number takes a `shape=` alternative.
3. Among several `shape=` alternatives, the one whose number of axes fits, with the groups' lengths as solved
   from the other arguments. Declared patterns must make this unambiguous: for any two array alternatives, one
   is the other with extra leading groups (`(r[0],)`, `C+(r[0],)`, `W+C+(r[0],)`), so that two alternatives
   with equal numbers of axes are the same pattern. Anything else is a declaration error. If the groups that
   tell the alternatives apart are not determined by the other arguments, the call is refused and the message
   says so.

`took` records the choice. An alternative never takes part in solving the lengths in step 3 of section 4
before it is chosen.

Not built in A1: a body for "a Python integer or a sequence of `d` of them" (`t3svd`). It is settled when B3
reaches it.

## 7. The vocabulary, as data

Plain module-level data in `type_patterns.py`, each with a comment saying who reads it.

| Name | Holds | Read by |
|---|---|---|
| `SPACES` | `P`, `V_i`, `X`, `Y`, `E` and their duals, `ℝ`, `index^d`; for each, in words, what block of axes it occupies | the reader (to recognise a space field); the tools of A3 |
| `STACKS` | `('W', 'K', 'C')`, in the library's order | the tools of A3 (the order `W+K+C`) |
| `JET_BLOCKS` | `('F', 'F_in')` | the matcher: all jet blocks in one call have the same number of axes (every operand of a `jet_contract` has the same number of jet axes; their sizes may differ) |
| `MODE_FAMILIES`, `BOND_FAMILIES` | the library's family letters | the tools of A3. The matcher itself derives mode or bond from the indices used, so that a renamed family (`rx`) or a user's own letters need no entry |
| `BOUNDARY_ARGUMENTS` | `{'left_boundary': 'left', 'right_boundary': 'right'}` | the matcher (section 6) |
| `FAR_LEGS`, the leg table | section 6 | the matcher |

`stack` needs no entry: it is a group like any other, and its meaning ("leading axes this function does not
tell apart") is a convention of the comments.

## 8. Ragged and uniform

- A per-mode body (`len=`, `elm_shape=`) has a form: **ragged** when neither word is written (a `tuple` or
  `list` of arrays), **`uniform`** (one array whose leading axis is the mode axis), or **`ragged or uniform`**
  (the container decides). All arguments of a call that say `ragged or uniform` must have the same form, or the
  call is refused naming two that differ; `tags['form']` is that common form, and is absent when no argument
  says `ragged or uniform`.
- A sequence of arrays is ragged whatever their shapes; one array is uniform. Nothing is converted.
- **A uniform leaf** `len=L, elm_shape=expr` is one array of shape `(L,) + expr`, in which every family axis
  `fam[...]` is that argument's pad of `fam`: one integer per family per top-level argument, the same at every
  position the family appears in that argument (a TT supercore `(d,)+C+(r, n, r)` has one pad of `r`). The pads
  go to `pads[argument][family]`. Pads of different arguments are not compared.
- **True sizes** of a family come only from a `value=` leaf (the `shape` tuple of a uniform T3) or from
  `given`. Where both a pad and the true sizes are known, the pad must be at least every member. True ranks are
  not in the record: they are counts of mask values.
- A group per mode (`F_in[i]`) on a uniform leaf is one block, the same for every mode.
- `pads` keyed by argument is provisional: stage B5 (the uniform twins) decides whether it is what bodies want.

**The watch item of the plan applies in A1 too.** If describing a real uniform object of the library (its
supercores, its `shape` tuple, its masks; a uniform frame; packed vectors) needs more than the above, do not
extend the language or add a rule about padding: build the ragged patterns, list precisely what did not fit,
and report it.

## 9. Named patterns

Write each from the mathematics and the layouts (the project guide's "Tuple orders"; `docs/boundary_legs.md`;
the classes' `validate` methods say what they hold today), and test each on real objects built by the library
with all sizes distinct, a stack `C`, and for coordinates a `K`.

- `algebra_types.py`: `T3`, `TT_CHAIN`, `FRAME`, `CENTERS`, `COORDINATES`, `COREWISE_COORDINATES`,
  `T3_WEIGHTS`, `FRAME_WEIGHTS`, `MODE_SIZES`, `TUCKER_RANKS`, `TT_RANKS`; the boundary patterns of
  `PLAN.md` 3.5, one per family and per end; the uniform twins of the objects.
- `sampling_types.py`: `INPUT_JETS`, `INDEX`, the value of `z` for each kind, the data `y`, the block weight and
  the full weight.
- `.renamed(n='nx', r='rx')` renames families, groups and axis names throughout a pattern, parts included, and
  returns a new `TypePattern`. Renaming to a name the pattern already uses is an error.
- Families of a frame, as in `WORKED_EXAMPLES.md` 5: `down C+(nD[i],N[i])`, `up C+(rL[i],nU[i],rR[i+1])`,
  `left C+(rL[i],nD[i],rL[i+1])`, `right C+(rR[i],nD[i],rR[i+1])`. Check these against the code; if the code
  disagrees with a plan document, the code is right and the disagreement goes in the report.
- If the names in the two declaration modules need more than this list, add what the ten worked examples and
  the tests need and no more: Part B adds patterns as functions are converted.

## 10. Messages

`PLAN.md` section 4 gives the form: `who: what is wrong, with the sizes. The way out.` Every refusal names the
calling function and the leaf's path, shows the shape and the pattern's text, and for a disagreement between
two leaves shows both and presumes neither. `notes={'vectors': '...'}` adds the caller's sentence to refusals
about that argument. The prototype's order hint (two arguments or two parts exchanged) is worth keeping if it
stays small. Tests pin the first line's function name and argument path, not the sentences.

## 11. `contract` and `jet_contract` exact: the design, not built in A1

For B1. In a grouped string, `~` before a group letter of one operand (`'Caib,P~WCi,PWKCb->PWKCa'`) says that
operand's axes of that group may each have the group's size or 1. Without the mark, a labelled axis (a group
letter among `W`, `K`, `C`, or a single letter) that has size 1 on one operand and another size on another is
refused, naming the operands and the letter. For `P` the string pins only the number of jet axes. The check
reads shapes only and sits where the string is expanded, so it costs once per distinct call pattern. A1 writes
this paragraph into the language page's draft as "planned" and changes nothing in `contractions.py`.

## 12. Tests

As `PLAN.md` section 6, "Tests of A1". In particular:

- every body of section 3 accepted and refused once; every declaration error;
- tags: both ends open and closed with a bracketed leg on an input; a far leg; a flag guard both ways; a
  missing tag;
- alternatives: each member of the four boundary patterns of `PLAN.md` 3.5 taken; an undeterminable one refused;
- an unsplit block carried, and the `ValueError` on asking for a part; an extra leading stack (`K+C` against
  `C`) solved; `~` per group; a return-only size is simply absent from the record;
- uniform: a uniform T3 and its masks; one form per call refused when mixed; a pad smaller than a true size;
- the record: read-only, hashable keys, plain values; the same call twice returns equal records;
- `jit` (the match runs at trace time and once), `vmap` (the mapped axis is not seen);
- the ten worked examples, as the demo script and as tests: for each, the call the example shows (or the one it
  implies), what is deduced, and the refusals the example lists (`t3_zeros`: the four wrong inputs of example 1;
  `tv_retract`: coordinates whose stack does not end in the frame's; and so on).

The tests share no code with the matcher beyond calling it, and build their expected values by hand.

## 13. Do not

- Call `match_types` from any existing library function, or rewrite an existing signature comment.
- Add a form to the language, a rule about padding, or a new word. If something seems needed, stop and report
  (`PLAN.md` section 9).
- Patch `prototype/shapespec.py` into place: it is a reference for the solver and the messages.
- Spawn helper agents, commit, or run the whole test suite (the orchestrator runs the gate; one heavy run at a
  time on this machine). Run the new test files, `tests/test_import_graph.py`, the new dispatch case by name,
  `tools/check_signature_columns.py` on the new files, and `tools/run_gate.sh docs-check`.
