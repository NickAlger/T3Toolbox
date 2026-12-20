# The matcher arc: plan

_Revision 3, 2026-12-14, by Claude with the maintainer. It replaces `PLAN_2026-12-03.md` (revision 2) and
`PLAN_r1.md`, which are kept for their surveys and reasoning and are no longer the plan. Written for the
orchestrator of the arc and for the agents that implement it; the maintainer reads `plan_brief_2026-12-14.html`
and skims this. **Approved by the maintainer on 2026-12-14**, with the choices that were Claude's (section 11, last
row). Nothing of the arc is built; where it stands is `STATUS.md`._

Where a line of this plan would make something notably bigger or stranger than its purpose, the line is being read
past its purpose: stop and say so (section 9).

| If you want | Read |
|---|---|
| what the arc is for and the principles that govern every choice | sections 1 and 2 |
| the language a comment is written in | section 3 |
| the matcher's interface | section 4 |
| the tools that check comments | section 5 |
| what is built, in what order, and when a stage is done | section 6 |
| how to convert one function | section 7, then `WORKED_EXAMPLES.md` |
| how the work is run, and when to stop | sections 8 and 9 |
| what was decided, by whom, how firmly | section 11, `workshop_2026-12-14/OUTCOMES.md` |
| the evidence | `scouting_2026-12-14/` (five reports), `workshop_2026-12-14/candidates_*.md` |

## 0. Words

- **Type.** What an argument or a return is, in the mathematical sense. In this library the trailing `#` comment
  of a signature carries the part of it that Python's annotation cannot (the project guide, "Signature comments").
- **Type pattern.** A type written in the formal language of section 3, e.g.
  `z: P⊗V_i*, len=d, elm_shape=F+W+C+[(r[0],)]+(N[i],)+[(r[d],)]`.
- **The matcher.** The function `match_types` (section 4). It **parses**: given arguments and their patterns it
  returns the structure it deduced (the number of modes, the stacks, every per-mode size, the tags), or refuses
  with a message that names the arguments. "Checker" and "validator" in older notes mean the matcher.
- **Group.** A block of zero or more axes with one name: `C`, `K`, `W`, `F`, `stack`.
- **Family.** A size per mode or per bond: `N[i]` (`d` members), `r[i]` (`d+1` members).
- **Tag.** A property of a call with two values, set in one place and read in others: an end of a chain open or
  closed; an object ragged or uniform; a flag on or off.
- **Guard.** What decides whether a bracketed term of a pattern is present: a tag.
- **Vocabulary.** The declared symbols the language uses in this library: the spaces and the blocks of axes they
  occupy, the stacks, the families, the tags.
- **Named pattern.** A pattern stated once in code under a name (`T3`, `FRAME`), for use in `match_types` calls.
- **Test mode.** A test-time switch under which every function's arguments and returns are matched against its
  own comments while the ordinary suite runs (stage A2).
- **Ratchet.** A test that holds a count or a list which may only shrink.

Older words: "shape pattern", `match_shapes`, `ShapeMatch`, "signature-check mode", "variations" (now
coordinates). `dev/names_after_the_redesign.md` translates the rest.

## 1. What the arc is for

The library's type system lives in comments and conventions, and nothing reads them. The arc hoists as much of that
implicit type information as is reasonably possible into one framework: one language, one parser, and tools that
keep the comments true. It is about the whole type, of which the shape is one part.

A type has four parts. For `# z: P⊗V_i*, len=d, elm_shape=F+W+C+[(r[0],)]+(N[i],)+[(r[d],)]`:

| Part | Here | Says | Visible in an array? |
|---|---|---|---|
| name | `z` | which registered sampling variable (a row of the engine's table) | no |
| space | `P⊗V_i*` | which groups are jets, and which axes are covectors | no |
| container | `len=d` | a sequence, one array per mode | yes |
| shape | `F+W+C+[(r[0],)]+(N[i],)+[(r[d],)]` | the blocks of axes and their sizes | yes |

What the framework is used for:

| # | Purpose | When | Uses |
|---|---|---|---|
| 1 | deduce the structure of a call's arguments: `d`, the stacks, the jet axes, every per-mode size, the tags | run time, at the top of a function | container, shape |
| 2 | refuse what does not fit, naming the argument | run time | container, shape |
| 3 | a signpost for the reader | reading | all four |
| 4 | a function does not pass the wrong kind of object into another | static | space |
| 5 | a comment's shape is true of the values that flow, returns included | tests | container, shape |
| 6 | a comment's space is true: the function commutes with the transformation law of its declared spaces | tests | space |
| 7 | one comment agrees with itself (`P` with a leading jet block, `V_i` with `(N[i],)`, a name with the engine's row) | static | all four |
| 8 | a contraction joins a vector end with a covector end of one space | static, the engine's steps | space, name |

The maintainer on why 4, 6, 7 and 8 matter although the code passes them today: the jet and duality typing of the
sampling layer is the end of a long repair, and "there is value in making sure they don't re-appear".

## 2. Principles

Each is the maintainer's unless marked; the reasons are his or were agreed with him. They decide the cases this
plan does not list.

**P1. A parser, not a checker.** The matcher returns the structure it deduced and the body uses it. A parse that
succeeds without pinning how a block of axes splits into groups is allowed; it is a smell that the function
deserves a second look, and a tool lists such functions (stage A2). Sometimes the second look says it is fine
(`probe_data_metric` cannot and need not tell `W` from `K` from `C`).

**P2. Throughout the backend.** Basically every function that has implicit type constraints parses its arguments
at or near its top; when in doubt, parse. The backend is where the tool earns most, because there the inputs are
least constrained by classes. Before this tool validation was too heavy to put in every backend function and was
often skipped; that reason is gone.

**P3. The contract is at the two seams.** Inputs are parsed at the top, at run time. The output is stated in the
return comment and checked in test mode (Claude's reading, not objected to): the function made that value itself.
What happens to names inside a body is judgement.

**P4. Parse and check as much as the mathematics allows,** and no more than it asks. A function asks for what its
mathematics needs; a property only some callers have is not its precondition (the project guide, "Objects, tiers
and preconditions").

**P5. Which private helpers parse is judged case by case.** What the examples showed:
- a function parses when its arguments must fit each other and no contraction string in its body already says so;
- a body made of `contract` or `jet_contract` strings is parsed by them (`nu_step`: no matcher call, comments kept);
- a helper that exists to validate, or to read sizes, is replaced by its caller's parse and removed;
- a private function whose arguments its caller spliced from different sources parses (a splice is where an
  internal mistake would sit);
- a trivial one-array helper need not parse; a public one usually does, for the refusal. No hard rule.

**P6. Hoist, and let helpers disappear.** Thinning or removing helpers by moving their matcher functionality one
level up, into the caller's parse, is to be considered throughout, within reason. "If helper functions start
becoming unnecessary and disappearing, that is a sign that things are going well."

**P7. Do not bloat the language.** A one-off condition, or one with complicated logic, is stated in the comment's
note and checked by a line of Python on the parse result. It does not become a form in the language. Applied so
far: "`rtol` given requires no stack"; "an open end shared by two chains has one size"; "closed and wider than 1
is refused"; `N >= max(N[i])`; `min(F_in, F)`.

**P8. The frontend parses too,** under its own name, to help the frontend's user. A frontend method that
delegates opens with its own parse; the backend function parses again. The outermost function therefore refuses
first, in its caller's terms, and parameters that exist only to carry a caller's name into a backend message
(`who`, `caller`, `needs`: about 150 functions have one) can go, case by case.

**P9. Sequence in, tuple out,** where possible and within reason. The parse accepts any sequence where the
mathematics does and returns tuples; the annotation says `Sequence`.

**P10. The matcher is public.** Users may parse and check their own code with it.

**P11. Where things live.** The language, the parser and the vocabulary in `backend/base/`. Each declaration with
its subject: patterns of a T3, a frame, coordinates and the uniform containers in `backend/algebra/`; the sampling
variables' table (it exists) and the patterns of jets, an index and the data in `backend/sampling/`. Tools that
read source comments in `tests/` and `tools/`. Imports stay one-directional (`tests/test_import_graph.py`).

**P12. A space is optional.** It is written where the conventions determine it and left out elsewhere. Frames and
coordinates have their legs by the stores' conventions (`X`, `X*`); plain T3 cores have no arrow convention and get
none. A comment without a space is skipped by the space tools. `E` stays the ambient tensor space; it is not used
to mean "undetermined".

**P13. No switch to turn parsing off.** Under `jit` it runs once. One can be added later if use shows a cost.

**P14. An explicit call in the body,** kept in step with the comment by a lint. Comments keep their shapes spelled
out; named patterns are used in code only (the maintainer's rulings of 2026-12-03, kept).

**P15. Functions stay split by kind** (`probe_*`, `apply_*`, `entries_*`). The space is one across kinds (`Y*`);
the shape is not. A kind-dependent shape in one comment is for code that is kind-generic by design (the engine,
the batch, the dense reference).

**P16. The annotations get stronger, never weaker** (the maintainer, 2026-12-15, after B4a had shortened a frame's four
stores to `typ.Tuple[typ.Sequence[NDArray], ...]`). "Automatic type checking built into python can no longer ensure
that the right number of stores are given, and IDEs cannot help the user in this regard. The additions of this
matcher arc should strictly strengthen the existing typing, not weaken it." So: an object with a fixed number of
parts has one element per part in its annotation, and `...` is for a tuple of `d` things; what a comment allows
(`None`, `'ones'`, a number, one array or a sequence) its annotation allows; a bare `typ.Tuple` or a missing
annotation is filled in when a function is converted. An input that takes any sequence says `typ.Sequence` (P9): that
is accurate and not a weakening. A static check holds annotations to their comments.

## 3. The language

Decided unless marked *(A1)*: those details are settled in stage A1 and shown to the maintainer with the
language's page.

### 3.1 A comment

    [name ':'] [space ','] [tags ','] body [';' note]

- **name**: a word or words saying what the thing is. When it is a registered sampling variable (`z`, `mu`, `Jp`,
  `r`, `w_tilde`, `JtJp_seed`, ...) it is compared with the engine's table; otherwise it is a role for the reader
  (`the carry`, `M r`, `V blocks`).
- **space**: factors joined by `⊗`: `P`, `P*`, `V_i`, `V_i*`, `X`, `X*`, `Y`, `Y*`, `E`, `E*`, `ℝ`, `index^d`; the
  word `flipped` where a dual jet is stored flipped. Optional (P12). `P_in` is dropped: input jets are `P⊗V_i` on
  their own box `F_in[i]`, and a jet axis shorter than the box is zero beyond it, which is `jet_contract`'s rule
  for every operand.
- **tags**: `HOST` (a host numpy array), a dtype kind (`bool`, `int`, `float`), a form (`ragged`, `uniform`; see
  3.6).
- **body**: one of the forms of 3.2.
- **note**: free prose after `;`. Conditions the language does not state go here (P7).

The reader tolerates prose around these parts in files not yet converted, and reads the older spellings (3.8). A
converted function's comments are in the canonical form of this section.

### 3.2 Bodies

| Body | For | Example |
|---|---|---|
| `shape=` expr (the keyword may be omitted) | one array | `shape=K+C` |
| `len=` length `, elm_shape=` expr | a sequence of arrays | `len=d, elm_shape=C+(r[i], n[i], r[i+1])` |
| `(` names `)`, `each len=d` or `lens d, d+1`, `elm_shapes` expr `,` expr ... | a tuple of named parts | `(tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i],N[i]), C+(r[i],n[i],r[i+1])` |
| `value=` expr | an integer sequence whose value is sizes | `value=(N[0],...,N[d-1])`, `value=C` |
| `len=` length `, elm_value=` expr | a sequence of integer tuples | `len=d, elm_value=(rL[i], nD[i], rR[i+1])` |
| `len=` length | a sequence of anything else | `len=d` |
| `NAME = ` expression of the argument | a value that needs arithmetic before it is a size; passed to the matcher as `given` | `F = order+1` |
| alternatives joined by `\|` | one of several; may include `None` and a quoted string | `'ones' \| None \| (r[0],) \| C+(r[0],)` |

A tuple-of-parts comment states its lengths: today 83 of 87 omit them, which is a habit and leaves `d` unbound.

### 3.3 Shape expressions

    expr  :=  term ('+' term)*
    term  :=  GROUP | '~' GROUP | '(' axes ')' | '[' term [' if ' guard] ']'
    axis  :=  NAME | INT | NAME '[' index ']'            index := i | i+1 | 0 | d | d-1 | ...
    whole :=  '(' NAME '[0],...,' NAME '[d-1])'          a mode family, d sizes
           |  '(' NAME '[0],...,' NAME '[d])'            a bond family, d+1 sizes

- **A term outside parentheses is a group**; a name inside parentheses is one axis. Position decides, not case.
- **Families are written with brackets** (firm): `N[i]`, `r[i+1]`, and at a fixed position `r[0]`, `r[d]`. The
  bracket form is what the solved value is in Python, cannot be misread (`ni`: a name, or `n` at `i`?), and puts
  the two ends under the same rule.
- **A whole family is written out** `(N[0],...,N[d-1])` (the maintainer: easier for a reader who does not know the
  notation; the length is the accepted cost). Its last index states how many members it has. A dense tensor is
  `C+(N[0],...,N[d-1])`.
- **Every name has one value across the call, exactly.** `~G` marks an occurrence of a group where each axis may be
  `G`'s size or 1 (the data `y` on `C`; the full weight on `W`, `K`, `C`).
- **`stack`** (the word, a lean) is a leading group whose parts this function does not tell apart: "any leading
  axes". Its length is a hint that a named stack should be used where one exists. The anonymous `...` is not in
  the language.
- **An extra leading stack on one operand** is written with two named groups: `K+C` on one, `C` on the other. The
  split is solved from the second. Several of the old "numpy-style broadcasting" cases are this.
- **Adjacent groups that no argument separates** are compared as one block (`W+K+C` in `probe_data_metric`); the
  block is returned whole and asking for one of its parts raises (P1's smell).
- **A size that no input determines** may appear in a return (the kept rank of an SVD). It is bound by the
  returned values and must agree among them.
- **A size is named by its axis letter where that reads well** (`stack+(i, a, j)` beside `G_iaj`); where `i` is
  also the site (the step functions), the size names stay (`(ra, n, rb)`). Judgement.
- **No derived families.** The point's bonds `rG` (`rL` up to bond `d-1`, `rR` at bond `d`) are written out where
  they occur.

### 3.4 Tags and guards

A bracketed term is present or absent, and a **guard** decides which. The matcher evaluates the tags first, from
the call's arguments; after that every pattern of the call is plain, with each bracketed term in or out. Nothing
is tried both ways.

| Tag | Set by | Read by |
|---|---|---|
| each end's legs open or closed | `left_boundary is None` opens the left end, `right_boundary is None` the right | a bracketed leg, `[(rL[0],)]`, `[(r[d],)]`, with nothing extra written |
| a flag | a boolean argument | a term that writes its guard: `[W if not sum_over_samples]` |
| ragged or uniform | the container (a sequence of arrays, or one array) | 3.6 |

- **Open or closed is type information of the call**: it changes what every argument and the result denote. 39
  functions have a bracketed leg on an input (a transpose's `c` carries the legs when they are open), 50 on a
  return.
- **The end's argument sets the tag, and a bracketed leg is present when its end is open.** A frame has two legs
  at each end. Today `None` opens its own leg (`rL[0]`, `rR[d]`) and leaves the far one closed with zero, so no
  comment writes a bracketed far leg. A1 first held this as a table from the state of the end to the state of
  each leg; nothing read it, and it was dropped after check-in 1 (the maintainer: "Revisit in graded boundary
  messages. For now your call."). If a far leg can one day be open, the table returns with that design.
- **The tie rests on the two parameter names** `left_boundary` and `right_boundary` (250 of 266 boundary functions
  use exactly these); a lint requires that a bracketed leg has its boundary parameter. The nine private helpers of
  the dense reference that take openness from a settings record write an explicit guard or stay unchecked.
- **Brackets are only for a term whose presence is decided by something other than its own value.** A group that
  may simply be empty is written plain: `K`, not `[K]`.
- For the bilinear functions (`inner`, `norm`, the zipper) an open end puts no leg in the result: `None` is the
  identity between the operands' legs. The tag is still set; no bracket reads it.

### 3.5 Boundary arguments

`left_boundary` and `right_boundary` are **the entire left and right environments**, as far as the function needs
them, not something that closes one particular T3 or tangent. There are to be no separate `left_*` arguments. The
tag asks only whether an environment was supplied. What the environment is belongs to the argument's pattern,
which differs by family:

| Family | Pattern today |
|---|---|
| metric and gauge | `'ones' \| None` |
| T3 and chain algebra | `'ones' \| None \| (r[0],) \| C+(r[0],)` |
| a tangent's `to_dense` | `... \| K+C+(rL[0],)` |
| sampling | `'ones' \| None \| (r[0],) \| C+(r[0],) \| W+C+(r[0],)` |

- Alternatives are told apart by number of axes, never by sizes. A pattern whose alternatives cannot be told apart
  that way is refused when it is declared, as `contract` refuses an undetermined split.
- A boundary vector must be one of the forms the comment lists ("fine for now"; to be adjusted with the graded
  boundary messages if needed). `_over_stack`'s "any trailing part of the stack" goes.
- On the uniform layer a closing vector has the leg's true length, a count of mask values. The mask helper
  supplies it to the parse as a `given`.
- In tier 3 the argument grows from a vector to a record of partners: a tuple pattern with named members, each a
  sampling variable at the cut (its type the engine's row at bond 0 or `d`). Nothing in this arc assumes the
  datum is a vector beyond the patterns above. Read `docs/contributor/boundary_internals.md` before touching any
  boundary code, and never close a leg, force a size of 1 or squash inside a function to make a caller work.

### 3.6 Ragged and uniform

- **The form is a tag.** A supercore on the uniform layer is one contiguous array; a sequence of arrays that
  happen to have equal shapes is ragged. With the tag, `len=d, elm_shape=` describes a per-site object in both
  forms.
- **One form per call** for the arguments that take part (the `RaggedOrPacked` annotation's rule). Not every
  argument takes part: a boundary vector, the block weight `(d,)+F`, masks, a `shape` tuple and `order` have one
  form in both layers; converters change form on purpose; shared kernels have uniform-only arguments.
- **A uniform object's pattern is its ragged twin's, with the tag.** The family letters keep meaning the true
  sizes. An array axis written with a family is padded: its size, the pad, is at least every member. The parse
  returns the pads under their own keys, the true mode sizes read from the `shape` tuple or `mode_sizes`, and no
  true ranks: those are counts of mask values, per stack element, and stay with the masks and their helpers.
- A mask is described in the same language: `HOST bool, uniform, len=d, elm_shape=C+(n[i],)`.
- Padded widths are not part of the type between two objects unless the operation contracts slot with slot (two
  packers pad `rL` differently for objects made from one ragged frame; the docs say padded widths "need not"
  agree across an open leg).
- The word is `uniform`, for objects and for per-mode vectors alike (the maintainer at check-in 1, firm). The
  library's names `PackedVectors`, `RaggedOrPacked`, `packing.form_of` stay; `packed` is not a word of the
  language. A pattern with neither word is ragged; `ragged or uniform` lets the container decide. Among
  alternatives a tag sits in the alternative it describes: `None | ragged or uniform, len=d, elm_shape=...`.
- **Watch item (the maintainer):** "the padding is tricky and I can imagine possible traps. So if this starts to
  lead to complications during the implementation we should revisit it rather than barreling on." See 9.

### 3.7 Jets, and `contract`

- Every operand of a `jet_contract` whose term has `P` has the same number of jet axes; their sizes may differ per
  operand; the return's are `order + 1`. Jets are forgetful: a jet is a local Taylor series and does not remember
  the function it came from. There is no mark for an "exact" jet.
- **`contract` and `jet_contract` become exact** (a lean): a size of 1 against another size on a labelled axis is
  refused unless the string marks that operand's group with `~`. Exact means `W`, `K`, `C` and the single letters;
  for `P` the string pins only the number of jet axes. Measured on the whole suite: 37 of about 1,500 strings rely
  on a size of 1 (`scouting_2026-12-14/5_contract_size_one_probe.md`): 25 are the engine's steps, on purpose (an
  open leg runs as extra sample axes and the leaves carry them at size 1: mark the leaf `~W`); 12 are in
  `padded_frames.py`, a size of 1 against a size of 0, which looks unintended and is investigated first.
- A private scan body may keep a `'...'` einsum when its only caller has parsed the operands.

### 3.8 Reading unconverted files

So that the tools of Part A can run before any comment is rewritten, the reader also accepts, as the same things:
the glued families `Ni`, `r(i+1)`, `r0`, `rd`, `rL0`, `rRd`; `(N0,...,N(d-1))`; `stack_shape` as a group name;
`[K]`, `[W]` without a guard (read as possibly absent, both ways tried, as a weaker check); kind-dependent shapes
written `probe ...; apply ...; entries ...` or with bars; prose before the body and, where the end of the body is
unambiguous, after it. A comment that has a shape and cannot be read is counted (the ratchet of A2), not failed.

### 3.9 The vocabulary *(A1: the table's exact form)*

| Symbol | Kind | Notes |
|---|---|---|
| `C`, `K`, `W` | stacks | base points; tangents at one base point; samples. Order `W+K+C` |
| `F`, `F_in[i]` | jet blocks | `F = order+1`; the input jets' own box |
| `stack` | an undivided leading group | |
| `N`, `n`, `nD`, `nU` | mode families | `d` members |
| `r`, `rL`, `rR`, `rA`, `rB`, ... | bond families | `d+1` members |
| `P`, `P*` | the jets and their dual | occupy a jet block |
| `V_i`, `V_i*` | mode space `i` and its dual | occupy `(N[i],)` |
| `X`, `X*` | coordinates of a tangent or a core direction, and their dual | occupy the core shapes |
| `Y*`, `Y` | the measurements and their dual | probe `P⊗V_i*` per mode, apply `P`, entries `ℝ` |
| `E`, `E*` | the ambient tensor space and its dual | |
| leg tags | open or closed, per leg | 3.4 |

Named patterns (code only). `backend/algebra/`: `T3`, `TT_CHAIN`, `FRAME`, `CENTERS`, `COORDINATES`,
`COREWISE_COORDINATES`, `T3_WEIGHTS`, `FRAME_WEIGHTS`, the uniform twins, the boundary patterns by family,
`MODE_SIZES`, `TUCKER_RANKS`, `TT_RANKS`. `backend/sampling/`: `INPUT_JETS`, `INDEX`, the values of the type of
`z` per kind, the data `y`, the weights. A named pattern can be renamed for a second operand
(`T3.renamed(n='ny', r='ry')`).

## 4. The matcher

    s = match_types('t3_inner_product', x=(x, T3.renamed(n='nx', r='rx')), y=(y, T3.renamed(n='ny', r='ry')))
    s = match_types('probe_data_metric', r=(r, PROBE_VALUE), block_weight=(block_weight, 'None | shape=(d,)+F'),
                    given={'F': tuple(n + 1 for n in order)})

- **Module** `backend/base/type_patterns.py`; the function `match_types`; the string a "type pattern". The names
  were proposed by Claude and approved by the maintainer with the plan.
- **It reads** containers, `.shape`, `.dtype`, the values of integer arguments, `None`, quoted strings, and
  whether an argument is one array or a sequence. It reads no array values. Under `jax.jit` it runs once, at trace
  time.
- **It returns** an immutable record *(A1: its exact form; the proposal)*: a frozen dataclass `TypeMatch` holding
  plain read-only mappings: the solved integers, groups and families (`s['d']`, `s['C']`, `s['N']`); the tags
  (`form`, `left_open`, `right_open`, flags); the pads of a uniform object; and which alternative each argument
  took. `s[name]` reads the first mapping. No convenience methods: the 2026-12-03 plan's `lens()` and
  `group_lengths()` are dropped.
- **It refuses** with `TypeError` for a wrong container and `ValueError` for a wrong count, number of axes, size
  or dtype. Structural refusals raise in every mode; the backend does not import `safety`.
- **Messages.** `who: what is wrong, with the sizes. The way out.` A disagreement between two arguments shows both
  and presumes neither:

      t3_inner_product: y.tucker_cores[1] and x.tucker_cores[1] disagree on N[1].
          y.tucker_cores[1]  has shape (2, 5, 1)  so N[1] = 1   [len=d, elm_shape=C+(ny[i],N[i])]
          x.tucker_cores[1]  has shape (2, 4, 9)  so N[1] = 9   [len=d, elm_shape=C+(nx[i],N[i])]

  A caller supplies a fix only it knows as `notes={'vectors': '...'}`. Tests pin the function's name and the
  argument's name, not the sentence. A short contributor page states this (none exists today).
- **Solving.** Numbers of axes first, exactly, from the patterns (never from sizes); then sizes, first sighting
  binds and records where, later sightings are compared. The elimination is the matcher's own (about 25 lines);
  it is not shared with `contract`'s solver, which must raise where the matcher must carry a block unsplit.
- **Cost.** By the number of arrays, not their sizes. The prototype: about half of a hand-written `validate` on
  shapes seen before, about ten times on new sizes. The cache is bounded and evicts (the prototype's stops at
  4,096 entries and is slow from then on). No switch (P13).
- **Prototype.** `prototype/shapespec.py` works on today's ragged objects with the old names. It lacks: the
  comment's name and space, value patterns, alternatives with `None` and strings, tags and guards, brackets for
  families, the form tag and padded axes, `renamed`, the frozen result. It still has the anonymous `...`, `*G` and
  `broadcast`, which are out. Use it as a reference for the solver and the messages, not as a base to patch.

## 5. The tools that read comments

All in `tests/` and `tools/`; none is library code. They share one reader of source comments (start from
`tools/extract_signature_comments.py` and `prototype/lint_comments.py` here; `tools/check_signature_columns.py`
in the repo root is the model for a source-scanning tool).

| Tool | Checks | Stage |
|---|---|---|
| the ratchet | per file, the number of comments that have a shape and cannot be read; may only go down | A2 |
| test mode | each function's arguments and returns against its own comments, while the suite runs | A2 |
| the list of unpinned splits | functions whose parse leaves a block of groups unsplit (P1) | A2 |
| call against comment | a function's `match_types` call states what its comments state (P14) | B, with the first conversions |
| self-consistency | space against shape (`P` with a leading jet block, `V_i` with `(N[i],)`); a registered name against the engine's row | A3 |
| families across the seam | an input binds a family the return never uses while the return uses families no input binds (the `rL`/`rR` comment on `t3_zeros`) | A3 |
| flow | a value of one declared space is not passed where another is due (direct passes; examples and doctests included) | A3 |
| laws from comments | move each argument by its declared space's law, check the result moves by its own | A4 |
| contraction typing | each summed letter of an engine step joins a `+` leg with a `-` leg of one edge in one basis, row by row against `_CORE_LEGS` | A5 |

Notes for whoever builds them:

- Test mode replaces today's nothing; it is the only check on return comments. Its running cost is unknown until
  built and decides whether it runs in CI or as a release gate. Measure first.
- Test mode alone would not catch the `rL`/`rR` comment (two return-only families match any chain); that is why
  "families across the seam" exists.
- The flow check sees direct passes only. The old prototype (`prototype/duality/lint_flow.py`) found 0 flows
  inside the library, 32 in examples (2 wrong, still there: `examples/fit_hilbert_from_apply_derivatives.py:145`
  and its `_flat` twin pass a `Y*` where a `Y` is due), 46 in doctests. Whether those two examples change is the
  maintainer's (he left it "to decide with the orchestrator when we get to it"): bring it at the Part A check-in.
- Laws: `tests/_typing_laws.py` has the jet law and the input law and applies them to 78 functions with each
  argument's law written by hand. A4 begins by finding out how much of that can be derived from the comments. If
  little can, fall back to checking that the comments' spaces agree with the hand-written laws, and say so. The
  laws are homogeneity tests: necessary, not sufficient. The dense oracles stay the primary tests.
- Contraction typing: `prototype/duality/lint_engine.py` typed 184 of 274 rows after a path fix; it lacks
  declarations for `G`, `G_dot`, `JtJp_seed`, `b_right`. The leg table (`_CORE_LEGS`, `_leg`, `_block_legs` in
  `backend/sampling/sampling_variables.py`) and its numerical tests (`TestTheLegs`) exist and are the declaration.
  Part 2 plans to change the step strings (leg letters; a letter for dual jets) and to type the engine at import;
  build A5 as a test whose reader of the strings is small and replaceable.
- The dense reference (`backend/reference/`) calls no matcher (it may share no checker with what it tests). Its
  comments are read and checked from outside by these tools. It has no stack `C`.

## 6. Stages

**Part A changes nothing a user can see.** At its end, for every function, we know whether its comment can be
read, whether it is true of the values the suite passes, and whether its declared spaces hold.

| Stage | Deliverable | Done when |
|---|---|---|
| A1 | `backend/base/type_patterns.py`: the reader of a comment, `match_types`, the result record, the vocabulary; the named patterns in `algebra` and `sampling`; exactness and `~` designed for `contract` (not yet switched on). A page for the language (`docs/`), drafted. No call sites | its tests pass (below); the import-graph pins hold; a case in `tests/test_dispatch.py`; the ten worked examples parse and refuse as `WORKED_EXAMPLES.md` says; the language page is with the maintainer |
| A2 | the ratchet; test mode; the list of unpinned splits | the suite runs under test mode with its cost measured; a report lists every comment that is false of a value the suite passes and every function whose accepted inputs differ from its comment |
| A3 | self-consistency; families across the seam; flow | each runs in the suite; findings listed |
| A4 | laws from comments, or the fallback | the 78 functions are covered at least as well as by hand; what could not be derived is listed |
| A5 | contraction typing of the engine's steps | every row of the six graphs is typed or listed with the reason; the seeded mistakes of the old prototype are caught |

Tests of A1: the matcher on real instances with all sizes distinct and a stack; a wrong instance refused for each
named pattern, with the message's first line pinned; structure (the result's keys, tags, pads); `jit` and `vmap`
(the match runs once; a mapped axis is hidden); cost on repeated shapes and on new sizes, as ratios. The matcher's
tests share no code with it beyond calling it.

**Check-in 1, after A1:** the language's page and the names, about ten minutes of the maintainer's time (names and
notation are his). **Check-in 2, after Part A:** a brief with the findings. What Part A finds is a list of
decisions: a false comment, an input a pattern would refuse although it works today (known: weights of stack `()`
on a stacked train; coordinates of `K=(1,)` against `K=(3,)`; an entries index given as nested lists), the two
examples, the cost of test mode.

**Part B converts the bodies.** Wrong answers and numpy errors become refusals; messages change.

| Stage | What | Notes |
|---|---|---|
| B1 | `contract` and `jet_contract` exact | mark the 25 engine strings; settle the 12 in `padded_frames.py` first |
| B2 | `backend/base/`: `linalg`, `corewise`, the shared helpers | `stack` for the leading group; the SVD comments (open finding: fourteen are false) |
| B3 | chains and T3s: `tt_*`, `t3_*`, ranks, sharing, stacking, with `TuckerTensorTrain` | closes the `zip` truncations and the engine's unchecked bond chain |
| B4 | frames and tangents: `fv_*`, `tv_*`, `padded_frames`, with `tangent_vectors.py`, `corewise_vectors.py`, `manifold.py` | spaces `X`, `X*` on coordinates as each function is converted; one small function for "closed and wider than 1" |
| B5 | the uniform twins: `ut3_*`, `utv_*`, `ufv_*`, `uniform_padded_frames`, with the uniform frontends | the watch item of 3.6; repair the kernel path that mixes a tuple and a supercore (`ut3_linalg.py:465`) |
| B6 | sampling: `packing`, `jets`, `data_preparation`, the typed wrappers, with the frontend's sampling methods | most of the hand-written checking is here (`packing.py` is two thirds checks) |
| B7 | optimization: `geometry`, `fitting`, `uniform_fitting`, `regularization`, `optimizers`, with `fitting.py`, `optimizers.py` | arguments known only by what they can do (`typ.Any`) are left as they are (section 10) |
| B8 | the engine's entry `sampling_variables` | last: its hand-written readers become parses where the language can say it; its table supplies the patterns of its variables. Its boundary arguments will be rebuilt by the graded boundary messages |

A slice is a backend family together with the frontend classes over it, so that the frontend's parse (P8), the
removal of name-carrying parameters and the re-pinning of messages happen once per family.

**A slice is done when:**
1. every public function in it opens with a parse, or is on the slice's list of exemptions with a reason (a body
   that is contraction strings; a trivial one-array helper; arguments the language does not describe);
2. the comments of its converted functions are canonical and the ratchet's count for its files is zero or listed;
3. test mode passes on it; the call-against-comment lint passes;
4. each named pattern it uses has a refusal test, and each family of functions a sample of refusals, with the
   function's and the argument's names pinned;
5. the helpers it removed are listed, and none is left that only validates or reads sizes without a reason;
6. every input that worked before and is now refused is listed and was decided (not discovered by a failing test
   and patched around);
7. `tools/run_gate.sh -n 4 affected` is green, plus the source-scanning tests it does not select; the full gate at
   the end of B3, B5 and B8;
8. the slice's short report is written (what changed in terms a user sees; what was removed; what was found).

The dense reference: its comments are made canonical in the slice whose functions it mirrors (B6); no calls.

Seven of the 49 open findings of `dev/howdoi/LIBRARY_FINDINGS.md` and `dev/refactor/08_ROADMAP.md` section 1 are
closed along the way and are done here, not by hand first: the `zip` truncations, the engine's bond chain, the
uniform `inner`'s stack, `stack` of different ranks, `randn`'s rank lengths, mixed forms in
`t3_absorb_tucker_into_tt`, and the name in `probe_transpose`'s refusal. An eighth that a shape check could have
closed, `jet_contract` with an `order` beyond a truncated operand's jet length (finding 24), stays a documented
caveat: jets are forgetful (3.7).

## 7. Converting one function

Read `WORKED_EXAMPLES.md` first: ten functions walked through with the maintainer, with what was decided at each.

1. **Read the function's mathematics**: what does it compute, and what must be true of its arguments for that to
   be defined. That is the pattern. What every caller happens to have is not.
2. **Decide whether it parses** (P2, P5). If its body is contraction strings, it does not; keep its comments.
3. **Write the comments in canonical form** (section 3). The comment is content: keep the columns straight
   (`tools/check_signature_columns.py --changed FILES`) and read the diff. No scripted rewrite of comments across
   files.
4. **Write the call**, with named patterns where they exist. Use what it returns in the body in place of shape
   reads of the arguments. A value read after the body has made a new object from an argument describes the old
   object: give the new one its own name where that helps (judgement; a loop variable is fine).
5. **Hoist and remove** (P6): a helper this function called to validate or to read sizes. If other callers remain,
   convert them in the same change or leave the helper until they are.
6. **Conditions the language does not state** (P7): a note in the comment, a line on the parse result, a refusal
   in the house form.
7. **Tests**: the refusals this conversion adds; the messages it changes (about 490 assertions in the suite depend
   on message text, mostly on a keyword from mid-sentence; re-pin to names).
8. **Do not** change what the function accepts beyond what the comment says; widen or narrow a contract without
   listing it; add a form to the language; restyle signatures the change does not need; close, squash or force a
   boundary leg; add a guard or a rule for padding.

Things that have come up, and what was decided:

| Case | Treatment |
|---|---|
| an integer argument that carries sizes (`shape`, ranks, `stack_shape`) | a `value=` pattern on the argument; `given` only when arithmetic comes first (`F = order+1`) |
| "any leading axes" | `stack` |
| a list of objects with seam constraints (`fv_concatenate`) | loop in Python, parse each piece, compare the results; no list-of-patterns in the language |
| weights with stack `C` or none (`t3_absorb_weights`) | two alternatives told apart by number of axes; today three statements of this rule disagree, and one pattern replaces them |
| "a number or a sequence of length `d`" (`t3svd`) | alternatives of two sorts |
| sharing labels | the sharing check stays a helper: it depends on values |
| a flag that adds a precondition | a line |
| a dataclass companion (`SharedFrameData`, `LiftFactors`) | its fields get patterns where its shapes matter; whether it "belongs to this frame" is not a shape |
| a record whose shapes depend on kind (`LeastSquaresBatch`) | labelled alternatives; the function picks |
| a geometry, an oracle, a batch known only by what it can do | not parsed; left as it is |
| a thin frontend delegation | parses under its own name (P8) |
| two chains where one may carry `K` over the other's `C` | `K+C` and `C` |
| a precondition "closed and wider than 1 is refused" | one small function taking plain values from the parse and the reason as words; it replaces `fv_require_legs_open_or_size_one` and `tt_require_open_or_size_one` |

## 8. How the work is run

- **Independent work** by the orchestrator with `implementer` and `reviewer` agents (the maintainer's
  `independent-work` skill), after he approves this plan. One implementer per stage or slice; a reviewer where a
  mistake would be a wrong answer or the change adds something new (A1, B1, each slice's first conversions). Tell
  implementers not to spawn helpers.
- **Models** (the maintainer, 2026-12-14): the hardest design-level work on the strongest model (A1, the A4 spike,
  B5); Opus as the usual choice; Sonnet for straightforward work (re-pinning messages, canonical comments from an
  exact list). Ask before starting more than a few agents at once.
- **Branch.** A branch of its own off `graded-messages`; commit each stage or slice when its checks pass and push
  (a push is a backup). `main` is not touched. Commit messages end with the trailer the maintainer's guide gives.
- **Checks.** While working, the tests the change can reach. After a slice, `tools/run_gate.sh -n 4 affected`; it
  does not select source-scanning tests or the how-do-I guard, so run those by name. `docs-check` when docs or
  docstrings changed. One heavy run at a time on the 13 GB laptop.
- **Docs.** The language's page and the matcher's page are drafted in A1 and finished at the end; the two
  signature pages (`docs/contributor/signature_style.md`, `docs/reading_signatures.md`), the glossary (type
  pattern, tag, guard, `stack`, the leg tags; `X`, `X*` as spaces), a contributor page on refusal wording, the
  project guide's lines on the interpreters and on errors, and the changelog items (beside
  `dev/refactor/P19_owed_by_the_redesign.md`). Docs prose is the maintainer's to review.
- **Reports.** A short one per slice (section 6); a brief for the maintainer at each check-in and at the end, as
  the `briefing` skill describes.
- **Handoff.** Keep `dev/HANDOFF.md` and `README.md` here current as stages land.

## 9. When to stop and come back to the maintainer

- A function's inputs cannot be stated in the language without a new form. Do not work around it and do not add
  the form.
- The uniform patterns lead to complications: a pad that must be compared across objects, a true size that the
  parse needs and cannot have, a rule about padding that wants adding (3.6's watch item).
- A new word or concept seems needed.
- A conversion would refuse an input that tests, examples or docs rely on.
- Anything that touches the design of boundaries beyond section 3.5, the default environment, or the engine's
  boundary arguments.
- The work is growing well past the size its stage was given.
- A measured cost that matters in eager loops on small arrays.

## 10. Left out of the arc, and why

| What | Why | Where it goes |
|---|---|---|
| the `typ.Any` audit (234 lines outside the dense reference, 108 in the backend optimizers) | settling those means settling what a geometry, an oracle and a batch must provide | a session with the maintainer; `dev/OPEN_QUESTION_extension_surface.md`. A2 can produce the reasoned list |
| the data side as classes (a `c` against a `z` are both plain arrays) | a question of types, not of checking | to raise separately |
| an arrow convention for plain T3 cores | none exists | separately |
| reading mask values in a pattern | tied to masks staying host arrays, which Part 2's traced-masks idea questions | with Part 2 |
| the graded boundary messages, the default environment | their own arc | `dev/graded_boundary_messages/` |
| converting `'...'` einsums to `contract` | work of its own | as functions are touched, by judgement |
| a mass rewrite of comments | comments are content; they are rewritten when their function is converted | |
| a rename of `fv_`, `tv_`, `ufv_`, `utv_` | not asked | |

## 11. Decisions

| Decision | By | Firmness |
|---|---|---|
| the arc is about the whole type; jets and duality included | the maintainer | firm |
| a parser that returns structure; an unpinned split is a smell, not an error | the maintainer | firm |
| used throughout the backend, when in doubt parse; private helpers by judgement | the maintainer | firm in direction, judgement in cases |
| hoist and let helpers disappear | the maintainer | a principle, within reason |
| the contract at the two seams; names inside a body are judgement | the maintainer | firm |
| the frontend parses too | the maintainer | a preference |
| the matcher is public | the maintainer | firm |
| folders: language in `base`, declarations with their subject, comment tools in tests | agreed | agreed |
| a space is optional; none on plain T3 cores | the maintainer | a lean |
| no switch | the maintainer | agreed |
| explicit call and lint; comments spelled out | the maintainer, 2026-12-03 | kept |
| functions stay split by kind | agreed | a lean |
| `contract` exact with `~`; `P` pins the count only | agreed | a lean |
| alternatives, a string value and `None` in the language | agreed | a lean |
| brackets for families | the maintainer | firm |
| a whole family written `(N[0],...,N[d-1])` | the maintainer | decided |
| value patterns for integer arguments | agreed | "subject to updating if we encounter unforeseen problems" |
| sequence in, tuple out | the maintainer | "generally ... (within reason)" |
| `stack` for an undivided leading group | the maintainer | a lean |
| a return-only size is allowed | agreed | agreed |
| one-off conditions are notes and lines, not language | the maintainer | a lean, stated generally |
| jets are forgetful; no exactness mark; `P_in` dropped | the maintainer | decided |
| `[K]` written `K`; brackets only with a guard | the maintainer | decided |
| a step's name and space are the graph's rows' | agreed | agreed |
| the form is a tag; a supercore is one array; mixed forms are a finding | the maintainer | decided |
| a private scan body may keep a `'...'` einsum behind its caller's parse | the maintainer | "not worth changing" |
| no derived families (`rG` written out) | the maintainer | decided |
| tags and guards; open or closed is type information of the call | the maintainer's idea | agreed |
| boundary arguments are whole environments; the tie by the two parameter names | the maintainer | agreed |
| a boundary vector must be one of the listed forms | agreed | "fine for now" |
| `probe_data_metric` keeps `W+K+C` | the maintainer | decided |
| uniform patterns as the ragged pattern with a tag and padded axes | agreed | agreed, with the watch item |
| "closed and wider than 1" is not a form in the language | the maintainer | decided |
| one small function for that precondition | Claude | a small call, not objected to |
| the `typ.Any` audit out of the arc | Claude | his call to Claude |
| the names `match_types`, "type pattern", `type_patterns.py`; the result record's form; Part A before Part B; slices by family with their frontends; two check-ins | Claude | approved by the maintainer, 2026-12-14 ("Your 6 calls are good") |

## 12. Findings so far, for the stages that reach them

| Finding | Where | Stage |
|---|---|---|
| the return comments of `t3_zeros` and `t3_corewise_randn` write one rank family as `rL` and `rR` | `backend/algebra/t3_constructors.py` | B3 |
| a size of 1 against a size of 0 in twelve contractions. Looked at on 2026-12-14: the message sweeps start from an empty message past each end (`edge_end`, `coordinates_end`: an axis `k` of width 0), and the end core's completion block has width 1 when the old block there has width 0 (an empty frame). numpy broadcasts 1 against 0 to an empty sum, which is the intended zero, so the numbers are right by accident of broadcasting. Padded frames refuse boundary bonds other than 1 (a stated limitation), so a width of 2 against 0 cannot arise today. The repair for B1: start each sweep from zeros of the end's own completion width | `backend/algebra/padded_frames.py` 464 to 604; the starts at 683 and 684 | B1 |
| the zipper is handed a tuple and a supercore | `ut3_linalg.py:465` into `t3_linalg._inner_product_frame_transpose` | B5 |
| `tv_squash_tails` refuses a `K+C` boundary vector that `tv_to_dense` accepts | `backend/algebra/tv_operations.py` | B4; and the second look at boundary calls in `dev/graded_boundary_messages/` |
| three statements of "weights fit a T3" disagree (exact; `C` or `()`; any broadcast) | `t3_weights_consistent`, `_require_t3_weights_consistent`, `t3_absorb_weights` | B3 |
| `left_svd`'s `rtol` comment contradicts `truncated_svd`'s; the rank-range comments are false (the code clamps) | `backend/base/linalg.py` | B2 |
| the boundary helpers name neither the function nor the argument in their refusals | `tt_boundary_is_open`, `tt_boundary_vector` | B3 |
| two uniform packers pad `rL` to different widths for objects from one ragged frame | `UT3Frame.from_t3frame`; `UT3Tangent.from_t3tangent` | B5; bears on the watch item |
| the ragged tangent classes dropped the space prefixes their uniform twins kept; `N[i]` beside `Ni` | `tangent_vectors.py` | B4 |
| a test of the frame's legs still skips the two end cores | `tests/test_sampling_typed.py:564` | A5 |
| stale notes: "the arrow convention appears in no file"; "the matcher arc supplies Part 2's arrow table" | `FOR_THE_REFACTOR.md`; `dev/refactor/08_ROADMAP.md` | with the handoff |
