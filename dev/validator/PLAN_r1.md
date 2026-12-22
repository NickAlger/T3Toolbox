# Shape contracts: one language, one matcher, one lint

A plan for validating the type information Python cannot express. Written 2026-12-03 by Claude, from a read-only
investigation of the tree at `k4-wip` (`bfd1a5c2`, K4 part R uncommitted). Nothing in `t3toolbox/`, `tests/` or
`docs/` was touched; everything this plan refers to is in `dev/validator/` (index in the appendix).

**Status: revision 1, partly superseded.** The maintainer ruled on most of section 13 the same day; the rulings,
what they change here, and the points still open are in `DECISIONS.md`, which is the later document where the two
differ. This file is rewritten to them once the open points are settled.

## 0. Summary

**The idea.** A shape comment such as `C+(ri, ni, r(i+1))` is already a Python tuple expression with free
variables: "there are a tuple `C` and integers `r[i]`, `n[i]`, `r[i+1]` such that the array's shape is
`C + (r[i], n[i], r[i+1])`". Validating the arguments of a call is *solving for the variables*; a variable that
appears in several arguments must take one value. So the validator is a matcher, and it should return what it
solved, because the function body needs those values anyway (`d`, `W`, how many axes `K` has).

```python
def t3_inner_product(x, y):
    s = match_shapes('t3_inner_product', x=(x, T3), y=(y, T3_OTHER_RANKS))     # raises, or returns the solution
    ...                                                                        # s.d, s.C, s.N_i are there to use
```

**Three layers**, each useful without the next:

1. **The language**: the notation the signature comments already use, made formal. The shape expressions are
   91% regular as written; what does not parse is the prose run into them. Against the draft grammar, 16% of the
   2,151 contract-bearing comments parse whole today, half more after mechanical rewrites, and about a fifth need
   a person.
2. **The matcher**: `match_shapes(...)`, about 500 lines, no dependencies, reading only `.shape` and `.dtype` (so it
   runs once at trace time under `jax.jit`). A working prototype is in `prototype/shapespec.py`.
3. **The lint**: a test that every signature comment parses in the language, that a function's `match_shapes` call
   agrees with its comments, and (in a "contract mode" run of the suite) that the comments are true of the values
   that actually flow, returns included. This is what stops the comment and the call from drifting apart.

**What the prototype shows.**

- `TuckerTensorTrain.validate` (43 lines of checks) is one two-line contract; `pack_vectors` goes from 24 checking
  lines to 7; `check_probe_data` with its helpers (about 60) to 3. Same refusals, on the same inputs.
- Replayed against contracts, 50 of the 56 mistakes the survey recorded on raw backend tuples are refused, every
  time with a message naming the argument (`survey/E_mistake_replay.md`). That includes four of the five that
  return a silently wrong number today (all `zip` truncation on a length mismatch) and 21 of the 23 that fail
  today with an opaque error. All 18 correct-input controls pass. The six misses are the expected ones: two
  nominal, three value-dependent, one relation the grammar leaves to a line of Python.
- Messages carry provenance, which hand-written checks rarely do:
  `t3_probe: ww[2], of shape (7, 9), has axis 1 = 9, but N[2] = 6 (from x.tucker_cores[2], shape (2, 2, 6))`.
- Cost: 4 to 9 µs for a call whose shapes were seen before, about 65 µs for new sizes (prototype, unoptimized).
  For scale: constructing a `TuckerTensorTrain` with today's `validate` is 10 µs, `contract` on tiny arrays 12 µs,
  `t3_inner_product` on tiny arrays 680 µs, one probe 1,300 µs.

**What it cannot do.** Eight of the 53 kinds of implicit type information are purely nominal (vector against
covector, Taylor against derivative coordinates, which of two same-typed arguments is which): no array inspection
can see them. The plan declares them in the language and lints the declarations against each other; it does not
pretend to check them at run time.

**The decision that matters most.** On 2026-11-16 you ruled that "we make no checking guarantees about backend
functions" and that the backend provides checkers as tools. This plan fits that ruling as it stands: the matcher
and the named contracts *are* the checker tools, one line each. Your message proposes more, a validator call at the
top of backend functions. That would revise the ruling, and section 10 lays out the options. My recommendation is
to revise it for structural contracts only, on the public functions of the algebra backend, and to leave the
sampling engine alone.

**Timing.** Nothing lands in the library before K7 and the `typ.Any` audit. Every remaining slice rewrites
sampling-layer signatures and pinned refusal words, and P19 rewrites the two signature-convention pages this plan
would also change.

---

## 1. The problem, from first principles

In array code the nominal type says almost nothing, so the contract lives in comments. The library accepted two
costs for that knowingly (`signature_style.md`): the comments are unverified, and they can drift. A third cost was
not chosen: because the contract is not executable, each function that wants to enforce it re-derives it by hand,
in its own words, and most functions do not.

What a hand-written check does, every time, is the same three steps:

1. read the containers and the numbers of axes, and decide which axes are which group;
2. bind each named size the first time it is seen;
3. compare every later sighting with the binding, and compose a message.

That is unification of a pattern against a value. Writing it by hand per function is like writing a parser by hand
per regular expression. The fix is the usual one: state the pattern, and let one engine do the matching.

Three consequences follow from taking that seriously.

- **Parse, don't validate.** The matcher has solved for `d`, `C`, `W`, `N_i` by the time it has checked them.
  Returning the solution removes a second class of boilerplate: `lead = arrays[0].shape[len_P:-1]`,
  `widths = [...]`, `frame_stack_shape(...)`, the reading of `K` off one operand, the building of `GroupLengths`.
- **Never guess a split from sizes.** `contract` already has the right rule: the number of axes of each group is
  solved from the numbers of axes of the operands, exactly, and where they do not pin a split the caller says so
  (`len_W=`). Whether a call site needs that is decided by the strings, never by the shapes of the day. The matcher
  keeps the rule and reuses the method.
- **One source of truth, where the reader looks.** The contract must not exist in two unverified copies. Either
  there is one copy, or a machine checks that the copies agree. Section 8 takes the second route and section 9
  explains why.

---

## 2. What the surveys found

Four surveys and two evidence runs, in `survey/` (A to F). The findings that shaped the plan:

### 2.1 The kinds of implicit type information (`survey/C_type_information_taxonomy.md`)

53 kinds, in nine families: containers and records; axes and sizes; groups; jets; algebraic type and role; the
uniform layout; array representation; static configuration; numerical properties. Sorted by what can decide them:

| decided by | count | examples | fate in this plan |
|---|---|---|---|
| containers, numbers of axes, shapes, dtypes (static: free under jit) | 35 | form, lengths in `d`, bond chains, one `C`/`W`/`K`, broadcast permissions, jet sizes against `order`, mask shape and dtype | the matcher |
| array values | 10 | orthogonality, gauge, same frame, index range, zero padding | the existing safe-mode checkers; not this plan |
| nothing observable (nominal) | 8 | vector vs covector, primal vs dual, metric applied or not, Taylor vs derivative coordinates, turned vs forward, role among same-typed arguments | declared in the language, linted statically (section 7) |

Four of the 35 keep a nominal residue at equal sizes (which of two equal-size groups is `W`, which leg is `rL`).
Mask *content* is value-dependent but lives on the host, so it is checkable at trace time: the useful split is
structure / host value / device value, not static / value.

The sixteen relational contracts that recur most (bond chain, Tucker edge, mode size, one `d`, variations fill the
frame's holes, one `C`, one `W`, one `K`, `y` has `z`'s shape but `C` may be 1, ...) are a few symbols related by
equality, an `i+1` offset, and a per-argument broadcast permission. A language with indexed size symbols, groups,
and a broadcast mark states fifteen of them; the sixteenth (index range) needs values.

Two facts worth knowing on their own: `np.einsum` broadcasts a size-1 axis on *any* label, and so does `contract`,
so an unchecked equal-size contract can silently broadcast rather than fail; and complex cores are accepted, after
which `norm` is silently wrong.

### 2.2 The language as written (`survey/A_language_census.md`, `survey/signature_corpus.jsonl`)

1,885 functions, 5,406 parameters; 4,915 trailing comments, of which 1,562 contain a shape expression.

- The documented form `len=d, elm_shape=...` is a minority (323). Bare expressions with no keyword lead (738), then
  `shape=` (480).
- **Position, not case, separates a group from an axis.** `Ni`, `nDi`, `rLi`, `N` are single axes that start with
  capitals; `lead` and `stack_shape` are groups in lowercase. What is always true: a term outside parentheses is a
  group, a name inside parentheses is one axis. That is the Python reading, and the plan adopts it as the rule.
- One concept, several spellings: the core stack is `C` (742 comments), `stack_shape` (272), `...` (54), `lead`
  (12); the same bond is `ri`, `rLi`, `r_i`, `rL`; wildcards are `...`, `..` and `.`.
- **The largest thing the notation cannot say** is a contract that depends on the sampling kind, written in 124
  comments as prose alternatives (`probe len=d, elm_shape=F+W+(Ni,); apply F+W; entries W`). Next: relations
  between arguments stated in words in 257 comments ("of the type of z", "in r's form", "lead agrees across the
  modes", "exactly", "broadcastable to").
- 442 of 919 `NDArray`-typed parameters have no shape comment.
- Only 22% of the shape-bearing comments parse *whole* under a strict grammar, 91% have every shape expression
  parse. The expressions are regular; the prose mixed in with them is not delimited.

Against the draft grammar of section 3 (`survey/F_comment_lint.md`; a lint prototype over the same corpus, counting
2,151 comments with a contract, `len=`-only ones included):

| | comments | |
|---|---|---|
| parse as written | 345 | 16% |
| parse after mechanical rewrites (537 need one rule, 528 two or more) | 1,065 | 50% |
| a sequence of non-arrays, `len=d` and nothing else: the draft had no slot for it (added in 3.1) | 271 | 13% |
| need a person: prose inside the shape, unnamed tuples of parts, `min(...)`, unions by argument, ... | 470 | 22% |

The algebraic types already written are consistent with their shapes: of 236 typed comments that parse, none
violates "a `P` in the type means `F` leads the shape, a `V_i` means the last axis is `Ni`". The vocabulary is
nearly closed: the only groups outside the documented set are `M` (16 comments, one file) and `G` (1).

### 2.3 Validation today (`survey/B_validation_census.md`, `experiments/`)

- 590 `raise` sites; checking is 19% of all body lines; 95 functions of ten lines or more are at least half checks.
- All thirteen `validate()` methods are in the frontend. The sampling family is checked by the engine on every
  call (so `t3_probe` is not unchecked, as I first assumed). **The unchecked surface is the algebra backend**: about
  70 public functions in `t3_linalg`, `t3_operations`, `tv_operations`, `fv_conversions`, `t3_conversions` and the
  `ut3_*`/`utv_*` operations.
- 54 plausible mistakes on raw `.data` tuples: 5 silently wrong (four `zip` truncations on a length mismatch, one
  permissive mask over garbage), about 20 opaque (`IndexError: tuple index out of range`, `not enough values to
  unpack`, numpy einsum messages eleven frames deep), about 21 good messages, nearly all from the sampling engine
  and `packing`. The frontend never failed silently.
- Refusal words are a reviewed artifact of the K arc and are pinned by 374 `assertRaisesRegex` sites. Doctests pin
  only the exception class.

### 2.4 The refactor and its rulings (`survey/D_refactor_and_constraints.md`)

What binds this plan (KAD n = entry n of `K_ARC_DECISIONS.md`):

- "The container is the form"; a check reads a form by kind, never by shape. `RaggedOrPacked` is the one named
  type; plain unions are written out (KAD 92, 103, 109).
- Wrong container: `TypeError`. Wrong count, shape, size or dtype: `ValueError` (KAD 85c).
- **The two tiers** (`TARGET_DECISIONS.md`, 2026-11-16): "We make no checking guarantees about backend functions
  (some functions have them, others don't, that's fine). However, we must provide the *tools* to the backend user
  to do checks themselves ... There is no safe mode in the backend." A test forbids the backend from importing
  `safety`. And O-18: the engine checks what it needs to run, and nothing more.
- One reader per rule; the dense reference may not share a checker with the engine (KAD 99).
- Import sets of several backend modules are pinned by `tests/test_import_graph.py`.
- The API reference renders each function's verbatim source signature, comments included, from the `def` line to
  the first body statement. A contract in a body call is not rendered; one in an annotation is rendered twice.
- Python 3.9 and numpy 1.22 floors; numpy is the only dependency, jax optional. No third-party checker is
  installed, and one would be the library's first dependency beyond numpy.
- Remaining slices: K5, K6, K7, `from_t3`, then P17, P18, P19, with the `typ.Any` audit after K7.

---

## 3. The language

One grammar, used in three places: the trailing signature comments, the strings given to the matcher, and (already,
in compressed form) `contract`'s subscripts.

### 3.1 A contract

```
contract  :=  [tags ','] body [',' tags] ['|' 'None']
body      :=  'len=' length ',' 'elm_shape=' shape      a tuple or a list of arrays (the ragged form)
           |  ['shape='] shape                           one array
           |  'len=' length                              a sequence of anything else (ranks, labels): its length
length    :=  NAME | INT | NAME ('+'|'-') INT            len=d, len=d+1, len=3
shape     :=  term ('+' term)*
term      :=  GROUP | '~' GROUP | '*' GROUP | '[' GROUP ']' | '...' | '(' [axis (',' axis)* [',']] ')'
axis      :=  NAME | INT | '_' | NAME ('+'|'-') INT | NAME 'i' | NAME '(i+1)'
tags      :=  any of  HOST  bool  int  float  static  broadcast
```

Read it as Python:

- **A term outside parentheses is a group**: a tuple of zero or more axes (`C`, `W`, `K`, `F`, `lead`). A group
  whose name ends in `_i` is per-mode (`F_in_i`): one tuple per element, all of one length.
- **A name inside parentheses is one axis**: an integer. In an `elm_shape`, a trailing `i` or a following `(i+1)`
  makes it a per-mode family indexed by the element's position: `Ni` at element 2 is `N[2]`, and `r(i+1)` there is
  `r[3]`. So `ri` and `r(i+1)` in one contract state the bond chain, and `Ni` in two arguments states that their
  mode sizes agree. Outside an `elm_shape`, `N` is a plain integer (the padded width), distinct from the family.
- `len=d` and an axis `(d,)` are the same variable: a ragged sequence has the length, a packed array the axis.
- A variable has one value across the whole call.

Marks, each from something the comments already say in words:

| mark | meaning | replaces |
|---|---|---|
| `~G` | this occurrence of `G` has `G`'s number of axes, each of `G`'s size or 1; one pattern per argument | "each C axis C's size or 1", "one pattern of size-1 C axes in all d arrays" |
| `*G` | any leading axes that numpy-broadcast with `G` from the right (more axes, fewer, or size 1) | "heterogeneous but broadcastable stacks"; what the `'...'` einsums accept |
| `[G]` | `G`, absent (zero axes) for some variables or settings; matched as `G` | as today |
| `...` | an anonymous group, any axes | `...`, `..`, `(...)` |
| `_` | an anonymous axis | `.` |
| `broadcast` (tag) | the whole array numpy-broadcasts to the shape: fewer axes allowed, each the size or 1 | "broadcastable to C+(1,)" |
| `HOST`, `bool`, `int`, `float` (tags) | a host numpy array; a dtype kind | as today, checked |
| `\| None` | the argument may be `None` | "or None", "None = ones" |

Exact agreement is the default, and that is deliberate: einsum broadcasts size-1 axes silently, so a contract that
does not say otherwise refuses them. The three levels (`G`, `~G`, `*G`) are the three behaviours the library has
today: the sampling engine is exact on every stack, the data `y` and the weights may be 1 along named groups, and
the algebra backend's `'...'` einsums accept anything numpy broadcasts (`tv_to_dense` and `tv_retract` take
variations that broadcast over the frame stack, on purpose). A function's contract says which it is.

### 3.2 What the shapes cannot say stays an argument

How many leading axes of `ww[i]` are jet axes is not in its shape. `packing.check_vectors` documents the trap ("the
jet shape is never inferred: say it"), and the matcher has the same rule: such facts are *given*.

```python
given={'len_F_in': len(order), 'F': tuple(n + 1 for n in order), 'C': stack_shape}
```

The same facts need a place in the comment language. About 110 comments today restate them in words: the rule
`F=tuple(n+1 for n in order)` appears 61 times, and a mode-size tuple is written `(N0,...,N(d-1))` 52 times. A
static argument that *is* the value of a variable should say so once, in a form the lint can read; I would write
`# is C`, `# is (Ni), len=d`, `# is F-1` (the jet shape), and define `F` and `order` once in the glossary. The
lint run did not test this slot, so it is the least settled part of the grammar.

A given group value fixes that group's number of axes too. If the numbers of axes do not determine a split and
nothing is given, two things can happen, both taken from `contract`: where the undetermined groups always travel
together (`W+C` in every argument) they are compared as one block and the match succeeds, but asking the result for
`s.W` raises and names `len_W`; where they do not, the match itself raises and names the `len_G` to give.

### 3.3 A comment

A signature comment is a contract with optional decoration, or it is prose:

```
comment   :=  [role ':'] [type ','] alts [';' note]
           |  note
alts      :=  alt ('|' alt)*
alt       :=  [label ':'] contract | NAME | 'None'       NAME: a named contract (T3, FRAME, ...)
label     :=  'probe' | 'apply' | 'entries' | 'ragged' | 'packed'
```

```python
ww:  typ.Sequence[NDArray],   # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
x:   typ.Tuple,               # the point: X, T3
r:   RaggedOrPacked,          # Y*, probe: len=d, elm_shape=F+W+[K]+C+(Ni,) | apply: F+W+[K]+C | entries: W+[K]+C
w:   typ.Optional[NDArray],   # shape=(d,)+F | None; None is ones
```

The role, the algebraic type and the note are carried, not checked at run time. The algebraic type is checked
*against the shape* by the lint (a `P` in the type means `F` leads the shape; a `V_i` means the last axis is `Ni`).

### 3.4 Changes to what is written today

The lint run counted the comments each rule touches (a comment is counted under every rule it needs). In order
of size:

1. **A delimiter between the contract and the prose** (493). The single biggest gap: most comments run the shape
   into a sentence, after a colon, a comma, a space or a parenthesis. Proposal: `;` ends the contract, and
   everything after it is a note.
2. **A colon after the role** (390), in place of `mus.` or a comma.
3. **`C` for the core stack** (319) in place of `stack_shape` and `stack` where they mean it, mostly in the older
   modules.
4. **`shape=` without spaces** (128).
5. **Kind alternatives get labels and `|`** (107): `probe: ... | apply: ... | entries: ...`, since `;` now ends the
   contract. Better still where it applies: the named contract (`Z`), which is what "of the type of z" (136
   comments) already means.
6. **Named contracts for the standard tuples** (88 + 8) in place of `(D, U, L, R)` part lists and
   `elm_shapes A, B`.
7. **`| None`** (72) for an optional argument; what `None` *means* (`None = ones`) stays in the note.
8. **`elm_shape=` always written after `len=`** (49); **one wildcard spelling** (48), `...` for a group and `_` for
   an axis; **dtype as a tag** (30) in place of `dtype=bool`.
9. **Tags accepted on either side of the shape.** Today 81 comments put `HOST` first and 13 last, while
   `signature_style.md` documents last. I would make first canonical (it reads like a type) and change the page.
10. **No uppercase `K` as an axis size** (12: `Ka`, `Kb` in the padded-frame files), since `K` is a group.

The 470 that need a person are mostly four things: prose where a shape belongs (162, e.g.
`shape=[W]+C+(the modes not yet contracted)`), tuples of parts with no name (74), a size given by a call such as
`min(F_in_i, F)` (42), and one comment describing two different arguments (40). Some of these are real limits of
any notation and should become notes; they are not a reason to widen the grammar.

What I would *not* change: the glued per-mode index (`Ni`, 537 comments, against 22 of `N_i`). It needs one parsing
rule (a trailing `i` in an `elm_shape`), and rewriting 537 reviewed comments buys nothing a reader would notice. The
matcher accepts both.

### 3.5 The relation to `contract` strings and name suffixes

`'WCa,Caib,WCi->WCb'` is this language with one-letter names and the `+` and parentheses elided: the term `WCa` is
`W+C+(a,)`. Nothing needs to change there. A helper whose operands are named `mu_WCa` could be validated by its own
`contract` string, and a static lint can check that an operand's suffix matches its term (section 7). Your toy
example `'W+aib'` mixes the two styles; I would keep them apart (`W+(a,i,b)` in contracts, `Waib` in subscripts),
so that every string has exactly one reading.

---

## 4. The matcher

### 4.1 Prototypes

In the house signature style. Module name and function names are open (decision D4); the prototype uses these.

```python
def match_shapes(
        fname:   str,                                      # the calling function, for the messages
        given:   typ.Optional[typ.Mapping[str, typ.Union[int, typ.Tuple]]] = None,
                                                           # known values: d=3, C=(2,), N_i=(4,5,6); and len_G=k
        **args:  typ.Tuple[typ.Any, typ.Union[str, 'Struct']],    # name=(value, contract)
) -> 'Bindings':                                           # the solution; a wrong argument raises
    """Match the arguments against their contracts: one value for every variable, or a refusal that names the
    argument, its shape, the variable, and where the variable's value came from.

    A wrong container is a TypeError; a wrong count, number of axes, size or dtype a ValueError. Only containers,
    `.shape` and `.dtype` are read: it runs at trace time under jax.jit, and on a jax.ShapeDtypeStruct."""


class Struct:
    """A fixed tuple of named parts, each with its own contract: the library's record types.

    T3 = Struct(tucker_cores='len=d, elm_shape=C+(ni,Ni)', tt_cores='len=d, elm_shape=C+(ri,ni,r(i+1))')"""
    def __init__(self, **parts: typ.Union[str, 'Struct']): ...
    def renamed(self, **symbols: str) -> 'Struct': ...     # T3.renamed(n='ny', r='ry'): a second T3, its own ranks


class Bindings:
    """The solution of a match. Immutable; shared between calls on the same shapes."""
    def __getattr__(self, name: str) -> typ.Union[int, typ.Tuple]: ...   # s.d, s.C, s.N_i, s.r_i, s.F_in_i
    def len(self, group: str) -> int: ...                                # s.len('W'): the number of axes of W
    def lens(self, *groups: str) -> typ.Dict[str, int]: ...              # contract(..., **s.lens('W'))  -> len_W=
    def group_lengths(self) -> 'contractions.GroupLengths': ...          # P, W, K, C for jet_contract


def parse_contract(
        text:  str,                                        # one contract, section 3.1
) -> 'Contract':                                           # parsed once per distinct text (cached)


def shapes_match(
        given:   typ.Optional[typ.Mapping] = None,
        **args:  typ.Tuple[typ.Any, typ.Union[str, 'Struct']],
) -> bool:                                                 # the non-raising twin, in the checker grammar
```

The lint's side (test code, not library code):

```python
def parse_signature_comment(
        text:  str,                                        # a trailing comment, section 3.3
) -> typ.Optional['SignatureComment']:                     # role, type, alternatives, note; None for prose


def signature_contracts(
        func:  typ.Callable,
) -> typ.Dict[str, 'SignatureComment']:                    # parameter name (or 'return', 'return[0]') -> its comment


def contract_mode(
        modules:  typ.Sequence[types.ModuleType],          # wrap their public functions for the duration
) -> typ.ContextManager:                                   # every call: arguments and returns against the comments
```

### 4.2 How it solves

Two stages, as `contract` has them.

1. **Numbers of axes.** Each array gives one equation: the group lengths of its contract sum to its number of axes
   minus its named axes. The system is solved exactly (the method of `contractions._solve_group_lengths`, which the
   library module should share rather than copy). The solution is cached on the tuple of (contract, number of axes)
   pairs, as `_expanded_subscripts` caches on (string, ndims).
2. **Sizes.** The arrays are walked in the order the arguments were given. The first sighting of a variable binds
   it and records where; every later sighting is compared. `~G` occurrences are compared with `G` at the end.

The order of the arguments is therefore the order of blame: put the argument that defines a size first (`x` before
`ww`) and a mismatch is reported against the other one.

A whole-call cache sits in front: the same contracts on the same shapes return the same `Bindings`, so a call in a
loop costs one tuple build and one dictionary lookup.

### 4.3 Messages

One form, generated:

```
<function>: <argument path>, of shape <shape>, has <what> = <value>, but <variable> = <value> (from <path>, shape <shape>)  [contract: <text>]
```

```
t3_probe: ww has len = 2, but d = 3 (from x.tucker_cores)  [contract: len=d, elm_shape=F_in_i+W+(N_i,)]
t3_probe: x.tt_cores[2], of shape (2, 2, 2, 1), has axis 1 = 2, but r[2] = 1 (from x.tt_cores[1], shape (2, 2, 3, 1))
check_probe_data: y[0], of shape (3, 7, 5, 4), has the axes ~C = (5,); each must be 1 or its size in C = (2,) (from given)
t3_probe: x.tt_cores[0] has shape (2, 2, 4), 3 axes: the wrong number for its contract, where C has 2 (from the arguments before it)
```

What a generated message has that most hand-written ones lack: the function, the element, and the *other* place
the conflicting value came from. What it lacks: the fix. `packing`'s refusals tell a packed array to call
`unpack_vectors`; a generated message cannot know that. The remedy is a per-argument note the caller supplies
(`notes={'vectors': 'for one packed array use packing.unpack_vectors'}`), appended to that argument's refusals. That
keeps the advice where it is known and the mechanics in one place.

### 4.4 What the prototype does not do yet

Listed so the plan is not read as more finished than it is: `Struct.renamed`, `Bindings.lens` and
`group_lengths`, `shapes_match`, the per-argument notes and the comment level are specified here but not built;
the miss path is unoptimized; an open group run that contains a `~` mark is refused rather than handled.

Deliberately absent, because the returned bindings make each a plain line of Python: value constraints (`d >= 1`,
`N >= max(Ni)`), and relations between particular members of two families (the seam of `t3_concatenate`,
`x`'s last bond against `y`'s first: `s.r_i[-1] == s.ry_i[0]`).

Gaps the replay run found (`survey/E_mistake_replay.md`, with reproductions): no sequence of Structs (a list of
T3s, as `t3_concatenate` takes: today a loop of matches); a second T3 in one call needs its rank families renamed
(hence `Struct.renamed`); a contract cannot choose between the ragged and the packed form by itself. On the last
I would not add alternatives to the matcher: the K arc's rule is that a form is read by kind, from the container,
first, so the caller reads `form_of(value)` and picks the contract. The replay found no crash and no wrong verdict
in the prototype itself; it did find three awkward messages, one since fixed.

---

## 5. Named contracts: the library's structural types, stated once

Today the shape of a T3 is restated in `TuckerTensorTrain.validate`, in the engine's `_check_stacks`, and in
hundreds of comments. A named contract states it once, in the backend, where both tiers can use it:

```python
T3         = Struct(tucker_cores='len=d, elm_shape=C+(ni,Ni)',
                    tt_cores    ='len=d, elm_shape=C+(ri,ni,r(i+1))')

FRAME      = Struct(D='len=d, elm_shape=C+(nDi,Ni)',
                    U='len=d, elm_shape=C+(rLi,nUi,rR(i+1))',
                    L='len=d, elm_shape=C+(rLi,nDi,rL(i+1))',
                    R='len=d, elm_shape=C+(rRi,nDi,rR(i+1))')

VARIATIONS = Struct(V='len=d, elm_shape=K+C+(nUi,Ni)',
                    H='len=d, elm_shape=K+C+(rLi,nDi,rR(i+1))')

INPUT_JETS = 'len=d, elm_shape=F_in_i+W+(Ni,)'
INDEX      = 'int, len=d, elm_shape=W'

Z          = {'probe':   'len=d, elm_shape=F+W+[K]+C+(Ni,)',     # "of the type of z"
              'apply':   'shape=F+W+[K]+C',
              'entries': 'shape=W+[K]+C'}
DATA       = {'probe':   'len=d, elm_shape=F+W+~C+(Ni,)', ...}   # y: z's shape, each C axis C's size or 1

T3_WEIGHTS = Struct(tucker='len=d, elm_shape=C+(ni,)', tt='len=d+1, elm_shape=C+(ri,)')
UT3_CORES  = Struct(tucker_supercore='shape=(d,)+C+(n,N)', tt_supercore='shape=(d,)+C+(r,n,r)')
UT3_MASKS  = Struct(tucker='HOST bool, shape=(d,)+C+(n,)', tt='HOST bool, shape=(d+1,)+C+(r,)')
```

`FRAME` and `VARIATIONS` share `rL`, `rR`, `nD`, `nU`, `N`, `C` and `d`, so passing both to one match states "the
variations fill this frame's holes, and the frame's stack is the trailing part of theirs" with no further code:
that is `check_fv_pair` (26 lines).

A contract that depends on a static argument is a dictionary indexed by it, `Z[kind]`. The engine's `_SHAPES` table
already holds the same information in its own form; the two should be one table, generated in one direction or the
other, when the engine is next opened (not before).

This is also the answer to the two-tier ruling's requirement that "a checker exists for each thing the frontend
checks": the checker for a T3 is `match_shapes('...', x=(x, T3))`, and it is the same object the frontend's
`validate` calls.

---

## 6. Worked examples

All run in `prototype/` (`demo_*.py`, `examples_before_after.py`, with saved outputs).

### 6.1 A frontend `validate`

`TuckerTensorTrain.validate`, 43 lines of checks, becomes:

```python
def validate(self):
    s = match_shapes('TuckerTensorTrain', x=(self.data, T3))
    if s.d < 1:
        raise ValueError('TuckerTensorTrain: no mode (d = 0)')
```

On the same seven inputs (`demo_validate_and_jit.py`): the same six refusals and the same acceptance. Two of the
messages, today and with the contract:

```
Inconsistent TuckerTensorTrain. | (1, 2, 2, 1) = left_tt_ranks != right_tt_ranks = (1, 2, 1, 1)
TuckerTensorTrain: x.tt_cores[2], of shape (2, 2, 1), has axis 0 = 2, but r[2] = 1 (from x.tt_cores[1], shape (2, 3, 1))

Inconsistent TuckerTensorTrain. | ((), (), ()) = tt_stack_shapes | ((1,), (), ()) = tucker_stack_shapes
TuckerTensorTrain: x.tucker_cores[1] has shape (3, 5), 2 axes: the wrong number for its contract, where C has 1 ...
```

`T3Frame.validate` (69 lines) is `match_shapes('T3Frame', frame=(self.data, FRAME))` plus the same `d >= 1` line.

### 6.2 An unchecked backend function

```python
def t3_inner_product(x, y):
    match_shapes('t3_inner_product', x=(x, T3), y=(y, T3.renamed(n='ny', r='ry')))
    ...
```

`y` has the same mode sizes, stack and `d` as `x`, and ranks of its own, so its rank families are renamed.
(`renamed` is specified, not built: the run wrote the second `Struct` out.)

| input | today | with the contract |
|---|---|---|
| `d = 3` against `d = 2` | returns a number (`zip` truncation) | `y.tucker_cores has len = 2, but d = 3 (from x.tucker_cores)` |
| mode sizes `(4,5,6)` against `(4,5,7)` | numpy: `operands could not be broadcast together with remapped shapes ...` | `y.tucker_cores[2], of shape (2, 7), has axis 1 = 7, but N[2] = 6 (from x.tucker_cores[2], shape (2, 6))` |
| `y`'s core tuples swapped | `IndexError: tuple index out of range` | `y.tt_cores[0] has shape (3, 4): too few axes` |

### 6.3 A validation-dominated function

`pack_vectors`, the body in full (24 checking lines today, 7 here; identical arrays out):

```python
def pack_vectors(vectors, N=None, len_P=0):
    len_P = _read_int(len_P, 'pack_vectors: len_P')
    s = match_shapes('pack_vectors', vectors=(vectors, 'len=d, elm_shape=F_in_i+lead+(Ni,)'),
                     given={'len_F_in': len_P})
    if s.d == 0:
        raise ValueError('pack_vectors: vectors has no mode (an empty %s)' % type(vectors).__name__)
    N = max(s.N_i) if N is None else _read_int(N, 'pack_vectors: N')
    if N < max(s.N_i):
        raise ValueError('pack_vectors: N = %d is below the largest width, %d' % (N, max(s.N_i)))
    F_in = tuple(max(f[j] for f in s.F_in_i) for j in range(len_P))
    xnp, _, _ = get_backend(False, tree_contains_jax(vectors))
    return xnp.stack([xnp.pad(xnp.asarray(v), tuple((0, a - b) for a, b in zip(F_in, f))
                              + ((0, 0),) * s.len('lead') + ((0, N - n),))
                      for v, f, n in zip(vectors, s.F_in_i, s.N_i)])
```

The contract says what the comment says today in words ("lead agrees across the modes"): `lead` is one variable.
The solution supplies `d`, the widths, the per-mode jet sizes and the number of `lead` axes, each of which the
current body reads off by hand after checking it.

### 6.4 A checker with a broadcast rule

`check_probe_data` with `_check_data`, `_require_input_jets` and `_check_against_z` (about 60 lines):

```python
def check_probe_data(y, sample, order, stack_shape=()):
    match_shapes('check_probe_data',
                 sample=(sample, INPUT_JETS),
                 y=(y, 'len=d, elm_shape=F+W+~C+(Ni,)'),
                 given={'len_F_in': len(order), 'F': tuple(n + 1 for n in order), 'C': tuple(stack_shape)})
```

Every rule in its docstring is in those two strings: `F` exact and on the full box, `W` and the widths read off the
sample, each `C` axis `C`'s size or 1, one pattern of size-1 axes across the modes, the rank exact. Seven inputs,
the same seven verdicts (`examples_before_after.out.txt`).

### 6.5 A contract that depends on the kind, and an optional argument

```python
match_shapes('data_metric', r=(r, Z[kind]), full_weight=(w, WEIGHT[kind]), given=...)   # WEIGHT[kind] ends '| None'
```

### 6.6 Uniform masks

```python
match_shapes('ut3_apply', cores=(cores, UT3_CORES), masks=(masks, UT3_MASKS), ww=(ww, 'shape=(d,)+F_in+W+(N,)'))
```

`HOST bool` makes a jax or float mask a refusal in eager mode too. Today that contract is enforced only under a
trace, and a float or jax mask works eagerly on clean padding, so this is a behaviour change to decide, not a free
improvement: the tag can be left off a contract.

### 6.7 A function that accepts broadcast stacks

`tv_to_dense` takes variations whose stack is `K+C`, or unstacked variations against a stacked frame, or a size-1
stack: whatever its `'...'` einsums broadcast. The strict `VARIATIONS` contract, right for `tv_probe`, would refuse
inputs it accepts today. Its contract is the loose one:

```python
match_shapes('tv_to_dense', frame=(frame, FRAME),
             variations=(variations, Struct(V='len=d, elm_shape=*C+(nUi,Ni)', H='len=d, elm_shape=*C+(rLi,nDi,rR(i+1))')))
```

which passes stacks `(4, 3)`, `()` and `(1,)` against `C = (3,)` and refuses `(2,)`.

### 6.8 Under `jit` and `vmap`

Shapes are static under a trace, so the match runs once per compilation and costs nothing per call; a bad bond
raises at trace time with the same message. Inside `jax.vmap` the mapped axis is hidden and `C` is simply a group
of one fewer axes: the same contract holds, which is the point of groups being zero or more axes.

---

## 7. What is checked where

| | run time, by the matcher | static, by the lint | not at all |
|---|---|---|---|
| containers, lengths, numbers of axes, sizes, bond chains, one `C`/`W`/`K`, broadcast permissions, dtype kind, `HOST` | yes | | |
| jet sizes against `order`; a group's number of axes | yes, given `order` / `len_G` | | |
| the comment is well formed; the call agrees with the comment | | yes | |
| a return has the shape its comment says | in contract mode (tests) | | |
| algebraic type consistent with the shape (`P` with `F`, `V_i` with `Ni`) | | yes (prototyped: 0 violations in 236 today) | |
| a function and its `_transpose` declare dual types | | possible (future) | |
| an operand's name suffix agrees with its `contract` term | | possible (future) | |
| vector vs covector on an array; metric applied; Taylor vs derivative; turned | | | declared only |
| which of two equal-size groups is which | | | nominal residue |
| orthogonality, gauge, same frame, index range, zero padding | the existing safe-mode checkers | | out of scope |

On the nominal kinds, three things are honest to say. First, the library identifies `Y` with `Y*` through the unit
metric on purpose and often (`tv_probe_transpose` holds `c` in the `Jp` slot; doctests pass `t3_probe(x, ww)` in as
`c`), so a strict duality checker would flag correct code. Second, the cheapest real protection against swapping
two same-typed arguments is keyword-only parameters, which is an API decision and not a validator feature. Third, a
machine-readable declaration is still worth having for them: it is what makes the static lints possible, and
`TYPE_CATALOG.md` §9 already ran one such check by script over 424 contractions.

---

## 8. One language in two places: the lint and contract mode

With an explicit call in the body, the contract is written twice: in the comment (for the reader, and for the
rendered reference) and in the call (for the machine). `signature_style.md` is right that a second unverified copy
is a liability. So the copies are verified:

1. **Every signature comment parses.** A test walks the source (the extractor exists:
   `tools/extract_signature_comments.py`) and parses each trailing comment as section 3.3. A comment is either a
   contract or prose; a comment that contains a shape expression but does not parse fails the test. This alone
   turns the comment language from a convention into a checked one, for all 1,562 shape comments, with no run-time
   change at all.
2. **A call agrees with its comments.** For a function that calls `match_shapes`, the test compares each argument's
   contract in the call with the contract in that parameter's comment (after resolving named contracts). Different
   text, same meaning, passes; different meaning fails.
3. **Contract mode.** A test-time wrapper (`contract_mode`) replaces each public function of the chosen modules by
   one that matches the arguments *and the returns* against the function's own comments, then runs the ordinary
   suite. This verifies the comments of functions that have no `match_shapes` call, and it is the only one of the
   three that checks return comments. It is the comment-reading decorator of section 9, applied from outside, in
   tests only, so production code carries no source parsing. It would run as a separate CI leg or a release gate,
   since it slows the suite.

Item 1 is the cheapest valuable thing in this whole plan.

---

## 9. Alternatives considered

**A decorator that reads annotations** (`x: Annotated[Sequence[NDArray], 'len=d, ...']`, the `jaxtyping` model).
One copy, in the place Python provides for metadata, introspectable without source. By `signature_style.md`'s own
principle ("whatever Python can express, put in the annotation") this is where a contract belongs once it is
formal. I do not recommend it, for four reasons. The three-column signature table, which is the best thing about
the current style, does not survive 60-character annotations. Every signature in the library would change during a
refactor that has reviewed each one. A decorator cannot easily take what is *given* (`F` from `order`, `C` from a
`stack_shape` argument, a contract chosen by `kind`) or hand the solution to the body, and those are half the
value. And the reference would render each contract twice. It remains the right fallback if the comment-and-call
duplication proves irritating in practice: the matcher is the same.

**A decorator, or a no-argument call, that reads the function's own comments at run time.** One copy and no
signature change. But it needs source at run time (not there in a zipped or frozen install), makes a typo in a
comment an import error for users, and is the kind of cleverness a general-purpose library should not ask its
readers to trust. Contract mode gets the benefit in tests without the cost in production.

**`jaxtyping` + `beartype`.** Mature, and the group and broadcast ideas are theirs too (`*batch`, `#dim`). They do
not express a sequence whose i-th element's shape depends on `i` (`Ni`, `r(i+1)`), which is the core of this
library's contracts; they would be its first dependency beyond numpy, on a 3.9 floor with jax optional; and their
messages cannot say where a conflicting size came from in the library's own terms.

**Static shape typing** (variadic generics, `TypeVarTuple`). Python 3.11 and up, and far short of per-mode families.
Not viable on the supported floor.

**Tagged array wrappers for the nominal kinds.** The library already uses wrappers where a nominal fact bit
(`PackedVectors`, `HeldVariables`, `T3Tangent`). More of them cut against the backend rule that a raw-`.data` user
can do everything. Case by case, not a framework.

---

## 10. Where the calls go, and the two-tier ruling

The machinery belongs in the backend by the razor: it is nontrivial, easy to get wrong, and a raw-tuple user needs
it. The question is which functions call it.

**Frontend: yes.** The thirteen `validate()` methods become contract calls, plus the residual value lines. This
changes their messages (46 raises in the old `Inconsistent X.` style) and whatever tests pin those words.

**Backend: three options.**

- **A. As ruled.** No backend function gains a check. The backend gains the tools: the matcher and the named
  contracts. A backend user who wants a check writes one line. This satisfies the 2026-11-16 ruling exactly, and
  better than today, since for most objects no backend checker exists.
- **B. Structural contracts at the public entries of the algebra backend.** The roughly 70 unchecked public
  functions in `t3_linalg`, `t3_operations`, `tv_operations`, `fv_conversions`, `t3_conversions` and the uniform
  operations each get one `match_shapes` line. Private helpers get none. Numerical preconditions stay unchecked in
  the backend, as ruled. The sampling engine is not touched.
- **C. Everywhere**, the engine and the helpers included.

I recommend **B**, and I think it is consistent with the reason behind the ruling rather than against it. The
ruling's example is numerical ("the backend functions that require orthogonal frames will happily compute a wrong
answer"), and the house rule in `CLAUDE.md` already draws the line there: structural problems always error,
numerical preconditions are the caller's business outside safe mode. What made structural checks unreasonable to
require of every backend function was their price: forty lines each, written and reviewed by hand. At one line and
a few microseconds the price is gone, and what is left on the other side of the scale is four silently wrong
answers out of 54 ordinary mistakes, and twenty errors that name a numpy einsum label instead of an argument. B
would amend the ruling to: *the backend makes no numerical checking guarantees; a public backend function checks
the structural contract its signature states*.

Against **C**: the engine's refusals are a reviewed table pinned by hundreds of tests, O-18 stands, and inside
`jet_contract` a check is multiplied 57 times per gradient. The engine could later express `_check_stacks` as
contracts if you wanted its words regenerated, but that is a slice of its own and not a reason to adopt this plan.

**Not gated by safe mode.** Structural checks always run (the house rule). The backend may not import `safety`
(a pinned test). And the gate itself, `safety.checks_active`, measured about 27 µs per call, several times the
check it would skip.

**One reader per rule** is respected: a named contract is the one statement of a shape. The dense reference keeps
its own checks (KAD 99) and does not use the matcher.

---

## 11. Cost

Measured on the laptop, eager numpy, tiny arrays, while the K arc's runs shared the machine: read the ratios.

| | µs per call |
|---|---|
| `match_shapes`, a T3, shapes seen before | 3.8 |
| `match_shapes`, T3 + input jets (9 arrays), seen before | 4.8 to 6 |
| `match_shapes`, frame + variations + input jets (21 arrays), seen before | 8.5 |
| `match_shapes`, a T3, new sizes, the same numbers of axes | 65 |
| `match_shapes`, a T3, new numbers of axes (solves the lengths) | 94 |
| `TuckerTensorTrain(B, G)`, today's `validate` | 10.4 |
| `np.einsum`, 2 tiny operands | 3.3 to 3.8 |
| `contract`, the same | 11 to 12 |
| `t3_inner_product`, tiny | 680 |
| `t3_probe`, tiny | 1,300 to 1,500 |

So at a public entry the repeated-shape cost is under 1% of the cheapest function measured. The new-sizes path is
slower than a hand-written check (65 against 10 µs) and is what a rank-adaptive loop would pay each time the ranks
change; it is unoptimized Python and I would expect a factor of three from compiling each contract to a closure,
but I have not done it, so treat 65 µs as the number. Under `jit` everything is trace-time only.

Where a check should *not* go: inside `contract`/`jet_contract` or the per-site step functions, where it would be
multiplied by tens per query and by `d` per sweep.

---

## 12. Rollout

Around the refactor, in stages that each stand alone. Each library stage goes through the usual process (proposal,
critic, implementation, review, gates), with docstrings and refusal words reviewed before code.

| stage | what | touches | when |
|---|---|---|---|
| 0 | this plan, the prototype, your rulings on section 13 | `dev/validator/` only | now |
| 1 | the module: parser, matcher, `Struct`, `Bindings`, the named contracts; its tests. No call sites | one new backend module; `test_import_graph.py` pins | after K7 and the `typ.Any` audit |
| 2 | the comment grammar in `signature_style.md` and `reading_signatures.md`; the lint test (every comment parses); the comments normalized to it | comments only, across the library | with or just after P19, which rewrites those two pages anyway |
| 3 | the frontend's `validate()` methods on contracts | 13 methods; their pinned messages | after 2 |
| 4 | option B, if you rule for it: the algebra backend's public entries, a module per slice | about 70 functions, one line each; new tests | after 3 |
| 5 | contract mode as a CI leg; the type-against-shape lint | tests only | after 2, any time |
| later | the engine's own checks and `_SHAPES` on the same table; the transpose-pair and suffix lints | | only if wanted |

Stage 2 is the large one, and it is comments only. The lint run sizes it (`survey/F_comment_lint.md`, with
per-file counts): 1,065 comments rewritten by rule, across 49 files, 92 of them multi-line, and about 470 more by
hand; the heaviest files are `sampling_definitions.py` (170), `uniform_tucker_tensor_train.py` (65) and
`sampling_steps.py` (63). Comments are content here, and a scripted rewrite of signature comments has broken
aligned columns before, so each rule's edits want review, not just a green lint. Two things make it tractable.
The lint can be a ratchet: it starts with an allow-list of the files not yet converted and enforces the grammar
on everything else and on every new signature, so the conversion can go a module at a time, behind the slices
that are rewriting those signatures anyway. And the rules are independent, so the two cheapest and largest (the
`;` delimiter and the role colon, 883 rule applications between them) can go first, alone.

Stages 1, 2 and 5 change no behaviour and no message. Stage 3 changes frontend messages. Stage 4 turns silent or
opaque backend failures into refusals; a call that worked by accident (a size-1 stack that happened to broadcast,
a tangent's variations broadcast over the frame stack) would start raising unless its contract says `~` or `*`,
so each function's contract must be written from what the function actually accepts, and tested on what it accepts
today. The mistake replay found five such cases among seven permissive inputs (`survey/E_mistake_replay.md`):
variations broadcast over `C` in `tv_to_dense` and `tv_retract` (deliberate: contract `*C`), float and jax masks in
eager mode, a ragged point given to `ut3_apply`, and an entries index given as nested lists (the match belongs
after the index is normalized, which an explicit call allows).

---

## 13. Decisions for you

1. **The entry point.** An explicit call in the body with the lint keeping it in step with the comment
   (recommended), or contracts in annotations with a decorator, or comments read at run time. Section 9.
2. **Backend calls.** Option A (tools only, as ruled), B (structural contracts at the algebra backend's public
   entries; recommended), or C. Section 10. This one revises a ruling of yours, so it is the one to think about.
3. **The spellings.** (a) `;` ends a contract and starts the note; (b) kind alternatives as
   `probe: ... | apply: ... | entries: ...`; (c) `C` for the core stack everywhere; (d) tags before the shape;
   (e) keep the glued `Ni`; (f) `~G` for the size-1 permission, `*G` for numpy broadcasting against a group,
   and `broadcast` for a whole array; (g) a form for a static argument that is a variable's value (`# is C`),
   the least settled. Each is a recommendation; (a) and (b) interact, the rest are independent. One more that the
   lint run raised and I have not taken a side on: whether group names must be capitalised. The parsing rule is
   position, and `lead` is a group today; requiring capitals would be a readability rule on top.
4. **Names.** `match_shapes` (it returns the solution) or `check_shapes` (the library's word for a checker);
   `Struct`; the module (`backend/shape_contracts.py`? not `contracts.py`, one letter from `contractions.py`); the
   names of the named contracts (`T3`, `FRAME`, `VARIATIONS`, `INPUT_JETS`, `Z`).
5. **Messages.** Generated, in the one form of section 4.3, with per-argument notes for the fix. For functions
   whose refusals are already reviewed and pinned (packing, the engine): leave them as they are (recommended), or
   migrate them and re-pin.
6. **Contract mode** as a CI leg or a release gate, and whether return comments become something you want kept
   true by machine.
7. **The nominal kinds.** Adopt the type-against-shape lint (cheap; recommended). Keyword-only parameters for the
   transposes' same-typed arguments are the only real protection there and are an API change: flagged, not
   proposed.
8. **Timing.** Stage 1 after K7 and the audit, stage 2 with P19 (recommended), or all of it after Part 1.

---

## Appendix: what is in `dev/validator/`

| path | what |
|---|---|
| `PLAN.md` | this document |
| `prototype/shapespec.py` | the matcher prototype (contract level): parser, length solver, size binding, messages, cache |
| `prototype/GRAMMAR_DRAFT.md` | the grammar as given to the lint and replay runs |
| `prototype/demo_basic.py`, `demo_validate_and_jit.py`, `demo_extras.py`, `examples_before_after.py` (+ `.out.txt`) | the runs quoted in sections 6 and 11 |
| `prototype/contracts.py`, `replay_mistakes.py`, `replay_extras.py` (+ `.out.txt`) | the named contracts drafted from the real signatures, each with its file:line; the mistakes replayed |
| `prototype/lint_comments.py`, `lint_report.py` | the comment-level lint prototype (`python lint_comments.py --write`) |
| `survey/A_language_census.md`, `signature_corpus.jsonl`, `contract_strings.txt` | the language as written: every signature comment, classified |
| `survey/B_validation_census.md` | every `raise`, classified; the 54 mistakes and what happens today |
| `survey/C_type_information_taxonomy.md` | the 53 kinds of implicit type information |
| `survey/D_refactor_and_constraints.md` | the refactor's state, its rulings, the engineering constraints |
| `survey/E_mistake_replay.md` | the mistakes against contracts |
| `survey/F_comment_lint.md`, `.jsonl` | the comments against the grammar |
| `tools/`, `experiments/` | the survey scripts and their outputs |
