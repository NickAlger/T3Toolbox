# Shape patterns: one language, one matcher, one lint

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

Revision 2, 2026-12-03, by Claude. It carries the maintainer's rulings of the same day (`DECISIONS.md`, rounds 1
and 2); `PLAN_r1.md` is the first revision, kept for the reasoning behind points now decided and for the survey
findings in full. Written from a read-only investigation; nothing in `t3toolbox/`, `tests/` or `docs/` was touched.
Everything this plan refers to is in `dev/validator/` (index in the appendix).

**Words.** A *shape pattern* is a string such as `len=d, elm_shape=C+(ri,ni,r(i+1))`. The *matcher* is
`match_shapes`, which matches arguments against patterns and returns a *match*. ("Contract" is retired: too close
to "contraction". "Checker" and "validator" in older text mean the matcher.)

## 0. Summary

**The idea.** A shape comment is already a Python tuple expression with free variables: `C+(ri, ni, r(i+1))` says
there are a tuple `C` and integers `r[i]`, `n[i]`, `r[i+1]` with `array.shape == C + (r[i], n[i], r[i+1])`. Checking
the arguments of a call is solving for the variables, each of which has one value across the call. So the tool is a
matcher, and it returns what it solved, because the body needs those values anyway.

```python
def t3_inner_product(x, y):
    s = match_shapes('t3_inner_product', x=(x, T3), y=(y, T3.renamed(n='ny', r='ry')))
    ...                                                           # s.d, s.C, s.N_i are there to use
```

**Three layers.**

1. **The language**: the notation of the signature comments, made formal (section 3).
2. **The matcher**: one public function, about 500 lines, no dependencies, reading only containers, `.shape` and
   `.dtype`, so that under `jax.jit` it runs once at trace time (section 4).
3. **The lints**: every signature comment parses; a function's `match_shapes` call agrees with its comments; in
   signature-check mode the test suite verifies the comments, returns included, against the values that flow; and
   two static duality lints (section 8).

**Ruled** (`DECISIONS.md`):

- an explicit `match_shapes` call in the body, kept in step with the comment by the lint;
- **every public backend function calls it**, with exceptions case by case; the dense reference is one;
- signature comments keep their shapes spelled out; named patterns are used in code only;
- the matcher is public, its message prefix optional;
- exact matching, plus `~G` for a size of 1 on a named stack; numpy-style broadcasting is not in the language;
- the vocabulary: shape pattern, `match_shapes`, `TuplePattern`, `ShapeMatch`, `backend/shape_patterns.py`;
- duality is linted where the typing is declared;
- the work is its own arc between Part 1 and Part 2 of the graded-messages refactor.

**Open**: nothing (section 11). `FOR_THE_REFACTOR.md` lists what the rulings ask of the graded-messages refactor.

**What the prototype shows** (`prototype/`, all runs saved beside their scripts):

- `TuckerTensorTrain.validate` (43 lines of checks) is one pattern and one `d >= 1` line; `pack_vectors` goes from
  24 checking lines to 7; `check_probe_data` with its helpers (about 60) to 3. The same verdicts on the same inputs.
- Of 56 recorded mistakes on raw backend tuples, 50 are refused, each naming the argument: four of the five that
  return a silently wrong number today (all `zip` truncation on a length mismatch) and 21 of the 23 that fail with
  an opaque error. The six misses: two that no shape can see, three that need values, one relation left to a line
  of Python.
- Cost: 4 to 9 µs for a call whose shapes were seen before; about 65 µs for new sizes, unoptimized. For scale:
  today's `TuckerTensorTrain` construction with `validate` is 10 µs, `contract` on tiny arrays 11, a tiny
  `t3_inner_product` about 600, a tiny probe about 1,300.

---

## 1. Why a matcher

A hand-written check does three things every time: it decides which axes are which group, it binds each named size
on first sight, and it compares later sightings and composes a message. That is unification of a pattern against a
value, written out by hand per function. Stating the pattern and letting one engine match it gives three things.

- **Parse, don't validate.** By the time the matcher has checked `d`, `C`, `W`, `N_i` it has solved for them. The
  body stops re-deriving them (`lead = arrays[0].shape[len_P:-1]`, the reading of `K` off one operand, the
  building of `GroupLengths`).
- **No guessing.** As in `contract`, the number of axes of each group is solved exactly from the numbers of axes of
  the arrays, never from sizes. Where they do not determine a split, the caller says so (`len_W`), and whether a
  call site needs that is decided by its patterns, not by the shapes of the day.
- **One source of truth.** The pattern is written twice, in the comment for the reader and in the call for the
  machine, and a lint proves the two agree.

---

## 2. The evidence, in brief

Nine survey reports in `survey/` (A to I). The findings this revision rests on; `PLAN_r1.md` section 2 has more.

| | finding | report |
|---|---|---|
| kinds of implicit type information | 53. 35 decidable from containers, numbers of axes, shapes and dtypes; 10 need array values; 8 unobservable (vector against covector and the like) | C |
| the language as written | 4,915 signature comments, 2,151 with a pattern. The shape expressions are 91% regular; 16% of the comments parse whole against the grammar, 50% more after mechanical rewrites, 13% are length-only (a slot the grammar now has), 22% need a person | A, F |
| position, not case | a term outside parentheses is a group, a name inside is one axis; that holds everywhere, capitalization does not | A |
| validation today | 590 `raise` sites; checking is 19% of body lines; all 13 `validate()` methods are frontend; the sampling family is checked by the engine; the algebra backend is not | B |
| mistakes | 54 on raw tuples: 5 silently wrong, about 20 opaque, about 21 good messages | B, E |
| `'...'` einsums | 79 public functions use the machinery; for 76 the prefix is one named group or two | G |
| broadcasting | after Part 1 the sampling layer allows a size of 1 on stack axes of `y` (`C`) and of the full weight (`W`, `C`) and nothing else; numpy-style broadcasting survives in 11 rules of the older backend | G, H |
| kinds | K6 dissolves 7 of the 124 kind-dependent comments; 117 stay, 87 of them in the dense reference | H |
| duality | the engine's 268 graph rows arrow-check with 0 violations; 44 forward/transpose signature pairs check with 0; the convention is written in no shipped file | I |
| the refactor | Part 2 "adds to Part 1's interface and does not change it"; the rest of Part 1 rewrites much of what this arc annotates | D, H |

---

## 3. The language

One grammar for the signature comments and for the strings given to the matcher. `contract`'s subscripts are the
same language with one-letter names and the `+` and parentheses elided (`WCa` is `W+C+(a,)`); nothing changes there,
and the two spellings are kept apart so that every string has one reading.

### 3.1 A pattern

```
pattern   :=  [tags ','] body [',' tags] ['|' 'None']
body      :=  'len=' length ',' 'elm_shape=' shape      a tuple or a list of arrays
           |  ['shape='] shape                           one array
           |  'len=' length                              a sequence of anything else (ranks, labels): its length
length    :=  NAME | INT | NAME ('+'|'-') INT            len=d, len=d+1, len=3
shape     :=  term ('+' term)*
term      :=  GROUP | '~' GROUP | '[' GROUP ']' | '(' [axis (',' axis)* [',']] ')'
axis      :=  NAME | INT | '_' | NAME ('+'|'-') INT | NAME 'i' | NAME '(i+1)'
tags      :=  any of  HOST  bool  int  float  static
```

Read it as Python.

- **A term outside parentheses is a group**: a tuple of zero or more axes (`C`, `W`, `K`, `F`). A group whose name
  ends in `_i` is per-mode (`F_in_i`): one tuple per element, all of one length.
- **A name inside parentheses is one axis.** In an `elm_shape`, a trailing `i` or a following `(i+1)` makes it a
  per-mode family indexed by the element's position: `Ni` at element 2 is `N[2]`, `r(i+1)` there is `r[3]`. So
  `ri` and `r(i+1)` in one pattern state the bond chain, and `Ni` in two arguments states that their mode sizes
  agree. Outside an `elm_shape`, `N` is a plain integer, distinct from the family.
- `len=d` and an axis `(d,)` are one variable: a ragged sequence has the length, a packed array the axis.
- **Every variable has one value across the call, exactly.** `np.einsum` and `contract` broadcast a size-1 axis on
  any label, so an unchecked equality can silently broadcast; a pattern refuses it unless it says `~`.

| mark | meaning |
|---|---|
| `~G` | this occurrence of `G` has `G`'s number of axes, each of `G`'s size or 1, with one pattern of size-1 axes across the argument |
| `[G]` | the group `G`, absent (zero axes) for some variables or settings; matched as `G` |
| `_` | an axis of any size |
| `HOST`, `bool`, `int`, `float` | a host numpy array; a dtype kind |
| `\| None` | the argument may be `None` |

There is no anonymous `...`. Every prefix in the library is one named group or two (section 2), a helper "over
any leading axes" has one free group and gives it a name, and a named group makes a better message.

### 3.2 Broadcasting

Two levels, by ruling.

- **A size of 1 on a named stack: `~G`.** The packing ruling of 2026-11-24/25 allows a size of 1 "exactly on stack
  axes ... never on structural axes", and after Part 1 exactly two rules use it: the data `y` on its `C` axes
  (`F+W+~C+(Ni,)`) and the full weight on `W` and `C`. The mark is per argument and per group, which is what the
  ruling says, and it replaces a hand-written reader with a `size_one=('C',)` parameter.
- **Numpy-style broadcasting (axes absent): not in the language.** About sixteen functions of the older backend
  accept it (weights of stack `()` over a stacked train; `scale`, `rcond`, `eps` as a number or per stack; masks;
  heterogeneous core stacks in `t3_to_dense` and `t3_broadcast_to_common_stack`; Kronecker weights). Each is an
  exception, handled case by case: the broadcasting argument is matched under a group of its own, and one line of
  Python on the match states the rule.

```python
s = match_shapes('t3_absorb_weights', x=(x, T3), weights=(weights, T3_WEIGHTS.renamed(C='Cw')))
if s.Cw not in ((), s.C):
    raise ValueError('t3_absorb_weights: the weights have the stack %s; it is the tensor\'s, %s, or ()' % (s.Cw, s.C))
```

### 3.3 What the shapes cannot say is given

How many leading axes of `ww[i]` are jet axes is not in its shape (`check_vectors` documents the trap). Such facts
are given, never inferred:

```python
given={'len_F_in': len(order), 'F': tuple(n + 1 for n in order), 'C': stack_shape}
```

A given group value fixes that group's number of axes too. In a comment, a static argument that carries a
variable's value says so as a definition:

```python
order:        typ.Tuple[int, ...],        # F = order+1; the jet shape
stack_shape:  typ.Tuple[int, ...] = (),   # C = stack_shape; the model's stack of base points
shape:        typ.Sequence[int],          # Ni = shape[i], len=d; the mode sizes
```

(Today `F=tuple(n+1 for n in order)` is restated in 61 comments and a mode-size tuple is spelled out in 52.)

### 3.4 An undetermined split: variations alone

A variations object has the stack `K+C`, and alone it cannot say where `K` ends. Its pattern is `K+C+(nUi,Ni)`
always, and the matcher does what `contract` does with groups that travel together:

- alone, the block `K+C` is compared exactly across all the cores, `s['K+C']` returns it, and asking for `s.K`
  raises, naming `len_K` and `len_C`;
- beside a frame (whose cores are `C+...`) the same pattern determines the split, and `s.K` and `s.C` are there.

So `stack_shape` in a comment becomes `C` for a T3 or a frame and `K+C` for variations, with no special construct
(`prototype/demo_variations_stack.py`).

### 3.5 A comment

```
comment   :=  [role ':'] [type ','] alts [';' note]      a comment with a pattern
           |  NAME '=' expr [';' note]                    a static argument that carries a variable's value (3.3)
           |  note                                        prose, a constraint, an enumeration
alts      :=  alt ('|' alt)*
alt       :=  [label ':'] pattern | parts | 'None'
label     :=  'probe' | 'apply' | 'entries' | 'ragged' | 'packed'
parts     :=  '(' NAME (',' NAME)* ')' ',' ['lens' length (',' length)* ','] 'elm_shapes' shape (',' shape)*
type      :=  an algebraic type: P, P*, P_in_i, V_i, V_i*, X, X*, Y, Y*, E, E*, ℝ, index^d, joined by ⊗
```

```python
ww:  typ.Sequence[NDArray],   # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
x:   typ.Tuple,               # the point: X, (tucker_cores, tt_cores), elm_shapes C+(nDi,Ni), C+(ri,nDi,r(i+1))
r:   RaggedOrPacked,          # Y*, probe: len=d, elm_shape=F+W+[K]+C+(Ni,) | apply: F+W+[K]+C | entries: W+[K]+C
w:   typ.Optional[NDArray],   # shape=(d,)+F | None; None is ones
```

- **`;` ends the pattern**; what follows is a note for the reader.
- **Shapes are spelled out**, tuples of parts included (`parts` formalizes what 45 comments already write; a frame
  becomes two comment lines). A named pattern never appears in a comment. The lint checks that the spelled-out
  comment and the named pattern in the call are the same pattern, and a small tool prints a named pattern as
  comment text, so an author pastes it instead of retyping it.
- **A kind-dependent shape** is written with labels and bars. After K6 that is about 30 comments outside the dense
  reference, in the engine and on the batch, which stay kind-generic by design.
- The role, the algebraic type and the note are carried, not matched at run time. The type is checked against the
  shape by the lint (section 8).

### 3.6 Changes to what is written today

Counts from the lint prototype (`survey/F_comment_lint.md`; a comment is counted under every rule it needs):

| rule | comments |
|---|---|
| `;` between the pattern and the prose | 493 |
| a colon after the role, in place of a period or a comma | 390 |
| `C` (or `K+C`) for `stack_shape` and `stack` | 319 |
| `shape=` without spaces | 128 |
| kind alternatives with labels and bars | 107 |
| the tuple-of-parts form, shapes spelled out | 96 |
| `\| None` | 72 |
| `elm_shape=` written after `len=`; `_` for an unnamed axis; a dtype as a tag | 49, 48, 30 |
| no uppercase `K` as an axis size (`Ka`, `Kb`) | 12 |
| tags before the shape as the documented order (81 comments already do; 13 do not) | 13 |

1,065 comments are rewritten by rule, in 49 files, 92 of them multi-line; about 470 more need a person (prose
where a shape belongs, a size given by a call such as `min(F_in_i, F)`, one comment describing two arguments).
Some of those are limits of any notation and become notes. The glued per-mode index (`Ni`, 537 comments) stays.

---

## 4. The matcher

### 4.1 Prototypes

```python
def match_shapes(
        message_prefix:  typ.Optional[str] = None,         # what a refusal starts with: the caller's name;
        /,                                                 #   None: 'match_shapes'
        *,
        given:   typ.Optional[typ.Mapping[str, typ.Union[int, typ.Tuple]]] = None,
                                                           # known values: d=3, C=(2,), N_i=(4,5,6); and len_G=k
        notes:   typ.Optional[typ.Mapping[str, str]] = None,      # per argument: the fix, appended to its refusals
        **args:  typ.Tuple[typ.Any, typ.Union[str, 'TuplePattern']],     # name=(value, pattern)
) -> 'ShapeMatch':                                         # the solution; a wrong argument raises
    """Match the arguments against their patterns: one value for every variable, or a refusal that names the
    arguments, their shapes, the variable, and where each value of it came from.

    A wrong container is a TypeError; a wrong count, number of axes, size or dtype a ValueError. Only containers,
    `.shape` and `.dtype` are read: it runs at trace time under jax.jit, and on a jax.ShapeDtypeStruct."""


@dc.dataclass(frozen=True)
class TuplePattern:
    """The pattern of a fixed tuple of named parts: the library's record types.

    T3 = TuplePattern.of(tucker_cores='len=d, elm_shape=C+(ni,Ni)', tt_cores='len=d, elm_shape=C+(ri,ni,r(i+1))')"""
    parts:  typ.Tuple[typ.Tuple[str, typ.Union[str, 'TuplePattern']], ...]      # (name, pattern), in order

    @classmethod
    def of(cls, **parts: typ.Union[str, 'TuplePattern']) -> 'TuplePattern': ...
    def renamed(self, **symbols: str) -> 'TuplePattern': ...     # T3.renamed(n='ny', r='ry'): a second T3's ranks
    def as_comment(self) -> str: ...                             # the text a signature comment spells out


@dc.dataclass(frozen=True)
class ShapeMatch:
    """The solution of a match. Immutable; one object is shared by every call on the same shapes."""
    values:   typ.Tuple[typ.Tuple[str, typ.Any], ...]      # (variable, value): an int, a tuple, a tuple per mode
    lengths:  typ.Tuple[typ.Tuple[str, int], ...]          # (group, its number of axes)

    def __getattr__(self, name: str) -> typ.Any: ...               # s.d, s.C, s.N_i, s.r_i, s.F_in_i
    def __getitem__(self, name: str) -> typ.Any: ...               # s['K+C']: a block whose split is not read
    def len(self, group: str) -> int: ...                          # s.len('W')
    def lens(self, *groups: str) -> typ.Dict[str, int]: ...        # contract(..., **s.lens('W'))  ->  len_W=
    def group_lengths(self) -> 'contractions.GroupLengths': ...    # P, W, K, C for jet_contract


def parse_pattern(
        text:  str,                                        # one pattern, section 3.1
) -> 'ShapePattern':                                       # a frozen dataclass; parsed once per distinct text


def shapes_match(
        *, given=None, **args,
) -> bool:                                                 # the non-raising twin, in the checker grammar
```

The names `given` and `notes` are therefore reserved: no argument may be called either. No library function has
such a parameter today.

**Immutability.** `ShapePattern`, `TuplePattern` and `ShapeMatch` are frozen dataclasses whose fields are tuples.
The only mutable state is two bounded memo caches, of the kind `contract` keeps (`_expanded_subscripts`): one of
solved group lengths, one of whole matches. They are keyed by the pattern *texts* and the shapes, so no dataclass is
hashed on the hot path.

**Public.** `match_shapes`, `TuplePattern` and the named patterns are exported for users' own code and for tests,
where a one-line match is an assertion on an output's shape:

```python
s = t3.match_shapes(x=(x.data, T3), ww=(ww, 'len=d, elm_shape=W+(Ni,)'))
```

### 4.2 How it solves

1. **Numbers of axes.** Each array gives one equation: the group lengths of its pattern sum to its number of axes
   minus its named axes. The system is solved exactly, by the method of `contractions._solve_group_lengths`, which
   the module shares with `contract` rather than copies. Groups that always travel together and are not split by
   anything are compared as one block (3.4).
2. **Sizes.** The arrays are walked in the order the arguments were given; the first sighting of a variable binds
   it and records where; later sightings are compared. `~G` occurrences are compared with `G` at the end.

### 4.3 Messages

The rule is the maintainer's: a message helps the user who meets it understand precisely what went wrong, and
names the fix where the fix is clear. A refusal already reviewed is replaced only by a better one, judged function
by function. Three devices, all in the prototype (`demo_messages.py`):

**A disagreement shows both sides and presumes neither.**

```
t3_probe: ww[2] and x.tucker_cores[2] disagree on N[2].
    ww[2]              has shape (7, 9)  so N[2] = 9   [len=d, elm_shape=F_in_i+W+(Ni,)]
    x.tucker_cores[2]  has shape (2, 6)  so N[2] = 6   [len=d, elm_shape=C+(ni,Ni)]
```

**After a refusal the matcher looks for the fix it can find**: it retries with the parts of a tuple, and with pairs
of arguments, in other orders, and says so if one fits.

```
t3_probe: x.tt_cores[0] has shape (2, 4): too few axes  [len=d, elm_shape=C+(ri,ni,r(i+1))]
    the call fits if the parts of x are read in the order (tt_cores, tucker_cores): it is (tucker_cores, tt_cores).
    Were they given out of order?
```

**The caller supplies the fix only it knows**, as a note on an argument
(`notes={'vectors': 'for one packed array use packing.unpack_vectors'}`).

A test of a refusal pins the first line, which names the function and the arguments.

### 4.4 What the prototype is not

`prototype/shapespec.py` is the first revision's prototype with the ruled names as aliases. Not built: frozen
dataclasses and text-keyed caches, `renamed`, `as_comment`, `lens`, `group_lengths`, `shapes_match`, `notes`, the
`parts` and `NAME = expr` comment forms. Still in it and now out of the language: the anonymous `...`, `*G`, and the
`broadcast` tag. Its new-sizes path is unoptimized. It has no sequence of tuple patterns (a list of T3s is a loop
of matches). Value relations (`d >= 1`, `N >= max(Ni)`, the seam of `t3_concatenate`) are deliberately plain
Python on the match.

---

## 5. Named patterns

The shape of a T3 is restated today in `TuckerTensorTrain.validate`, in the engine's `_check_stacks`, and in
hundreds of comments. In code it is stated once, in the backend, where both tiers use it; in comments it stays
spelled out, and the lint ties the two.

```python
T3         = TuplePattern.of(tucker_cores='len=d, elm_shape=C+(ni,Ni)',
                             tt_cores    ='len=d, elm_shape=C+(ri,ni,r(i+1))')

FRAME      = TuplePattern.of(D='len=d, elm_shape=C+(nDi,Ni)',
                             U='len=d, elm_shape=C+(rLi,nUi,rR(i+1))',
                             L='len=d, elm_shape=C+(rLi,nDi,rL(i+1))',
                             R='len=d, elm_shape=C+(rRi,nDi,rR(i+1))')

VARIATIONS = TuplePattern.of(V='len=d, elm_shape=K+C+(nUi,Ni)',
                             H='len=d, elm_shape=K+C+(rLi,nDi,rR(i+1))')

INPUT_JETS = 'len=d, elm_shape=F_in_i+W+(Ni,)'
INDEX      = 'int, len=d, elm_shape=W'

Z          = {'probe':   'len=d, elm_shape=F+W+[K]+C+(Ni,)',     # "of the type of z"
              'apply':   'shape=F+W+[K]+C',
              'entries': 'shape=W+[K]+C'}

T3_WEIGHTS = TuplePattern.of(tucker='len=d, elm_shape=C+(ni,)', tt='len=d+1, elm_shape=C+(ri,)')
UT3_CORES  = TuplePattern.of(tucker_supercore='shape=(d,)+C+(n,N)', tt_supercore='shape=(d,)+C+(r,n,r)')
UT3_MASKS  = TuplePattern.of(tucker='HOST bool, shape=(d,)+C+(n,)', tt='HOST bool, shape=(d+1,)+C+(r,)')
```

`FRAME` and `VARIATIONS` share `rL`, `rR`, `nD`, `nU`, `N`, `C` and `d`, so giving both to one match states that
the variations fill this frame's holes and that the frame's stack is the trailing part of theirs: that is
`check_fv_pair` (26 lines). A pattern that depends on a static argument is a dictionary indexed by it, `Z[kind]`.
A first draft of the named patterns, each with the file and line it was read from, is `prototype/contracts.py`.

---

## 6. Worked examples

All run in `prototype/` (`examples_before_after.py`, `demo_*.py`, each with its saved output). `PLAN_r1.md`
section 6 shows them at length; the short forms:

```python
def validate(self):                                             # TuckerTensorTrain: 43 lines of checks today
    s = match_shapes('TuckerTensorTrain', x=(self.data, T3))
    if s.d < 1:
        raise ValueError('TuckerTensorTrain: no mode (d = 0)')

def t3_inner_product(x, y):                                     # no check today; d=3 against d=2 returns a number
    match_shapes('t3_inner_product', x=(x, T3), y=(y, T3.renamed(n='ny', r='ry')))
    ...

def check_probe_data(y, sample, order, stack_shape=()):         # about 60 lines with its helpers today
    match_shapes('check_probe_data', sample=(sample, INPUT_JETS), y=(y, 'len=d, elm_shape=F+W+~C+(Ni,)'),
                 given={'len_F_in': len(order), 'F': tuple(n + 1 for n in order), 'C': tuple(stack_shape)})

def pack_vectors(vectors, N=None, len_P=0):                     # 24 checking lines today; the body in full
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

Under `jit` the match runs once per compilation; inside `vmap` the mapped axis is hidden and `C` is a group of one
fewer axes, so the same pattern holds (`demo_validate_and_jit.py`).

---

## 7. Where the calls go

**Ruled: every public backend function calls the matcher**, revising the 2026-11-16 ruling ("no checking guarantees
about backend functions") for structural checks. 440 functions are in a backend `__all__`, at least 337 with array
or tuple arguments. What follows from it:

- **The frontend's 13 `validate()` methods** become matches plus their value lines, on the same named patterns the
  backend uses. A frontend method that today checks what its backend function will now check stops doing so ("no
  check twice, none missing").
- **The engine's entry** `sampling_variables` is public: its structural checks (`_check_stacks`, `_read_K`, the
  shapes of `y` and the weights) become matches where the matcher's refusal is at least as helpful, and its
  `GroupLengths` come from the match. Its private steps and `jet_contract` are not touched: a check there would be
  multiplied 57 times per gradient.
- **Private helpers** get no call.
- **Not gated by safe mode.** Structural checks always run; the backend may not import `safety`; and
  `safety.checks_active` costs about 27 µs, several times the match it would skip.
- **Numerical preconditions** (orthogonality, gauge, same frame) are unchanged: the frontend's safe mode, and no
  guarantee in the backend.
- **Each function's pattern is written from what the function accepts today**, and tested on it. Among seven
  permissive inputs the replay found five that a strict pattern would start refusing: variations broadcast over the
  frame stack in `tv_to_dense` and `tv_retract`, float and jax masks in eager mode, a ragged point given to
  `ut3_apply`, an entries index given as nested lists (the match belongs after the index is normalized).

**Exceptions so far.**

| function | why | instead |
|---|---|---|
| the dense reference `sampling_definitions.py` (37 public functions) | ruled; it may not share a checker with the engine (KAD 99) | no `match_shapes` in its bodies; the comment lint and signature-check mode still verify its comments from outside (section 8). Ruled 2026-12-03: it stays public, in a **reference tier** of its own with its own stated rules, where other reference code may be added later |
| the sixteen or so that accept numpy-style broadcasting | not in the language (3.2) | an exact match plus one line on the broadcasting argument |

---

## 8. The lints

**1. Every signature comment parses** (section 3.5). A comment is a pattern or prose; one that contains a shape
expression and does not parse fails. Run as a ratchet: an allow-list of the files not yet converted, the grammar
enforced on everything else and on every new signature. This alone makes all the shape comments a checked language,
with no run-time change.

**2. A call agrees with its comments.** For a function that calls `match_shapes`, each argument's pattern in the
call (named patterns resolved) is compared with the pattern spelled out in that parameter's comment, and each
`given` with the `NAME = expr` comments.

**3. Signature-check mode.** A test-time wrapper replaces each public function of the chosen modules by one that
matches the arguments *and the returns* against the function's own comments, and the ordinary suite runs under it.
It is the only check on return comments, and it covers functions that have no `match_shapes` call, the dense
reference among them. Ruled: CI if reasonably fast, a release gate otherwise, and return comments are kept true by
machine. Its cost is not known until it is built; the arc measures it first.

**4. Duality, statically** (`survey/I_duality_lint.md`; prototype in `prototype/duality/`). No array can show a
vector from a covector, so this is a lint on declarations, where they exist:

- **The engine's contractions.** Each row of the engine's rule graph is bound to its step's `jet_contract` strings,
  each operand typed from its name (the naming grammar) and a ten-row table of core legs; each summed leg must join
  an out end and an in end of one edge in one basis, and each result must have its name's type. On the tree: 268
  rows, 519 terms, 0 violations; 11 of 12 seeded mistakes caught. It needs an arrow table of about 12 lines beside
  `_SHAPES` and no comment edits.
- **Signatures.** A function and its transpose declare dual types; the four data metrics map `Y*` to `Y`. On the
  tree: 409 typed comments, 44 pairs, 0 violations; 5 of 5 seeded caught.
- **The algebraic type against the shape.** A `P` in the type means `F` leads the shape; a `V_i` means the last
  axis is `Ni`. On the tree: 0 violations in 236.
- **Frames and tangents need no per-leg markers**: the basis symbols (`nD`, `nU`, `rL`, `rR`) and the store give
  the signs, by the convention that every frame arrow points away from its store, towards the hole. That
  convention is in the refactor's records and in no shipped file; the arc writes it into `docs/`.
- **Not covered.** Plain T3 cores (no arrow convention yet). The 113 `contract` sites outside the engine (no
  library-wide letter convention; none is typable from names alone). The gauge code's inner products, which pass
  through identity forms and need a rule of their own before a strict check means anything there.

- **The transposes are Banach-space transposes, and the lint treats them so.** `J: X -> Y*`, `J^T: Y -> X*`, with no
  metric and no dualizing; the maintainer's reading, checked by change of coordinates
  (`experiments/transpose_covariance.py`): under invertible, non-orthogonal changes of basis of every mode space and
  a rescaling of the jet variable, `tv_probe_transpose`, `t3_probe_corewise_transpose` and `tv_apply_transpose`
  return the old result moved by `X*`'s law, to 1e-15, when `c` is moved as `P*⊗V_i`; moved as a covector, or as a
  jet, they miss by order 1. The ambient transpose is covariant too, as a map into the dual of the space the tensor
  lives in (its declared `E*`); the Euclidean metric enters only when its result is read as a tensor like `T`.

All three lints pass today. Their value is as guards for Part 2 and after, and as the place where the conventions
are finally written down.

**What stays unobservable.** Which of two equal-size groups is which, and `U` against `L` at equal ranks (a swap
passes every shape check). Exact against truncated jets. The role of two arguments of one type (`ww` and `c` of an
ambient transpose): keyword-only parameters are the only protection, and that is an API decision outside this
plan.

---

## 9. Cost

Laptop, eager numpy, tiny arrays, the machine shared with the K arc's runs: read the ratios.

| | µs per call |
|---|---|
| `match_shapes`, a T3, shapes seen before | 3.5 |
| `match_shapes`, T3 + input jets (9 arrays), seen before | 4.5 |
| `match_shapes`, frame + variations + input jets (21 arrays), seen before | 9 |
| `match_shapes`, a T3, new sizes | 62 |
| `match_shapes`, a T3, new numbers of axes | 93 |
| `TuckerTensorTrain(B, G)`, today's `validate` | 10 |
| `np.einsum`, two tiny operands; `contract`, the same | 4; 11 |
| `t3_inner_product`, tiny; one probe, tiny | 540 to 680; 1,100 to 1,500 |

At a public entry the repeated-shape cost is under 1% of the cheapest function measured. The new-sizes path is
what a rank-adaptive loop pays each time the ranks change; it is unoptimized, and 62 µs is the number until
someone does better. Under `jit` everything is trace-time only.

---

## 10. The arc

**Placement: between Part 1 and Part 2** of the graded-messages refactor (ruled; "Part 1b" or a name of its own).

| | for | against |
|---|---|---|
| inside Part 1, before P19 | P19 documents the final grammar once | K5 to K7, P17 and P19 are still rewriting the signatures the arc annotates |
| **between Parts 1 and 2** | signatures are settled; Part 2 "adds to Part 1's interface and does not change it", so it is written against checked signatures and little is redone; Part 2's typed checking inside the engine gets the declaration language and the arrow table ready-made | P19 touches the two signature pages just before the arc changes them; Part 2 waits |
| after Part 2 | | Part 2's new signatures are written unchecked and then redone |

Two adjustments, both ruled (`DECISIONS.md`, ruling 18). **The two signature-convention pages**
(`signature_style.md`, `reading_signatures.md`): P19 fixes what is stale in them and leaves their grammar to this
arc, so it is written once. **The `typ.Any` audit** (268 lines outside the dense reference) opens this arc: it is
a pass over the same signatures, and its list of the ones that stay starts the arc's list of exceptions.

**Slices** (a proposal for the arc's own plan; each through the usual process, with docstrings and refusal words
reviewed before code):

| | what | size |
|---|---|---|
| V0 | the `typ.Any` audit, moved here from Part 1 | 268 lines outside the dense reference |
| V1 | `backend/shape_patterns.py`: the parser, the matcher, `TuplePattern`, `ShapeMatch`, the named patterns, shared length solver with `contractions`; public exports; tests. No call sites | one module; the import-graph pins |
| V2 | the comment grammar in the two signature pages; the comment lint as a ratchet; `as_comment` | tests and docs |
| V3 | the comments normalized, a module at a time, the two largest rules (`;` and the role colon) first | 1,065 by rule, about 470 by hand, 49 files |
| V4 | the frontend's `validate()` methods on patterns | 13 methods and their pinned messages |
| V5 | the public backend, by family: ragged algebra; uniform twins; linear algebra, ranks, sharing; packing, jets, data preparation; the typed sampling faces and the engine's entry | 440 functions less the exceptions |
| V6 | signature-check mode: built, measured, then CI or a gate | tests |
| V7 | the duality lints; the arrow table beside `_SHAPES`; the arrow convention in `docs/` | tests, one table, one page |

V1, V2, V6 and V7 change no behaviour and no message. V3 is comments only, and comments are content here: a
scripted rewrite of signature comments has broken aligned columns before, so each rule's edits are reviewed. V4
changes frontend messages. V5 turns silent and opaque backend failures into refusals.

---

## 11. Open points

None. The last two were ruled on 2026-12-03 (`DECISIONS.md`, rounds 3 and 4):

- **The dense reference** stays public, in a reference tier of its own, where other reference code may be added.
- **A transpose's `c` enters the engine at its own type.** The types are the catalog's
  (`dev/archive/graded_messages_2026-12-05/TYPE_CATALOG.md` sections 2, 5, 6): `z`, `y`, `r` and `Jp` are in `Y*`; the seed `w_tilde`
  and a transpose's `c` are in `Y`; the data Riesz map `M: Y* -> Y` is applied in the seed step and is the only
  Riesz map in the sampling layer. Today 18 backend wrappers hold `c` in the `Jp` or `r` slot, a `Y` in a `Y*`
  slot. Ruled: the seed route. `c` is handed to the engine as the seed, which is of type `Y`
  (`experiments/c_typed_routes.py`: bit-identical for a transpose and a two-hole). The engine gains a seed entry
  that carries the stack `K`, and the 18 wrappers move together (the maintainer's weak lean) once it exists. The
  duality lint then has no exception.

What these and the earlier rulings ask of the graded-messages refactor, as distinct from this arc, is listed in
`FOR_THE_REFACTOR.md`.

---

## Appendix: what is in `dev/validator/`

| path | what |
|---|---|
| `PLAN.md`, `PLAN_r1.md`, `DECISIONS.md` | this plan; its first revision; the maintainer's rulings |
| `FOR_THE_REFACTOR.md` | what the rulings ask of the graded-messages refactor, outside this arc |
| `prototype/shapespec.py` | the matcher prototype (first revision's, with the ruled names as aliases) |
| `prototype/demo_*.py`, `examples_before_after.py` (+ `.out.txt`) | the runs quoted here |
| `prototype/contracts.py`, `replay_mistakes.py`, `replay_extras.py` | named patterns drafted from the real signatures; the mistakes replayed |
| `prototype/lint_comments.py`, `lint_report.py` | the comment lint prototype |
| `prototype/duality/` | the duality lints' prototype |
| `survey/A` to `I` | the reports: the language census, the validation census, the taxonomy, the refactor's constraints, the mistake replay, the comment lint, `'...'` and broadcasting, the refactor's plans, the duality lint |
| `survey/signature_corpus.jsonl`, `F_comment_lint.jsonl`, `contract_strings.txt` | the data |
| `tools/`, `experiments/` | the survey scripts and their outputs |
