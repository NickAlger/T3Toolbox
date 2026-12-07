# Signature style — shape comments as the real type system

A house convention for T3Toolbox function signatures. Apply the **principle** everywhere, the mechanics
**within reason**. Reference exemplar: `t3toolbox/backend/sampling/probing.py`. Shape vocabulary
(`C`/`W`/`K` blocks, `elm_shape`, single-axis letters): `docs/batching_and_stacking.md`.

## The principle (this is the part that matters)

**In array code the nominal type is nearly useless — the shape *is* the type.** Every argument is
`NDArray` (or `Union[Sequence[NDArray], NDArray]`), so Python's annotations tell a caller almost
nothing: not the rank, not which axes are batch vs core, not the length of a core tuple, not which
bond matches which. We recover that lost contract with a **trailing comment after each argument and
each return element**. The comment is not prose decoration — it *is* the type annotation that the
language cannot express.

Two goals, both about the reader:
1. **Fill the gap in Python's type system** for array/tensor code.
2. **Make a caller understand the arguments at a glance** — jump-to-definition should answer "what
   shapes does this need, and what comes back?" without reading the docstring or the body. That is
   where people actually look.

A comment answers one question: **what is this?** Not what it is for. What the function does with an
argument, what a flag or a default does, and why the argument exists go in the docstring.

If an edit serves those goals, it's in the spirit of the rule. If a mechanical detail ever works
*against* them, the goals win — see "Within reason" below.

## Annotations vs comments: express what the type system *can*, comment the rest

The comment-as-type technique is a patch for a *specific* deficiency — array **shape**. It is **not** a
license to write ordinary types as comments. The division of labor:

- **Whatever Python can express, put in the annotation.** A plain `int | Sequence[int] | None`,
  `Optional[float]`, `bool`, a `Literal`, a callable — fully expressible, so annotate them (real,
  checkable, IDE-visible; this is a library for outside users whose tooling consumes annotations). Be
  correct-and-explicit: include `None` in the union / use `Optional`.
- **Whatever it can't, put in the comment.** Array shapes (`NDArray` is content-free), the *length*
  of a sequence (`Sequence[int]` can't say `len=d+1`), ranges and cross-argument bounds
  (`1 <= max_rank <= min(N,M)`), and constraints on shape (`requires unstacked`).
- **Type aliases** only where a name says more than the inline type would.

The two coexist on one argument, exactly like array args do (a weak `NDArray` / `Union[...]` annotation
*plus* a load-bearing shape comment). Example:

```python
max_tt_ranks:  typ.Union[int, typ.Sequence[int], None] = None,  # scalar caps all, or len=d+1
rtol:          typ.Optional[float] = None,                      # requires unstacked
```

Why not comment-only? Because annotating the expressible part keeps the **presence of a comment
meaningful**: a `#` then signals "there is a contract here the type system cannot capture." If comments
also carried ordinary types, you couldn't distinguish load-bearing shape comments from
types-written-as-comments. (It also keeps the annotation column uniform — every arg carries its Python
type; the comment carries the rest.)

## The mechanics

```python
def tt_zipper_left_to_right(
        coresA:     typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rAi, ni, rA(i+1))
        coresB:     typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rBi, ni, rB(i+1))
) -> typ.Tuple[NDArray, ...]:  # zipper matrices, len=d+1, elm_shape=stack_shape+(rAi, rBi)
```

1. `def name(` on its own line; **one argument per line** as `name: type, # contract`.
2. The closing `) -> ...:` carries the **return shape(s)**, each return element on **its own line**
   with its own trailing contract — expand return tuples one-element-per-line *even when they would
   fit on one line*.
3. **Three vertically-aligned columns**: argument name · type annotation · `#` contract. The block
   reads as a table; a single-arg change touches a single line.
4. The contract uses the **shared shape vocabulary** — the same letters as the body-local suffixes
   (`mu_WCa`, `B0_b_j_c`) and the grouped-contraction subscripts (`'WCa,Caib,WCi->WCb'`). One vocabulary across
   signature, body, and helper names: learn it once, read it everywhere.

## Micro-grammar (keep the table cells uniform)

- Arrays: **`# len=<n>, elm_shape=<...>`** — `len` first (for core tuples), then `elm_shape`, comma
  separator. Use `shape=<...>` when there is no tuple wrapper (a bare array).
- Non-array / scalar args: a constraint (a range, a bound), e.g. `# 1 <= max_rank <= min(N,M)`,
  `# requires unstacked`. If the name and annotation already say it all, omit the comment.
- **Placement / dtype, when load-bearing:** `NDArray` says nothing about *dtype* or *host-vs-device*
  either — so when those are part of the contract (not just shape), put them in the comment too. The
  motivating case is the uniform **masks**, tagged **`HOST bool, static`** alongside their shape. The
  `HOST` token means *"must be a host (numpy) array, never jax/traced — it is static structure"*
  (under jit a traced mask breaks; see `uniform_pytree_composition.md`). **No tag = the default**:
  dtype-agnostic and `xnp`/backend-polymorphic (numpy *or* jax). Spell a dtype (`bool`, `int`) only
  when it actually matters.
- Prefer the comma form over a period (`# len=d, elm_shape=...`, not `# len=d. elm_shape=...`).
- **Order, in the sampling signatures:** a part name if the comment gives one, then the **algebraic
  type**, then `len`, then the shape, then a placement or dtype tag:
  `# z: P⊗V_i*, len=d, elm_shape=F+W+C+(Ni,)`. With `len=` the type is the element's; without it, the
  whole object's. A part name says which part of a plain tuple this is (a return element, mostly); an
  argument's name is its own role. The vocabulary (`P`, `V_i`, `X`, `Y`, `*` for the dual, `[G]` for a
  group present only for some settings) is the glossary's [Symbols](../glossary.md#symbols); algebraic
  types are written in Unicode (`⊗`, `ℝ`), identifiers stay ASCII. An example, adapted from
  `backend/sampling/probing.py`'s `t3_probe_corewise_transpose`:

  ```python
  def t3_probe_corewise_transpose(
          x:                 typ.Tuple,                    # X, (tucker_cores, tt_cores)
          ww:                typ.Sequence[NDArray],        # P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
          c:                 typ.Sequence[NDArray],        # P*⊗V_i, len=d, elm_shape=F+W+[K]+C+(Ni,)
          order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
          sum_over_samples:  bool = True,
  ) -> typ.Tuple[
          typ.Tuple[NDArray, ...],                         # Tucker-core blocks: X*, len=d, elm_shape=[W]+[K]+C+(nDi,Ni)
          typ.Tuple[NDArray, ...],                         # TT-core blocks:     X*, len=d,
                                                           #   elm_shape=[W]+[K]+C+(ri,nDi,r(i+1))
  ]:
  ```

  (What `sum_over_samples=False` does belongs in the docstring; the returns' `[W]` already shows it as
  a shape.)

## Aligning the comment column: one block, or grouped?

Names and annotations sit in one column across the signature — each is an O(1) jump for the eye. The
only open question is the **comment** column. The cost of forcing every comment into a single column
is the **type-length spread**: the gap an argument gets is `(longest type+default) − (its type+default)`. So:

- **Small spread → one aligned comment column.** Cheap, tidy, every comment O(1). The common case
  (e.g. `probing.py`, where every arg is the same array type — the column falls out for free).
- **Large spread → group, and align *within* each group.** Split the args into runs of similar-length
  types (which usually coincide with roles: operands / rank caps / tolerances / flags), put a **blank
  line** between groups, and align the comment column *within* each group. **Group by type-*length*,
  not role** — length is what sets the gap; role is only the usual proxy. When they disagree (e.g. a
  short `str` selector sitting among long `Union` caps), an argument whose type-length matches no group
  gets **its own** blank-delimited group rather than being force-aligned into a column it doesn't fit —
  otherwise you reintroduce the very gap grouping exists to remove. The test is the reader's eye, not a
  column count: split an arg out when force-aligning it would open a gap big enough to lose the row (a
  few spaces is fine; a tab-plus usually is not). The comment column resets
  per group; names/types stay aligned across the whole signature — only the comment
  column is per-group. This keeps every comment O(1) *within its group*, keeps lines short, and makes
  the grouping visible. It is strictly better than one column with 30-space gaps, and far better than
  the **staircase** (each comment 2 spaces after its own type, no cross-row alignment): the staircase
  minimizes gaps but makes the comment column *unpredictable* — O(n) to find.

Rule of thumb: group when the args span clearly different type-lengths (a long array/`Union` next to a
bare `float`/`bool`) **and** there are enough rows for a staircase to bite (≳4). For two or three args
a single column is already fine. (`TuckerTensorTrain.t3m` is a worked example: groups
operands / `max_*` caps / `rtol`,`atol` / `oversample`, blank-line-separated.)

## Within reason (principle over dogma)

This is a convention, not a contract enforced by anything. A comment that repeats what the annotation
or the name already says is a second copy that can drift; leave it out.

Apply the convention where it earns its keep; handle the exceptions case by case. **These rules cannot
anticipate every case: the deviations below are illustrative, not exhaustive, and it matters more to
follow their spirit than their wording.** Reasonable deviations:

- **Trivial scalars** (`use_jax: bool`, an obvious `axis: int`) need no comment. Don't manufacture
  filler to fill a column.
- **Self-evident or non-array types** (a callable, a plain Python `int` count, an enum-like string)
  need only a short note, or none.
- **Pathologically long types/contracts** (a deep nested `Union` of two full representations) may
  wrap across several lines; perfect single-line alignment is impossible there, so keep it readable
  rather than rigidly tabular.
- **One-off / throwaway internal closures** (`_func` inside an `xmap`) don't need the full treatment.
- **Grouped-contraction call sites (`contractions.contract`).** A `contract` string is already the
  shape contract; a comment restating it adds nothing.

**One signature at a time.** A change touches the signatures it needs to; restyling others is work of
its own.

The comments are unchecked and the columns are hand-kept, so update them when a shape changes.

## Scope notes

- These trailing comments are the **source-reader / jump-to-def** surface; shapes live there. The
  docstring says what the function computes and what to know to call it.
- Applies to the **frontend** (`TuckerTensorTrain` & friends) too, not only the backend — and to the
  uniform layer (whose `HOST bool, static` mask tags are the motivating case above).
- The reader-side half of this convention (the decode table users need) is
  [`../reading_signatures.md`](../reading_signatures.md).
