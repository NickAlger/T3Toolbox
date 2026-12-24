# The grouped-einsum interpreter — implementation internals

How `backend.base.contractions.contract('WCa,Caib,WCi->WCb', *operands, len_W=...)` works, and why each
piece is the way it is, for someone reading or changing the implementation, or adding a contraction
to the library. How to write a string and call `contract` is
[`../grouped_contractions`](../grouped_contractions.md).

| If you are asking | Read |
|---|---|
| I added a `contract` call and a test fails. What is owed? | [§9](#9-the-evidence-structure-and-the-one-maintenance-duty), last paragraph |
| Why is a size of 1 refused, and what does `~` say? | [§7](#7-sizes-checked-per-axis) |
| Why does my string need `len_W=`? | [§3](#3-group-lengths-as-an-exact-linear-system) |
| Why are `W` and `K` never asked to be split? | [§4](#4-co-traveling-runs--the-splits-that-never-matter) |
| Why not reshape the groups instead? | [§7](#7-sizes-checked-per-axis), [§8](#8-sharding-by-construction-and-by-compiler) |
| How is the code checked? | [§9](#9-the-evidence-structure-and-the-one-maintenance-duty) |

## 1. The pipeline

A call runs five stages; the first four are pure string/integer work, cached:

```
parse            'WCo,WCa->Cao'  ->  input terms ('WCo','WCa'), output 'Cao', marks; validation
solve lengths    operand ndims + len_* kwargs  ->  {W: 1, C: 1}   (exact linear algebra)
expand           groups -> fresh single-axis letters  ->  'bco,bca->cao' (ordinary einsum)
check sizes      operand shapes  ->  each letter one size, or 1 where its group is marked '~'
dispatch         one einsum; with three or more operands, along an explicit path of pairs
```

The first three are cached on `(subscripts, tuple of operand ndims, sorted len_* items)`
(`_expanded_subscripts`), everything the expansion depends on; the size check on the operand
shapes in place of the ndims (`_checked_subscripts`, which calls the first). A warm call on shapes
seen before is one dictionary lookup plus the einsum: **no reshape, no shape arithmetic, no
per-call string work**. Under `jit` the shapes of a tracer are static, so all of this happens once
at trace time and the compiled program contains only the einsum. The shape-keyed cache is bounded
(4096 entries, least recently used dropped), since a long computation may meet many shapes. The
default path (§6) is cached the same way.

## 2. Parsing and the dialect's hard edges

`_parse_grouped_subscripts` enforces: ascii letters only, and `~` only before a group of an input
term (never in the output, never before a single letter); exactly one `->` (explicit output);
nonempty input terms (the output may be empty = scalar); no symbol repeated within a term; every
output symbol present in some input; no `'...'` (groups subsume it). It returns the terms without
the marks, and for each input term the set of its marked groups. Whitespace is stripped, so
`'WCo, WCa -> Cao'` and `'WCo,WCa->Cao'` are the same contraction (they get separate
`_expanded_subscripts` cache entries — the cache is keyed on the raw argument — and error messages
quote the caller's *original* string).

## 3. Group lengths as an exact linear system

Unknowns: `x_G` = the number of axes of group `G`. Every input term contributes one equation —

```
sum of x_G over the groups in the term  =  ndim(operand) - (number of lowercase letters in the term)
```

— and every supplied `len_G` contributes a unit-row equation `x_G = value`. The system is solved by
row reduction over exact `Fraction`s (`_solve_group_lengths`); float arithmetic is never involved.
Three checks fall out of the reduced form:

- **consistency** — a zero row with nonzero right-hand side means the ndims (or a supplied length)
  contradict the subscripts;
- **integrality and nonnegativity** — a 0/1 coefficient matrix can still produce fractional or
  negative solutions for wrong operands (e.g. `'Wab,c->Wabc'` on a 1-d first operand forces
  `x_W = -1`); both raise the same "inconsistent" error;
- **identifiability** — the part with actual design content, below.

### Identifiability is a rank condition on the SUBSCRIPTS

Whether the solution is unique depends only on the coefficient matrix — i.e. only on the string —
never on the right-hand side (the ndims). Two worked examples:

```
'WCo,WCa->Cao'      rows (1 1), (1 1) over (x_W, x_C)      rank 1 < 2
                    kernel spanned by (1, -1): the sum x_W + x_C is pinned, the split is free
                    -> underdetermined; any ONE of len_W, len_C completes it

'WKCa,Caib,WCi->WKCb'   rows (1 1 1), (0 0 1), (1 0 1)     rank 3 = 3
                    -> fully determined, no supplement, always
```

A group's length is determined iff its indicator vector lies in the row space; the check is
performed by reducing the indicator against the pivot rows (`reduce_functional`), accumulating the
value from the right-hand sides as it goes. When something is undetermined, the kernel *is* the
diagnosis — the error message lists exactly the confounded groups and the `len_*` candidates.

Supplements compose greedily: adding `len_G` for any currently-undetermined `G` raises the rank by
exactly 1 (its indicator was outside the row space), so any sequence of choices among undetermined
groups terminates after nullity-many steps — which is why the error message can honestly say
"supply one of …, repeat with another if still underdetermined" without prescribing a particular
set.

**Design decision — identifiability is judged from the string alone, never from the instance.** A
particular call's shapes can *accidentally* pin an underdetermined split (a zero-length prefix, a
nonnegativity corner). The solver deliberately refuses to use such accidents: if the string is
rank-deficient, the supplement is required on every call. Otherwise a call site could work
correctly on unstacked inputs and silently reinterpret axes the first time a stack appears — the
exact silent-misgrouping class that motivated the interpreter. The user-visible corollary is a
stability guarantee: whether a call site needs `len_<G>` is decidable by reading its source.

## 4. Co-traveling runs — the splits that never matter

For `'WKCi,Cio->WKCo'` the `W|K` split is not just underdetermined — it is *unobservable*: `W` and
`K` always appear adjacent, in order, everywhere. Any split of their combined axes produces the
identical expanded einsum, so demanding one would be pure bureaucracy.

`_co_travel_runs` merges `X` and `Y` into one run iff **every occurrence of `X` is immediately
followed by `Y`, and every occurrence of `Y` is immediately preceded by `X`, across all input terms
AND the output, and every term marks both `~` or neither.** Three details carry the correctness:

- **The output must be included.** In `'WCo,WCa->Cao'`, `W` is always followed by `C` in the input
  terms — but the output contains `C` *without* a preceding `W`. The boundary is observable there
  (`C` survives, `W` is summed), so the merge must not happen, and it doesn't.
- **A mark on one of the two makes the split observable.** In `'Cio,~WKCo,WKCo->WKCi'` the size
  check lets the axes of `W` have size 1 on the second operand and not those of `K`, so whether a
  call is accepted depends on which axes are `W`'s. The two are not merged, and the string asks for
  a `len_W` or `len_K` like any undetermined split. `'Cio,~W~KCo,WKCo->WKCi'` marks both and merges.
- **The merge edges form chains, never cycles.** An edge `X→Y` requires `follower(X) = {Y}` and
  `preceder(Y) = {X}` exactly; a cycle `X→Y→X` would force a term containing `…XYX…`, i.e. a
  repeated symbol in one term, which the parser rejects. So runs are read off by walking maximal
  chains — no fixpoint iteration.

Only each run's **total** must be determined by the linear system. Members whose individual lengths
happen to be pinned (including by a redundant `len_*`) keep their values; the remainder is assigned
arbitrarily to the first free member — legitimate precisely because the expansion, and the size
check, are invariant to the split (the members' fresh letters concatenate identically for every
split, and their marks agree; this is pinned by `TestSplitInvariance`, and the marks by
`TestExactSizes`).

## 5. Letter assignment and expansion

Groups expand, in first-appearance order (scanning input terms left to right, then the output),
into consecutive fresh letters from a pool: lowercase letters not used as singles in the string,
then uppercase letters not used as group names. Singles keep their own letters, which keeps
generated strings readable in a debugger. Real examples (the string `_expanded_subscripts` returns):

```
'Cio,WCo->WCi'              |W|=1, |C|=1   ->   'aio,bao->bai'
'Cio,WCo->WCi'              |W|=2, |C|=2   ->   'abio,cdabo->cdabi'
'WKCa,Caib,WCi->WKCb'       1 axis each    ->   'cdea,eaib,cei->cdeb'
'trs,rWCa,Caib,sWCi->tWCb'  |W|=1, |C|=0   ->   'trs,rca,aib,sci->tcb'
```

Note the last line: an **empty group simply vanishes** — no size-1 placeholder axis. The assignment is deterministic, so
equal calls produce byte-equal expanded strings — cache-friendly and reproducible. The 52-letter
einsum alphabet is the ceiling; the largest realistic library contraction uses ~16 symbols, and the
bound is asserted with a clear error.

## 6. Which two operands first

A contraction of three operands is always run as two contractions of two, on numpy and on jax alike: `einsum` is
handed an explicit path, the caller's (`first=(i, j)`) or the default's. The backend is not left to choose:

- numpy's optimizer may run operands that tie in its operation count as one `c_einsum`, a nested loop with no BLAS,
  10 to 55 times slower;
- jax's takes the fewest multiplications, counted when the call is traced. With no jets the three orders of a sweep
  step nearly tie in that count, while their intermediate results differ several times over in size.

**The default rule** (`_smallest_intermediate_path`): the pair with the smallest result; ties to the fewer
multiplications of the two contractions together; then to the first pair in the order `(0, 1)`, `(0, 2)`, `(1, 2)`. It
reads the sizes of the expanded string, so it is a function of the shapes, and under `jit` it runs once, at trace
time. The size of a result is that of the array the pair makes: an axis marked `~` that has size 1 on both operands
of the pair, or on the one that carries it, has size 1 there, even if the third operand is larger. With more than
three operands the rule is applied again to what is left, until two remain; `first` is for exactly three.

**In `jet_contract`** the string is one term of a recurrence, and each contraction made for it (one per coefficient of a
partner) has the same operands in the same places, so one pair serves them all. The sampling engine takes a table from
string to pair (`first_pairs`), passes it to every step as a static, and `jet_contract` reads it at its own string, so that a
step still writes each literal once. The strings a table may name are listed in `sampling_steps.THREE_OPERAND_STEPS`,
which `tests/test_sampling_first_pairs.py` compares with the literals.

In a product of jets there is a choice before this one: which jet keeps its jet axes, the others being taken one
coefficient at a time. It is the one with the most slots, and among equals the one with the most axes, so that where one
jet has the stack `K` the core can meet a coefficient that has neither the jet axes nor `K`.

## 7. Sizes, checked per axis

Because every group axis is a named index in the expanded einsum, extent agreement can be checked
**per axis, per operand**. A flatten could not do this: a transposed batch (`W=(2,3)` on one
operand, `(3,2)` on another) flattens to the same size 6, so a reshape would succeed and the
contraction would silently compute a wrong number. Expanded, the axes carry sizes 2,3 vs 3,2.

The check is the interpreter's own (`_checked_subscripts`), not einsum's, because einsum broadcasts
a size of 1 against any other size. The rule: every letter of the expanded string has one size on
the operands that carry it; an operand may have size 1 where another has another size only on an
axis of a group its term marks `~`, and the result then has the other size. The refusal names the
string, the two operands with their terms, and the axis (`b`, or `axis 1 of group W`). `expand`
records, for each axis of each operand, what it is and whether it is marked, so that the check
needs only the shapes.

The interpreter's own errors are designed to name the fix: underdetermined → which `len_*` to pass
(and that the need is string-level, not shape-level); inconsistent/negative/fractional solve →
check operand order against the terms; unknown `len_X` → the group is not in the subscripts;
malformed kwarg / non-integer length → `TypeError` (via `operator.index`, so `len_W=1.5` cannot
truncate silently).

## 8. Sharding, by construction and by compiler

There is no reshape anywhere in the pipeline, so no flatten ever freezes a layout: every group
sub-axis is an independent einsum axis, sharding a batch/free axis costs zero collectives wherever
it sits, and *fusing* two groups is not expressible. The invariant is still verified with the
compiler — shard each sub-axis of each group of every library subscripts string under 4 virtual
devices and assert zero all-gathers (`tests/test_contractions_sharding.py`). The reason it is
compiled rather than argued: a reshape that fuses or flattens groups is numerically exact, so no
numerical test can see it, yet it reindexes which elements live on which device and makes XLA
insert collectives (a flattened `(t, W)` block, for instance, is free to shard only on its leading
member). The compiler is the only instrument that sees layout.

## 9. The evidence structure (and the one maintenance duty)

The interpreter is a single implementation serving every grouped contraction in the library, so its
test suite (`tests/test_contractions_interpreter.py`) carries the weight of every call site. The
seven lines of evidence, each independent of the implementation's mechanism:

1. **the definitional loop oracle** — the lowercase-only contraction literally mapped over every
   group index tuple, over the full vocabulary × an empty/single/multi-axis shape matrix;
2. **the frozen identifiability table** (`HISTORICAL`) — for every string, whether a supplement is
   demanded, pinned as data, added as call sites appeared;
3. **call-site consistency** — every literal `contract(...)` call in the library supplies a
   sufficient supplement set;
4. **split invariance** — all valid splits of a co-traveling run give the same results;
5. **the error contract**, plus generic strings beyond the library's letters;
6. **`jet_contract`'s derived strings** (`TestJetContractDerivedStrings`) — every string
   `jet_contract` hands `contract` is valid, carries every group length, and matches the definition;
7. **exact sizes** (`TestExactSizes`) — a size of 1 against another refused on a single letter and on a
   group, in both interpreters and at trace time under `jit`; with `~`, the value of the operand broadcast
   out by hand; the mark refused on the output and on a single letter.

The vocabulary for (1), (3) and the sharding sweep is **AST-scanned from the library source**, so a
new call site is covered the moment it is written — there is no inventory to maintain.

**What a new contraction asks of you:** write the string at the call site, then record its expected
supplement in `HISTORICAL`. Decide the entry by hand first, from §3: the table then checks the
solver against your analysis, rather than recording whatever the solver says.
`TestVocabularyCompleteness` fails until the entry exists, and its message says what to add.
