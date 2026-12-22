# The grouped-einsum interpreter — implementation internals

How `backend.base.contractions.contract('WCa,Caib,WCi->WCb', *operands, len_W=...)` works, and why each
piece is the way it is, for someone reading or changing the implementation, or adding a contraction
to the library. How to write a string and call `contract` is
[`../grouped_contractions`](../grouped_contractions.md).

| If you are asking | Read |
|---|---|
| I added a `contract` call and a test fails. What is owed? | [§9](#9-the-evidence-structure-and-the-one-maintenance-duty), last paragraph |
| Why does my string need `len_W=`? | [§3](#3-group-lengths-as-an-exact-linear-system) |
| Why are `W` and `K` never asked to be split? | [§4](#4-co-traveling-runs--the-splits-that-never-matter) |
| Why not reshape the groups instead? | [§7](#7-what-einsum-validates-for-free), [§8](#8-sharding-by-construction-and-by-compiler) |
| How is the code checked? | [§9](#9-the-evidence-structure-and-the-one-maintenance-duty) |

## 1. The pipeline

A call runs four stages; the first three are pure string/integer work, cached as a unit:

```
parse            'WCo,WCa->Cao'  ->  input terms ('WCo','WCa'), output 'Cao'; validation
solve lengths    operand ndims + len_* kwargs  ->  {W: 1, C: 1}   (exact linear algebra)
expand           groups -> fresh single-axis letters  ->  'bco,bca->cao' (ordinary einsum)
dispatch         numpy: greedy pairwise path (computed on the GROUPED string); jax: one einsum
```

The cache key is `(subscripts, tuple of operand ndims, sorted len_* items)` — everything the
expansion depends on. A warm call is one dictionary lookup plus the einsum: **no reshape, no shape
arithmetic, no per-call string work**. Under `jit`, `.ndim` of a tracer is static, so all of this
happens once at trace time and the compiled program contains only the einsum.

## 2. Parsing and the dialect's hard edges

`_parse_grouped_subscripts` enforces: ascii letters only; exactly one `->` (explicit output);
nonempty input terms (the output may be empty = scalar); no symbol repeated within a term; every
output symbol present in some input; no `'...'` (groups subsume it). Whitespace is stripped, so
`'WCo, WCa -> Cao'` and `'WCo,WCa->Cao'` are the same contraction (they get separate
`_expanded_subscripts` cache entries — the cache is keyed on the raw argument — and error messages
quote the caller's *original* string; only `_pairwise_path` is keyed on the stripped form).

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
AND the output.** Two details carry the correctness:

- **The output must be included.** In `'WCo,WCa->Cao'`, `W` is always followed by `C` in the input
  terms — but the output contains `C` *without* a preceding `W`. The boundary is observable there
  (`C` survives, `W` is summed), so the merge must not happen, and it doesn't.
- **The merge edges form chains, never cycles.** An edge `X→Y` requires `follower(X) = {Y}` and
  `preceder(Y) = {X}` exactly; a cycle `X→Y→X` would force a term containing `…XYX…`, i.e. a
  repeated symbol in one term, which the parser rejects. So runs are read off by walking maximal
  chains — no fixpoint iteration.

Only each run's **total** must be determined by the linear system. Members whose individual lengths
happen to be pinned (including by a redundant `len_*`) keep their values; the remainder is assigned
arbitrarily to the first free member — legitimate precisely because the expansion is invariant to
the split (the members' fresh letters concatenate identically for every split; this is pinned
bitwise by `TestSplitInvariance`).

## 5. Letter assignment and expansion

Groups expand, in first-appearance order (scanning input terms left to right, then the output),
into consecutive fresh letters from a pool: lowercase letters not used as singles in the string,
then uppercase letters not used as group names. Singles keep their own letters, which keeps
generated strings readable in a debugger. Real examples (via `_expanded_subscripts`):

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

## 6. Dispatch, and why the pairwise path is computed on the grouped string

The backend split follows the dispatcher comment block in `contractions.py`: jax gets ONE einsum
(XLA's optimizer beats any forced order); numpy at 3+ operands gets a forced greedy pairwise path,
because numpy's own optimizer runs FLOP-tied multi-operand contractions as a single non-BLAS
`c_einsum`, which is much slower on multi-operand contractions.

The greedy path, however, is computed on the **grouped** string, not the expanded one:

- the path is just a sequence of operand-index pairs, valid for any spelling of the same
  contraction, so it can be computed on one form and applied to the other;
- keyed on the grouped string it stays **size-independent** (one symbol per group), so it is
  computed once per distinct contraction rather than once per batch configuration.

Computing greedy on the *expanded* string would also skew the heuristic itself: a 3-axis group
would count as three shared indices where it used to count as one.

## 7. What einsum validates for free

Because every group axis is a named index in the expanded einsum, extent agreement is checked
**per axis, per operand** by einsum itself. A flatten could not do this: a transposed batch
(`W=(2,3)` on one operand, `(3,2)` on another) flattens to the same size 6, so a reshape would
succeed and the contraction would silently compute garbage. Expanded, the axes carry sizes 2,3 vs
3,2 and einsum raises. One deliberate inheritance from einsum semantics: a size-1 group axis
**broadcasts** against the matching axis of other operands, as in einsum (documented in
`contract`).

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
six lines of evidence, each independent of the implementation's mechanism:

1. **the definitional loop oracle** — the lowercase-only contraction literally mapped over every
   group index tuple, over the full vocabulary × an empty/single/multi-axis shape matrix;
2. **the frozen identifiability table** (`HISTORICAL`) — for every string, whether a supplement is
   demanded, pinned as data, added as call sites appeared;
3. **call-site consistency** — every literal `contract(...)` call in the library supplies a
   sufficient supplement set;
4. **split invariance** — all valid splits of a co-traveling run give bitwise-identical results;
5. **the error contract**, plus generic strings beyond the library's letters;
6. **`jet_contract`'s derived strings** (`TestJetContractDerivedStrings`) — every string
   `jet_contract` hands `contract` is valid, carries every group length, and matches the definition.

The vocabulary for (1), (3) and the sharding sweep is **AST-scanned from the library source**, so a
new call site is covered the moment it is written — there is no inventory to maintain.

**What a new contraction asks of you:** write the string at the call site, then record its expected
supplement in `HISTORICAL`. Decide the entry by hand first, from §3: the table then checks the
solver against your analysis, rather than recording whatever the solver says.
`TestVocabularyCompleteness` fails until the entry exists, and its message says what to add.
