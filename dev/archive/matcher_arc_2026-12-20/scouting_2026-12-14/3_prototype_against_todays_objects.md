## Summary (the full report follows it)

**`REPORT.md` was not written.** The harness refuses report files from a subagent ("Subagents should return findings as text"), and I did not work around it. The full report is below this summary. Scripts and outputs are in `/tmp/claude-1000/s/175156383156/scratchpad/scout3/` (`work/`, `out/`, `proto/`, `proto_fixed/`). The repo is untouched (`git status` clean).

**What the language handles well today (all run)**
- The ragged objects. The plan's patterns still fit after the redesign; only the name `VARIATIONS` is stale. T3 legs of any size cost nothing (`r_i[0]`, `r_i[d]` are unconstrained). A frame's two sizes at each end come out as four solved values. Centers are `C`, coordinates `K+C`, and the frame-to-slot tie through shared names works with a good message.
- Corewise vectors, the four weight classes, input jets, the index, `y` (`~C`) and the full weight all matched, and each refused a wrong instance.
- Same verdicts as today's `validate` on 31 inputs: `TuckerTensorTrain` (48 lines to 3), `T3Tangent` (108 to 1), `UniformTuckerTensorTrain` (30 to 3). Messages are sometimes better (names the index, spots swapped parts) and sometimes worse (stack errors; the uniform frame's full table).
- Cost: 0.4 to 0.6 times the hand-written `validate` for shapes seen before, 9 to 10 times for new sizes.

**What it cannot say, or says awkwardly**
1. **Boundary arguments.** 280 functions take `left_boundary` (241 outside the dense reference). The value is `'ones'`, `None`, or an array `(r,)`, `C+(r,)`, in sampling also `W+C+(r,)`, on a tangent's `to_dense` `K+C+(r,)`. The grammar has no string literal and no alternatives by rank, so this stays Python. The prototype's `broadcast` tag accepts three shapes the library refuses.
2. **`r0` and `rd` outside a sequence are new symbols**, not `r_i[0]`. An open-leg value with `r0=2` matched a T3 with `r0=3`. Missing: an axis that indexes a family at a fixed position.
3. **"Open or of size 1"** depends on an argument's value and one family member: a match plus four lines. Open legs add conditional axes, `[(r0,)]` in 90 comments, which do not parse; the workaround is one pattern per open/closed combination.
4. **Uniform: every solved size is a padded width.** Real ranks, leg sizes, equal `shape` tuples and a `PackedVectors`' mode sizes are values. A closing vector has the leg's real length, so the pattern `(r,)` accepts what the library refuses and refuses what it accepts. The match checks the container only, which is what the uniform `validate`s already do.
5. **No alternation.** Ragged-or-uniform functions, the kind, manifold frame or corewise point, and optional tuples are all dispatched in Python; the engine's entry has 12 combinations.
6. `G_dot`'s bond family changes basis at its last member.
7. 148 comment lines now write `nD[i]`, which the parser refuses.

**How much the first `contract` call covers**
- 14 of 288 public algebra functions call `contract` directly, none in sampling; most of algebra is `'...'` einsums.
- On one that does (`t3_precompute_inner_product_sweep`), of 10 wrong inputs a one-line match refuses: 2 get `contract`'s own message, 4 numpy's, 1 an `IndexError`, and 3 return a result (a size of 1 twice, a length mismatch once).
- `contract`'s size errors name letters of the expanded string (`Size of label 'd'`).
- The solver is not reusable as it stands: one-letter names, it raises on an undetermined split, and it returns an arbitrary split for groups that travel together (`{'K': 3, 'C': 0}`). Its elimination core could be lifted out.

**Surprises and wrong assumptions**
- No `contract` call in the library passes `len_X=`, and `GroupLengths` is built once, where `W` includes the open legs, so the match's value would be wrong. "The body stops re-deriving" rests on stack reads: of 1,295 size reads, at most 50% read an argument of a public function and 23% read intermediates.
- `t3_inner_product` does check stacks and open legs today. What a match adds: `N[1] = 1` in one operand returns a number today.
- Demos: 3 of 9 run unchanged, 6 fail on moved modules. With paths patched 5 run; `demo_validate_and_jit` fails because its silent-answer example now raises. That call is still silent when the bond at the cut has size 1. The replay's "today" column is recorded constants, not re-run.

---

# Full report: the shape-pattern prototype against the library as it is today

Repo `/home/nick/repos/T3Toolbox`, branch `graded-messages`, HEAD `74f6bc35`, 2026-12-14. Everything is under `/tmp/claude-1000/s/175156383156/scratchpad/scout3/`:

| folder | what |
|---|---|
| `proto/` | the prototype, copied unchanged from `dev/validator/prototype/` |
| `proto_fixed/` | the same with import paths only patched (a `sed`) |
| `work/` | my scripts; `work/patterns_today.py` is the draft of today's patterns |
| `out/` | every output quoted here |

Each claim is marked **[ran]** (a script here produced it) or **[read]** (from source or docs, not run). All runs are numpy.

## 0. The table: today's objects and their patterns

Patterns are in the plan's grammar as the prototype reads it. Instances: `C=(2,)`, `K=(3,)`, `W=(4,)`, all ranks and mode sizes distinct, T3 legs `r0=5, rd=8`, and a frame built by hand with `rL=(5,6,7,8)`, `rR=(9,10,11,12)`, `nD=(13,14,15)`, `nU=(16,17,18)`, so both sizes at each end differ. Messages are in `out/match_objects.txt` and `out/match_sampling.txt`.

| object (`.data`) | pattern | matched | refused a wrong one | what the grammar does not say |
|---|---|---|---|---|
| `TuckerTensorTrain` `(tucker_cores, tt_cores)` (`tucker_tensor_train.py:322,340`) | `len=d, elm_shape=C+(ni,Ni)`; `len=d, elm_shape=C+(ri,ni,r(i+1))` | yes [ran] | broken bond, 2/3 cores, one core unstacked [ran] | nothing: legs are `r_i[0]`, `r_i[d]`, unconstrained. `d >= 1` is one line of Python (the match accepts `d = 0`) |
| `T3Frame` `(D, U, L, R)` (`tangent_vectors.py:124-127`) | the plan's `FRAME`, unchanged | yes [ran] | `U[0]` left leg in the wrong basis [ran] | nothing. The two sizes at each end are four solved values `rL_i[0], rR_i[0], rL_i[d], rR_i[d]` |
| `T3BasePoint` `(frame.data, (Vc, Hc))` (`:870-871`) | `FRAME` + `Vc: C+(nUi,Ni)`, `Hc: C+(rLi,nDi,rR(i+1))` | yes [ran] | centers with a `K` stack [ran] | nothing structural |
| `T3Tangent`, `T3Cotangent` `(frame.data, (V, H))` (`:1201-1202`) | `FRAME` + `V: K+C+(nUi,Ni)`, `H: K+C+(rLi,nDi,rR(i+1))` | yes, `s.K=(3,)`, `s.C=(2,)` [ran] | `H[1]` right leg in `rL`; a `C` axis of 1 [ran] | vector against covector (one pattern for both classes; the plan says so) |
| coordinates alone | the same | yes: `s['K+C']=(3,2)`; `s.K` raises and names `len_K`, `len_C` [ran] | | as the plan's 3.4 |
| `T3CorewiseTangent/Cotangent` `(dB, dG)` (`corewise_vectors.py:86`) | alone `S+(ni,Ni)`, `S+(ri,ni,r(i+1))`; beside the point `K+C+...` with `T3` | yes [ran] | wrong Tucker rank; a point with another `r0` [ran] | vector against covector |
| `T3Weights` (`tucker_tensor_train.py:5165-5166`) | `len=d, elm_shape=C+(ni,)`; `len=d+1, elm_shape=C+(ri,)` | yes [ran] | `d` TT weights [ran] | weights of stack `()` over a stacked train: the library takes them, the exact pattern refuses [ran] (the plan's known exception, 3.2) |
| `T3FrameWeights` (`tangent_vectors.py:2036-2039`) | four `len=d` families `C+(nDi,)`, `C+(nUi,)`, `C+(rLi,)`, `C+(rR(i+1),)` | yes [ran] | | |
| `UniformTuckerTensorTrain` `(B, G, shape, masks)` (`uniform_tucker_tensor_train.py:451-454`) | `(d,)+C+(n,N)`; `(d,)+C+(r,n,r)`; `len=d`; masks `HOST bool, (d,)+C+(n,)`, `HOST bool, (d+1,)+C+(r,)` | yes [ran] | float mask, mask of `d` rows, `shape` of length 2 [ran] | every size it solves is a padded width; real ranks, leg sizes and `0 <= shape[i] <= N` are values (2.4) |
| `UT3Frame` `(D, U, L, R, shape, masks)` (`uniform_tangent_vectors.py:155-160`) | `(d,)+C+(nD,N)`, `(d,)+C+(rL,nU,rR)`, `(d,)+C+(rL,nD,rL)`, `(d,)+C+(rR,nD,rR)`, `len=d`, four `HOST bool` masks | yes [ran] | | the same |
| `UT3BasePoint`, `UT3Tangent`, `UT3Cotangent` (`:816`, `:1145`) | frame + `(d,)+C+(nU,N)`, `(d,)+C+(rL,nD,rR)` (centers) or `(d,)+K+C+...` (coordinates) | yes [ran] | coordinates packed at other widths than the frame [ran] | the same; "read through the frame's masks" is not a shape |
| `UT3CorewiseTangent` `(dB, dG, shape, masks)` (`corewise_vectors.py:410-412`) | `(d,)+K+C+(n,N)`, `(d,)+K+C+(r,n,r)`, `len=d`, masks | yes, `K`/`C` split read off the masks [ran] | | the same |
| `UT3Weights` (`uniform_tucker_tensor_train.py:1864-1866`) | `(d,)+C+(n,)`, `(d+1,)+C+(r,)`, masks | yes [ran] | | |
| input jets, ragged | `len=d, elm_shape=F_in_i+W+(Ni,)`, `given={'len_F_in': m}` | yes, also jet sizes that differ per mode [ran] | another `W`, another `N[1]` [ran] | the known trap: with `len_F_in=0` jets pass as `W=(2,4)` [ran] |
| input jets, packed | `shape=(d,)+F_in+W+(N,)` | yes [ran] | a ragged list given [ran] | mode sizes: a `PackedVectors` of sizes `(9,10,10)` matches a tensor of shape `(9,10,11)`; the library refuses it [ran] |
| `PackedVectors` `(array, mode_sizes)` (`:121-122`) | `shape=(d,)+lead+(N,)`; `len=d` | yes [ran] | | `0 <= N_i <= N` is a value |
| entries index | ragged `int, len=d, elm_shape=W`; packed `int, shape=(d,)+W` | yes [ran] | float member, bool member [ran] | nested lists are taken by the library and refused by the pattern [ran] (plan section 7: match after normalizing) |
| value `z`, legs closed | the plan's `Z[kind]` | yes, three kinds [ran] | | |
| data `y` | `F+W+~C+(Ni,)`, `F+W+~C`, `W+~C` | yes [ran] | a `W` axis of 1; mixed size-1 patterns across the `d` arrays [ran] | |
| full weight; block weight | `F+~W+~C+(Ni,)` etc.; probe `(d,)+F`, apply `F`, entries `()` | yes [ran] | wrong `F` [ran] | |
| value with open legs | one pattern per (left open, right open): `F+W+[K]+C+(r0,)+(Ni,)+(rd,)`, ... | yes, 9 of 9 [ran] | **no**: an open value of `r0=2` matched against a T3 of `r0=3` [ran] | a conditional axis; `r0` tied to `r_i[0]` (2.1, 2.3) |
| `left_boundary=`, `right_boundary=` | none in the grammar; three workarounds in 2.2 | (a) and (b) agree with the library [ran] | | the union `'ones' \| None \| array`, alternatives by rank, `r0` |

Edge weights are still present (four classes). `RaggedOrPacked` is a `TypeVar` (`backend/base/common.py:81`), used in `common` (three functions) and `jets.py:1069-1076`.

## 1. Does the prototype still run?

| script | unchanged copy | with import paths patched |
|---|---|---|
| `demo_extras`, `demo_public_use`, `demo_variations_stack` | run; output identical to the saved `.out.txt` [ran]. They use no library module | |
| `demo_basic`, `demo_messages` | `ModuleNotFoundError: t3toolbox.backend.t3_constructors` [ran] | run; identical to saved output but for timings [ran]. `fv_conversions.t3_orthogonal_representations` now returns `(frame, centers)`; the demos read the second as "variations", which fits by shape (`K = ()`) |
| `examples_before_after` | `ModuleNotFoundError: t3toolbox.backend.packing` [ran] | runs; one line differs: `t3_inner_product(d=3, d=2)` "today" is now a `ValueError` where the saved output says "ok, shape ()" [ran] |
| `replay_extras`, `replay_mistakes` | `ModuleNotFoundError` [ran] | run; the verdict lines of `replay_mistakes` are identical to the saved output. The 62 differing lines are the prototype's own message format: the saved outputs predate the two-sided "disagree" message and the order hint [ran] |
| `demo_validate_and_jit` | `ModuleNotFoundError` [ran] | **still fails**, at its line 82: it prints `float(t3_inner_product(x, y2))` for `d=3` against `d=2`, and that call now raises `ValueError: dimensions in operand 0 for collapsing index 't' don't match (2 != 1)` (`backend/algebra/t3_linalg.py:235`). The jit and vmap parts before it run [ran] |

Two things to know when reading the plan's evidence:
- `replay_mistakes.py` does not call the library for its "today" column: each mistake's class and message are constants in the script (`replay_mistakes.py:62-66`). "5 silently wrong, about 20 opaque" is a record of 2026-12-03, not re-measured. [read]
- The flagship silent answer changed. `t3_inner_product` now closes the legs first (`t3_linalg.py:203-204`) and ends in a trace (`:235`), so the demo's case raises an opaque error. It is still silent when `x`'s bond at the cut has size 1: ranks `(2,3,1,3)` against a `d=2` operand returns `-9.146` [ran, `out/probe_misc.txt`]. The frontend `x.inner(y)` refuses it by shape.

## 2. What the grammar cannot say, or says only with a workaround

### 2.1 The first and last bond have no name outside a sequence
Inside a T3's pattern the legs are `r_i[0]` and `r_i[d]`, any size, and that part is right as it stands. The gap is every other argument that carries a leg: a boundary vector `(r0,)`, an open-leg value `W+C+(r0, rd)`, a transpose's `c`. There `r0` parses as a new plain symbol:

```
OK   an axis naming the first bond: shape=(r0,)     keys=['r0', 'r_i']        <- two unrelated variables
OK   open apply value against a T3 of r0=3          r0=2, r_i=(3, 3, 4, 3)    <- a wrong instance, accepted
REFUSED shape=(r[0],)   SyntaxError: cannot read the axis 'r[0]'
REFUSED shape=(r(d),)   SyntaxError: cannot read the axis 'r(d)'
```
[ran] **Missing:** an axis term that indexes a family at a fixed position, `r[0]`, `r[d]` (for frames `rL[0]`, `rR[d]`). The grammar has `NAME 'i'` and `NAME '(i+1)'` only. **Workarounds:** a line of Python (`s.r0 == s.r_i[0]`), or two matches with `given={'r0': s.r_i[0]}`.

### 2.2 A boundary argument is not a shape
280 function definitions take `left_boundary` [ran, an AST count, `out/boundary_params.txt`]:

| what the argument accepts (annotation and comment) | frontend | algebra | sampling | reference |
|---|---|---|---|---|
| an array `(r,)`, `C+(r,)` or `W+C+(r,)`; `None`; `'ones'` | 36 | 0 | 37 | 0 |
| no array: `None` or `'ones'` only (the metric and the gauge) | 58 | 11 | 0 | 0 |
| an array `(r,)` or `C+(r,)`; `None`; `'ones'` | 22 | 27 | 0 | 0 |
| uniform: an array `(k,)` or `C+(k,)`, `k` the leg's real slots | 14 | 16 | 0 | 0 |
| an array `(r,)`, `C+(r,)` or `K+C+(r,)` (a tangent's `to_dense`) | 2 | 1 | 0 | 0 |
| an array `(r,)` or `W+(r,)` (the dense reference has no `C`) | 0 | 0 | 0 | 39 |
| unannotated overload bodies; "only whether it is None is read"; no shape stated | 11 | 5 | 1 | 0 |

What the library takes, on a T3 with `C=(2,)`, `W=(4,)`, `r0=2` [ran]: `to_dense` and `inner` take `(r0,)` and `C+(r0,)` and refuse `W+C+(r0,)`; `apply` takes all three; both refuse `(1, r0)`, `(1,)` and `W+(r0,)`. A tangent's `to_dense` takes `K+C+(rL0,)` [ran]. The checks are `tt_boundary_vector` (`backend/algebra/tt_operations.py:53-77`), `ut3_boundary_vector` (`backend/algebra/ut3_masking.py:117-143`) and the engine's `_check_boundary` (`backend/sampling/sampling_variables.py:1641-1656`), each an exact membership test.

The grammar lacks three things at once: the literal `'ones'` (a string given to a pattern is a `TypeError` [ran]); alternatives by rank, which is the "numpy-style broadcasting (axes absent)" ruled out in 3.2; and `r0` (2.1). Three ways to say it, all run:

| way | size | agrees with the library? |
|---|---|---|
| (a) a group of its own, `'shape=Bl+(rl,)'`, then `s.rl == s.r_i[0]` and `s.Bl in ((), s.C, s.W+s.C)` | 1 pattern + 4 lines per side | yes, 6 of 6 shapes |
| (b) two matches; Python picks one of three patterns by `ndim`; the second is given `r0`, `C`, `W` | 2 matches + a dict | yes, 5 of 5 |
| (c) the prototype's `broadcast` tag (already out of the language) | 1 pattern, 2 matches | **no**: accepts `(1, r0)`, `(1,)` for `r0=2`, and `W+(1,)+(r0,)` |

So the boundary arguments stay hand-written at 241 functions, or become one shared helper that is not a pattern, which is roughly what `tt_boundary_vector` already is.

### 2.3 "This leg is open or of size 1"
It depends on the value of an argument (`None` or `'ones'`) and one member of a family. A literal `1` in an `elm_shape` applies to every element, so it cannot say "element 0 only" [ran]. It is a match and four lines:

```python
s = match_shapes('inner', v=(v.data, TANGENT))
for side, b, size in (('left', left_boundary, s.rL_i[0]), ('right', right_boundary, s.rR_i[s.d])):
    if b is not None and size != 1:
        raise ValueError(...)
```
[ran: refuses `'ones'` on legs `(2, 3)` and passes `None`, as `MANIFOLD.inner` does.] This agrees with the tiers page: it is a precondition of a function, and the object's match rightly knows nothing of it. On the uniform layer the size is the number of real slots, which the match cannot supply (2.4).

Related: an open leg adds an axis to the value, `F+W+[K]+C+[(r0,)]+(Ni,)+[(rd,)]` (90 signature comments write it so [ran, grep]). The grammar's `[G]` is for a group; a bracketed axis does not parse [ran]. Workaround: one pattern per (left open, right open), 4 per kind, 12 in all.

### 2.4 Uniform masks: the match sees the padding
A uniform object matches [ran], and every size returned is a padded width: `s.n=15, s.N=21, s.r=8` where the real TT ranks are `(5,6,7,8)`. `s` has no `N_i` and no real rank. What today's code checks on the uniform layer that lives in values (`out/match_sampling.txt`, `out/uniform_legs.txt`):

| rule | library [ran unless marked] | a pattern [ran] |
|---|---|---|
| a closing vector has the leg's real length (`docs/boundary_legs.md:313`) | takes length 2, refuses the padded 4 | `(r,)` does the opposite. With `given={'k0': ...}` it works, `k0` read from the mask's values by hand |
| an open leg between two operands: real lengths agree, padded widths need not (`:318`) | takes real `2, 2` at padded `4, 6`; refuses real `2, 3` | one `r` for both refuses the good pair; own `r`, `ry` accepts the bad pair |
| two uniform operands have one `shape` | refuses `(9,10,11)` against `(9,10,10)` at one padded `N` | accepts: `shape` is `len=d` |
| a `PackedVectors` belongs to this tensor | refuses | accepts |
| `0 <= shape[i] <= N` | refuses | one line of Python |
| one real length across a stack; masks agree slot by slot at a seam | [read] `docs/boundary_legs.md:319-323` | not expressible |

So for a uniform function the match checks the container: number of axes, `d`, `C`, `K`, and that the padded widths within one object agree. That is what `UniformTuckerTensorTrain.validate` and `UT3Frame.validate` check today, and no more. The mathematical content is in the masks and the `shape` tuple.

A smaller consequence: two uniform objects made from one ragged frame need not share padded widths. `UT3Frame.from_t3frame` pads `rL` to `max(left_ranks + (right_ranks[d],))`; `UT3Tangent.from_t3tangent` and `UT3BasePoint.from_t3basepoint` pad to `max(left_ranks)`: `12` against `8` on my frame, `5` against `3` on the example of `docs/boundary_legs.md` [ran, `out/widths.txt`, `out/widths2.txt`]. The numbers agreed in the two checks I ran (`apply` and `to_dense`, open legs). A pattern that shares `rL` across two uniform arguments would refuse that pair.

### 2.5 No alternation: the pattern is chosen in Python
The matcher takes one pattern per argument. Today's functions branch on more than the plan's `Z[kind]`:
- ragged or uniform in one function: `t3_precompute_inner_product_sweep` (`t3_linalg.py:816-870`), `t3_to_dense_chain`, `t3_absorb_tucker_into_tt`, the zippers, `tt_squash_tails`; 25 signature comments carry `ragged:` / `uniform:` labels [ran, grep];
- the engine's entry: kind (3) by layout (2) by manifold frame or corewise point, with `centers`, `coordinates`, `core_directions`, `y`, both weights and `held` each optional (`sampling_variables.py:2425-2467`);
- open legs (2.3).

A `Struct` cannot be `| None` in the prototype, so optional tuple arguments are assembled in Python too.

### 2.6 A family that changes basis at its last member
`G_dot[i]` has the shape of the point's TT core, `(rG_i, nD_i, rG_(i+1))` with `rG = rL[:-1] + rR[-1:]` (`sampling_variables.py:1318`). Workaround: a family `rG` of its own and one line, `s.rG_i == s.rL_i[:-1] + s.rR_i[-1:]` [ran: agrees with the engine on a good and a bad `G_dot`]. On the uniform layout `G` is "read in L's padded width" (`:1308`, `:2402-2422`), a rule about masks.

### 2.7 The notation in the code has moved
The redesign's files write families as `nD[i]`, `rR[i+1]`: 148 comment lines in 13 files [ran, grep]. It is a third spelling beside `Ni` and the prototype's `N_i`, and the prototype refuses it [ran]. Also not parseable today: `(r0,) | C+(r0,) | W+C+(r0,)` (111 comments), `shape=(r0,) or stack_shape+(r0,)` (82), `[(r0,)]` (90), `dtype=bool, (d,)+C+(nD,)`. The plan's counts in 3.6 predate all of these.

### 2.8 What fits without change
For the ragged objects the plan's patterns are still right, with "variations" renamed. The tie between a frame and what sits in its slots gives a good message:

```
T3Tangent: v.coordinates.H[1] and v.frame.U[1] disagree on rR[2].
    v.coordinates.H[1]  has shape (3, 2, 6, 14, 7)  so rR[2] = 7   [len=d, elm_shape=K+C+(rLi,nDi,rR(i+1))]
    v.frame.U[1]        has shape (2, 6, 17, 11)    so rR[2] = 11   [len=d, elm_shape=C+(rLi,nUi,rR(i+1))]
```
[ran] `~C` and `~W` reproduce `packing`'s rule, including the refusal of mixed size-1 patterns [ran].

## 3. Today's checking beside the match, for five functions

Same inputs for both, `out/compare_checks.txt` [ran]. Lines are non-blank lines of checking code.

| | today | with a match | same verdicts? | the message |
|---|---|---|---|---|
| (a) `TuckerTensorTrain.validate` (`tucker_tensor_train.py:919-975`) | 48 | 3 | 11 of 11. On two the match is better typed: a core given as a list is `AttributeError: 'list' object has no attribute 'shape'` today; `tt_cores` given as one array is reported today as a rank mismatch | about equal; the match names the index, today shows both rank tuples whole |
| (b) `T3Tangent.validate` = `T3Frame.validate` (`tangent_vectors.py:381-475`) + `_check_coordinates` (`:1134-1164`) | 81 + 23 + 4 | 1, plus the `isinstance` check | 11 of 11 | mixed. Better for a wrong basis and for "(H, V) given out of order". Worse for a stack: today `the coordinates have the stack (); it must be K + the frame stack C = (2,)`; match `coordinates.V[0] has shape (6, 9), 2 axes: the wrong number for its contract, where C has 1 (from the arguments before it)` |
| (c) `UniformTuckerTensorTrain.validate` (`uniform_tucker_tensor_train.py:522-556`) | 30 | 3 | 9 of 9 | less. Today prints every size; `UT3Frame.validate` (23 lines, `uniform_tangent_vectors.py:530-561`) prints the table of nine shapes with `<-- Bad` marks. The match names the first disagreement only |
| (d) `t3_inner_product` (`t3_linalg.py:185-236`) | 9 of its own: open-leg sizes (`:205-209`), equal stacks (`:218-221`) | 1; the 5 open-leg lines stay | **more.** Of 12 inputs: 4 opaque numpy errors become refusals naming the argument; 1 silent answer becomes a refusal (`N[1] = 1` in `y` broadcasts through the `'...'` einsum and returns a number today); the rest agree | today's own two are short (`stack_shape mismatch: (2,) vs (1,)`); the rest are numpy's |
| (e) the engine's entry: `_read_K` (`sampling_variables.py:1232-1272`), `_check_stacks` (`:1338-1433`), `_read_setting` (`:1275-1335`) | 29 + 68 (+ 40 of derivation) | about 10 for one of the 12 combinations (ragged, probe or apply, manifold) | 13 of 14. The 14th: a sample of 2 arrays on `d=3` passes `_check_stacks` and fails later as `ragged_map: the sequences have different lengths [3, 2]`; the match refuses at entry | today's are purpose-written (`every input must have its mode size N_i, read off D[2]: w[2] has shape (4, 1), where N_2 = 11`); the match's are as informative, in another voice |

Not replaced in (e): the container checks with their fixes (`:2275-2383`, about 75 lines naming the packer and its arguments), `_check_boundary`, `_check_held`, the uniform branches, `_in_the_left_width`.

In short: (a), (b) and (c) say the same thing in far fewer lines. (d) is where the match adds something the code lacks. (e) is a real reduction for the ragged case and needs a dispatch table for the rest.

## 4. Solved values: how bodies derive sizes today

An AST scan (`work/scan_derivations.py`, `out/scan_derivations.txt`) [ran]. A site is a read of `.shape[...]`, `np.shape(...)[...]`, `.ndim`, or `d = len(...)`.

| folder | shape slice | one size | `d = len` | `ndim` | `len_X=` in a `contract` call | `GroupLengths(` |
|---|---|---|---|---|---|---|
| frontend | 49 | 97 | 2 | 48 | 0 | 0 |
| base | 21 | 12 | 0 | 13 | 0 | 0 |
| algebra | 242 | 431 | 47 | 54 | 0 | 0 |
| sampling | 48 | 63 | 11 | 69 | 0 | 1 |
| optimization | 18 | 46 | 0 | 24 | 0 | 0 |

**Two of the plan's three examples of "re-deriving" barely exist in the code.** No `contract` call passes `len_W=`, `len_C=` or `len_K=` (the only `len_P=` is `pack_vectors`' own parameter), and `GroupLengths` is built in one place (`sampling_variables.py:2798`) [ran, grep]. `ShapeMatch.lens()` and `.group_lengths()` would have one caller between them, and there the value would be wrong (N2 below).

Of the 1,295 sites outside the reference, by what is read ("public" here means the outer function's name has no leading underscore):

| | sites | share |
|---|---|---|
| an argument, in a public function (a match at entry could have it) | 652 | 50% |
| an argument, in a private helper (no match there, by the plan) | 288 | 22% |
| an intermediate computed in the body | 301 | 23% |
| `self` (frontend methods) | 54 | 4% |

The 50% is an upper bound: the scan counts a reassigned argument as an argument (N1 is one), and many "one size" reads are a single `B.shape[-1]`, no shorter as `s.N_i[i]`. My reading of the listing: the match serves the stack reads at the top of a function, and little below the first few lines.

Three where it would clearly help:

```python
# backend/sampling/apply.py:122-125   t3_apply_ambient_transpose
    nW = ww[0].ndim - 1     # probe stack rank (ww[i] is W + (Ni,))
    W  = ww[0].shape[:nW]   # probe stack
    C  = c.shape[nW:]       # frame stack (c is W + C)
    nC = len(C)
```
```python
# backend/sampling/packing.py:285-291   pack_vectors
    lead = tuple(arrays[0].shape[len_P:-1])
    for i, v in enumerate(arrays):
        if tuple(v.shape[len_P:-1]) != lead:
            raise ValueError(...)
    widths = [int(v.shape[-1]) for v in arrays]
```
```python
# backend/sampling/sampling_variables.py:1311-1317   _read_setting, the ragged branch
        d = len(D)
        ...
            F_in, W = tuple(tuple(np.shape(w)[:m]) for w in sample), tuple(np.shape(sample[0])[m:-1])
        sizes = dict(rL=_bonds(L), rR=_bonds(R), nD=tuple(np.shape(B)[-2] for B in D),
                     nU=tuple(np.shape(G)[-2] for G in U), N=tuple(np.shape(B)[-1] for B in D))
```
(its uniform branch, `:1300-1309`, would not be served).

Three where it would not:

```python
# backend/algebra/t3_linalg.py:203, 223-224   t3_inner_product
    x = (x[0], tt_squash_tails(x[1], left_boundary, right_boundary))
    ...
    r0_x = tt_cores_x[0].shape[-3]
    r0_y = tt_cores_y[0].shape[-3]
```
N1: read after the legs were closed. The entry's `s.r_i[0]` is the size before; using it here would be a bug.

```python
# backend/sampling/sampling_variables.py:2755, 2798
        inner = setting._replace(W=setting.W + tuple(size for _, size in legs))
    ...
    lens = contractions.GroupLengths(P=m, W=len(inner.W), K=len(inner.K), C=len(inner.C))
```
N2: with a leg open, the open legs run as extra sample axes, so `W` here is not the caller's `W`.

```python
# backend/algebra/t3_conversions.py:72-76   t3_to_dense_chain
        ts = T.shape[len(vs):-1]
        cs = (T.shape[-1],)
        T_a_b_c_xyz_r = T.reshape(vs + (math.prod(ts),) + cs)
        ts2 = G.shape[-2:]
```
N3: the shape of a running product, which is what most of algebra's 242 slices are. A fourth of the kind: `stack_shape, k = E_Ckr.shape[:-2], E_Ckr.shape[-2]` (`backend/algebra/ut3_masking.py:136`), a uniform leg's real slots, from mask values.

## 5. The shared solver, and what `contract` already checks

**The interface** [read, `backend/base/contractions.py:207-320`; `docs/contributor/contractions_internals.md` §3-4]:

```python
def _solve_group_lengths(subscripts, terms, out, ndims, lens) -> typ.Dict[str, int]
```
`terms` are strings of single letters, uppercase a group, lowercase an axis. Each term gives the row "sum of its groups = ndim minus its lowercase count"; each `len_G` a unit row; exact reduction over `Fraction`.

**Reusable as it stands? No; its elimination core is.**

| | `contract`'s solver | what the matcher needs |
|---|---|---|
| input | one-letter group names, a term string per operand, an output term | named groups (`F_in_i`, `lead`), a list of patterns, no output |
| a split the shapes do not pin | raises `_Underdetermined` for the whole call [ran] | a result with that group unknown, so the block is compared whole |
| groups that travel together | returns a split by choice: `{'K': 3, 'C': 0}` for `'KCi'` [ran] | must not return it: `s.K` raises |
| errors | begin `contract('...')`, say "check the operand order against the terms" | name the argument and its pattern |
| `~G`, a loose pattern | no such thing | their rows are left out |

The prototype has its own elimination (`shapespec.py:192-217`), the same algorithm. Sharing means lifting the reduction (rows in, reduced matrix and pivots out) into a small function both call; the policies on each side stay apart.

**Does `contract` raise helpfully?** On numbers of axes, yes, in its own words. On sizes it passes numpy's error through, with letters of the expanded string. A size of 1 it accepts. [ran, `out/contract_messages.txt`], string `'WCa,Caib,WCi->WCb'`:

```
1. an operand with one axis too few:
   ValueError: contract('WCa,Caib,WCi->WCb'): the operand ndims (and any supplied len_*) are inconsistent with
   the subscripts -- check the operand order against the terms.
2. a single axis disagrees (i: 5 vs 7):
   ValueError: Size of label 'i' for operand 2 (5) does not match previous terms (7).
3. a group axis disagrees (C: 2 vs 3):
   ValueError: Size of label 'd' for operand 1 (2) does not match previous terms (3).
4. a group axis of size 1 (C: 2 vs 1):          accepted -> (4, 2, 6)
```
In 3 the label `'d'` is a letter the interpreter invented for an axis of `C`; it is not in the string the author wrote. With three or more operands on numpy the message is instead `operands could not be broadcast together with remapped shapes [original->remapped]: ...`. Neither names the argument of the enclosing function.

**How much of an entry match does the first `contract` call cover?** Measured on `t3_precompute_inner_product_sweep(z, core_pair)` (`t3_linalg.py:816`): public, no check of its own, body begins with `contract('Czn,Cun->Czu', ...)`. Ten wrong inputs, each refused by a one-line match [ran]:

| today | count | which |
|---|---|---|
| `contract`'s own message (numbers of axes) | 2 | `z` unstacked; `z` given as `(tt, tucker)` |
| numpy's message, from inside a contraction | 4 | `N[1]` differs; a Tucker rank; a bond of `z`; a bond of `theta` |
| `IndexError: tuple index out of range` | 1 | `z` with `d = 2` |
| **accepted, a result returned** | 3 | `N[1] = 1` in `z`; `z` with stack `(1,)` against `(2,)`; `z` with `d = 4` |

So where a function does call `contract`, most mistakes are stopped, late and in numpy's voice, and three classes pass: a size of 1, a length mismatch, and anything in an argument the first contraction does not touch. And most public backend functions do not call it directly: 14 of 288 in `algebra`, 2 of 59 in `base`, none of 91 in `sampling` (its contraction is `jet_contract` in the private steps, behind the engine's entry checks) [ran, AST count over `__all__`]. `algebra` has 147 einsum lines against 127 `contract` lines, 69 of the latter in the two padded-frames modules [ran, grep].

## 6. Cost

`work/timing.py`, two runs [ran]. Ratios to the hand-written `validate` called on an existing object.

| | T3 (6 arrays) | T3Tangent (18 arrays) |
|---|---|---|
| `validate()` today | 1.0 | 1.0 |
| match, shapes seen before | 0.56, 0.57 | 0.48, 0.40 |
| match, new sizes on every call | 9.4, 9.3 | 10.0, 9.6 |

These agree with the plan's section 9. One detail of the prototype [read, `shapespec.py:256, 304`]: the cache of whole matches is a module-level dict that stops accepting entries at 4,096 and never evicts, so a long rank-adaptive run would end up on the slow path for good.

## 7. Where the brief rested on something that is not so

- **Group lengths for `contract(..., len_X=...)`**: there are no such call sites, and `GroupLengths` is built once (section 4).
- **`t3_inner_product` "checks nothing today"**: it checks equal stacks and open-leg sizes, and its boundary helper checks the vectors. It does not check `d`, `N_i` or the bond chains.
- **"The plan's named patterns describe the old objects"**: for the ragged objects they describe the new ones equally. What is new and unstated is the boundary arguments, open legs, and centers as a separate part.
- The replays' saved outputs are older than the prototype beside them, and their "today" column is recorded, not run (section 1).

## 8. Noticed and left alone

- `T3Weights`' docstring still says "ends `r₀=r_d=1`" (`tucker_tensor_train.py:5144`).
- A tangent's `to_dense` with a boundary vector of stack `K` only, where `K+C` is due, fails inside numpy: `operands could not be broadcast together with remapped shapes [original->remapped]: (3,2) and requested shape (3,2,2)` [ran, `out/uniform_legs.txt`].
- The uniform packers' different padded `rL` (2.4).
- `t3_inner_product` on `d=3` against `d=2` still returns a number when the bond at the cut has size 1 (section 1).
- `replay_mistakes` prints 51 caught and 6 not caught, 57 mistakes; the plan's summary says 50 of 56. I did not trace the difference.
