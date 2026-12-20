# Worked examples

Ten functions walked through with the maintainer on 2026-12-14, with `PLAN.md` as the guide. Each shows the
function as it is, how it is to be treated, and what was decided there. The sketches show the intended form; the
exact call form, the pattern names and the result's keys are settled in stage A1. Nothing here is built. The full
candidate descriptions, with today's checks and callers, are in `workshop_2026-12-14/candidates_*.md`; the record
of decisions is `workshop_2026-12-14/OUTCOMES.md`.

"Run today" means run on the tree of 2026-12-14 (`74f6bc35`) with numpy.

---

## 1. `t3_zeros`: integer arguments that carry sizes

`backend/algebra/t3_constructors.py:20`. Public; no array input.

```python
def t3_zeros(
        shape:        typ.Tuple[int, ...],       # len=d, the tensor mode sizes (N0,...,N(d-1))
        tucker_ranks: typ.Tuple[int, ...],       # len=d
        tt_ranks:     typ.Tuple[int, ...],       # len=d+1
        stack_shape:  typ.Tuple[int, ...] = (),  # leading batch axes
        use_jax:      bool = False,
) -> typ.Tuple[
    typ.Sequence[NDArray],  # tucker_cores. len=d, elm_shape=stack_shape+(ni,Ni)
    typ.Sequence[NDArray],  # tt_cores.     len=d, elm_shape=stack_shape+(rLi,ni,rR(i+1))
]:
```

Run today: `tucker_ranks` one short returns a T3 with a mode dropped; `shape` one short returns 2 Tucker and 3 TT
cores; `tt_ranks` one short is an `IndexError`; one long is ignored; `stack_shape=[2]` is a `TypeError` about
concatenating a list.

```python
def t3_zeros(
        shape:        typ.Sequence[int],         # value=(N[0],...,N[d-1]): the mode sizes
        tucker_ranks: typ.Sequence[int],         # value=(n[0],...,n[d-1])
        tt_ranks:     typ.Sequence[int],         # value=(r[0],...,r[d])
        stack_shape:  typ.Sequence[int] = (),    # value=C
        use_jax:      bool = False,
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores: len=d, elm_shape=C+(n[i], N[i])
    typ.Tuple[NDArray, ...],  # tt_cores:     len=d, elm_shape=C+(r[i], n[i], r[i+1])
]:
    s = match_types('t3_zeros', shape=(shape, MODE_SIZES), tucker_ranks=(tucker_ranks, TUCKER_RANKS),
                    tt_ranks=(tt_ranks, TT_RANKS), stack_shape=(stack_shape, 'value=C'))
    d, C, N, n, r = s['d'], s['C'], s['N'], s['n'], s['r']
    xnp, _, _ = get_backend(False, use_jax)
    tucker_cores = tuple(xnp.zeros(C + (n[i], N[i])) for i in range(d))
    tt_cores     = tuple(xnp.zeros(C + (r[i], n[i], r[i+1])) for i in range(d))
    return tucker_cores, tt_cores
```

Decided:
- An integer argument gets a pattern matched against its value, as an array's shape would be. `given` stays for
  values that need arithmetic first.
- A whole family is written `(N[0],...,N[d-1])`; the last index states the length.
- Sequence in, tuple out; the annotation says `Sequence`.
- The return's `rLi ... rR(i+1)` was one family written two ways: a comment bug, visible once the language is
  formal. (No frame or tangent code calls these constructors; coordinates are built from explicit shapes.)

The gain here is four refusals, not fewer lines.

---

## 2. `left_svd`: one array over any leading axes

`backend/base/linalg.py:236`. Public; seven callers.

```python
def left_svd(
        G0_i_a_j: NDArray, # shape=(..., ni, na, nj)
        min_rank: int = None, # 1 <= min_rank <= max_rank <= minimum(ni*na, nj)
        max_rank: int = None, # 1 <= min_rank <= max_rank <= minimum(ni*na, nj)
        rtol: float = None, # removes singular values satisfying sigma < maximum(atol, rtol*sigma1)
        atol: float = None, # removes singular values satisfying sigma < maximum(atol, rtol*sigma1)
) -> typ.Tuple[
    NDArray, # U_i_a_x, shape=(..., ni, na, r)
    NDArray, # ss_x,    shape=(.., r)
    NDArray, # Vt_x_j,  shape=(..., r, nj)
]:
```

```python
def left_svd(
        G0_i_a_j: NDArray,     # shape=stack+(i, a, j)
        min_rank: int = None,  # a floor on the kept rank x
        max_rank: int = None,  # a cap on the kept rank x
        rtol: float = None,    # tail tolerance, as in truncated_svd; requires stack = ()
        atol: float = None,    # tail tolerance, as in truncated_svd; requires stack = ()
) -> typ.Tuple[
    NDArray,  # U:  shape=stack+(i, a, x)
    NDArray,  # ss: shape=stack+(x,)
    NDArray,  # Vt: shape=stack+(x, j)
]:
    s = match_types('left_svd', G0_i_a_j=(G0_i_a_j, 'shape=stack+(i, a, j)'))
    stack, i, a, j = s['stack'], s['i'], s['a'], s['j']
    U_ia_x, ss_x, Vt_x_j = truncated_svd(G0_i_a_j.reshape(stack + (i * a, j)), min_rank, max_rank, rtol, atol)
    return U_ia_x.reshape(stack + (i, a, ss_x.shape[-1])), ss_x, Vt_x_j
```

Decided:
- "Any leading axes" is the word `stack`. The anonymous `...` is out.
- A size no input determines (`x`) may appear in a return; it must agree among the returned values.
- This helper parses, for the refusal and because the body wants the values. Not a rule for one-array helpers.
- "`rtol` given requires no stack" is a note; `truncated_svd`, which needs it, already refuses. One-off conditions
  do not enter the language.
- The comments were partly false (the code clamps `max_rank`; the `rtol` rule is `truncated_svd`'s tail rule):
  corrected as the function is converted.

---

## 3. `nu_step`: a body that is one `jet_contract`

`backend/sampling/sampling_steps.py:107`. Private; called by four rows of the engine's graph.

```python
def nu_step(
        nu_PWKCb:  NDArray,                 # the carry: the right of bond i+1, F+W+[K]+C+(rb,)
        G_Caib:    NDArray,                 # a TT core, C+(ra, n, rb): R[i] for nu, L[i] for nu_L
        xi_PWCi:   NDArray,                 # the leaf of site i, min(F_in, F)+W+C+(n,)
        *, lens, order, form,
) -> NDArray:                               # the right of bond i, F+W+[K]+C+(ra,)
    return contractions.jet_contract('Caib,PWCi,PWKCb->PWKCa', G_Caib, xi_PWCi, nu_PWKCb,
                                     lens=lens, order=order, over_orders=form)
```

Treatment: no matcher call; the string is its parse. The comments stay ("the signature comments are useful").
After the arc: `[K]` written `K`; the leaf's jet sizes a named size with a note (`F_leaf+~W+C+(n,); F_leaf =
min(F_in, F)`); the string `'Caib,P~WCi,PWKCb->PWKCa'` once `contract` is exact.

Decided:
- A step's name and space are declared by the graph's rows that call it, not in its signature.
- Jets: one number of jet axes on every operand that has `P`; sizes per operand; the return's are `order + 1`.
  Jets are forgetful. No mark for exactness; `P_in` is dropped.
- `[K]` carries nothing where `K` may simply be empty.
- The sizes stay `(ra, n, rb)` here, because `i` is also the site.

---

## 4. `tt_zipper_left_to_right`: two chains, a boundary, two forms

`backend/algebra/tt_operations.py:261`. Public. Its scan body is one `'...'` einsum.

```python
def tt_zipper_left_to_right(
        coresA:         typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rAi, ni, rA(i+1))
        coresB:         typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rBi, ni, rB(i+1))
        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(r0,) or stack_shape+(r0,)
        start:          typ.Optional[NDArray] = None,                            # Z_0 itself, shape=stack_shape+(rA0, rB0)
) -> typ.Tuple[NDArray, ...]:  # zipper matrices, len=d+1, elm_shape=stack_shape+(rAi, rBi)
```

What callers pass (a recorder over eight test files): equal stacks in most calls; chain A at `K+C` and chain B at
`C` in ten (a stacked `z` against a frame); a tuple of cores for A and a supercore for B in 45.

```python
        coresA:         typ.Sequence[NDArray],  # len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1]); ragged or uniform
        coresB:         typ.Sequence[NDArray],  # len=d, elm_shape=C+(rB[i], n[i], rB[i+1]); in coresA's form
        left_boundary:  ... = 'ones',           # 'ones' | None | (r,) | C+(r,); None or a vector needs rA[0] = rB[0]
        start:          typ.Optional[NDArray] = None,   # None | shape=K+C+(rA[0], rB[0]): Z_0 itself; then left_boundary is not read
) -> typ.Tuple[NDArray, ...]:                   # len=d+1, elm_shape=K+C+(rA[i], rB[i])
```

Decided:
- Two chains sharing `d` and `n[i]`, each with its own bond family, fit as they stand.
- The stacks are `K+C` against `C`: an extra leading stack on one operand, solved, not guessed.
- "`None` or a vector needs `rA[0] = rB[0]`" is a note and one line on the parse result.
- The form is a tag; a supercore is one array. The 45 mixed calls (from `ut3_linalg.py:465`) are a finding to
  repair, not a third case.
- The private scan body keeps its `'...'` einsum, behind its caller's parse.

---

## 5. `tv_retract`: a frame, centers, coordinates

`backend/algebra/tv_operations.py:906`. Public. It checks nothing today.

```python
    s = match_types('tv_retract', frame=(frame, FRAME), centers=(centers, CENTERS), coordinates=(coordinates, COORDINATES))
    d = s['d']
    doubled = tv_to_t3(frame, _add_point_coordinates(centers, coordinates), shared_data=shared_data)
    retracted, _, _ = ragged_t3svd.t3svd(doubled, max_tucker_ranks=s['nD'], max_tt_ranks=s['rL'][:d] + (s['rR'][d],),
                                         sharing=sharing_labels, left_boundary=None, right_boundary=None)
```

with the canonical comments

```python
        frame:        # (down, up, left, right), each len=d, elm_shapes C+(nD[i],N[i]), C+(rL[i],nU[i],rR[i+1]),
                      #   C+(rL[i],nD[i],rL[i+1]), C+(rR[i],nD[i],rR[i+1])
        centers:      # (Vc, Hc), each len=d, elm_shapes C+(nU[i],N[i]), C+(rL[i],nD[i],rR[i+1])
        coordinates:  # X, (V, H), each len=d, elm_shapes K+C+(nU[i],N[i]), K+C+(rL[i],nD[i],rR[i+1])
```

Decided:
- One call with three named patterns states the frame's own fit, the slots, and `K` over `C`.
- `K` is solved as what the coordinates' stack has beyond the frame's. The helper `_tangent_stack_split` (four
  callers), which exists only to read that, goes.
- The body no longer builds the point's cores to read their shapes. The mixed fact is visible: the point's TT ranks
  are `rL` up to bond `d-1` and `rR` at bond `d`. That family (`rG` elsewhere) is written out; no derived families.
- `shared_data` (a dataclass) is left for a sharing example. The coordinates get the space `X`; the returned T3 gets
  none.

---

## 6. `tv_to_dense`: a boundary with three stacks, legs in the return

`backend/algebra/tv_operations.py:54`. Public.

```python
        left_boundary:   ... = 'ones',   # shape=(rL0,), C+(rL0,) or K+C+(rL0,)
        right_boundary:  ... = 'ones',   # shape=(rRd,), C+(rRd,) or K+C+(rRd,)
) -> NDArray:  # dense tangent vector. shape=K+C+[rL0]+(N0,...,N(d-1))+[rRd]
```

```python
        left_boundary:   ... = 'ones',   # 'ones' | None | (rL[0],) | C+(rL[0],) | K+C+(rL[0],)
        right_boundary:  ... = 'ones',   # 'ones' | None | (rR[d],) | C+(rR[d],) | K+C+(rR[d],)
) -> NDArray:                            # shape=K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]
```

Decided, and the origin of tags:
- Whether an end is open is type information of the whole call, set by whether its boundary argument is `None`,
  and read by every bracketed leg in the signature. The matcher evaluates it first; nothing is tried both ways.
- The three vector forms differ in number of axes; the parse says which was given, and the helper `_over_stack`
  shrinks to a broadcast line.
- A boundary vector must be one of the listed forms ("fine for now"); `_over_stack`'s "any trailing part of the
  stack" goes.
- Seen: `tv_squash_tails` refuses the `K+C` form that this function accepts.

---

## 7. `probe_data_metric`: `Y*` to `Y`, two forms, two weights

`backend/sampling/jets.py:1067`. Public. Two lines of body, about 90 lines of checking in five private readers.

```python
def probe_data_metric(
        order:            typ.Sequence[int],                # F = order+1: the jet shape
        r:                RaggedOrPacked,                   # r: Y*, len=d, elm_shape=F+W+K+C+(N[i],); ragged or packed
        block_weight:     typ.Optional[NDArray],            # None | shape=(d,)+F; None is ones
        full_weight:      typ.Optional[RaggedOrPacked],     # None | len=d, elm_shape=F+~W+~K+~C+(N[i],), in r's form; None is ones
        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],   # None | a number | shape=(); None is 1
) -> RaggedOrPacked:                                        # M r: Y, len=d, elm_shape=F+W+K+C+(N[i],), in r's form
```

Decided:
- All four parts of a type appear: the name `r` (the engine's row), the space `Y*` in and `Y` out, the form tag,
  and `F` from `order` through `given`.
- The full weight's "1 or the size" is `~` per group; it replaces a 14-line positional rule.
- The function cannot tell `W` from `K` from `C`; the three are compared as one block and the function is on the
  list of unpinned splits. That is accepted here, and the comment keeps `W+K+C`, because that is what `r` is.
- A check gained: the `d` arrays of a ragged `r` agree on the stack.
- A cost: the readers' refusals are worded for the kind; generated refusals name the argument, its shape and the
  pattern. `notes=` carries a fix where one matters.

---

## 8. `tv_probe_transpose`: a `c` in `Y`, the result in `X*`

`backend/sampling/probing.py:145`. Public; `T3Frame.probe_transpose` delegates to it.

```python
        ww:  typ.Sequence[NDArray],   # input jets: P⊗V_i, len=d, elm_shape=F_in[i]+W+(N[i],)
        c:   typ.Sequence[NDArray],   # c: P*⊗V_i, len=d, elm_shape=F+W+K+C+[(rL[0],)]+(N[i],)+[(rR[d],)]
        ...
        left_boundary:   ... = 'ones',   # 'ones' | None | (rL[0],) | C+(rL[0],) | W+C+(rL[0],)
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],      # V blocks: X*, len=d, elm_shape=[W if not sum_over_samples]+K+C+(nU[i],N[i])
        typ.Tuple[NDArray, ...],      # H blocks: X*, len=d, elm_shape=[W if not sum_over_samples]+K+C+(rL[i],nD[i],rR[i+1])
]:
```

Decided:
- Both kinds of guard: the legs on the input `c` are decided by the boundary tags before `c` is matched; `[W]` on
  the return writes its flag.
- `K` is solved at the seam: `F` from `order`, `W` from `ww`, `C` from the frame, the legs from the tags; `K` is
  what is left of `c`'s shape. Today the engine computes that remainder inside, from a seed already flipped.
- A wrong `c` is refused in the name of `c`, not of the engine's `JtJp_seed` (an open finding).
- The frontend method parses too, under its own name.
- "Flipped" does not appear: nothing is flipped at this function's seams.

---

## 9. `t3_to_ut3`: the converter

`backend/algebra/ut3_conversions.py:33`. Public.

Today one letter means two things: `N[i]` a true mode size on the ragged input, bare `N` the padded width on the
output and also an argument. Every uniform object holds both.

```python
        x:  typ.Tuple,   # ragged (tucker_cores, tt_cores), each len=d, elm_shapes C+(n[i],N[i]), C+(r[i],n[i],r[i+1])
        N:  int = None,  # the pad of the mode sizes; None is max(N[i]); requires N >= max(N[i])
        n:  int = None,  # the pad of the Tucker ranks; None is max(n[i])
        r:  int = None,  # the pad of the TT ranks; None is max(r[i])
) -> typ.Tuple:          # uniform (tucker_supercore, tt_supercore, shape, masks): x's type, padded
```

Decided (agreed, with a watch item):
- A uniform object's pattern is its ragged twin's with the tag `uniform`. The family letters mean true sizes. An
  array axis written with a family is padded, at least every member. The parse returns the pads under their own
  keys, the true mode sizes from the `shape` tuple, and no true ranks.
- A mask is in the same language: `HOST bool, uniform, len=d, elm_shape=C+(n[i],)`.
- `N >= max(N[i])` is a note and the existing one-line check.
- "The padding is tricky and I can imagine possible traps": if this leads to complications in the build, stop and
  revisit (`PLAN.md` section 9).

---

## 10. `fv_require_legs_open_or_size_one`: a helper that only validates

`backend/algebra/fv_operations.py:172`. Public; 16 callers. Twenty lines: it inspects a frame's layout for its leg
sizes, then refuses an array, or `'ones'` on a wide leg.

Treatment:
- "An array is refused" becomes the boundary pattern of the metric family, `'ones' | None`, with the tailored words
  as a note.
- Finding the leg sizes becomes reading `rL[0]` and `rR[d]` from the caller's parse; the dispatch on the tuple's
  length goes, because the parse knows the form.
- What is left, "closed and wider than 1 is refused" with a message naming both ways out, is one small function
  that takes plain values and the reason as words, and also replaces `tt_require_open_or_size_one`:

```python
    require_open_or_size_one('MANIFOLD.inner', 'left', s['left_open'], s['rL'][0], why=METRIC_NEEDS_OPEN_LEG)
```

Decided:
- This precondition is not a form in the language.
- Its matcher functionality is hoisted into the callers. Thinning or removing helpers this way is a principle of
  the arc: "if helper functions start becoming unnecessary and disappearing, that is a sign that things are going
  well."
