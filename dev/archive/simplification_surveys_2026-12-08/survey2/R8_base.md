# R8: can a person read the foundations? (`t3toolbox/backend/base/`)

Read in full: `contractions.py` (977 lines), `linalg.py` (1,091), `common.py` (880), `corewise.py` (472); the docs
`docs/grouped_contractions.md`, `docs/contributor/contractions_internals.md`, the algorithm section of
`docs/pad_safe_svd.tex`; the jet reference `tests/_jet_contract_cases.py:151`. Nothing in the repo was changed. Facts
marked *(run)* were confirmed with a few-second snippet.

Summary in five lines:

- `contract` implements a clean formal language, but the specification is in **no single place**: syntax in the
  user doc, the linear system and the well-determinedness rule in the internals doc, the co-travel rule in both,
  the expansion order (which the co-travel rule silently depends on) only in the internals doc. The code's
  pipeline matches the spec's parts, except that the solver is one 114-line function doing four things, and
  `contract` repeats a dead dispatcher.
- `jet_contract` has a one-line definition (stated well in its docstring) but computes it by three regimes and two
  forms; one regime ("ride") is a special case the general product path already computes, bit for bit *(run)*.
- `linalg` mostly reads as its mathematics; **all 14** `rtol`/`atol` signature comments on the directional SVDs
  state the wrong (per-singular-value) rule *(run: the code uses the tail-Frobenius rule)*, and several other
  signature comments on the same functions are wrong.
- `common.py` holds nine kinds of thing under a docstring that names three. 281 of 303 `get_backend` calls keep
  only `xnp`; the first argument only matters at the other 22.
- `corewise` is a vector space written as ten hand-copied recursions; `corewise_dot` is
  `corewise_stack_dot(n_stack=0)` written a second time.

---

## 1. Operations

Openings = other library definitions a reader must open (shared vocabulary `contract`, `get_backend`,
`tree_contains_jax` excluded); depth = longest chain from the entry point.

| Operation | Mathematics in a line | Entry | Openings / depth | Verdict |
|---|---|---|---|---|
| grouped einsum | solve the group sizes from the operand ndims, write each group as that many fresh letters, run one einsum | `contractions.py:368` | 5 / 3 (`_expanded_subscripts` → `_solve_group_lengths` → `_co_travel_runs`; `_parse_grouped_subscripts`, `_pairwise_path`) | followable with effort: the pipeline is right, the solver is one 114-line block, the spec is spread over two docs |
| jet contraction | `out[c] = Σ_{k_1+…+k_J = c} contract(s∖P, A_1[k_1], …, A_J[k_J])`, `c` on the box (or `c = order`) | `contractions.py:740` | 10 / 3 | hard to follow: 3 regimes × 2 forms, a new role vocabulary (ride, carrier, partner, taken, scannable, flipped) |
| truncated SVD | `A = U Σ Vᵀ`; keep the smallest `r` with `‖σ[r:]‖₂ < max(atol, rtol‖σ‖₂)`, clamped to `[min_rank, max_rank]` | `linalg.py:89` | 0 / 0 | reads as the mathematics |
| left / right / up SVD of a 3-tensor | SVD of the `(ia)×j`, `i×(aj)`, `(ij)×a` matricization | `linalg.py:236, 279, 318` | 1–2 / 2 | reads as the mathematics (right/up are axis swaps around `left_svd`) |
| orthogonalize one core, push the rest into the neighbour | `G0 = U (ΣVᵀ)`, `G1 ← ΣVᵀ G1` (and mirrors) | `linalg.py:358, 404, 447, 496` | 1–3 / 3 | reads as the mathematics; signature comments wrong (§3.2) |
| pad-safe SVD | economy SVD of the padded matrix whose first `q=min(n,m)` triplets are an SVD of the real block, bitwise zero off it | `linalg.py:566` | 1 / 1 | followable with effort; *checking* it needs `docs/pad_safe_svd.tex` |
| filtered reciprocal / damped pinv | `f(σ) = σ/(σ²+ε²)`, 0 where `σ ≤ rcond·σ₁`; `M^{+ε} = V f(Σ) Uᵀ` | `linalg.py:726, 782` | 0–1 / 1 | reads as the mathematics |
| pinned completion | columns `s..s+k-1` of the sign-fixed Householder QR of `[P | S_{:k}]` | `linalg.py:857` | 1 / 1 | reads as the mathematics (the body *is* the spec) |
| pinned leading columns | leading `k` left singular vectors of `(I−PPᵀ)A`, completed against `P` | `linalg.py:940` | 2 / 2 | reads as the mathematics |
| pad-safe pinned completion | per stack element, `pinned_completion` of the real block, scattered to the selected columns, zero elsewhere | `linalg.py:1003` | 1 / 1 | followable with effort: two host permutations and a column-position formula |
| numpy or jax | `jnp` if any input leaf is a jax array, else `np` | `common.py:325` | 1 / 1 | the function reads fine; the *call-site idiom* is the cost (§4) |
| static/dynamic split of a data tuple | tree → (traced leaves, hashable skeleton) and back | `common.py:735, 764` | 1 / 1 | reads as what it is |
| coordinate inner product of core tuples | `⟨X,Y⟩ = Σ_leaves Σ_entries mask·x·y` | `corewise.py:196` | 2 / 2 | followable; the recursion is re-written in each operation |

---

## 2. `contractions.py` as the implementation of a formal language

### 2.1 The specification, as precisely as the docs and code allow

**Syntax.** A string `T1,…,Tn->T0` of ASCII letters; spaces are ignored. Exactly one `->`; `n ≥ 1` input terms,
each nonempty; the output term may be empty; no letter repeats within one term; every letter of `T0` occurs in
some input term; `...` is not allowed (`contractions.py:151-174`). A **lowercase** letter is one axis. An
**uppercase** letter `G` is a **group** of `x_G ≥ 0` axes, the same block of axes wherever `G` occurs.

**Group sizes.** For operands `A1..An` and keywords `len_G=v` (key exactly `len_` + one uppercase letter, value
through `operator.index`, `contractions.py:420-425`), the unknowns `x_G` satisfy the linear system

```
Σ_{G ∈ Ti} x_G = ndim(Ai) − #lowercase(Ti)      (one row per operand, i = 1..n)
x_G = v                                          (one row per len_G=v)
```

(`contractions.py:240-253`). A `len_G` for a group not in the string raises (`:227-230`).

**Runs.** Groups `X`, `Y` are linked when, in every term *including the output*, every `X` is immediately
followed by `Y` and every `Y` immediately preceded by `X`; a run is a maximal chain of links (`:186-204`).
Within a run, the split of the total among the members leaves the expanded string unchanged, because the
members get consecutive letters (see Meaning).

**Well-determined.** The string (with the given set of `len_` keys) is well-determined when every run's total
`Σ_{G∈R} x_G` lies in the row space of the system's coefficient matrix. This depends on the string and on
*which* `len_` keys are given, never on their values or on the ndims (`:259-303`; rationale
`contractions_internals.md` §3). **Consistent** when no reduced row reads `0 = c ≠ 0` and every pinned value is a
nonnegative integer (`:277-279`, `:291-294`, `:311-313`). Within a run, a member pinned on its own keeps its value
and the first free member takes the rest of the total (`:306-317`).

**Meaning.** Groups are written, in order of first appearance (input terms left to right, then the output), as
consecutive fresh letters: lowercase letters not used in the string, then uppercase letters not used as groups
(`:348-360`). The result is `einsum(expanded, A1, …, An)` on the operands as given; no reshape. A size-1 group
axis broadcasts as einsum does. (On numpy with three or more operands the contraction order is a greedy pairwise
path computed on the grouped string, `:431-435`, `:88-105`; this changes cost, not value.)

**`jet_contract`.** Terms may name only the groups `P, W, K, C`; `P` leads every term that has it; no input
term is `P` alone; some operand has `P` (`:573-586`). The group sizes are not solved but given whole, as a record
`GroupLengths(P, W, K, C)` with `P = m` the number of jet variables, and every operand's ndim is checked against
it (`:870-874`). An operand whose term has `P` is a polynomial in `s_1..s_m` whose coefficient at multi-index
`k` is `A[k]` (zero beyond its jet sizes); one without `P` is a constant. With box `F = order + 1`:

```
P in T0:      out[c] = Σ_{k_1+…+k_J = c} contract(s∖P, …, A_p[k_p], …)      for c in the box
P not in T0:  out    = Σ_{k_1+…+k_J = order} contract(s∖P, …, A_p[k_p], …)
```

where `s∖P` is the string with `P` deleted and the sum runs over the jet operands' multi-indices. At `m = 0`
it is one `contract` call on the string as written (`:877-878`). The test oracle that computes exactly this
definition is 40 lines (`tests/_jet_contract_cases.py:151-191`).

### 2.2 Is the specification written down in one place?

No. Each piece has a home, but no page states syntax, system, well-determinedness and meaning together:

| Piece of the spec | Module docstring (`:5-22`) | `contract` docstring (`:375-419`) | `grouped_contractions.md` | `contractions_internals.md` |
|---|---|---|---|---|
| syntax | one sentence | `->` required | §2, complete | §2, complete |
| the linear system | "solved from the operand ndims" | same | not stated | §3, complete |
| well-determined = row-space condition, string-only | no | "decided from the subscripts alone" | as a guarantee, §3 | §3, complete |
| runs (co-travel) | no | no | as a guarantee with an example (`:173-185`) | §4, complete |
| expansion order, and that runs depend on it | no | no | no | §5 gives the order; that runs *need* it is in §4's last paragraph |
| meaning (one einsum) | yes | yes | yes | §1 |

The internals page is the nearest to a specification, but it is framed as a pipeline with design history and
rationale mixed in. The module docstring spends four of its 18 lines on history (`:19-22`), repeated at
`:60-62` and `:82-84`, and the comment at `:69` says "Every grouped contraction below routes its einsum through
`_grouped_einsum`", which is false: that function has no caller (`grep`), and `contract` repeats its body
(`:429-435` vs `:118-120`).

### 2.3 Is the co-travel rule specification or implementation device?

**Specification.** It decides which strings are accepted without a `len_`: `'WKCi,Cio->WKCo'` needs none; without
the rule it would be underdetermined. The user page promises it (`grouped_contractions.md:173-185`) and a test pins
it (`TestSplitInvariance`). A reader of the code can tell, with effort: the solver docstring mentions it in its last
sentence (`:219-221`), and `_co_travel_runs`' docstring calls it "the interpreter's form of the old rule" (`:185`),
history instead of a statement.

Two things a reader cannot see from the code:

- **The rule's correctness rests on the expansion order** (`:354-360`): the members of a run get consecutive
  letters only because groups are lettered in first-appearance order. Nothing in `_expanded_subscripts` says that
  this order matters.
- **The rule is sufficient, not exact.** It recognises splits that leave the expanded *string* unchanged, not all
  splits that leave the *value* unchanged: `contract('XaY,XaY->', a, a)` raises as underdetermined, though every
  split gives the same number *(run: `len_X=0` and `len_X=1` both give 6.0)*. That is a sound choice (a syntactic
  rule a person can check), but the spec should say "the split inside a run" rather than imply "every unobservable
  split".

### 2.4 The module as it is

Public: `contract` (`:368`), `GroupLengths` (`:507`), `jet_contract` (`:740`). The 22 private and nested functions:

| # | Helper | Line, lines | What it does | Part of the spec |
|---|---|---|---|---|
| 1 | `_pairwise_path` | 88, 18 | greedy pairwise contraction path for numpy, on the grouped string | dispatch (cost only) |
| 2 | `_grouped_einsum` | 108, 13 | the numpy/jax einsum dispatch; **no caller** | dead (its body is inlined in `contract`) |
| 3 | `_parse_grouped_subscripts` | 145, 30 | split and validate the string | syntax |
| 4 | `_co_travel_runs` | 177, 28 | the runs | well-determined |
| 5 | `_solve_group_lengths` | 207, 114 | find groups, check `len_` keys, a no-group special case, build the system, exact RREF, consistency, per-run solve, split assignment | system + well-determined + consistent |
| 6 | ↳ `reduce_functional` | 281, 9 | is a functional in the row space, and its value | well-determined |
| 7 | ↳ `as_length` | 291, 4 | a value must be a nonnegative integer | consistent |
| 8 | `_expanded_subscripts` | 324, 42 | parse, count operands, solve, build the underdetermined error, assign letters, expand (cached) | orchestration + meaning |
| 9 | ↳ `expand` | 362, 2 | one term with groups replaced by letters | meaning |
| 10 | `_read_order` | 539, 17 | validate a jet shape (tuple of nonnegative ints); **used at 22 sites in 7 other modules** | jet validation |
| 11 | `_read_jet_string` | 566, 22 | parse a jet string; which terms have `P` (cached) | jet syntax |
| 12 | `_jet_roles` | 603, 37 | pick regime (ride/product/readout), carrier, pair, taken operands, scanned operand (cached) | none: cost strategy |
| 13 | ↳ `n_slots` | 616, 2 | slots of an operand inside the box | cost strategy |
| 14 | ↳ `stepped` | 619, 3 | the string with `P` deleted from the taken operands | `s∖P` |
| 15 | ↳ `first_full` | 623, 4 | first taken operand as large as the box (m = 1) | cost strategy |
| 16 | `_jet_group_lens` | 642, 7 | `GroupLengths` → `len_` keywords for the groups a string names | plumbing between two forms of one object |
| 17 | `_multi_indices` | 651, 5 | an operand's multi-indices inside the box | the sum's index set |
| 18 | `_placed_in_box` | 658, 11 | pad a block of coefficients into the box at an offset | multiplication by a monomial |
| 19 | `_shifted_up` | 671, 8 | shift coefficients up by `t`, zeros in | multiplication by `sᵗ`, truncated |
| 20 | `_jet_scan_body` | 682, 32 | memoized scan body (one compile per statics) | none: jit |
| 21 | ↳ `_jet_scan_step` | 696, 16 | one coefficient of the partner against the shifted carried jet | one term of the sum |
| 22 | `_jet_scan` | 716, 22 | coefficient 0 by one call, then `xscan` over the rest | the sum over one partner's coefficients |

Plus three private classes: `_Underdetermined` (`:141`), `_JetString` (`:558`), `_JetRoles` (`:590`).

How `contract` reads top to bottom (`:420-435`, the docstring trimmed):

```python
    lens = {}
    for key, value in group_lens.items():
        if not (len(key) == 5 and key.startswith('len_') and key[4].isupper()):
            raise TypeError(f"contract() got an unexpected keyword argument {key!r} -- group "
                            f"lengths are passed as len_<GROUP LETTER>, e.g. len_W=2.")
        lens[key[4]] = operator.index(value)
    ndims = tuple(op.ndim for op in operands)
    expanded = _expanded_subscripts(subscripts, ndims, tuple(sorted(lens.items())))

    use_jax = tree_contains_jax(operands)
    xnp, _, _ = get_backend(True, use_jax)
    if use_jax or len(operands) <= 2:
        return xnp.einsum(expanded, *operands)
    # the pairwise path is computed on the GROUPED string: ...
    return xnp.einsum(expanded, *operands, optimize=list(_pairwise_path(subscripts.replace(' ', ''))))
```

The top level is good: read keywords, expand (cached), einsum. Its last five lines are `_grouped_einsum`
(`:118-120`) inlined; `get_backend(True, ...)` picks `is_uniform=True` for no reason the reader can see.

The solver, the heart (`:222-320`, condensed only where marked):

```python
    groups = []
    for t in terms + (out,):
        for ch in t:
            if ch.isupper() and ch not in groups:
                groups.append(ch)
    unknown = set(lens) - set(groups)
    if unknown: raise ValueError(...)
    n = len(groups)
    col = {g: j for j, g in enumerate(groups)}
    if not groups:                                     # special case: no groups
        for t, nd in zip(terms, ndims):
            if nd != len(t): raise ValueError(...)
        return {}

    rows = []   # (coeffs: list of Fraction, rhs: Fraction)
    for t, nd in zip(terms, ndims):
        coeffs = [Fraction(0)] * n
        n_single = 0
        for ch in t:
            if ch.isupper(): coeffs[col[ch]] = Fraction(1)
            else:            n_single += 1
        rows.append((coeffs, Fraction(nd - n_single)))
    for g, v in lens.items():
        coeffs = [Fraction(0)] * n
        coeffs[col[g]] = Fraction(1)
        rows.append((coeffs, Fraction(v)))

    inconsistent = ValueError(...)
    mat = [coeffs + [rhs] for coeffs, rhs in rows]
    pivots = []     # (row, col)
    r = 0
    for c in range(n):                                  # exact RREF
        piv = next((i for i in range(r, len(mat)) if mat[i][c] != 0), None)
        if piv is None: continue
        mat[r], mat[piv] = mat[piv], mat[r]
        f = mat[r][c]
        mat[r] = [x / f for x in mat[r]]
        for i in range(len(mat)):
            if i != r and mat[i][c] != 0:
                k = mat[i][c]
                mat[i] = [x - k * y for x, y in zip(mat[i], mat[r])]
        pivots.append((r, c))
        r += 1
    for row in mat:
        if all(x == 0 for x in row[:n]) and row[n] != 0:
            raise inconsistent

    def reduce_functional(f):   # -> (determined: bool, value: Fraction)
        ...                     # reduce f against the pivot rows, accumulating the value
    def as_length(value):       # a solved value must be a nonnegative integer
        ...

    runs = _co_travel_runs(terms + (out,), tuple(groups))
    lengths = {}
    undetermined_runs = []
    for run in runs:
        total_f = [Fraction(1 if g in run else 0) for g in groups]
        det, total = reduce_functional(total_f)
        if not det:
            undetermined_runs.append(run); continue
        total = as_length(total)
        known = {}
        for g in run:
            det_g, val_g = reduce_functional([Fraction(1 if h == g else 0) for h in groups])
            if det_g: known[g] = as_length(val_g)
        remainder = total - sum(known.values())
        if remainder < 0: raise inconsistent
        free = [g for g in run if g not in known]
        for j, g in enumerate(free):
            lengths[g] = remainder if j == 0 else 0
        lengths.update(known)
    if undetermined_runs:
        raise _Underdetermined(undetermined_runs)
    return lengths
```

What a person meets (tests 3–7): the function does four separable mathematical things (state the system;
row-reduce it; decide which functionals are pinned; assign run members) plus validation, in one body. The system,
the one line of the spec a reader most wants to see, takes 13 lines of index bookkeeping (`:240-253`). The
no-groups special case (`:233-238`) is a case the general system already handles: with no unknowns every row
reads `0 = ndim − #lowercase`, and the consistency check raises; only the message differs. The underdetermined
error is raised as an internal exception and turned into the user error one function up (`:336-346`), so the
error text and the condition live in different functions.

### 2.5 Sketch: the module organised as the specification

Full language and the exact solver kept; every keyword and error kept (messages abbreviated here).

```python
"""The grouped-einsum language: contract('WCa,Caib,WCi->WCb', *operands, len_W=...).

Syntax. 'T1,...,Tn->T0', ascii letters, spaces ignored: n >= 1 nonempty input terms and one output term
(possibly empty); no letter twice in a term; every letter of T0 in some input term; no '...'.
A lowercase letter is one axis; an uppercase letter G is a group of x_G >= 0 axes.

Group sizes. For operands A1..An and keywords len_G=v:
    sum_{G in Ti} x_G = ndim(Ai) - #lowercase(Ti)      i = 1..n
    x_G = v                                           each len_G=v
A run is a maximal chain G1 G2 ... of groups that, in every term (T0 included), occur only as the
consecutive block G1 G2 ... . The string is determined when each run's total lies in the row space of
the system (so it depends on the string and on which len_G are given, never on the ndims); consistent
when the solution is a nonnegative integer. A member of a run pinned on its own keeps its value; the
first free member takes the rest of the total (any split gives the same einsum, see Meaning).

Meaning. Write each group G as x_G fresh letters, groups in order of first appearance (so a run's
letters are consecutive); the result is einsum of that string on A1..An as given.
"""

def contract(subscripts, *operands, **group_lens):
    lens = _group_lens_from_keywords(group_lens)                 # len_W=2 -> {'W': 2}; TypeError otherwise
    ndims = tuple(A.ndim for A in operands)
    expanded = _expanded_subscripts(subscripts, ndims, tuple(sorted(lens.items())))
    return _einsum(expanded, operands, grouped=subscripts.replace(' ', ''))


@functools.lru_cache(maxsize=None)
def _expanded_subscripts(subscripts, ndims, lens_items) -> str:
    terms, out = _parse_grouped_subscripts(subscripts)                        # Syntax
    if len(terms) != len(ndims):
        raise ValueError(...)
    groups = _groups_in_order(terms + (out,))
    rows = _group_size_equations(terms, ndims, dict(lens_items), groups, subscripts)  # the system
    runs = _co_travel_runs(terms + (out,), groups)                            # the totals to pin
    lengths = _solve_group_lengths(rows, runs, groups, subscripts)
    return _expand(terms, out, lengths, subscripts)                           # Meaning


def _group_size_equations(terms, ndims, lens, groups, subscripts):
    '''One row per operand: its groups' axis counts sum to its ndim minus its lowercase count. One row per len_G.'''
    if set(lens) - set(groups):
        raise ValueError(...)                                                 # len_G for an absent group
    rows = [([Fraction(g in t) for g in groups], Fraction(nd - sum(ch.islower() for ch in t)))
            for t, nd in zip(terms, ndims)]
    rows += [([Fraction(g == h) for g in groups], Fraction(v)) for h, v in lens.items()]
    return rows


def _solve_group_lengths(rows, runs, groups, subscripts):
    '''Each run's total from the system, exactly. Raises when a total is not pinned (naming the runs and the
    len_G that would pin them), or when the system has no nonnegative integer solution.'''
    R, pivots = _row_reduced(rows, subscripts)            # exact RREF over Fractions; raises on a row 0 = c != 0
    lengths, undetermined = {}, []
    for run in runs:
        total = _pinned_value(R, pivots, [Fraction(g in run) for g in groups])
        if total is None:
            undetermined.append(run)
            continue
        known = {}
        for g in run:
            value = _pinned_value(R, pivots, [Fraction(h == g) for h in groups])
            if value is not None:
                known[g] = _nonnegative_int(value, subscripts)
        rest = _nonnegative_int(total, subscripts) - sum(known.values())   # raises if negative
        free = [g for g in run if g not in known]
        for j, g in enumerate(free):
            lengths[g] = rest if j == 0 else 0
        lengths.update(known)
    if undetermined:
        raise ValueError(_underdetermined_message(subscripts, undetermined))
    return lengths


def _pinned_value(R, pivots, f):
    '''The value of the functional sum_G f_G x_G if f lies in the row space of R; None if it does not.'''
    f, value = list(f), Fraction(0)
    for r, c in pivots:
        if f[c] != 0:
            k = f[c]
            value += k * R[r][-1]
            f = [a - k * b for a, b in zip(f, R[r][:-1])]
    return value if all(a == 0 for a in f) else None


def _einsum(expanded, operands, grouped):
    '''numpy with three or more operands: the greedy pairwise path, computed on the grouped string.'''
    xnp = array_namespace(*operands)                       # see §4.3
    if xnp is np and len(operands) > 2:
        return np.einsum(expanded, *operands, optimize=list(_pairwise_path(grouped)))
    return xnp.einsum(expanded, *operands)
```

`_row_reduced` is today's `:261-279` unchanged; `_co_travel_runs`, `_parse_grouped_subscripts`, `_pairwise_path`
unchanged; `_expand` is today's `:348-365`.

Honest cost: about the same number of lines, four more top-level names (`_group_size_equations`,
`_row_reduced`, `_pinned_value`, `_einsum`), each one line of the spec. The no-groups special case goes, so a
no-group string with a wrong ndim reports "inconsistent with the subscripts" instead of "operand for term 'ab' has
ndim 3, expected 2" (a message change; keep the special case if that message is valued). Everything is inside the
cache, so no runtime or compile change. The underdetermined message moves next to its condition; the
`_Underdetermined` exception goes.

### 2.6 Does `jet_contract` read as "the same, with jet axes multiplying as truncated polynomials"?

The **docstring** does (`:748-763` is a clear statement of the definition in 2.1). The **body** does not, for a
person. It has 3 regimes × 2 forms:

| Regime (`_jet_roles`, `:628-639`) | Loop form | Scan form (m = 1, a full partner) |
|---|---|---|
| ride: one jet operand, `P` out | `:890-894` | same |
| product: ≥2 jet operands, `P` out | carrier sliced to `box − offset`, padded at offset (`:926-928`) | carrier shifted, `_jet_scan` (`:929-933`) |
| readout: no `P` out | lone operand: corner slice or zeros (`:938-944`); pair: both sliced to the ranges meeting at the corner, second flipped (`:955-963`); nothing reaches the corner: an empty-range contraction for zeros (`:971-976`) | first shifted, second flipped, `_jet_scan` (`:964-969`) |

The regimes are cost devices: which operand keeps `P` (most slots), whether a partner is scanned (one compiled
program size at every order) or looped. None of them is in the definition, and a reader must reconstruct the
definition from them. Specific findings:

- **The ride is the product with no partners.** With `taken = ()`, the product loop runs once with offset `0`,
  slices the carrier to the box and pads it: exactly `:890-894`. Forcing the product path for a ride gives a
  bitwise-identical result *(run: `'PWCa,Caib->PWCib'`, order (3,), `np.array_equal` True)*. A special case the
  general path covers.
- **Two forms of one object.** Group sizes are keywords for `contract` and a record `GroupLengths` for
  `jet_contract`; `_jet_group_lens` (`:642`) converts at every call (four sites).
- **New words.** ride, carrier, partner, taken, scannable, flipped, pair, corner, box, slots: defined in the
  comment block `:442-500`, which is 59 lines and also carries two "PART 2" planning notes (`:485-491`, `:899-900`,
  `:906-917`) that belong to `dev/`.
- **Interleaving.** Validation is 28 lines before any mathematics (`:857-884`).

Sketch (top level only; the bodies of the two branches are today's code, the ride folded in):

```python
def jet_contract(subscripts, *operands, lens, order, over_orders):
    subscripts, order, reading = _checked_jet_call(subscripts, operands, lens, order, over_orders)  # today's :857-884
    if lens.P == 0:
        return contract(subscripts, *operands, **_jet_group_lens(subscripts, lens))
    jet_sizes = ...
    roles = _jet_roles(subscripts, jet_sizes, order)
    if 'P' in reading.out:
        return _truncated_product(operands, roles, jet_sizes, order, lens, over_orders)
    return _corner_coefficient(operands, roles, jet_sizes, order, lens, over_orders)


def _truncated_product(...):
    '''out[c] = sum over the partners' multi-indices k with |k| <= c of  carrier[c - |k|] * prod_p partner_p[k_p]:
    multiplying the carrier by the monomial s^|k| shifts its coefficients up by |k|.'''
    ...   # today's :918-935; with no partners the loop runs once at offset 0 (today's 'ride')


def _corner_coefficient(...):
    '''out = sum over the others' multi-indices k of  sum_j first[j] second[order - |k| - j] * prod_p other_p[k_p]:
    the inner sum is one contraction along the jet axes against `second` flipped.'''
    ...   # today's :938-977
```

Honest cost: two more named functions with long argument lists (about six arguments threaded); the ride's
dedicated path goes, so `_JetRoles.kind` has two values. `TestStructure` counts contractions per regime and would
need its 'ride' expectation checked (the count is the same: one call). The "PART 2" notes would move to `dev/`.
Not determined: whether a reader is better served by the two-function split or by the single body with the formula
as a comment above each branch.

---

## 3. `linalg.py`

### 3.1 Each function's specification

| Function | Line | Specification | Body reads as it? |
|---|---|---|---|
| `pad_or_truncate` | 41 | per axis, `(before, after)`: positive pads, negative cuts | yes; no signature types |
| `truncated_svd` | 89 | thin SVD over leading stack axes; rank `r = max(min(K, max_rank), max(1, min_rank))`, `K` = smallest `r` with `‖σ[r:]‖₂ < max(atol, rtol‖σ‖₂)` (tail-Frobenius); `rtol`/`atol` only unstacked | yes (`:203-233`) |
| `left_svd` | 236 | SVD of the `(i a) × j` matricization; `U` left-orthonormal | yes |
| `right_svd` | 279 | SVD of `i × (a j)`; `Vt` right-orthonormal | yes (axis swap around `left_svd`) |
| `up_svd` | 318 | SVD of `(i j) × a`; `U` orthonormal over `(i, j)` | yes |
| `left_svd_pair` | 358 | `G0 = U(ΣVᵀ)`; `G0 ← U`, `G1 ← ΣVᵀ·G1` | yes |
| `right_svd_pair` | 404 | mirror: `G1` right-orthonormal, remainder into `G0` | yes (reverses both cores, calls `left_svd_pair`) |
| `up_svd_pair` | 447 | `G` orthonormal over `(i, j)`, remainder into `B` | yes |
| `down_svd_pair` | 496 | `B = UΣVᵀ`; `B ← Vᵀ` (orthonormal rows), `G ← G·UΣ` | yes |
| `_haar_sketch` | 553 | a fixed Haar-orthonormal `M×M` matrix, one per `M` | yes |
| `pad_safe_svd` | 566 | §3.3 | with the design record only |
| `filtered_reciprocal` | 726 | `f(σ) = σ/(σ²+ε²)` (`1/σ` if `ε` is None), 0 where `σ ≤ rcond·σ₁` | yes (`:773-779`) |
| `damped_pseudo_inverse` | 782 | `M^{+ε} = V f(Σ) Uᵀ`, plus `σ` | yes |
| `_check_pinned_operands` | 836 | structural checks: `k ≥ 0` int, shared `C` and `n`, `s + k ≤ n` | yes |
| `pinned_completion` | 857 | §3.3 | yes: the body is the spec |
| `pinned_leading_columns` | 940 | `pinned_completion(P, left singular vectors of (I−PPᵀ)A, k)` | yes (`:997-1000`) |
| `pad_safe_pinned_completion` | 1003 | §3.3 | with effort |

### 3.2 Signature comments that misstate the code

**The truncation rule: confirmed, all 14.** Each says `removes singular values satisfying sigma <
maximum(atol, rtol*sigma1)` (a per-singular-value cut against `σ₁`). The code is `truncated_svd`'s tail-Frobenius
rule (`:215-220`). For `diag(1, .3, .3, .3)` with `rtol=0.4`, the comment's rule keeps 1 value; `left_svd` keeps 2
*(run)*.

| Function | Lines |
|---|---|
| `left_svd` | 240, 241 |
| `right_svd` | 283, 284 |
| `up_svd` | 322, 323 |
| `left_svd_pair` | 363, 364 |
| `right_svd_pair` | 409, 410 |
| `up_svd_pair` | 452, 453 |
| `down_svd_pair` | 501, 502 |

No other file has the phrase (`grep`). Other misstatements on the same functions:

| Where | Says | Is |
|---|---|---|
| `min_rank`/`max_rank` comments of `right_svd`, `up_svd`, `right_svd_pair`, `up_svd_pair`, `down_svd_pair` (`:281-282`, `:320-321`, `:407-408`, `:450-451`, `:499-500`) | `<= minimum(ni*na, nj)` (copied from `left_svd`) | `min(ni, na·nj)`, `min(ni·nj, na)`, `min(nj, nb·nk)`, `min(ni·nj, na)`, `min(na, N)` |
| `left_svd_pair`, `right_svd_pair` return (`:367`, `:413`) | `new_G1, shape=(..., r, nb, nj)` | `(..., r, nb, nk)` |
| `right_svd`, `up_svd` (`:280`, `:286-288`, `:319`, `:325-327`) | shapes without the stack `...` | stack-aware (negative-axis swaps) |
| `up_svd` docstring (`:329` vs `:331-332`) | "middle index as rows", then "the middle index forms columns" | columns |
| `truncated_svd` docstring (`:111`) | second `min_rank:` entry | `max_rank` |

### 3.3 The three hard ones

**`pad_safe_svd`** (`:566-723`).
*Specification* (stated well at `:583-593`): for `A` (`N×M`) zero outside real rows `R` (`|R| = n`) and real
columns (`m`), `q = min(n, m)`: `A = U diag(σ) Vᵀ` with `K = min(N, M)` triplets; the first `q` restricted to the
real block are an economy SVD of it, with `U[pad rows, :q] = 0` and `Vt[:q, pad cols] = 0` exactly; `σ[q:] = 0`
exactly; no tolerance.
*Body* (55 lines, four commented steps):

```python
    Omega = xnp.asarray(_haar_sketch(M), dtype=A.dtype)
    Y_nk = xnp.einsum('...nm,mk->...nk', A, Omega)                  # padded rows bitwise zero for any Omega
    key_n = xnp.where(row_mask, 0, N) + xnp.arange(N)               # real rows first
    pr = xnp.argsort(key_n, axis=-1)
    inv_pr = xnp.argsort(pr, axis=-1)
    Qp_nx, _ = xnp.linalg.qr(xnp.take_along_axis(Y_nk, pr[..., :, None], axis=-2))
    Q_nx = xnp.take_along_axis(Qp_nx, inv_pr[..., :, None], axis=-2)
    t_x = xnp.max(xnp.abs(Q_nx) * (~row_mask)[..., :, None], axis=-2) > 0.5     # surplus columns

    B_xm = xnp.einsum('...nx,...nm->...xm', Q_nx, A)
    normA = xnp.sqrt(xnp.sum(A * A, axis=(-2, -1)))
    c = 4.0 * normA + (normA == 0.0)
    pin_block = c[..., None, None] * (t_x[..., :, None] * xnp.eye(M, dtype=A.dtype))
    W1_xk, Sa_k, _ = xnp.linalg.svd(xnp.concatenate([B_xm, pin_block], axis=-1), full_matrices=False)

    pinned_k = Sa_k > c[..., None] / 2.0
    order = xnp.argsort(xnp.where(pinned_k, -1.0, Sa_k), axis=-1)[..., ::-1]
    ...                                                             # reorder, zero dirt, U = Q W1, zero pins and tail
    W_mk = xnp.einsum('...nm,...nk->...mk', A, U_nk)                # A^T U = V diag(ss)
    ...                                                             # permuted QR of W, sign fix -> V
```

*Can a reader check it?* Each step against its comment, yes. That the steps *meet the specification*, no: that
rests on Householder QR emitting exact coordinate vectors for trailing zero rows, on the block-diagonal Gram of
the augmented core, and on the measured margin of `c = 4‖A‖_F`, all in `docs/pad_safe_svd.tex` §3 (Lemma on
permutation, Proposition "Counting", §"separation constant"). The docstring points there. This is a model of how
to document a hard primitive; I do not propose a rewrite. Not determined: why the sketch `AΩ` rather than `A`
itself (the design record says `col(AΩ) = col(A)` but, in the section I read, not why the sketch is needed).

**`pinned_completion`** (`:857-937`). *Spec*: columns `s..s+k−1` of the sign-fixed (diag `R ≥ 0`) reduced
Householder QR of `[P | S_{:k}]`, missing seeds as zero columns. Generic case: Gram–Schmidt of the seeds against
`P`. Degenerate seeds: whatever orthonormal column the reflectors choose (defined by the algorithm, which the
docstring says plainly, `:869-872`). *Body* (`:930-937`) is the spec in eight lines. A model.

**`pad_safe_pinned_completion`** (`:1003-1091`). *Spec* (from the docstring and its first doctest): per stack
element, with real rows `R`, real pins `Pm`, selected seeds `Sm`,
`Q[R, Sm] = pinned_completion(P[R, Pm], seeds[R, Sm], |Sm|)`, and `Q = 0` elsewhere. The docstring's one-line
summary says this, but in prose (`:1012-1014`); the formula above is the clearer statement.
*Body*:

```python
    A_nx = xnp.concatenate([xnp.where(rm[..., :, None] & pm[..., None, :], xnp.broadcast_to(pinned, lead + (n, s)), 0.0),
                            xnp.where(rm[..., :, None] & sm[..., None, :], xnp.broadcast_to(seeds, lead + (n, m)), 0.0)],
                           axis=-1).astype(dtype)                       # masked at entry
    big = s + m
    key_x = np.concatenate([np.where(pm, np.arange(s), big + np.arange(s)),
                            np.where(sm, s + np.arange(m), big + s + np.arange(m))], axis=-1)
    pc = np.argsort(key_x, axis=-1, kind='stable')
    pr = np.argsort(np.where(rm, 0, n) + np.arange(n), axis=-1, kind='stable')
    A_nx = xnp.take_along_axis(xnp.take_along_axis(A_nx, pc[..., None, :], axis=-1), pr[..., :, None], axis=-2)
    Q_nk, R_kx = xnp.linalg.qr(A_nx)
    sg_k = xnp.where(xnp.diagonal(R_kx, axis1=-2, axis2=-1) >= 0, 1.0, -1.0).astype(Q_nk.dtype)
    Q_nk = xnp.take_along_axis(Q_nk * sg_k[..., None, :], np.argsort(pr, axis=-1)[..., :, None], axis=-2)
    position = pm.sum(axis=-1)[..., None] + np.cumsum(sm, axis=-1) - 1
    index = np.where(sm, np.minimum(position, Q_nk.shape[-1] - 1), 0)
    return xnp.take_along_axis(Q_nk, index[..., None, :], axis=-1) * sm[..., None, :].astype(dtype)
```

*Can a reader check it?* With effort. The column key (`:1080-1083`) encodes "real pins, then selected seeds, then
the rest" as integer offsets `0, s, big, big+s`; since the sort is already stable, the category alone would do
(`0` real pin, `1` selected seed, `2` the rest) and reads as the sentence it implements. Likewise the row key's
`+ np.arange(n)` is redundant under `kind='stable'`. `position` is "the QR column of each selected seed: after the
real pins, its rank among the selected seeds", which deserves that comment. Sketch of the middle:

```python
    # the columns of the QR: [real pins | selected seeds, in order | the rest]; the rows: real first.
    col_kind = np.concatenate([np.where(pm, 0, 2), np.where(sm, 1, 2)], axis=-1)
    cols = np.argsort(col_kind, axis=-1, kind='stable')
    rows = np.argsort(np.where(rm, 0, 1), axis=-1, kind='stable')
    ...
    # selected seed j sits at QR column (number of real pins) + (its rank among the selected seeds)
    qr_column = pm.sum(axis=-1)[..., None] + np.cumsum(sm, axis=-1) - 1
```

Cost: none (host integer work, same permutations). Two pad-safe functions take masks differently:
`pad_safe_svd` accepts traced masks (`:596-597`), `pad_safe_pinned_completion` requires host masks (`:1057`),
which is the library rule (CLAUDE.md, "Masks are host numpy arrays"). A deviation in `pad_safe_svd`, documented.

---

## 4. `common.py`

### 4.1 Its members, sorted by kind

| Kind | Members (line) | Named in the module docstring? |
|---|---|---|
| Types | `NDArray` (77), `RaggedOrPacked` (81), `CarryType` (142, not exported) | no |
| Array predicates and conversion | `is_ndarray` (89), `is_jax_ndarray` (94), `is_numpy_ndarray` (99), `is_boolean_ndarray` (102/109), `jax_available` (68), `jax_or_warn` (120), `to_jax` (132), `to_numpy` (136), `tree_contains_jax` (447), `tree_to_jax` (453), `tree_block_until_ready` (463) | partly |
| numpy/jax dispatch | `get_backend` (325) | yes |
| Loops | `ragged_scan` (144), `numpy_scan` (189), `jax_scan` (282/285), `ragged_map` (221), `numpy_map` (256), `jax_map` (298) with `_jax_map_adapter` (289), `xwhile` (351), `items_are_uniform` (474) | "scans/maps" |
| Ragged-or-packed joins | `xcat` (372), `xappend` (393), `xprepend` (416) | no |
| Random | `randn` (440) | no |
| Save/load | `save_core_families` (496), `load_core_families` (509) | no |
| Equality and jit keys | `ExplicitEquality` (540), `ValueHashedMasks` (599), `ValueHashedFields` (635), `StaticSkeleton` (716), `partition_static` (735), `rebuild_static` (764), `_is_static_leaf` (723), `_rebuilt` (580), `readonly_mask_copies` (529) | `ValueHashedMasks` only |
| Mask structure | `require_concrete_masks` (783), `prefix_mask` (809), `require_pads_cover` (841), `_supercore_real_slots` (860), `_select_real_slots` (871) | no |

A reader looking for "how are masks built" or "how does an object become a jit key" has no pointer from the
module docstring (`:5-12`), and `__all__` (`:20-66`) groups by blank comment lines without names. The file is
in physical order: predicates, loops, dispatch, joins, random, tree helpers, save/load, equality and jit keys,
masks; the dispatch function sits between the loop adapters and the joins.

Within the jit-key kind: **two mixins for one job.** `ValueHashedMasks` keys on `.data`; `ValueHashedFields`
keys on all dataclass fields (`:635-712`; its docstring calls itself "the generalization"). The three mask
holders that use `ValueHashedMasks` have exactly their masks as fields (e.g. `UT3Masks`,
`uniform_tucker_tensor_train.py:396-418`), so `ValueHashedFields` covers them; and they hand-write read-only copies
(`:410-415` there) beside `readonly_mask_copies` (`common.py:529`), which does the same. A duplicate (D).

`_supercore_real_slots`/`_select_real_slots` take the algebra layer's mask function as an argument
(`:860-880`) to respect the import rule; they are used in 6 and 4 other files under a private name.

### 4.2 The dispatch idiom

`get_backend(is_uniform, use_jax)` returns `(xnp, xmap, xscan)`; `is_uniform` chooses only the loops: stacked
outputs (`numpy_scan`/`jax_scan`) or tuples (`ragged_scan`) (`:329-338`). Counted over `t3toolbox/` (`grep`):
**303** call sites; **281** keep only `xnp` (`xnp, _, _ = ...`); **22** use `xmap` or `xscan`. `xmap(` is called
at 9 lines, `xscan(` at 18. So at 281 sites the reader is shown a flag that changes nothing; four sites carry the
comment "only xnp; it ignores the flag" (e.g. `tt_operations.py:167`, `contractions.py:706`). For inferred
`use_jax` the jax-absent warning path (`:340-342`) cannot fire: a jax array implies jax is installed; it serves only
constructors that pass `use_jax=True` explicitly.

What a reader sees at a typical site, before any mathematics:

```python
    use_jax = any([is_jax_ndarray(c) for c in tuple(x[0]) + tuple(x[1])])     # t3_orthogonalization.py:136-138
    is_uniform = False
    xnp, xmap, xscan = get_backend(is_uniform, use_jax)
```

```python
    use_jax = any([is_jax_ndarray(G) for G in tt_cores])                      # tt_operations.py:71-72
    xnp, _, _ = get_backend(False, use_jax)
```

```python
    use_jax = tree_contains_jax((X, Y))                                       # corewise.py:252-253, at EVERY
    xnp, _, _ = get_backend(False, use_jax)                                   #   level of the recursion
```

Three spellings of "is any input a jax array" (`any([is_jax_ndarray...])`, `is_jax_ndarray(a) or
is_jax_ndarray(b)`, `tree_contains_jax(...)`), 106 lines of the form `use_jax = ...`, then a call whose first
argument and two of three results are unused.

### 4.3 Sketch: one line, sometimes zero

```python
def array_namespace(*inputs) -> types.ModuleType:
    '''jax.numpy if any array leaf of the inputs (nested tuples and lists) is a jax array, else numpy.'''
    return jnp if tree_contains_jax(inputs) else np
```

Each of the 281 sites becomes `xnp = array_namespace(A, B)`. (`array_namespace` is the name the Python array-API
standard and `array_api_compat` use for this function, so it is not a new word.) The 22 loop sites keep
`get_backend`, or get `xscan = scan_for(packed, xnp)`; "packed" is the library's existing word for stacked
(`RaggedOrPacked`, `common.py:81-87`), and is what `is_uniform` actually means there.

Zero lines is available where a function uses `xnp` only for `einsum`, since `contract` infers for itself, or only
for methods and operators (`A @ B`, `.sum()`, `.reshape`). How many functions that covers is not determined.
The array-API route (`A.__array_namespace__()`) is not available: numpy 1.22 arrays lack it, and the library
supports numpy 1.22.

Honest cost: 281 mechanical edits across 49 files; no behaviour change (the warning path is dead at inferred
sites); `corewise` would call it once instead of once per tree level. The 22 loop sites keep a two-result idiom.

### 4.4 Other members

- `xcat`, `xappend`, `xprepend` (`:372-436`): one operation ("join along the site axis") in two forms, each
  re-deciding numpy vs jax by hand (`:382-385`, `:402-405`, `:425-428`). `xappend`/`xprepend` are `xcat` with a
  one-element side. Readable but triplicated.
- `jax_map` (`:298-322`): a cached scan adapter with weak references, to avoid a `lax.map` recompile. Plumbing
  with a clear docstring. Fine.
- `ragged_map`/`numpy_map` (`:221-279`): `numpy_map`'s signature comment declares a carry it does not take
  (`:257-265`).
- `_rebuilt` (`:580-596`): reads jax's placeholder class by name; plumbing, used by two frontend modules under a
  private name.

---

## 5. `corewise.py`

The library's core tuples as a Euclidean coordinate space: `add`, `sub`, `scale`, `neg`, `zeros_like`, `dot`,
`norm`, plus `sum`, `map`, `equal`, stack variants and masks. Each operation is obviously what it says, *at the
leaf*. The recursion over the tree is written out again in each: `corewise_add` (`:61-68`), `sub` (`:86-93`),
`scale` (`:110-113`), `neg` (`:165-168`), `sum` (`:190-193`), `dot` (`:216-223`), `stack_dot` (`:255-266`),
`stack_scale` via its own nested `go` (`:292-296`), `logical_not` (`:409-415`), `equal` (`:435-443`): ten copies
of what `corewise_map` (`:149-151`) does. They do not even agree on what a node is: `isinstance(X, (list, tuple))`
in most, `typ.Sequence` in `equal`; `add`/`sub`/`dot` check that `Y` matches, `map`/`scale` do not.

Two duplicates of the mathematics:

- `corewise_dot(X, Y, mask)` is `corewise_stack_dot(X, Y, 0, mask)`: summing over `range(0, ndim)` is summing
  everything (*run*: both 26.0 on `(ones(2,3), ones(4,5))`). They are written twice, reduce differently
  (`xnp.sum(xnp.array([...]))` at `:221` vs a Python `+` loop at `:261-264`), and differ on an empty subtree:
  `corewise_stack_dot` of a tree containing `()` raises `IndexError` (`terms[0]`, `:261`) *(run)*.
  `corewise_norm`/`corewise_stack_norm` repeat the pair.
- `corewise_zeros_like(X) = corewise_scale(X, 0)` (`:129`) is not zeros where `X` holds `nan` or `inf`:
  `0·nan = nan` *(run: `[nan, inf, 1] → [nan, nan, 0]`)*. The name promises zeros.

Sketch:

```python
def corewise_map(f, *Xs):
    '''f applied to matching leaves of identically structured trees.'''
    if isinstance(Xs[0], (list, tuple)):
        for Y in Xs[1:]:
            if not isinstance(Y, (list, tuple)) or len(Y) != len(Xs[0]):
                raise ValueError('corewise: the trees do not match')
        return tuple(corewise_map(f, *xs) for xs in zip(*Xs))
    return f(*Xs)

def corewise_leaves(X) -> list:
    '''The leaves of X, in order.'''
    return [l for x in X for l in corewise_leaves(x)] if isinstance(X, (list, tuple)) else [X]

def corewise_add(X, Y):      return corewise_map(operator.add, X, Y)
def corewise_sub(X, Y):      return corewise_map(operator.sub, X, Y)
def corewise_neg(X):         return corewise_map(operator.neg, X)
def corewise_scale(X, s):    return corewise_map(lambda x: s * x, X)
def corewise_zeros_like(X):  return corewise_map(lambda x: array_namespace(x).zeros_like(x), X)  # zeros, also where x is nan

def corewise_stack_dot(X, Y, n_stack, mask=None):
    '''<X, Y> per stack slice: sum over the leaves and over every non-stack axis of mask * x * y.'''
    xnp = array_namespace(X, Y)
    masks = corewise_leaves(mask) if mask is not None else [None] * len(corewise_leaves(X))
    terms = [xnp.sum(_masked(x, m) * _masked(y, m), axis=tuple(range(n_stack, xnp.ndim(x))))
             for x, y, m in zip(corewise_leaves(X), corewise_leaves(Y), masks)]
    return functools.reduce(operator.add, terms, 0.0)

def corewise_dot(X, Y, mask=None):           return corewise_stack_dot(X, Y, 0, mask)
def corewise_stack_norm(X, n_stack, mask=None): return array_namespace(X).sqrt(corewise_stack_dot(X, X, n_stack, mask))
def corewise_norm(X, mask=None):             return corewise_stack_norm(X, 0, mask)
```

Honest cost: the mask tree must match `X`'s structure leaf for leaf; today `_mask_children` checks this level by
level, the sketch would check `len(masks) == len(leaves)` only (structure checked by `corewise_map` if the mask
goes through it instead; one more line). Summation order changes (bitwise only, don't-care). Python-scalar leaves
(`1`, `3`, used in the doctests) still work, except that `zeros_like` would return a 0-d array for them where
today it returns a Python `0.0`. `abs` before `sqrt` (`:346`, `:373`) guards nothing for real data;
kept or dropped, no matter. `corewise_equal` stays as it is: it never raises on mismatch, a different contract.

---

## 6. Helpers (all private and nested functions in the lane)

Classes: M mathematical unit, F fragment, P plumbing, V validation, D duplicate, X dead. Names: ✓ says what it is
to a mathematician, ✗ names an implementation role.

| Helper | file:line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_pairwise_path` | contractions:88 | 18 | `contract` | greedy 2-operand einsum path (numpy) | P | ✓ |
| `_grouped_einsum` | contractions:108 | 13 | none | numpy/jax einsum dispatch | X (inlined at `:429-435`) | ✓ |
| `_parse_grouped_subscripts` | contractions:145 | 30 | 2 | syntax | M+V | ✓ |
| `_co_travel_runs` | contractions:177 | 28 | 1 | the runs | M | ✓ (the word is defined in the docs) |
| `_solve_group_lengths` | contractions:207 | 114 | 1 | the system, RREF, pinned totals, run split | M (four units in one) | ✓ |
| ↳ `reduce_functional` | contractions:281 | 9 | 1 | value of a functional if in the row space | M | ✓ |
| ↳ `as_length` | contractions:291 | 4 | 1 | nonnegative integer check | V | ✓ |
| `_expanded_subscripts` | contractions:324 | 42 | `contract` | orchestrate + letter assignment | M+P | ✓ |
| ↳ `expand` | contractions:362 | 2 | 1 | substitute letters | M | ✓ |
| `_read_order` | contractions:539 | 17 | 22 sites, 7 modules | validate a jet shape | V | ✓ (but private and misplaced: used library-wide) |
| `_read_jet_string` | contractions:566 | 22 | 2 | jet syntax; which terms have `P` | V+P | ✓ |
| `_jet_roles` | contractions:603 | 37 | 1 | choose regime and operand roles | P | ✗ |
| ↳ `n_slots` | contractions:616 | 2 | 1 | readable slots of an operand | P | ✓ |
| ↳ `stepped` | contractions:619 | 3 | 1 | the string with `P` deleted from given operands | F | ✗ |
| ↳ `first_full` | contractions:623 | 4 | 1 | first operand as large as the box | P | ✗ |
| `_jet_group_lens` | contractions:642 | 7 | 4 | `GroupLengths` → `len_` keywords | P | ✓ |
| `_multi_indices` | contractions:651 | 5 | 1 | multi-indices in the box | M | ✓ |
| `_placed_in_box` | contractions:658 | 11 | 2 | pad coefficients into the box at an offset | M | ✓ |
| `_shifted_up` | contractions:671 | 8 | 3 | multiply by `sᵗ`, truncated | M | ✓ |
| `_jet_scan_body` | contractions:682 | 32 | 1 | memoized scan body | P | ✗ |
| ↳ `_jet_scan_step` | contractions:696 | 16 | 1 | one partner coefficient × shifted carried jet | F | ✗ |
| `_jet_scan` | contractions:716 | 22 | 2 | sum over a partner's coefficients, as a scan | F | ✗ |
| `_haar_sketch` | linalg:553 | 11 | 1 | fixed Haar-orthonormal matrix | M | ✓ |
| `_check_pinned_operands` | linalg:836 | 19 | 2 | structural checks | V | ✓ |
| `_jax_map_adapter` (+ nested `g`) | common:289 | 8 | 1 | scan adapter for `lax.map` | P | ✓ |
| `load_core_families.fam` | common:522 | 4 | 1 | one family's arrays by key | P | ✗ (`fam`) |
| `_rebuilt` | common:580 | 17 | 2 other modules | pytree unflatten that checks real rebuilds | P | ✗ |
| `ValueHashedMasks._content_key` | common:618 | 5 | 2 | hash key of the masks | P | ✓ |
| `ValueHashedFields._value_key` | common:657 | 12 | 1 | hash key of one field | P | ✓ |
| `ValueHashedFields._fields_key` | common:697 | 6 | 2 | hash key of all fields | P | ✓ |
| `_is_static_leaf` | common:723 | 10 | 1 | is a leaf static structure | P | ✓ |
| `partition_static.walk` | common:752 | 7 | 1 | tree walk | P | ✓ |
| `rebuild_static.walk` | common:771 | 8 | 1 | tree walk | P | ✓ |
| `_supercore_real_slots` | common:860 | 9 | 6 other files | elementwise real-slot masks of supercores | P | ✓ |
| `_select_real_slots` | common:871 | 10 | 4 other files | supercores with padding zeroed | P | ✗ (it masks, it does not select) |
| `corewise_stack_scale.go` | corewise:292 | 4 | 1 | tree recursion | D (of `corewise_map`) | ✗ |
| `_mask_children` | corewise:446 | 12 | 3 | the mask subtree per child | P+V | ✓ |
| `_selected` | corewise:460 | 12 | 3 | the leaf with entries outside the mask zeroed | P | ✗ (it masks) |

Counts (38): **M 10** (`_parse_grouped_subscripts`, `_co_travel_runs`, `_solve_group_lengths`,
`reduce_functional`, `_expanded_subscripts`, `expand`, `_multi_indices`, `_placed_in_box`, `_shifted_up`,
`_haar_sketch`); **F 3** (`stepped`, `_jet_scan_step`, `_jet_scan`); **P 18**; **V 5** (`as_length`,
`_read_order`, `_read_jet_string` (V+P), `_check_pinned_operands`, `_mask_children` (P+V)); **D 1**
(`go`); **X 1** (`_grouped_einsum`). Names: 28 ✓, 10 ✗. The ✗ names cluster in the jet machinery and the masks.

---

## 7. The hardest cases

The detail, quotes and sketches are in the sections above; here in order of how hard they are for a person.

1. **`jet_contract`** (§2.6). Definition: one line (§2.1). Code: 3 regimes × 2 forms, one regime a special case of
   another, 10 openings, a role vocabulary of ten words, 28 lines of validation before the mathematics.
   Rewrite: fold the ride into the product; two functions named for the two mathematical outputs (truncated
   product, corner coefficient), each headed by its formula; planning notes to `dev/`.
2. **`contract`'s solver and the spec around it** (§2.2–2.5). The language is clean; its statement is split over
   two docs and the code's 114-line solver does four things. Rewrite: the spec in the module docstring; one
   function per line of it (system, row reduction, pinned value, run split); the dead dispatcher revived as
   `contract`'s one dispatch.
3. **The dispatch idiom** (§4.2–4.3), hard not in one place but everywhere: two or three lines and a meaningless
   flag at 281 sites. Rewrite: `xnp = array_namespace(...)`.
4. **`pad_safe_pinned_completion`** (§3.3): the spec is one formula; the body's integer keys encode categories by
   offsets. Rewrite: category keys and a comment on the column position.
5. **`corewise`** (§5): a vector space written as ten recursions with two duplicated operations. Rewrite: every
   operation through `corewise_map` and one leaf list; `dot = stack_dot(n_stack=0)`.

---

## 8. Habits

- **A specification lives in docs; the code carries history.** The language of `contract` is stated across two
  pages, while the module spends its docstring and three comment blocks on what it replaced (`contractions.py:19-22`,
  `:60-62`, `:82-84`) and planning notes (`:485-491`, `:906-917`). *Guide:* a module that implements a formal
  language (or any defined object) states it in its docstring; history goes in the release notes, plans in `dev/`.
- **One function per step of the computation, not per line of the mathematics.** `_solve_group_lengths` (114 lines)
  is one "step"; `_jet_roles`, `_jet_scan_body`, `_jet_scan` are steps of a strategy. *Guide:* cut helpers where
  the mathematics has a named piece (the system, the row space test, the truncated product); a helper with no
  such name is probably a fragment.
- **A special case beside a general path that already covers it.** The jet ride (`:890-894`), the no-group solve
  (`:233-238`), `corewise_dot` beside `corewise_stack_dot`, `corewise_logical_not`'s empty-tuple branch
  (`corewise.py:410-411`). *Guide:* before adding a branch, check whether the general path gives the same answer at
  the special case; if it does, the branch is a cost to every reader.
- **The recursion or dispatch is repeated instead of named once.** The tree recursion ten times in `corewise`;
  numpy/jax decided in three spellings at 303 sites and by hand again in `xcat`/`xappend`/`xprepend`.
  *Guide:* when a structural walk or a decision appears a third time, it gets one function and every operation
  is written through it.
- **A signature comment copied from a sibling.** All 14 truncation comments and five rank bounds on the
  directional SVDs come from one template that was wrong or did not fit (§3.2). *Guide:* a copied signature
  comment is re-derived for the function it now describes.

---

## 9. Models

- **`truncated_svd`** (`linalg.py:203-233`): SVD, the tail rule in four lines, the rank clamp, slice. Its docstring
  states the rule correctly and shows it with a doctest that checks the error bound.
- **`left_svd` → `right_svd`/`up_svd`** (`:268-353`): one matricization implemented, the others written as axis
  swaps around it; each function is the unfolding it names.
- **`pinned_completion`** (`:930-937`): the specification ("columns `s..s+k−1` of the sign-fixed QR of
  `[P | S]`") and the body are the same eight lines.
- **`pinned_leading_columns`** (`:997-1000`): project off `P` with two `contract` strings, SVD, complete. Four
  lines, each a step of the formula in the signature comment.
- **`filtered_reciprocal` / `damped_pseudo_inverse`** (`:773-779`, `:823-829`): the formula in the first docstring
  line, the code is that formula with its clip.
- **`pad_safe_svd`'s documentation** (`:575-622`): the contract stated as bullet points, the load-bearing steps
  named with their reasons, the full derivation linked. The body cannot be simple; the documentation makes it
  checkable.
- **`_parse_grouped_subscripts`, `_co_travel_runs`, `_expanded_subscripts`' lettering**: each a piece of the language
  in under 30 lines, readable on its own.
- **`prefix_mask`** (`common.py:838`): one line, the definition of a prefix structure.

---

## 10. Deviations from a clean specification

- `contract`: the co-travel rule is sufficient, not exact (§2.3); its correctness depends on the expansion order,
  which no code comment ties to it.
- `contract`: a no-group special case the general system covers (`:233-238`).
- `contractions.py:69`: a comment names `_grouped_einsum` as the dispatcher; it is dead.
- Group sizes held in two forms (`len_` keywords; `GroupLengths`), converted at four sites (`_jet_group_lens`).
- `jet_contract`: the ride regime is a special case of the product (bitwise, *run*).
- `_read_order` is library vocabulary (22 sites, 7 modules) with a private name in `contractions.py`.
- `linalg`: 14 wrong truncation comments; 5 wrong rank bounds; 2 wrong return shapes; stack missing from
  `right_svd`/`up_svd` comments; `up_svd` docstring contradicts itself; `truncated_svd` docstring lists `min_rank`
  twice (§3.2).
- `pad_safe_svd` accepts traced masks; the library rule and `pad_safe_pinned_completion` require host masks.
- `common`: `get_backend`'s `is_uniform` is meaningless at 281 of 303 sites; it means "packed loops" where it
  matters. Two value-hash mixins for one job; mask holders hand-write what `readonly_mask_copies` does.
- `common`: `numpy_map`'s signature declares a carry it does not take (`:257-265`).
- `corewise`: `zeros_like` returns `nan` where the input is `nan`/`inf`; `dot` and `stack_dot(0)` are one
  operation written twice and disagree on empty subtrees; node tests differ between functions.

---

## 11. Not determined

- Why `pad_safe_svd` sketches (`AΩ`) instead of factoring `A` directly; the design record's algorithm section
  does not say in the part I read.
- How many of the 281 `xnp`-only sites use `xnp` only for `einsum` or methods (where zero dispatch lines would do).
- Whether `jet_contract` reads better split into two functions or kept as one body with a formula above each
  branch; I lean to the split, but the argument lists are long.
- Whether anyone values the specific no-group error message in `contract` (§2.5).
- My counts of `get_backend` (303 sites, 281 `xnp`-only, 22 with loops) differ from the brief's (307, 266): mine
  match `xnp, _, _ = (common.)get_backend` and exclude mentions in comments and docstrings.
