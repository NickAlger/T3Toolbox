# R3: can a mathematician follow the sampling engine?

Surveyor's report, 2026-12-08, branch `graded-messages`. Read-only. Read in full: `backend/sampling/sampling_variables.py`
(sv), `sampling_steps.py` (st), `probing.py:1-440`; read the bodies of every named entry in `apply.py`, `entries.py`,
`ut3_sampling.py`, `utv_sampling.py`; `jets._flipped_held`, `jets._metric`, `packing._require_input_jets`,
`packing.check_vectors`; `docs/entries_apply_probe.md` §§ Notation, 1, 4, 8; `docs/contributor/scan_body_principles.md`
(the problem and the principles); the O-8 ruling in `dev/archive/graded_messages_2026-12-05/TARGET_DECISIONS.md:267`.
I did not read the t4s paper itself; its letters below come from `docs/entries_apply_probe.md` §8.

Facts beyond reading were confirmed by short snippets (no tests run): the closures of four requests (calling
`_closure`); the functions actually executed by `x.probe(ww)` and `T3Tangent.probe_transpose` (a `sys.setprofile`
trace, `survey2/r3/trace.txt`); the static reach of `TuckerTensorTrain.probe` (the round's `callgraph.py`,
`survey2/r3/reach.txt`); line counts per function split into signature, docstring and code (`survey2/r3/codelines.py`).

Round 1's H1 and H2 (one direction and one adjoint per call) are withdrawn and not argued here: every rule, every
wantable variable, the routes, the twins and `held` stay in every sketch below.

---

## 0. The answer in brief

The engine's design is readable where it is the mathematics: the step functions are the paper's recurrences, one
`jet_contract` per product-rule term, and the resolver (`_closure`) is 24 lines that a reader can follow in one
sitting. Three things make the implementation hard to follow:

1. **The interpreter is hidden inside its own entry point.** Of the main function's 81 code lines, 9 are the
   interpreter (find the rows, run them); the rest are checks, dtype and mask plumbing, between the two halves of the
   interpreter. The interpreter's ~90 lines are spread over 15 helpers, 12 of them one to six code lines long.
2. **The rows that run are often not rows a reader can find.** `x.probe(ww)` on a point runs `nu ← nu_step(L, xi)`;
   the source's row named `nu` reads `R` and never runs on a point. What runs is the row `nu_L`, renamed at import by a
   13-entry table. Likewise the transposes run ten rows (`_Jp.*`) that exist only after a derivation at import.
3. **A second language for shapes** (`_SHAPES`, codes `'bond'`/`'leaf'`/`'VD'`/`'HL'`) and a five-deep chain of
   one-line lookups (`_check_held → _expected → _shape → _entry → _table_name → _base`) carry what the variable's
   letter already says.

Of the 56 private helpers `x.probe(ww)` can reach, 16 are the interpreter, 27 are checks and 13 are layout, dtype and
mask plumbing (section 1). Only about 33 of the 56 run on a ragged call; the rest are the uniform layer's.

---

## 1. The path of one request (lane question 1)

### 1.1 `x.probe(ww)`

**The mathematics** (paper Algorithm 5, a point `(B, G)`):

```
ξ_i = B_i w_i                       (leaf)
μ_0 = 1,   μ_{i+1} = μ_i G_i(ξ_i)    (left sweep)
ν_d = 1,   ν_i = G_i(ξ_i) ν_{i+1}    (right sweep)
z_i = B_iᵀ (μ_i G_i ν_{i+1})         (trunk η_i, then down the Tucker core)
```

**What the engine runs** (`_closure('probe', ('z',), ∅, {_corewise})`, confirmed): five rows,
`xi:xi_step, mu:mu_step, nu:nu_step, eta:eta_step, z:z_step`; the sweeps through the point's `G` (the store `L`).

**The call chain to the arithmetic** (the executed chain, from the trace):

| Depth | Function | `file:line` | What it does here | Class |
|---|---|---|---|---|
| 0 | `TuckerTensorTrain.probe` | `tucker_tensor_train.py:3699` (body :3803-3804) | check the input jets, call the backend | frontend |
| 1 | `packing.check_vectors` | `packing.py:536` | the sample's container, count, `W`, `N_i` | V |
| 1 | `probing.t3_probe` | `probing.py:54` (body :83-85) | refuse a uniform point; one engine call wanting `z` | entry |
| 2 | `sampling_variables` | sv:2023 (body :2245-2332) | everything below | interpreter + V + P |
| 3 | `_closure_facts` | sv:1640 | check kind, order, `want`, `held`; read layout and call type; the facts; the closure | V + interpreter |
| 3 | `_require_ragged_engine_sample` | sv:1917 | the sample's container and members, again | V (repeats check_vectors) |
| 3 | `_read_setting` | sv:1119 | `d`, `F`, `W`, `C`, `K`, the sizes | P |
| 3 | `_check_stacks` | sv:1178 | every core's `C`, every input's `W` and `N_i`, again | V (repeats check_vectors) |
| 3 | `jets._read_block_weight` | `jets.py:383` | the block weight's shape (none given) | V |
| 3 | dtype: `tree_contains_jax`, `get_backend`, `_leaves`, `_lowest_precision_dtype`, `_cast` | sv:2290-2317 | numpy or jax; one result dtype; cast | P |
| 3 | `_run` (once per row) | sv:1461 | run one row by its driver | interpreter |
| 4 | `ragged_map` / `ragged_scan`; `start_ones` | `common.py:221`, `:144`; st:1088 | the loop over sites; the sweep's boundary value | interpreter |
| 4 | `_at_sites`, `_table_name`, `_base`, `_letter`, `_is_block`, `_entry` | sv:1453, 787, 775, 782, 1352, 1298 | is this read a bond variable, and which bond; is this row a block | P (name and table lookups) |
| 5 | `_site_body.<locals>.body`, `_sweep_body.<locals>.body` | sv:1430, 1438 | adapt a step to `xmap`/`xscan` (memoized for jax's compile cache) | P |
| 4 | `_with_end` | sv:1444 | join the start value to the swept bonds | F |
| 6 | `xi_step`, `mu_step`, `nu_step`, `eta_step`, `z_step` | st:77, 91, 105, 121, 136 | one line of the mathematics each | **M** |
| 7 | `jet_contract` | `contractions.py:740` | the jet product (at `order=()`, one `contract`) | vocabulary |
| 8 | `contract` | `contractions.py:368` | grouped string to `einsum` | vocabulary |

Executed (warm caches): 56 named library functions, 36 of them private or nested. Five of the 56 do the arithmetic.

**Openings (brief test 2).** To see what is computed, a reader must open: `t3_probe`, `sampling_variables`,
`_closure_facts`, `_closure`, the rows `_PLAIN_ROWS`/`_PROBE_Z_ROWS` (sv:407-458), `_corewise` and
`_COREWISE_RENAME` (sv:685-723; without them the reader takes the wrong `nu` row, section 4 case 2), `_run`,
`_at_sites` with `_BOND_OFFSET`, `_letter`, `_base`, `_table_name`, `_site_body`, `_sweep_body`, `start_ones`,
`_with_end`, the five steps and `_leaf_order`: **about 22 openings, depth 8**, for five lines of mathematics. A reader
who does not yet know which helpers are checks will also open the ~30 others.

### 1.2 `T3Tangent.probe_transpose(frame, ww, c)`

**The mathematics** (Algorithm 8, `𝒥ᵀ c` at a frame): with `c̃ = flip(c)`,

```
δη̃_i = D_i c̃_i  (the paper's U_iᵀ z̃_i)            engine: xi_tilde
τ̃: left sweep  τ̃_{i+1} = τ̃_i L_i(ξ_i) + μ_i L_i(δη̃_i)    engine: mu_tilde
σ̃: right sweep σ̃_i = R_i(ξ_i) σ̃_{i+1} + R_i(δη̃_i) ν_{i+1} engine: nu_tilde
δŨ_i = corner(δξ̃_i ⊗ w_i + η_i ⊗ c̃_i),  δξ̃_i = τ̃_i U_i ν_{i+1} + μ_i U_i σ̃_{i+1}
δG̃_i = corner(τ̃_i ⊗ ξ_i ⊗ ν_{i+1} + μ_i ⊗ δη̃_i ⊗ ν_{i+1} + μ_i ⊗ ξ_i ⊗ σ̃_{i+1})
```

**What the engine runs** (confirmed): eleven rows, `xi, mu, _Jp.xi_tilde, _Jp.mu_tilde, nu, _Jp.nu_tilde,
_Jp.eta_tilde_top, eta, _Jp.V_tilde, _Jp.H_tilde, JtJp`. Seven of them are named `_Jp.*` or `JtJp`, though nothing
here involves `J p`: the request is "the twin of `g` whose seed is held", `want=('JtJp',)` with
`held=HeldVariables(JtJp_seed=flip(c))` (`probing.py:174-176`). The `_Jp.*` rows are not in the source; `_jp_twins`
(sv:652) writes them at import from the residual's rows (they are listed in the docstring table, sv:93-102).

The chain is the one above, with these additions: `manifold.py:841-844` (check, call, wrap), `jets._flipped_held`
(`jets.py:349`, flip `c`'s jet axes; identity at `order=()`), `HeldVariables` construction, then in the engine
`_check_held → _expected → _count, _shape → _entry → _table_name → _base` and `_check_form` (the held seed's shape),
`_read_setting` reading `K` off the held seed (sv:1160-1169), seven steps (`xi_tilde_step`, `mu_tilde_step`,
`nu_tilde_step`, `eta_tilde_top_step`, `V_tilde_step`, `H_tilde_step`, `g_step`, beside the plain four). After the
engine, the frontend re-validates what it wraps: `T3Variations.validate`, `T3Frame.validate`, `check_fv_pair` and
eleven more frontend functions (`frame_variations_format.py`), outside this lane.

Executed (first call, cold closure cache and contraction-string cache): 104 named library functions, 61 private;
14 of them are `contract`'s string parser, run once per new string and then cached.

### 1.3 The 56 private helpers `x.probe` can reach, classified

The static reach (`callgraph.py`) includes the uniform layer's helpers, which a ragged call does not run.

| Group | Count | Helpers |
|---|---|---|
| **Interpreter proper** (resolve the rows, run them) | **16** | `_closure_facts` (half of it), `_closure`, `_closure.visit`, `_deps`, `_made`, `_public`, `_names`, `_run`, `_site_body`, `_site_body.body`, `_sweep_body`, `_sweep_body.body`, `_with_end`, `_at_sites`, `_letter`, `_base` |
| **Checks** (V) | **27** | `contractions._read_order`; packing's `_form`, `_read_shape`, `_read_sizes`, `_read_int`, `_require_input_jets`, `_is_member`, `_ragged_refusal_end`, `_given`, `_require_index_members`, `_index_member`, `_check_against_z`; jets' `_read_block_weight`, `_is_packed_vectors`; sv's `_require_layout`, `_require_ragged_engine_sample`, `_require_uniform_engine_arguments`, `_check_stacks`, `_core_shapes`, `_check_data_space`, `_check_held`, `_check_form`, `_per`, `_uniform_index`; and `_expected`, `_shape`, `_count`, the shape table as the held check uses it |
| **Layout, dtype, masks, table lookups** (P) | **13** | `_read_setting`, `_bonds`, `_read_K`, `_lowest_precision_dtype`, `_leaves`, `_cast`, `_families`, `_masked`, `_mask_variable`, `_table_name`, `_entry`, `_is_block`, `_twin` |
| Something else | 0 | |

Of the 16 interpreter helpers, 7 are a few lines that only an interpreter author needs to name (`_made`, `_public`,
`_with_end`, `_letter`, `_base`, the two `body` adapters). The steps themselves (reached by `getattr`) and
`start_ones` are not among the 56: the static count misses exactly the part that is mathematics.

---

## 2. The interpreter proper (lane question 2)

### 2.1 Where it is

"How does the engine turn a list of wanted names into a sequence of step calls" is answered in three places:

**(a) Resolve** (sv:850-885, `_closure`, memoized on its arguments):

```python
    graph = _GRAPHS[kind, '_corewise' if '_corewise' in present else '_manifold']
    rows: typ.Dict[str, typ.List[Rule]] = {}
    for rule in graph:
        rows.setdefault(rule.name, []).append(rule)
    done, out = set(held), []

    def visit(name, chain):
        if name in done or name not in rows:            # held, already made, or a store or an argument
            return
        for rule in rows[name]:
            if rule.needs <= present:
                break
        else:
            missing = ...                                # 6 lines: the error message
            raise ValueError(...)
        for dep in _deps(rule):
            visit(dep, chain + (name,))
        done.add(name)
        out.append(rule)

    for name in want:
        visit(name, ())
    return tuple(out)
```

This is a depth-first topological sort with route choice: clean, and it is the interpreter's heart. With `_deps`
(sv:625, a row's reads plus a start that names a node) it is the whole resolver.

**(b) The facts it resolves against** (sv:1679-1685, inside `_closure_facts`):

```python
    given = {'y': y, 'Vc': Vc, 'variations': variations, 'core_directions': core_directions}
    held_names = frozenset(held.keys()) if held is not None else frozenset()
    present = (frozenset(name for name, value in given.items() if value is not None) | {call}
               | ({_HELD_JP} if 'Jp' in held_names else frozenset())
               | ({_HELD_SEED} if 'JtJp_seed' in held_names else frozenset()))
    w_given = 'w' not in _made(_GRAPHS[kind, call])
    rules = _closure(kind, tuple(name for name in want if not (name == 'w' and w_given)), held_names, present)
```

**(c) Run** (sv:2320-2326 in the main function, then `_run` sv:1461-1497):

```python
    lens = contractions.GroupLengths(P=m, W=len(setting.W), K=len(setting.K), C=len(setting.C))
    lens_no_K = dc.replace(lens, K=0)
    form = 'scan' if uniform else 'loop'
    for rule in rules:
        values[rule.name] = _run(rule, values, lens if rule.carries_K else lens_no_K, setting, form, dtype,
                                 xnp, xmap, xscan)
```

```python
    driver, step_name = rule.step
    args = [values[name] for name in rule.reads]
    if driver == 'whole':
        return getattr(sampling_steps, step_name)(*args, lens=lens, order=order, form=form, kind=setting.kind)
    per_site = tuple(_at_sites(name, arg, setting.d) for name, arg in zip(rule.reads, args))
    if driver == 'site':
        keep_W = setting.keep_W if _is_block(rule.name, setting.kind) else None
        return xmap(_site_body(step_name, lens, order, form, keep_W), per_site)[0]
    store = args[0]
    at_start = driver == 'left'
    size = np.shape(store[0])[-3] if at_start else np.shape(store[-1])[-1]
    if rule.start is None: raise ValueError(...)
    if rule.start in _STARTS:
        stacks = (setting.K if rule.carries_K else ()) + tuple(np.shape(store[0])[:-3])
        start = getattr(sampling_steps, 'start_' + rule.start)(setting.box, setting.W, stacks, size, dtype, xnp)
    else:
        start = sampling_steps.start_node(values[rule.start], size, xnp)
    if setting.masks is not None:                    # uniform: ones on the real slots of the end bond only
        bond = setting.masks[_STORE_FAMILY[rule.reads[0]]][0 if at_start else -1]
        start = start * bond.reshape(...)
    body = _sweep_body(step_name, lens, order, form)
    if at_start:
        _, (bonds,) = xscan(body, start, per_site)
        return _with_end(bonds, start, at_start=True)
    _, (bonds,) = xscan(body, start, tuple(arg[::-1] for arg in per_site))
    return _with_end(bonds[::-1], start, at_start=False)
```

`_run` reads well: the three drivers are visible, each a few lines. It is close to a model.

### 2.2 How many lines, and where

| Part of the interpreter | Code lines | Where | Helpers |
|---|---|---|---|
| The declared rows | ~160 (incl. comments) | sv:384-566 | `Rule` |
| Deriving the other graphs at import (entries, corewise, twins) | ~75 | sv:579-756, 890-893 | `_entries`, `_twin`, `_jp_twins`, `_corewise`, `_manifold`, two module loops |
| Resolve | ~30 | sv:625, 850-885, 1679-1685 | `_closure`, `visit`, `_deps`, part of `_closure_facts` |
| Run | ~60 | sv:2320-2326, 1418-1497, 775-792, 1298-1301, 1352-1356 | `_run`, `_site_body`(+body), `_sweep_body`(+body), `_with_end`, `_at_sites`, `_letter`, `_base`, `_table_name`, `_entry`, `_is_block` |
| Boundary values | 6 | st:1088-1124 | `start_ones`, `start_zeros`, `start_node` |

So resolve-and-run is about 90 code lines across 15 helpers and two places in the main function. Of
`sampling_variables`' own 81 code lines (signature 36, docstring 186), **9 are the interpreter** (sv:2246-2247 and
2320-2326); the other 72 are: layout and container checks (sv:2250-2269, ~20), the uniform index and mask families
(sv:2270-2274), the setting and `K` off a held seed (sv:2275-2279), five more checks (sv:2280-2287), dispatch, inputs,
entry masking, dtype and cast (sv:2289-2317, ~27), and exit masking (sv:2328-2331). The two halves of the interpreter
are 70 lines apart.

### 2.3 Sketch: the main function with the interpreter contiguous

The same behaviour, every check and every plumbing step kept, grouped so that the function reads as the
interpreter. `_closure_facts` stays as is (`computed_names` shares it so the two cannot diverge). Two units are
gathered from lines now inline: `_checked_setting` (every structural check of the arguments, and the sizes, which
are read while checking) and `_inputs` (array module, entry masking, one dtype, the cast).

```python
def sampling_variables(kind, frame, sample, want, order=(), y=None, block_weight=None, full_weight=None,
                       variations=None, core_directions=None, Vc=None, sum_over_samples=True, held=None):
    # What the call computes: the rows of the declared graph that make `want`, in dependency order.
    order, want, uniform, call, held_names, w_given, rows = _closure_facts(
        kind, frame, want, order, y, variations, core_directions, Vc, held)
    # What the call is given: every structural check, and the sizes the steps are made for.
    setting, sample = _checked_setting(kind, frame, sample, order, call, y, block_weight, full_weight,
                                       variations, core_directions, Vc, sum_over_samples, held)
    # What a row may read: the stores, the arguments, the held variables; one array module, one dtype.
    values, xnp, xmap, xscan = _inputs(kind, frame, call, sample, y, block_weight, full_weight, variations,
                                       core_directions, Vc, held, rows, want, setting)

    for rule in rows:                                           # the interpreter: each row once, in order
        values[rule.name] = _run(rule, values, setting, xnp, xmap, xscan)

    out = tuple(sample if (name == 'w' and w_given) else values[name] for name in want)
    if uniform:                                                 # every output selected on its real entries
        out = tuple(_mask_variable(name, value, setting) for name, value in zip(want, out))
    return out


def _run(rule, values, setting, xnp, xmap, xscan):
    '''One row: its step, over the sites as its driver says.'''
    driver, step_name = rule.step
    lens = setting.lens if rule.carries_K else dc.replace(setting.lens, K=0)
    statics = dict(lens=lens, order=setting.order, form=setting.form)
    args = [values[name] for name in rule.reads]
    if driver == 'whole':                                       # once, on whole variables
        return getattr(sampling_steps, step_name)(*args, kind=setting.kind, **statics)
    d = setting.d                                               # at site i: mu at bond i, nu at bond i + 1
    at_sites = tuple(arg[_BOND_OFFSET[_letter(name)]:][:d] if _letter(name) in _BOND_OFFSET else arg
                     for name, arg in zip(rule.reads, args))
    if driver == 'site':                                        # a map over the sites 0 .. d-1
        keep_W = setting.keep_W if _letter(rule.name) in ('V', 'H') else None     # a block: summed over W or not
        return xmap(_site_body(step_name, keep_W=keep_W, **statics), at_sites)[0]
    start = _start(rule, values, setting, lens, xnp)            # ones, zeros, or a node, on the end bond
    body = _sweep_body(step_name, **statics)
    if driver == 'left':                                        # bonds 0 .. d, from bond 0
        _, (bonds,) = xscan(body, start, at_sites)
        return xprepend(start, bonds)
    _, (bonds,) = xscan(body, start, tuple(arg[::-1] for arg in at_sites))    # bonds d .. 0, from bond d
    return xappend(bonds[::-1], start)
```

What changes for the reader: the main function is 12 lines and the loop is visible; `_run` no longer reaches the
shape table (`_table_name`, `_entry`, `_SHAPES`) to learn that `mu_tilde` is a bond variable or `_Jp.V_tilde` a block:
the letter says so (`_letter` already strips `_Jp.`/`_frame.`/`_raw.` and the leading underscore; every bond variable
has the letter `mu` or `nu`, every block `V` or `H`; I checked this against `_SHAPES`, sv:797-838). `_with_end`
(one line) goes inline; `_start` gathers the boundary value and its uniform masking (sv:1479-1491), a unit with a
mathematical meaning.

**Honest cost.** Two new one-caller functions (`_checked_setting` ~90 lines, `_inputs` ~25), which are not
mathematics but are each one recognisable job. The body adapters stay memoized: a lambda per call would defeat jax's
compile cache (`scan_body_principles.md`, principle 1 and 4). `lens`, `form` move into `_Setting`. No change to
behaviour, compiled program or error messages; the `_is_block`-by-letter replacement must be confirmed against the
tests of `sum_over_samples=False`.

---

## 3. The graph declaration read as a mathematician (lane question 3)

### 3.1 Can each row be matched to a line of the mathematics?

Mostly yes. Read `Rule('mu_tilde', ('left', 'mu_tilde_step'), ('L', 'mu', 'xi', 'xi_tilde'), _NONE, False, 'zeros')`
as "μ̃ is a left sweep starting from zero, through `L`, using μ, ξ and ξ̃"; the formula is in the step's docstring
(`st:177`: `mu_tilde[i+1] = mu_term(mu_tilde[i], L[i], xi[i]) + mu_term(mu[i], L[i], xi_tilde[i])`). Of the 58 rows of
the probe graph on a frame:

| Rows | Count | Matches a line of the mathematics? |
|---|---|---|
| plain, residual, adjoint, dot (frame form and raw form), `Jp`, curvature | 42 | yes, through the step's docstring formula |
| short nodes `_eta_tilde_top`, `_eta_D_tilde_top`, `_eta_D_tilde_dot_top` | 3 | a performance form of a line (only the slots a block reads) |
| route rows `nu_L_dot`, `eta_D_dot` via `identity_step` (sv:444-447) | 4 | no: they say "the public name is the raw node when `core_directions` is given, else the frame node" |
| twins `_Jp.*`, `JtJp_seed`, `JtJp` ×3 (derived, sv:93-102) | 10 (+1) | yes once one knows "the same adjoint with another seed"; not in the source |

### 3.2 What in a row is not mathematics

| Element | Example | Mathematics? | Comment |
|---|---|---|---|
| driver | `'site'`, `'left'`, `'right'`, `'whole'` | yes, in plain words | a map; a recurrence in either direction; a function of whole variables |
| start | `'ones'`, `'zeros'`, a node (`'w_tilde'`) | yes | the boundary value of a recurrence |
| reads | `('R', 'mu', 'xi', 'xi_U_dot', 'U', 'H')` | yes, but positional | matched by position to the step's parameters `(G, mu, xi, xi_dot, G_up, H)` (st:323-330); the raw form's `('L', 'mu', 'xi', 'xi_dot', 'L', 'L_dot')` reads `L` twice, which only the step's signature explains |
| needs | `_NONE`, `_VAR`, `_COR`, `_COREWISE`, `frozenset({'Vc'})`, `'held:Jp'` | no: call conditions for route choice | abbreviations defined at sv:394-400 |
| carries_K | `True`/`False` | half: "linear in the direction" | whether the row's arrays have the direction stack `K` |
| row order | first applicable route wins | no | an implicit rule (sv:16-18); rows of one name must be written most specific first |
| private names | `_frame.nu_L_dot`, `_raw.eta_D_dot`, `_Jp.mu_tilde`, `_eta_tilde_top` | no | prefixes mark devices: the two forms of a direction, the second seed, the short form |
| `identity_step` | four route rows | no | a row whose step is the identity, so one public name can have two private sources |

### 3.3 Is there a legend?

Yes, in the module docstring (sv:5-352, 347 lines): the fields (sv:12-36), the bond offset (sv:38-39), the probe graph
as a table (sv:43-102, a copy of the code tested equal to it), the dot forms (sv:104-116), the twins (sv:118-125), the
corewise derivation and its rename table (sv:127-149), apply and entries (sv:151-214), the short form (sv:216-221), the
shapes (sv:223-280), the types (sv:282-288), layouts and masks (sv:290-349). A reader finds it; it is long, and it is
the only place the derived rows appear. What it lacks is the bridge to the paper.

### 3.4 The paper's letters and the engine's names

From `docs/entries_apply_probe.md` §8 (the paper writes `U, O, P, Q, δU, δG` for the library's `D, U, L, R, V, H`)
and the step formulas. Today nothing maps these: §8 maps them to functions that no longer exist (`compute_sigma`,
`compute_tau`, ...; 0 hits in `t3toolbox/`), and the glossary's entry "edge variables" (`docs/glossary.md:418`)
names `sigma`, `tau`, `dxi`, `deta`, which appear nowhere in the code. No user doc mentions `mu_R_dot` or `nu_L_dot`.

| Paper | What it is | Engine, on a frame | Engine, on a point `(B, G)` |
|---|---|---|---|
| `U, O, P, Q` | Tucker core; TT core over the free mode, left-orthogonal, right-orthogonal | stores `D`, `U`, `L`, `R` | `B` (as `D`), `G` (as `L`) |
| `δU, δG` | the direction's Tucker and TT variations | `V`, `H` (`variations`) | `core_directions = (D_dot, L_dot)` |
| `ξ̂_i = U_iᵀ w_i` | leaf | `xi` | `xi` |
| `μ̂` | left side through `P` | `mu` | `mu` |
| `ν̂` | right side through `Q` | `nu` | (none) |
| (right side through `P`) | used for `z` without `Vc`, the corewise gradient | `nu_L` | `nu` |
| `η̂_i` | trunk over `O_i` | `eta` | (none) |
| (trunk over `P_i`) | | `eta_D` | `eta` |
| `ẑ_i` | output | `z` | `z` |
| `δξ_i = δU_iᵀ w_i` | the direction's leaf | `xi_U_dot` | `xi_dot` (raw) |
| `σ` | left perturbation sweep (through `Q`) | `mu_R_dot` | `mu_dot` (raw) |
| `τ` | right perturbation sweep (through `P`) | `nu_L_dot` (private `_frame.nu_L_dot`) | `nu_dot` |
| `δη_i` | perturbation of the trunk, over `U_i` | `eta_D_dot` (private `_frame.eta_D_dot`) | `eta_dot` |
| `δz_i` | the tangent's output, `𝒥 p` | `Jp` | `Jp` |
| `z̃` | the seed: `M r`, or `c` for a transpose | `w_tilde` = flip(`M r`); `JtJp_seed` = flip(`c`) or flip(`M Jp`) | same |
| `δη̃` | adjoint of `δη`: `Uᵀ z̃` | `xi_tilde` (`_Jp.xi_tilde`) | `xi_tilde` |
| `τ̃` | adjoint of `τ` (a **left** sweep) | `mu_tilde` (`_Jp.mu_tilde`) | `mu_tilde` |
| `σ̃` | adjoint of `σ` (a **right** sweep) | `nu_tilde` (`_Jp.nu_tilde`) | `nu_tilde` |
| `δξ̃` | adjoint of `δξ` | `eta_tilde`, short `_eta_tilde_top` | `eta_tilde` |
| `δŨ, δG̃` | the gradient blocks | `V_tilde`, `H_tilde`; pair `g` (seed `M r`), `JtJp` (held seed) | same, in the point's basis |
| (none: the library's own) | second derivative, `Kp` | `*_tilde_dot`, `V_tilde_dot`, `H_tilde_dot`, `Kp` | same |

**A trap worth stating where the table goes:** the paper names an adjoint variable after the forward variable it is
adjoint to; the engine names every variable after the part of the network it contracts. So the paper's `τ̃` (adjoint of
the right sweep `τ`) is the engine's `mu_tilde`, a left sweep, and `δη̃` is `xi_tilde`. Matched by letter, the two
conventions mislead.

---

## 4. The step functions (lane question 4)

Every step has the same statics: `*, lens, order, form` in its signature (4 lines) and `lens=lens, order=...,
over_orders=form` as the second line of every `jet_contract` call (92 calls). The statics do not get in the way of
reading the contraction string, which is the first line; they double each step's height. `order=` is not boilerplate
everywhere: it is the output's jet shape, `_leaf_order(w, order)` for a leaf, `corner` for a readout at a lowered
corner, `order` otherwise, so that line carries mathematics in a third of the steps.

**`mu_step`** (st:91). Math: `μ_{i+1} = μ_i G_i(ξ_i)`.
```python
    return contractions.jet_contract('PWCa,Caib,PWCi->PWCb', mu_PWCa, G_Caib, xi_PWCi,
                                     lens=lens, order=order, over_orders=form)
```
2 code lines: 1 contraction, 1 statics. 9 signature lines, 1 docstring. Reads as the mathematics.

**`mu_dot_step`** (st:323). Math: `σ_{i+1} = σ_i R_i(ξ_i) + μ_i H_i(ξ_i) + μ_i U_i(δξ_i)` (paper's `σ`).
```python
    return (contractions.jet_contract('PWKCa,Caib,PWCi->PWKCb', mu_dot_PWKCa, G_Caib, xi_PWCi, ...)
            + contractions.jet_contract('PWCa,KCaib,PWCi->PWKCb', mu_PWCa, H_KCaib, xi_PWCi, ...)
            + contractions.jet_contract('PWCa,Caib,PWKCi->PWKCb', mu_PWCa, G_up_Caib, xi_dot_PWKCi, ...))
```
6 code lines: 3 contraction, 3 statics. The product rule is visible term by term, `K` on the dotted operand. The
same step serves the raw form (`L, L, L_dot`), so its parameter names are generic (`G`, `G_up`, `H`); the row says
which cores. Reads as the mathematics.

**`eta_tilde_step`** (st:202). Math: `η̃_i = μ̃_i U_i ν_{i+1} + μ_i U_i ν̃_{i+1}`. 4 code lines, 2 contraction, 2
statics. Reads as the mathematics.

**`eta_tilde_top_step`** (st:220). Math: the top `a` slots of `η̃_i` on every jet axis, `η̃_i[c−a+1 : c+1]`, `a` the
input's jet sizes clipped to the box, `c` the corner; slot `j` is the corner of the two products at `c − a + 1 + j`.
```python
    xnp, _, _ = get_backend(False, tree_contains_jax((mu_tilde_PWCa, mu_PWCa, G_Caib, nu_tilde_PWCb, nu_PWCb)))
    a = tuple(f + 1 for f in _leaf_order(w_PWo, order))
    slots = []
    for j in np.ndindex(*a):
        corner = tuple(n - a_k + 1 + j_k for n, a_k, j_k in zip(order, a, j))
        slots.append(contractions.jet_contract('PWKCa,Caib,PWCb->WKCi', mu_tilde_PWCa, G_Caib, nu_PWCb,
                                               lens=lens, order=corner, over_orders=form)
                     + contractions.jet_contract('PWCa,Caib,PWKCb->WKCi', mu_PWCa, G_Caib, nu_tilde_PWCb,
                                                 lens=lens, order=corner, over_orders=form))
    return xnp.stack(slots).reshape(a + slots[0].shape)
```
10 code lines: 4 contraction, 6 index arithmetic, dispatch and restacking. The hardest step to read, because the
mathematics is in the corner arithmetic, which the docstring states (st:232-234). Followable with effort; it is a
performance form, and the full `eta_tilde_step` beside it is the reference.

**`V_tilde_step`** (st:247). Math: `Ṽ_i = corner(η̃_i ⊗ w_i + η_i ⊗ w̃_i)`, summed over `W` or not.
```python
    if keep_W:                              # W kept: the readouts with W first
        return (contractions.jet_contract('PWKCi,PWo->WKCio', top_PWCi, w_PWo, lens=lens,
                                          order=_leaf_order(w_PWo, order), over_orders=form)
                + contractions.jet_contract('PWCi,PWKCo->WKCio', eta_PWCi, w_tilde_PWCo, ...))
    return (contractions.jet_contract('PWKCi,PWo->KCio', top_PWCi, w_PWo, ...,
                                      order=_leaf_order(w_PWo, order), ...)
            + contractions.jet_contract('PWCi,PWKCo->KCio', eta_PWCi, w_tilde_PWCo, ...))
```
9 code lines: the two-term readout written twice, differing only in `W` in the output spec. A flag selecting between
two bodies (brief test 6); six steps do this (round 1, H7). Reads as the mathematics once the reader sees the two
halves are the same.

**`w_tilde_step`** (st:979). Math: `w̃ = flip(M r)`, `M = b² f²` (block and full weight, `γ = 1`).
```python
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight)))
    seed = [jets._metric(array, block, full, None, xnp)[(slice(None),) * lead + (slice(None, None, -1),) * lens.P]
            for array, block, full, _, lead in _modes(kind, r, block_weight, _with_K(full_weight, kind, lens), xnp)]
    if kind != 'probe' or not isinstance(r, (tuple, list)):
        return seed[0]
    return tuple(seed)
```
6 code lines for one line of mathematics; the reader opens `_modes` (st:855, a list of 5-tuples: array, block row,
full weight's array, edge axes, leading mode axes), `_with_K` (st:884, insert `K` size-1 axes into the full weight)
and `jets._metric` (`jets.py:1027`). The arithmetic is one product and one slice; the rest is "which array of `r`
goes with which row of the weight", in three layouts (ragged probe, packed probe, apply/entries). Hard to follow
(section 6, case 4).

---

## 5. The helpers (lane question 5; brief section 2)

### 5.1 `sampling_variables.py`, all 46

Classes per brief test 3. "Name" is brief test 4: **pass** (a mathematician, or a reader who knows the library's
letters, would guess what it does), **part** (a programmer would guess; the role, not the content), **fail**.

| # | Name | sv:line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|---|
| 1 | `_entries` | 579 | 21 | module | the entries kind's rows, from apply's by a table of step substitutions | M (graph derivation) | part: "the entries kind's rows"; reads as "entries of something" |
| 2 | `_made` | 615 | 3 | 2 | names a graph makes, in first-row order | P | fail |
| 3 | `_public` | 620 | 3 | 1 | those without a leading underscore | P | pass |
| 4 | `_deps` | 625 | 5 | 5 | a row's reads, plus its start if that names a node | M (resolver) | pass |
| 5 | `_twin` | 646 | 4 | 3 | the name of a row's copy on the `Jp`-seeded path | P (naming) | fail: coined word |
| 6 | `_jp_twins` | 652 | 26 | 2 | derive the rows of the adjoint seeded by `Jp` (or a held seed) | M (graph derivation) | fail |
| 7 | `_corewise` | 695 | 29 | module | derive a point's graph: drop rows reading `U R V H Vc`, rename by table, add twins | M (graph derivation) | part: names the call type, not "graph" |
| 8 | `_manifold` | 726 | 9 | module | rows plus twins | F (4 code lines) | part |
| 9 | `_base` | 775 | 5 | 2 | strip `_Jp.`/`_frame.`/`_raw.` and the leading underscore | P (name parsing) | fail |
| 10 | `_letter` | 782 | 3 | 1 | `mu`, `nu`, `xi`, `eta`, ... of a name | P (name parsing) | pass |
| 11 | `_table_name` | 787 | 6 | 5 | which `_SHAPES` key a name's shape is read from | P (shape table) | fail |
| 12 | `_closure` | 851 | 35 | 1 | the rows that make `want`, in order (the resolver) | M (resolver) | pass: the right word |
| 13 | `_closure.visit` | 866 | 16 | 1 | depth-first step of the resolver | M (resolver) | pass |
| 14 | `_names` | 896 | 9 | 1 | names a call accepts in `want` (public, and `'w'`) | P | part |
| 15 | `HeldVariables._require_slot` | 988 | 4 | 1 | unknown slot raises | V | pass |
| 16 | `_bonds` | 1058 | 3 | 1 | bond sizes `0..d` of TT cores | P | pass |
| 17 | `_core_shapes` | 1063 | 11 | 2 | shapes of a store's cores (ragged each, uniform the supercore once) | P | pass |
| 18 | `_read_K` | 1076 | 41 | 1 | read the direction stack `K` off `V[0]` or `D_dot[0]` and check every direction has `K + C` | V + P | pass |
| 19 | `_read_setting` | 1119 | 57 | 1 | `d`, `F`, `F_in`, `W`, `C`, sizes, `K` (also off a held seed) | P | part: "setting" is generic |
| 20 | `_check_stacks` | 1178 | 94 | 1 | `C` on every core, `W`/`N_i` on every input, core sizes of every direction | V | pass |
| 21 | `_check_data_space` | 1274 | 22 | 1 | `y` or full weight against `z`'s shape | V | pass |
| 22 | `_entry` | 1298 | 4 | 5 | a name's `(index, jets, size)` code for a kind | P (shape table) | fail: collides with the entries kind |
| 23 | `_shape` | 1304 | 26 | 1 | a variable's shape at index `i` | P (shape table) | pass |
| 24 | `_count` | 1332 | 3 | 1 | `d+1` for a bond variable, `d` otherwise | P (shape table) | part |
| 25 | `_expected` | 1337 | 13 | 1 | shapes of a whole held variable | V (shape table) | fail: expected what? |
| 26 | `_is_block` | 1352 | 5 | 1 | is a row a block (for `keep_W`) | P | pass |
| 27 | `_check_form` | 1359 | 29 | 1 | a held value's container and shapes; recognises `PackedVectors` by type name | V | part |
| 28 | `_per` | 1396 | 9 | 3 | what a held tuple runs over: `'site'`/`'bond'`/`'mode'`/`'blocks'` | V/P (messages, per-mode test) | fail |
| 29 | `_check_held` | 1407 | 5 | 1 | every held slot against the table | V | pass |
| 30 | `_site_body` | 1419 | 14 | 1 | memoized map body for a step (stable identity for jax's cache) | P | part |
| 31 | `_site_body.body` | 1430 | 2 | 1 | the adapter | P | part |
| 32 | `_sweep_body` | 1436 | 6 | 1 | memoized scan body | P | part |
| 33 | `_sweep_body.body` | 1438 | 3 | 1 | the adapter | P | part |
| 34 | `_with_end` | 1444 | 7 | 1 | prepend or append the start bond | F (1 code line) | fail |
| 35 | `_at_sites` | 1453 | 6 | 1 | a bond variable at the sites: `mu` at `i`, `nu` at `i+1` | M (runner) | pass |
| 36 | `_run` | 1461 | 37 | 1 | run one row by its driver | M (runner) | pass |
| 37 | `_leaves` | 1500 | 7 | 1 | arrays of a nested value | P (dtype) | pass |
| 38 | `_cast` | 1509 | 7 | 1 | cast a nested value | P (dtype) | pass |
| 39 | `_families` | 1550 | 11 | 1 | a uniform frame's masks by edge kind | P (masks) | fail: coined word |
| 40 | `_masked` | 1563 | 23 | 2 | `where(mask, x, 0)`, masks placed on their axes | P (masks) | pass |
| 41 | `_mask_variable` | 1588 | 20 | 1 | mask a variable by its table entry | P (masks) | pass |
| 42 | `_uniform_index` | 1610 | 24 | 1 | the uniform entries index: integer dtype, range, negative wrap | V | part |
| 43 | `_closure_facts` | 1640 | 47 | 2 | check kind, order, `want`, `held`; the facts; the closure | V + M | part: "facts" is a coined word |
| 44 | `_require_layout` | 1897 | 18 | 37 | refuse the other layer's frame, naming the twin | V | pass |
| 45 | `_require_ragged_engine_sample` | 1917 | 38 | 2 | ragged sample's container, members, index count | V | pass |
| 46 | `_require_uniform_engine_arguments` | 1961 | 60 | 2 | every uniform argument one packed array | V | pass |

**Counts by class:** M 8 (graph derivation 3, resolver 3, runner 2), F 2, P 23, V 13 (counting the two mixed
ones, `_read_K` and `_closure_facts`, by their larger part). No D, I or X. 29 of 46 have one caller, and 3 more (`_entries`, `_corewise`, `_manifold`) are called once, at
import.
**Counts by name:** pass 23, part 13, fail 10. The ten that fail are all P or graph-naming helpers whose names
describe a role in the machinery (`_made`, `_base`, `_table_name`, `_entry`, `_expected`, `_per`, `_with_end`,
`_families`) or a coined word (`_twin`, `_jp_twins`).

### 5.2 `sampling_steps.py` (6) and the entry modules (5)

| Name | `file:line` | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_leaf_order` | st:66 | 5 | 9 | the leaf's jet shape: the input's jet sizes clipped to the box | M | pass |
| `_numpy_set` | st:836 | 3 | 1 | `out[where] = values` (numpy has no `.at[].set`) | P (dispatch) | part |
| `_modes` | st:855 | 27 | 3 | the arrays of a `z`-typed value, each with its block row, full weight, edge axes and lead | P (layout) | fail: not about modes in the mathematical sense only |
| `_with_K` | st:884 | 22 | 2 | insert `K` size-1 axes into the full weight | P (layout) | fail: says "with K", not "the weight placed against K" |
| `_with_K.placed` | st:898 | 5 | 1 | the reshape | P | part |
| `_weighted_sum` | st:908 | 20 | 2 | `⟨v, M v⟩` summed over modes, slots, samples, edge | M | pass |
| `probing._require_per_mode` | `probing.py:429` | 10 | 4 | a per-mode argument is a tuple or list | V | pass |
| `probing._dense_contract_one_mode` | `probing.py:441` | 21 | 1 | dense reference, one mode | M | pass |
| `probing._dense_jet` | `probing.py:464` | 68 | 2 | dense reference of probe and apply with jets | M | part |
| `utv._gauge_masks_over_Knew` | `utv_sampling.py:88` | 11 | 1 | the variation masks over the result's stack | P (masks) | fail: `Knew` |
| `utv._remasked_transpose_output` | `utv_sampling.py:101` | 11 | 3 | multiply the engine's (already masked) blocks by their masks again, attach masks | P (masks) | part |

---

## 6. The hardest cases

### Case 1. The main function: the interpreter between its checks

*Mathematics.* Resolve the rows that make `want`; run each once in order.

*Code.* sv:2245-2332, condensed (message text elided):

```python
    facts = _closure_facts(kind, frame, want, order, y, variations, core_directions, Vc, held)     # resolve
    order, want, uniform, call, held_names, w_given, rules = facts
    stores = dict(zip(('D', 'L') if call == '_corewise' else ('D', 'U', 'L', 'R'), frame))
    d = len(frame[0])
    if not uniform:
        _require_ragged_engine_sample(kind, sample, d, order)
        for what, given in (('y', y), ('the full weight', full_weight)):
            if kind == 'probe' and given is not None and packing._form(given) != 'ragged': raise TypeError(...)
        for name in (() if held is None else held.keys()):
            if _per(name, kind) == 'mode' and packing._form(held[name]) != 'ragged': raise TypeError(...)
        if kind == 'entries':
            sample = packing._require_index_members(sample, 'sampling_variables: ')
    else:
        _require_uniform_engine_arguments(kind, frame, sample, order, y, full_weight, Vc, variations,
                                          core_directions, held)
        if kind == 'entries' and (np.ndim(sample) < 1 or np.shape(sample)[0] != d): raise ValueError(...)
    masks = None
    if uniform:
        masks = _families(frame)
        if kind == 'entries':
            sample = _uniform_index(sample, frame[-2])
    graph = _GRAPHS[kind, call]
    seed_name = next((name for name in ('JtJp_seed', 'Jp') if held is not None and name in held), None)
    setting = _read_setting(kind, stores, frame_stack_shape(frame), sample, order, variations, graph,
                            core_directions, keep_W=not sum_over_samples, masks=masks,
                            held_seed=None if seed_name is None else held[seed_name], held_seed_name=seed_name)
    _check_stacks(setting, stores, sample, Vc, variations, core_directions)
    for given, size_one, what in ((y, ('C',), 'the data y'), (full_weight, ('W', 'C'), 'the full weight')):
        if given is not None:
            _check_data_space(setting, given, size_one, what)
    _read_block_weight(block_weight, ((setting.d,) if kind == 'probe' else ()) + setting.box, kind, order, ...)
    if held is not None:
        _check_held(held, setting)
    held_values = {name: held[name] for name in held_names}
    use_jax = tree_contains_jax((frame, sample, y, block_weight, full_weight, variations, core_directions, Vc, ...))
    xnp, xmap, xscan = get_backend(uniform, use_jax)
    ...                                                   # 20 more lines: inputs, entry masking, dtype, cast
    lens = contractions.GroupLengths(P=m, W=len(setting.W), K=len(setting.K), C=len(setting.C))   # run
    lens_no_K = dc.replace(lens, K=0)
    form = 'scan' if uniform else 'loop'
    for rule in rules:
        values[rule.name] = _run(rule, values, lens if rule.carries_K else lens_no_K, setting, form, dtype, ...)
    out = tuple(sample if (name == 'w' and w_given) else values[name] for name in want)
    if uniform:
        out = tuple(_mask_variable(name, value, setting) for name, value in zip(want, out))
    return out
```

*What makes it hard.* Test 5: 9 of 81 code lines are the interpreter, split 70 lines apart. Test 2: the checks reach
14 helpers, so a reader looking for "what runs" opens them before learning they are checks. Test 6: `K` is read in
two places (directions in `_read_K`; a held seed in `_read_setting`, sv:1160-1169), the layout switch (`if uniform`,
`if not uniform`) appears five times in the body. Test 7: the ragged sample's container and members are checked by the
frontend (`check_vectors`, `packing.py:536`) and again here (`_require_ragged_engine_sample`, `_check_stacks`) on the
same call; both are kept for backend users, but a reader of `x.probe` meets them twice.

*Rewrite sketch.* Section 2.3. Every check, mask and cast is kept; they move into two units named for their job, and
the interpreter becomes five contiguous lines.

*Honest cost.* Two new one-caller helpers, one of them long (~90 lines of checks); no change to behaviour, messages
or the compiled program. The checks are not reduced: that is not this lane's question.

### Case 2. The rows that run are not rows a reader can find

*Mathematics.* On a point `(B, G)`, `ν_i = G_i(ξ_i) ν_{i+1}`; for a transpose, the adjoint with seed `c̃`.

*Code.* The source declares (sv:410-413):

```python
    Rule('nu',             ('right', 'nu_step'),            ('R', 'xi'),                   _NONE,             False, 'ones'),
    Rule('nu_L',           ('right', 'nu_step'),            ('L', 'xi'),                   _NONE,             False, 'ones'),
    Rule('eta',            ('site', 'eta_step'),            ('mu', 'U', 'nu'),             _NONE,             False),
    Rule('eta_D',          ('site', 'eta_step'),            ('mu', 'L', 'nu_L'),           _NONE,             False),
```

and on a point the engine runs `nu ← nu_step(L, xi)` and `eta ← eta_step(mu, L, nu)`: the rows `nu_L` and `eta_D`,
renamed at import (sv:685-723):

```python
_COREWISE_RENAME = {
    'nu_L': 'nu', 'eta_D': 'eta', 'nu_L_tilde': 'nu_tilde', 'eta_D_tilde': 'eta_tilde',
    'nu_L_dot': 'nu_dot', 'eta_D_dot': 'eta_dot', 'nu_L_tilde_dot': 'nu_tilde_dot', 'eta_D_tilde_dot': 'eta_tilde_dot',
    '_raw.nu_L_dot': '_raw.nu_dot', '_raw.eta_D_dot': '_raw.eta_dot',
    '_eta_D_tilde_top': '_eta_tilde_top', '_eta_D_tilde_dot_top': '_eta_tilde_dot_top',
    'variations': 'core_directions',
}
...
    while True:
        alive = {rule.name for k, rule in enumerate(rows) if k not in dropped_rows}
        more = {k for k, rule in enumerate(rows) if k not in dropped_rows and (
            rule.name.startswith('_frame.') or '_manifold' in rule.needs or set(_deps(rule)) & _COREWISE_DROP
            or any(dep not in alive and dep in names for dep in _deps(rule)))}
        ...
    renamed = tuple(rule._replace(name=rename(rule.name), reads=tuple(map(rename, rule.reads)),
                                  needs=frozenset(map(rename, rule.needs)), start=...) for rule in kept)
```

The transposes likewise run `_Jp.xi_tilde`, `_Jp.mu_tilde`, ..., `JtJp`, written by `_jp_twins` (sv:652-677) from the
residual's rows with every read renamed and three routes for `JtJp`. The entries kind's rows are a third derivation
(`_entries`, sv:579, step substitution).

*What makes it hard.* A reader who searches the source for how `nu` is computed for `x.probe(ww)`, the plainest
request, finds a row that reads `R` and never runs on a point. To know what runs he must simulate a fixpoint drop and
a rename in his head, or read the docstring's rename table and remember to apply it. For the transposes he must know
the twin convention (`'_Jp.' + name.lstrip('_')`, `w_tilde ↦ JtJp_seed`, `g ↦ JtJp`). The derivation is good
engineering (round 1: writing the point's rows by hand would be ~90 more rows, and Nick wants each sweep once on a
point), but its result is not on the page.

*Rewrite sketch* (two options; both keep every rule, both layouts, jets, the routes and the twins):

(a) **Keep the derivation; show its result where the reader looks.** Each kind's module docstring gets one running
example of what a request computes, through the public `computed_names` (so it stays true):

```python
    >>> sorted(computed_names('probe', x, ww, ('z',)))             # on a point: one sweep each way through G
    ['eta', 'mu', 'nu', 'xi', 'z']
    >>> sorted(computed_names('probe', frame, ww, ('JtJp',), held=HeldVariables(JtJp_seed=c)))
    ['JtJp', 'eta', 'mu', 'nu', 'xi']                               # the _Jp.* rows are private
```

and the rename table moves next to the four rows it changes, as a comment on `Rule('nu_L', ...)`:
`# on a corewise point this row is nu (the point has one basis per edge; _COREWISE_RENAME)`.

(b) **Do not rename on a point.** A point `(B, G)` is read as the frame `(B, ·, G, ·)` restricted to the rows that
read only `D`, `L` and the raw direction; the names keep their basis, so what runs on a point is `Rule('nu_L', ...)`
as written:

```python
_COREWISE_DROP = frozenset({'U', 'R', 'V', 'H', 'Vc'})   # a point has no U or R, and no frame form of a direction

def _corewise(rows, kind):
    '''A point's graph: the manifold rows that read none of U, R, V, H, Vc nor a frame node, and none of what such a
    row makes; the names as on a frame (nu_L is the right side through the point's G), then the twins.'''
    names = {rule.name for rule in rows}
    dropped = set()
    while True:
        alive = {rule.name for k, rule in enumerate(rows) if k not in dropped}
        more = {k for k, rule in enumerate(rows) if k not in dropped and (
            rule.name.startswith('_frame.') or '_manifold' in rule.needs or set(_deps(rule)) & _COREWISE_DROP
            or any(dep in names and dep not in alive for dep in _deps(rule)))}
        if not more:
            break
        dropped |= more
    kept = tuple(rule for k, rule in enumerate(rows) if k not in dropped)
    return kept + _jp_twins(kept, _JP_PATHS[kind, '_corewise'], 'core_directions', '_corewise')
```

*Honest cost.* (a) costs a few doctest lines and no code; the derivation stays a thing to learn. (b) removes the
rename table, its invariant check, 5 `_SHAPES` entries and 4 `HeldVariables` slots, but changes 12 public names on a
corewise call (`nu` becomes `nu_L`, `eta` becomes `eta_D`, ...), so tests and docs that use them change
(`test_sampling_corewise.py`), and it reverses Nick's ruling O-13 ("a name with a basis is unknown on a point").
`_JP_PATHS[kind, '_corewise']` would then name `_eta_D_tilde_top`, as the manifold paths of the corewise route do. A
question for Nick: on a point, names that drop the basis because it is redundant there, or one name per quantity
everywhere? Neither option touches the twins, which are a feature; for them (a) is the only remedy.

### Case 3. The shape table: a second declaration with a five-deep lookup

*Mathematics.* A held variable has the shape the engine would give it: `P + W + [K] + C + (edge,)` at each index, the
index over bonds `0..d` (`mu`, `nu`), sites or modes `0..d-1`; a block the core's shape.

*Code.* `_check_held` (sv:1407) → `_expected` (sv:1337) → `_count` (sv:1332), `_shape` (sv:1304) → `_entry`
(sv:1298) → `_table_name` (sv:787) → `_base` (sv:775), over the table in a code language:

```python
_SHAPES = {
    'xi':              ('site', 'leaf', 'nD'),
    'mu':              ('bond', 'F',    'rL'),
    ...
    'V_tilde_dot':     ('site', 'none', 'VD'),
    'H_tilde_dot':     ('site', 'none', 'HL'),
    ...
}
_KIND_SHAPES = {'apply': {'z': ('one', 'F', None), ...}, 'entries': {... the same ...}}

def _table_name(name):
    if name in _SHAPES:
        return name
    base = _base(name)
    return base if base in _SHAPES else '_' + base

def _shape(name, i, setting):
    if name == 'f': return setting.C
    if name == 'r_block_sumsq': return ((setting.d,) if setting.kind == 'probe' else ()) + setting.box
    K = setting.K if name in setting.with_K else ()
    if name == 'Jp_norm_sq': return K + setting.C
    index, jets, size = _entry(name, setting.kind)
    if index == 'one': return setting.box + setting.W + K + setting.C
    sizes = setting.sizes
    if jets == 'none':
        core = {'V':  lambda: (sizes['nU'][i], sizes['N'][i]),
                'H':  lambda: (sizes['rL'][i], sizes['nD'][i], sizes['rR'][i + 1]),
                'VD': lambda: (sizes['nD'][i], sizes['N'][i]),
                'HL': lambda: (sizes['rL'][i], sizes['nD'][i], sizes['rL'][i + 1])}[size]()
        return (setting.W if setting.keep_W else ()) + K + setting.C + core
    jet_sizes = tuple(min(a, f) for a, f in zip(setting.F_in[i], setting.box)) if jets == 'leaf' else setting.box
    return jet_sizes + setting.W + K + setting.C + (sizes[size][i],)
```

The same shapes are declared three more times: in the 41 field comments of `HeldVariables` (sv:940-981), in the
docstring table (sv:232-272, tested equal), and implicitly in every step's signature comment.

*What makes it hard.* Test 2: depth 5 for a lookup. Test 4: `_entry`, `_table_name`, `_expected`, `_per` name roles.
Test 7: one fact, four homes. And the runner leans on the table for two facts the letter states: whether a read is a
bond variable (`_at_sites`, sv:1455) and whether a row is a block (`_is_block`, sv:1352).

*Rewrite sketch.* Keep the table for what needs sizes (the held check, the uniform masks); let the letter answer the
two yes/no questions (section 2.3: `_letter(name) in _BOND_OFFSET`, `_letter(name) in ('V', 'H')`); and give
`_shape` the name's kind of index directly, so `_table_name` and `_entry` leave the path:

```python
def _shape(name, i, setting):
    '''The shape of the variable `name` at index i (None for a variable with no index).'''
    letter, K = _letter(name), (setting.K if name in setting.with_K else ())
    if name == 'f':
        return setting.C
    if name == 'r_block_sumsq':
        return ((setting.d,) if setting.kind == 'probe' else ()) + setting.box
    if name == 'Jp_norm_sq':
        return K + setting.C
    if letter in ('z', 'r', 'w', 'Jp', 'JtJp') and setting.kind != 'probe':    # apply, entries: one array
        return setting.box + setting.W + K + setting.C
    _, jets, size = _SHAPES[_base(name)]
    n = setting.sizes
    if letter in ('V', 'H'):                                                    # a block: the core's shape
        core = {'V': (n['nU'][i], n['N'][i]), 'H': (n['rL'][i], n['nD'][i], n['rR'][i + 1]),
                'VD': (n['nD'][i], n['N'][i]), 'HL': (n['rL'][i], n['nD'][i], n['rL'][i + 1])}[size]
        return (setting.W if setting.keep_W else ()) + K + setting.C + core
                                                                                # an edge variable: jets, then its edge
    F = (tuple(min(a, f) for a, f in zip(setting.F_in[i], setting.box)) if jets == 'leaf' else setting.box)
    return F + setting.W + K + setting.C + (setting.sizes[size][i],)
```

*Honest cost.* Small. `_KIND_SHAPES` becomes one line of `_shape`; `_table_name`'s fallback (`'_' + base`, for the short
nodes `_eta_tilde_top`, whose `_SHAPES` keys keep the underscore) would need the table keyed without it. The held
check, the masks and the docstring table are unchanged. I am not sure the letter test covers every private node
(`_eta_tilde_top` is a site variable with letter `eta`: correct), but the rows are few and a test of
`_at_sites`/`_is_block` against `_SHAPES` for every name of every graph would settle it at import.

### Case 4. The whole steps: one product, three layouts, a 5-tuple

*Mathematics.* `w̃ = flip(M r)`, `f = ½⟨r, M r⟩`, `⟨Jp, M Jp⟩`, per-block `⟨r, M r⟩`, with `M = b² f²`.

*Code.* `w_tilde_step` (section 4) and its helpers (st:855-905):

```python
def _modes(kind, value, block_weight, full_weight, xnp):
    if kind == 'probe' and isinstance(value, (tuple, list)):     # ragged: one per mode
        return [(xnp.asarray(value[i]), None if block_weight is None else block_weight[i],
                 None if full_weight is None else full_weight[i], 1, 0) for i in range(len(value))]
    if kind == 'probe':                                 # packed: one array, its mode axis leading, the whole table
        return [(xnp.asarray(value), block_weight, full_weight, 1, 1)]
    return [(xnp.asarray(value), block_weight, full_weight, 0, 0)]

def _with_K(full_weight, kind, lens):
    if full_weight is None or lens.K == 0:
        return full_weight
    def placed(omega, lead):
        shape = tuple(np.shape(omega))
        at = lead + lens.P + lens.W
        xnp, _, _ = get_backend(False, tree_contains_jax(omega))
        return xnp.reshape(omega, shape[:at] + (1,) * lens.K + shape[at:])
    if kind == 'probe' and isinstance(full_weight, (tuple, list)):
        return tuple(placed(omega, 0) for omega in full_weight)
    return placed(full_weight, 1 if kind == 'probe' else 0)
```

*What makes it hard.* Test 4: `_modes` returns a list of 5-tuples whose fields (`edge`, `lead`) are integers the
reader must decode; `_with_K` says "with K" for "the full weight given size-1 axes for `K`". Test 6: the layout and
the kind are threaded through every whole step as `kind` plus `isinstance` tests. Test 5: the weight product is in
`jets._metric`, the flip is a slice expression in the comprehension, and the reassembly is an `if` after it. The steps
module's own docstring promises "a step knows nothing of the layout" (st:10-11); the whole steps are where that
breaks, by necessity, since a probe object is a tuple on one layout and an array on the other.

*Rewrite sketch.* Write the layout cases out where the mathematics is; keep `_with_K` (renamed for what it does) and
`jets._metric` (the library's one home of `M`):

```python
def w_tilde_step(r, block_weight, full_weight, *, lens, order, form, kind):
    '''The seed of the adjoint, w_tilde = flip(M r), M = block_weight**2 * full_weight**2 (gamma = 1).'''
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight)))
    full_weight = _full_weight_against_K(full_weight, kind, lens)    # the weight has no K; r may (JtJp_seed)
    if kind == 'probe' and isinstance(r, (tuple, list)):              # ragged probe: mode i has block row i
        return tuple(jets._flipped(jets._metric(r_i, _at(block_weight, i), _at(full_weight, i), None, xnp), lens.P)
                     for i, r_i in enumerate(r))
    lead = 1 if kind == 'probe' else 0                                # a packed probe r: its mode axis first
    return jets._flipped(jets._metric(xnp.asarray(r), block_weight, full_weight, None, xnp), lens.P, lead)
```

with `_at = lambda w, i: None if w is None else w[i]`, and `f_step`, `r_block_sumsq_step`, `Jp_norm_sq_step` written
the same way (each: the ragged-probe case, then the one-array case, two lines each).

*Honest cost.* The ragged/one-array split is written in four steps instead of once in `_modes` (about 8 lines of
repetition). `_weighted_sum` (st:908) would keep a two-case body. No change to numbers or the compiled program;
`jets._flipped` exists (`jets.py:341`).

---

## 7. The named entries (lane question 6)

Every engine entry reads "check the layer, maybe flip `c`, make one call": two or three code lines under a 30-60
line docstring. They do read that way. The pattern, all 37 (bodies listed in round 1's Appendix D and confirmed by
grep):

| Operation | Body | What it asks the engine | Does the entry say why? |
|---|---|---|---|
| value of a point (`t3_probe`, `ut3_apply`, ...) | `_require_layout`; `want=('z',)` | `z` on a point | yes: "wanting `z` on the point" |
| tangent (`tv_probe`, `utv_*`) | `want=('Jp',)`, `variations=` | `Jp` along the frame form | yes |
| corewise tangent | `want=('Jp',)`, `core_directions=` | `Jp` along the raw form | yes |
| tangent and corewise transposes (12) | `held=HeldVariables(JtJp_seed=_flipped_held(c, order, lead))`; `want=('JtJp',)` | "the twin of `g` with its seed held" | in prose only: the request's names say `J^T J p`, the operation is `J^T c` |
| corewise Hessians (6) | `held=HeldVariables(w_tilde=_flipped_held(c, order, lead))`; `want=('Kp',)` | `Kp` with the residual's seed replaced by `c` | in prose only |
| `ut3_full_sum` | apply at ones | `z` | yes |

What a reader cannot see from an entry:

- **Which sweeps run.** `want=('z',)` does not say "ξ, μ, ν, η on the point". The fix that cannot go stale is a
  `computed_names` line in one doctest per kind module (case 2, option a).
- **The seed device.** `want=('JtJp',)` with `held=HeldVariables(JtJp_seed=...)` is how the engine's language spells
  `J^T c`; the docstrings say so (`probing.py:144-146`), but a reader matching names to mathematics is misled by
  `JtJp`. Since the twins are a feature, the remedy is words: a one-line comment at each of the 18 sites, or (cheaper)
  a module-docstring sentence per kind.
- **`lead`, a layout code.** `_flipped_held(c, order, None | 0 | 1)` (`jets.py:349`): `None` a ragged probe tuple, `1` a
  packed probe array, `0` apply. Three magic values across 12 sites (the 6 entries sites pass `c` unflipped).
- **The entries kind passes `c` unflipped** with the comment "no jet axes: c is its own flip" (`entries.py:233`):
  correct and stated.
- The utv transposes then multiply the engine's (already masked) blocks by their masks a second time
  (`utv_sampling.py:101-111`), a step the ragged twin lacks.

Each entry restates its own name as a string for `_require_layout` (`probing.py:83`: `'t3_probe',
'ut3_sampling.ut3_probe'`), 37 times. Harmless; noted as a habit.

---

## 8. `HeldVariables` (lane question 7)

**What it is** (sv:911-1035): a frozen dataclass with 41 optional fields, one per public variable of any graph
(corewise names included), each with a type annotation and a shape comment; dictionary methods over the filled
fields (`[]`, `in`, `keys`, iteration, `len`); `with_values` returns a new record; `==` raises; registered as a jax
pytree whose static structure is the tuple of filled names.

**What it does that a `dict` of arrays would not:**

| Property | `HeldVariables` | A `dict` | Matters for the engine? |
|---|---|---|---|
| A misspelled name | refused at construction (Python's dataclass `__init__`: `TypeError: unexpected keyword argument 'mu_tlide'`, confirmed) | carried to the engine | only if the engine does not check keys; it checks `want`'s names already (sv:1671-1678) and could check `held`'s in the same line |
| A name valid elsewhere but not in this call | accepted and ignored (confirmed: a held `nu_L` of zeros on a point leaves `z` unchanged) | same, unless the engine checks keys against this call's names | a dict plus an engine key check would be *stricter* than the class |
| Immutability | frozen; `with_values` copies | mutable | no: the engine copies the values it reads (sv:2290) |
| `==` | raises (the library's rule for array-carrying classes) | compares arrays elementwise or raises | no |
| `jit` and compile keys | custom pytree: static part = filled names in slot order | built-in pytree: static part = sorted keys | no difference in what triggers a recompile |
| Typing | 41 annotated fields with shape comments | `typ.Mapping[str, ...]` with one comment | the annotations are a third copy of `_SHAPES`; the engine's real check is `_check_held` against `_SHAPES` |
| Accepted by the engine | yes | no: `_closure_facts` refuses anything else (sv:1664-1665) | a choice, one line |

So the class buys early refusal of a misspelled name, and one place where the holdable names are listed with their
shapes. It costs about 125 library lines with its docstring, a pytree registration, its own test file, and a list of 41 names that must agree
with the graphs (a test checks it).

**What Nick asked for.** The design notes quote only the first half of his O-8 ruling. In full
(`dev/archive/graded_messages_2026-12-05/TARGET_DECISIONS.md:267-270`): *"We are dancing around the fact that the
natural datatype for held variables really is a dictionary. I'll allow a dictionary or dictionary-like object here.
What about a held variables object, which has slots for all the allowable held variables only. It can be used like a
dictionary, but will refuse if someone tries to put in an invalid key."* The class is what he proposed. The question
for him is only whether, seen built, the 41 declared slots are worth it against a plain dict whose keys the engine
checks against the call's own names (which would also catch the foreign-but-valid name above). Reversing either way
is small: the class has 2 library users outside the engine and the 18 entries (`fitting.py:681`, `optimizers.py:329`).

---

## 9. Habits

1. **The interpreter's entry point does everything else first.** Checks, layout reading, dtype and masking are
   written inline between "resolve" and "run" (sv:2245-2332). *Guide:* in an interpreter, keep resolve-and-run
   contiguous in its entry function and put argument checking and input preparation in one unit each, named for the
   job.
2. **Derived rows the reader cannot grep.** Three import-time derivations (corewise rename, twins, entries
   substitution) produce most of what runs on a point and every row of a transpose (sv:579-756). *Guide:* when a
   declaration is transformed before use, show the transformed result where the reader looks (a running example
   through `computed_names`, or a comment on the rows the transform changes), and prefer transforms that drop rows
   to transforms that rename them.
3. **One fact, several homes, kept equal by tests.** The probe graph in code and in a docstring table (sv:43-102 vs
   407-517); shapes in `_SHAPES`, in 41 `HeldVariables` comments, in the docstring table; `_DIRECTION_MASKS` beside
   `_UNIFORM_MASKS` (sv:768 vs 1531). *Guide:* one home per fact; a docstring may show a running example, not a copy.
4. **Lookups that name a role, chained.** `_check_held → _expected → _shape → _entry → _table_name → _base`;
   `_run → _at_sites → _table_name → _base`, `_letter`; `_mask_variable → _entry`. Each link is 1-6 lines named for
   what it does in the machinery (`_entry`, `_expected`, `_per`, `_with_end`, `_made`). *Guide:* a helper of under
   five lines with one caller is inlined unless its name states a mathematical fact (`_letter` does; `_with_end`
   does not).
5. **Layout threaded into the mathematics through codes.** `lead` 0/1/None (`jets._flipped_held`, 12 sites); `_modes`'
   5-tuples with `edge` and `lead`; `'lo'`/`'hi'` mask parts (sv:1527-1535); `kind` in every whole step. *Guide:*
   when a computation differs by layout, write the cases as visible branches beside the mathematics, not as integers
   that a shared helper decodes.
6. **A flag that selects a second body.** `keep_W` doubles six readout steps (st:261-269, 287-300, 581-589, 613-650,
   727-731, 746-751). *Guide:* noted for Nick's decision (round 1 H7: the literal-string rule against one body).
7. **The same input checked at two layers on one call.** `check_vectors` in the frontend, then
   `_require_ragged_engine_sample` and `_check_stacks` in the engine, on the same `ww` (section 1.1). *Guide:* each
   check has one home; the frontend can rely on the backend's, or the backend's can say it is the one.

---

## 10. Models

| Function | What it does right |
|---|---|
| The step functions of the plain, dot, tilde and tilde-dot grades (st:77-650, except the `_top` loops and the `keep_W` doubles) | One `jet_contract` per product-rule term, the string a literal, the formula in the docstring, locals suffixed with their axes. `mu_dot_step` is the paper's `σ` recurrence term for term. |
| `_closure` (sv:851) | A recognisable algorithm (depth-first topological sort with route choice) in 24 lines, its error naming the chain that needed the missing argument. |
| `_run` (sv:1461) | Three drivers, three short branches; the boundary value and the direction of the sweep are visible. |
| The `Rule` rows of the plain, adjoint and dot grades | Each row a recurrence's name, direction, cores and boundary value; a reader can scan the dependency structure of every sweep. |
| `start_ones`, `start_zeros`, `start_node` (st:1088-1124) | Boundary values as functions, one line of mathematics each. |
| `_weighted_sum` (st:908) | `⟨v, M v⟩` in a loop, the metric from its one home. |

---

## 11. Deviations from a clean specification

- **A name means two things by call type.** `nu` is the right side through `R` on a frame and through `G` (the
  base point's `L`) on a point; likewise `eta`, and 10 more (sv:685-691).
- **`JtJp` names an operation that is `Jᵀc` in all 12 transposes**, with three routes; there its seed slot `JtJp_seed`
  holds `flip(c)`, not anything of `Jp` (sv:93-102, `probing.py:174`).
- **The steps module promises the steps know nothing of layout** (st:10-11); the whole steps branch on ragged versus
  packed and on kind (st:855-1081).
- **The glossary names variables that do not exist** (`sigma`, `tau`, `dxi`, `deta`, `docs/glossary.md:418`), and the
  docs' paper map names deleted functions (`docs/entries_apply_probe.md` §8).
- **`HeldVariables` accepts a name foreign to the call** and ignores it (section 8).
- **`_check_form` recognises the frontend's `PackedVectors` by its type's name** (sv:1371), the backend knowing a
  frontend class.
- **The uniform transposes mask the engine's already-masked blocks again** (`utv_sampling.py:101-111`); the ragged
  twins do not need to.
- **The docstring table of the probe graph is a copy of the code**, tested equal (sv:43-102).

---

## 12. Not determined

- Whether the letter test (`_letter(name) in ('mu', 'nu')` for a bond, `in ('V', 'H')` for a block) agrees with
  `_SHAPES` for every name of every graph, private nodes included: argued from the table, not run.
- Whether gathering the checks into one `_checked_setting` changes the order in which errors are raised for a call
  wrong in two ways (tests that assert a specific message for a doubly wrong call would show it).
- The cost of a jax retrace if `_run` built `statics` per call: the sketch keeps the memoized bodies keyed on hashable
  statics, as today; I did not measure.
- Whether anything outside the engine reads `HeldVariables` by attribute (`held.mu`) rather than by key; a grep of the
  library shows only key access and construction, tests not checked.
- The paper's own notation beyond what `docs/entries_apply_probe.md` §8 states; I did not read the paper.
