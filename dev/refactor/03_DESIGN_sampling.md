# 03 · Design: the sampling layer

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

## Purpose

This is the design of the new sampling layer as the code has it today: the graded-messages engine, the jets, the
reference module, the three kinds, and the fitting layer built on top of them, each with its reasons. The old notes
state the same design across a 3,000-line agenda, a 2,800-line plan and forty slice records, in several generations
of names. This document replaces them as the one statement to read. Where it gives a name, the name was checked
against the code.

Why the layer was rebuilt: in release 2026.5.0 the three sampling operations, with their derivatives and transposes,
were computed by about two hundred hand-written contractions spread over four modules, under about thirty
inconsistent names for the intermediate arrays, with performance choices fixed inside each kernel. The same
computation was written many times. The refactor replaces those kernels with one engine that computes any
intermediate array from one declared dependency graph, and rebuilds the fitting layer on it. It is a breaking release
by choice (section 7).

## What this covers

The operations and the idea, with its mathematics (section 1); the engine (2); jets (3); the reference module (4);
kinds, batch, oracle, local model, transposes and what the optimizers need (5); the public surface and the changes
against 2026.5.0 (6); the principles (7); the soft spots (8). Not covered, except in a sentence with a pointer: the
data space and its metric, the two weights, ragged versus packed forms, padding and masking. Those are
`04_DESIGN_data_space_and_packing.md`.

## Connected documents

- Before this one: `01_OVERVIEW.md` (why the refactor exists, its arcs, the timeline). `02_GLOSSARY.md` holds every
  letter and variable name; this document defines what it uses, so the glossary is a backup, not a prerequisite.
- With it: `04_DESIGN_data_space_and_packing.md`, the other half of the design (what `y`, `c`, the weights and the
  packed forms are).
- After it: `05_BUILT_part1.md` (how this was built, slice by slice); `07_REMAINING_PART1.md` (P17 to P19, the seed
  route, `from_t3`: the work this design still owes); `08_ROADMAP.md` (Part 2's performance work, the matcher arc);
  `09_DECISIONS.md` (the open questions and the decisions to revisit that section 8 lists in short).

Status: facts checked on 2026-12-05 against commit `8530f679` on the branch `graded-messages`.

---

## 1. The problem and the idea

### 1.1 The three sampling operations

A Tucker tensor train (T3) with Tucker cores `B_i` (shape `n_i x N_i`) and TT cores `G_i` (shape
`r_i x n_i x r_(i+1)`) is sampled by contracting its `d` modes with input vectors `w_i` (length `N_i`), without
forming the dense tensor. There are three operations, called **kinds**:

| Kind | Input per sample | Output per sample | Code |
| --- | --- | --- | --- |
| `apply` | one vector `w_i` per mode | one number: every mode contracted | `x.apply(ww)` |
| `probe` | one vector `w_i` per mode | `d` vectors: `z_i` leaves mode `i` open, all others contracted | `x.probe(ww)` |
| `entries` | one integer index per mode | one tensor entry (apply at the unit vectors `e_index`) | `x.entries(index)` |

In formulas, with `xi_i = B_i w_i` and `G_i(xi)` the `r_i x r_(i+1)` matrix `sum_a G_i[:, a, :] xi[a]`:

    apply:   z = 1^T G_0(xi_0) G_1(xi_1) ... G_(d-1)(xi_(d-1)) 1
    probe:   z_i = dz / dw_i            (a vector of length N_i)
    entries: apply at w_i = e_(index_i)

The vectors of ones close the two end bonds, so cores with "tails" (end ranks above one) work. Each operation comes
with a stack of samples `W` (leading axes on the inputs), a tangent form (the derivative along a direction in the
cores, `J p`), transposes (`J^T c`), and, for exact Newton, a second-order form. The sampling layer also serves
fitting: least squares on sampled data.

### 1.2 What was wrong in 2026.5.0

From the first proposal and its two reviews (survey report 04, section 3.1; archived at
`dev/archive/consolidation_2026-12-05/survey/04_origin_and_first_design.md`):

- **One computation written many times.** `entries.py`, `apply.py`, `probing.py` and `sampling_derivatives.py` held
  188 `contract` calls with 117 distinct subscript strings (a second count, by syntax tree, found 194 calls, 21 of
  them with a non-literal string). Stripped of stack and order letters, every kernel was one of seven site rules
  evaluated at one of four grades (section 1.3).
- **A large public surface.** 166 public backend names in six sampling modules (46 edge-variable kernels, 48
  sweep-split functions such as `*precompute*sweep*` and `*_from_sweep`, 72 whole operations, validators, dense
  oracles and chunk estimators), 51 frontend sampling methods, and 6 ragged plus 6 uniform `SamplingKind` classes.
- **About thirty names for intermediate arrays, inconsistently used.** `sigma` came from the left but `sigma_tilde`
  from the right (likewise `tau`); `dxis` meant two different things; one array had two names; `mus[i]` sat on bond
  `i` but `nus[i]` on bond `i+1`; the end bonds were handled three different ways.
- **Duplicated machinery.** Jets were stored as derivatives with binomial weights, so the adjoint recurrences
  differed from the forward ones and needed their own kernels. Ragged and uniform twin strings, summed and unsummed
  twin bodies, and chunking in one kernel family only, with `chunk_size` a field of the sampling kind (Nick: "an
  uncomfortable compromise").
- **Performance choices fixed inside each kernel** (scan or vectorize, chunk or not). Nick wanted "a framework that
  gives users control over performance options".

### 1.3 The idea: graded messages

**Messages on a tree.** The sampled network is a tree: a chain of `d` TT cores, a Tucker core under each, an input
under each Tucker core. Cutting any edge splits it in two; the contraction of one side is a **message** (the code
says **sampling variable**). Four letters name them, by the side contracted:

| Letter | Side contracted | Sits on | Travels |
| --- | --- | --- | --- |
| `mu[i]` | left of bond `i`: sites `0 .. i-1` | bond `i = 0 .. d` | left-to-right |
| `nu[i]` | right of bond `i`: sites `i .. d-1` | bond `i = 0 .. d` | right-to-left |
| `xi[i]` | the leaf below Tucker edge `i`: Tucker core `i` on its input | Tucker edge `i = 0 .. d-1` | bottom-to-top |
| `eta[i]` | the trunk above Tucker edge `i`: everything but that leaf | Tucker edge `i` | top-to-bottom |

Bond `i` is the edge left of site `i`; `mu[0]` and `nu[d]` are the closing vectors of ones. Two messages on one edge,
written in one basis, pair to the full contraction: on a point `(B, G)`, `<mu[i], nu[i]>` is `apply` on every bond,
and likewise `xi` with `eta`.

**Seven contraction rules.** Every message is built from its neighbours by one of seven rules (a single site's
arrays; `W` the samples):

| Term | String | Makes |
| --- | --- | --- |
| `xi_term` | `io,Wo->Wi` | a leaf: Tucker core on an input |
| `mu_term` | `Wa,aib,Wi->Wb` | the next left message |
| `nu_term` | `aib,Wi,Wb->Wa` | the next right message |
| `eta_term` | `Wa,aib,Wb->Wi` | a trunk: left, core, right |
| `z_term` | `Wi,io->Wo` | the output on a mode edge |
| `V_term` | `Wi,Wo->io` | a Tucker-core block (a gradient with respect to a Tucker core) |
| `H_term` | `Wa,Wi,Wb->aib` | a TT-core block (a gradient with respect to a TT core) |

plus closing a bond with ones. These are names in docstrings, not functions: in the code each term is one
`jet_contract` call with a literal string (section 3.3).

**Frames and bases.** The fitting code linearizes at a **frame**, four stores of `d` cores each,
`(D, U, L, R)` (down = Tucker cores; up, left, right = TT cores in three orthogonal gauges), whose base point is
`(D, L)`. A message can be written in more than one basis: `nu` through the `R` cores, or `nu_L` through the `L`
cores. The name says the basis only when it is not the letter's usual one (`L` for `mu`, `R` for `nu`, `D` for `xi`,
`U` for `eta`), so the other four are `mu_R`, `nu_L`, `xi_U`, `eta_D`. The value is
`z[i] = z_term(eta_D[i], D[i])`, or, with the frame's Tucker centers `Vc` (the base point written into the frame's
Tucker hole), `z[i] = z_term(eta[i], Vc[i])`, which saves a sweep.

**Grades.** A grade records what was put into one side besides the plain network:

| Grade | Suffix | What is put in |
| --- | --- | --- |
| plain | none | nothing |
| dot | `_dot` | a direction in the cores, at one site, summed over sites |
| tilde | `_tilde` | the seed (a residual-like data vector) at one input, summed over inputs |
| tilde-dot | `_tilde_dot` | both |

Each rule is multilinear, so a grade's recurrence follows from the product rule: one term per way of placing the
grade. For example, with the direction in the frame's form `(V, H)` (at its site `H[j]` over `D[j]`, or `U[j]` over
`V[j]`; `L` cores to its left, `R` cores to its right), the code's `mu_dot_step` computes

    mu_R_dot[i+1] = mu_term(mu_R_dot[i], R[i], xi[i]) + mu_term(mu[i], H[i], xi[i]) + mu_term(mu[i], U[i], xi_U_dot[i])

The full name grammar is `<letter>[_<basis>][_tilde][_dot]`. Nick locked it on 2026-11-15 at 23:23 ("I want to lock
in this new notation"; firm). Its statement is now public: `docs/sampling_variables.md` (the grammar, every
definition, and the types; since 2026-12-08). The legs of the types are declared in the engine module (`_CORE_LEGS`,
`_leg`) and tested in `tests/test_sampling_typed.py`, which also checks the page against them. The page it grew out
of is `dev/archive/graded_messages_2026-12-05/SAMPLE_VARIABLES.md`; that page's section 7 and `TYPE_CATALOG.md`
section 2 still state the superseded rule "the letter gives the variance".

**Taylor jets.** Derivatives along a line `w + s p` are handled by making every message a polynomial in `s`,
stored as Taylor coefficients (not derivatives) and multiplied as truncated polynomials. In Taylor coefficients the
forward step and the adjoint step are the same truncated product, once an adjoint jet is stored **flipped** (reversed
along its jet axes): pairing a jet `a` with a dual jet `c` is the corner coefficient of a product,
`sum_k a_k c_k = [s^n] (a(s) * flip(c)(s))`. So no separate adjoint kernels are needed, and factorials appear only
where data enter and leave (section 3).

**Why one engine.** With seven rules, four grades, three kinds and two forms of a direction, every sampling
operation is the same set of recurrences; operations differ only in which variables they want and what they put
in. So one function with a declared dependency graph can compute any subset of the variables, each once, and
everything else (transposes, tangents, Hessian products, the least-squares objective) is one call of it.

---

## 2. The engine

### 2.1 What it takes and returns

`sampling_variables` is the one public backend function that computes sampling variables. Signature (keywords after
`want`):

    sampling_variables(kind, frame, sample, want,
                       order=(), y=None, block_weight=None, full_weight=None,
                       variations=None, core_directions=None, Vc=None,
                       sum_over_samples=True, held=None) -> tuple aligned with want

| Argument | Meaning |
| --- | --- |
| `kind` | `'probe'`, `'apply'` or `'entries'` |
| `frame` | a manifold frame `(D, U, L, R)`, or a corewise point `(B, G)` (the cores of a T3); on the uniform layout `(D, U, L, R, shape, masks)` or `(B, G, shape, masks)` |
| `sample` | the input jets `ww` (probe, apply), or the integer `index` (entries) |
| `want` | the names wanted; the return is a tuple in the same order |
| `order` | the jet shape, a tuple (section 3); `()` for no jets |
| `y` | the data, of the type of `z`; needed for `r` and what reads it |
| `block_weight`, `full_weight` | the two weights of the data metric (`04_DESIGN_data_space_and_packing.md`); `None` is ones |
| `variations` | a direction in the frame's form, `(V, H)` |
| `core_directions` | a direction in the raw form at the base point, `(D_dot, L_dot)`; on a corewise point the only form |
| `Vc` | the frame's Tucker centers (probe's `z` then needs no sweep through `L`) |
| `sum_over_samples` | `True` sums the core-shaped blocks (`g`, `JtJp`, `Kp`) over the samples; `False` keeps `W` first |
| `held` | a `HeldVariables` of variables computed earlier at this frame and sample |

Shapes follow one layout: every variable is `P + W + [K] + C + (edge,)`, where `P` is the jet axes, `W` the sample
stack, `K` the stack of directions (only on what is linear in a direction), `C` the stack of base points, and the
edge the variable's own open index (a rank, a Tucker width or a mode size). A block (a gradient-shaped output) is
`[W] + [K] + C` and the core's shape. The module docstring of `sampling_variables.py` has the full table of every
variable's shape and algebraic type; it is the reference.

### 2.2 The sampling variables

| Family | Names |
| --- | --- |
| plain | `xi`, `mu`, `nu`, `nu_L`, `eta`, `eta_D`, and the outputs `z`, `r = z - y`, `f = ½<r, M r>`, `r_block_sumsq` |
| tilde (the residual's adjoint) | the seed `w_tilde`, then `xi_tilde`, `mu_tilde`, `nu_tilde`, `nu_L_tilde`, `eta_tilde`, `eta_D_tilde`; the blocks `V_tilde`, `H_tilde`; `g = (V_tilde, H_tilde)` |
| dot, frame form `(V, H)` | `xi_U_dot`, `mu_R_dot`, `nu_L_dot`, `eta_D_dot`; `Jp`, `Jp_norm_sq = <Jp, M Jp>`; `JtJp` |
| dot, raw form `(D_dot, L_dot)` | `xi_dot`, `mu_dot`, `nu_L_dot`, `eta_D_dot` |
| tilde-dot | `xi_tilde_dot`, `mu_tilde_dot`, `nu_L_tilde_dot`, `eta_D_tilde_dot`; blocks `V_tilde_dot`, `H_tilde_dot`; `Kp = (V_tilde_dot, H_tilde_dot)` |

Here `M` is the data metric, `γ · block_weight² · full_weight²` elementwise (`γ` a minibatch scale; the engine works
at `γ = 1` and the oracle scales afterwards). What the outputs are:

- `g` is the gradient of `f` with respect to the frame's variation cores, **before** any projection.
- `Jp` is the derivative of `z` along the direction (`𝒥p`, the bare Jacobian, no gauge projection).
- `JtJp` is `𝒥ᵀ M 𝒥 p`, the Gauss-Newton product before projection.
- `Kp` is the curvature part of the exact Hessian at the base point: the second derivative of `<seed, z>` in the
  base point's cores, applied to `core_directions`.
- `Hp` is not an engine output. The local model assembles it (section 5.4). Nick asked that `Hp` never mean
  Gauss-Newton (2026-11-14).

The tilde names always mean the adjoint seeded by the residual (Nick agreed, 2026-11-16, 01:36). The adjoint seeded
by `Jp`, which `JtJp` needs, runs on private twin nodes, except its seed, the public `JtJp_seed` (since 2026-12-07:
the name is a result's, outside the letter grammar; a transpose holds the flip of its `c` there). Every public variable at every grade can be wanted and held,
and wanting a variable never changes a value (Nick: "Table written out and tested against the declared graph",
2026-11-16, 02:37; firm). The table is written by hand in the docstring and tested exactly against the graph.

On a corewise point `(B, G)` there is one basis per edge, so names lose their basis: `nu` there is a manifold call's
`nu_L`, `eta` is `eta_D`, and likewise for their tilde, dot and tilde-dot forms. A name with a basis is unknown on a
corewise call.

### 2.3 How they depend on each other: the declared graph

The engine's knowledge is plain data. For each kind and call type (manifold or corewise) there is a tuple of rows
`Rule(name, step, reads, needs, carries_K, start)`:

- `name`: the variable made. A name can have several rows, its **routes**; the first row whose `needs` are all
  present is taken, so rows run from most specific to least. A held variable never changes the route.
- `step = (driver, step_name)`. The step is a function of `backend/sampling_steps.py`, for one site's arrays. The
  driver says how it runs: `'site'` (a map over sites), `'left'` (a sweep from bond 0, making bonds `0 .. d`),
  `'right'` (a sweep from bond `d`), `'whole'` (once, on whole variables: `r`, `f`, `w_tilde`, `g`, ...).
- `reads`: the arrays the step takes, each a variable, a frame store (`D`, `U`, `L`, `R`), or a call argument (`w`,
  `y`, `block_weight`, `full_weight`, `Vc`, `V`, `H`, `D_dot`, `L_dot`).
- `needs`: facts of the call: which arguments were given (`y`, `Vc`, `variations`, `core_directions`) and the call
  type (`_manifold`, `_corewise`).
- `carries_K`: whether the row runs with the call's direction stack `K` or with `K = 0`.
- `start`: a sweep's start value: `'ones'` (plain), `'zeros'` (dot, tilde, tilde-dot), or a node (the apply kind's
  seed times the closing ones).

Two examples of routes. `z` has a row through `Vc` (needs `Vc`) before the row through `D`. `nu_L_dot` and
`eta_D_dot` have a raw route (needs `core_directions`) before the frame route (needs `variations`); `Jp` always reads
the frame-form nodes and `Kp` the raw ones, so a call with both directions computes each family once (plan point
O-12, which Nick accepted; the purpose recorded is one name, one meaning).

**Private nodes** (a leading underscore; never wanted or held):

- `_frame.*` and `_raw.*`: the two forms of `nu_L_dot` and `eta_D_dot` behind the public route names.
- `_Jp.*`: the twin of each row on the residual's path from `w_tilde` to the blocks, seeded by `Jp` instead of `r`.
  `JtJp` is the twin of `g`. The twins are derived mechanically from the path, not written by hand.
- Short nodes `_eta_tilde_top`, `_eta_D_tilde_top`, `_eta_D_tilde_dot_top`: only the jet slots a block readout uses
  (the top `min(F_in_i, F)` slots). `V_tilde` always reads the short node, so `g` costs the same whether or not
  `eta_tilde` is also wanted.

**Derived graphs.** Only probe and apply are written. The corewise graph of each kind is derived at import from its
manifold graph: rows that read `U`, `R`, `V`, `H`, `Vc` or a `_frame.*` node are dropped, the rest renamed by one
table. So a corewise call sweeps each side once (Nick, 2026-11-16: an extra sweep "will be a real performance hit
and is unacceptable"; firm). The entries graph is derived from apply's by a table of three step substitutions: the
leaf is a gather of columns of `D` at `index`, and the Tucker-core block is a scatter-add (memory `W x n`, not the
one-hot product's `W x N`).

**The apply kind's adjoint.** Its seed is one number per sample and slot, sitting on the ones that close bond `d`.
So a right side or a trunk has the seed as a factor (`nu_tilde` is the jet product of the seed and `nu`), and a left
side or a leaf has none: `xi_tilde`, `mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot` are zero for apply and entries. They
are not names of those graphs; asking for one raises, and the message says why.

**A held `Jp` stands for any vector.** `JtJp` has a second route, from a held `Jp` with no direction. The twin path is
linear in what it is seeded with, so holding any vector `c` of `Jp`'s shape as `Jp` gives `𝒥ᵀ` of `M c` (of `c` itself
when no weight is passed). The transposes use this route (section 5.5); a direction, when given, wins. This route is
under review (section 8, item 5).

### 2.4 Asking for what you want

A call takes the **closure** of `want` over the graph: everything the wanted names read, recursively, stopping at
held names. It computes those rows, each once, and returns exactly `want`. A missing argument raises with the chain
that needed it (`'r' needs the argument y, which was not given (needed through f -> r)`).

- **`HeldVariables`** (in `sampling_variables.py`) is a frozen record with one slot per public computed variable (40
  slots; the sample `w` and private nodes excepted). It reads like a dictionary over its filled slots
  (`held['mu']`, `'mu' in held`, `held.keys()`), refuses unknown names, and `with_values(...)` returns a new record.
  It is a registered jax pytree where jax is importable. The engine checks a held variable's shape and trusts its
  value (Nick, 2026-11-16: "Check shapes, trust values. Also, I want to leave it open to the user to apply the
  algorithm to whatever they want."; firm). It is a dictionary-like container, an acknowledged exception to the rule
  of plain arguments (Nick, O-8: "the natural datatype for held variables really is a dictionary"; firm).
- **`computed_names(...)`** takes exactly an engine call's arguments and returns the public names that call would
  compute, as a `frozenset`, without computing anything. It replaced an engine keyword `keep=` (Nick, 2026-11-21;
  firm), so that an engine call returns exactly `want` and its output is predictable from its inputs. Its use: hold
  what is free. From its docstring (a doctest), with plain probes `ww` and data `y`:

      >>> sorted(computed_names('probe', frame, ww, ('f',), y=y))
      ['eta_D', 'f', 'mu', 'nu_L', 'r', 'xi', 'z']

- **Frame readers**, all public in `sampling_variables.py`: `frame_form(frame)` returns `(layout, call)`, for example
  `('ragged', 'manifold')`; `frame_shape(frame)` the mode sizes; `frame_stack_shape(frame)` the stack `C`;
  `frame_padded_width(frame)` the padded width `N` of a uniform frame. A count of four stores is a ragged frame or a
  uniform point; only the layout tells them apart, which is why everything reads frames through `frame_form`.

A worked call (names checked against the signatures; not run):

    import numpy as np
    import t3toolbox as t3t
    import t3toolbox.manifold as t3m
    from t3toolbox.backend.sampling_variables import sampling_variables, HeldVariables
    from t3toolbox.backend.jets import affine_jet

    x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    target = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    F = t3m.MANIFOLD.frame(x)                         # a T3Frame; F.data is (D, U, L, R)
    ww, pp = ([np.random.randn(7, N) for N in x.shape] for _ in range(2))      # W = (7,)
    line = affine_jet(ww, pp)                         # input jets w + s p, jet sizes (2,)
    y = target.probe(line, (3,))                      # data of the type of z: F + W + (N_i,), F = (4,)

    z, f, g = sampling_variables('probe', F.data, line, ('z', 'f', 'g'), order=(3,), y=y)

    mu, nu = sampling_variables('probe', F.data, line, ('mu', 'nu'), order=(3,))
    held = HeldVariables(mu=mu, nu=nu)                # reused below, not recomputed
    (g2,) = sampling_variables('probe', F.data, line, ('g',), order=(3,), y=y, held=held)

    v = t3m.MANIFOLD.randn(F, stack_shape=(2,))       # a stack of K = (2,) tangents at F
    (Jp,) = sampling_variables('probe', F.data, line, ('Jp',), order=(3,), variations=v.variations.data)
    # Jp[i].shape == (4, 7, 2, N_i): P + W + K + (N_i,)

### 2.5 The ragged and the uniform path

One set of step functions serves both layouts (Nick, row 5.2, 2026-11-16; firm, reaffirmed 2026-11-17: "Sweep
polymorphism ... is intended and stays"). A step sees one site's arrays and knows nothing of layout, masks or the
other sites. The engine reads the layout from the frame's structure and runs the steps:

| | Ragged | Uniform |
| --- | --- | --- |
| Frame | tuples of `d` cores | supercores with the site index `d` leading, plus the static `shape` and host-numpy `masks` |
| Per-mode arguments | a tuple or a list of `d` arrays; one array is refused, naming `unpack_vectors` or `tuple(index)` | one packed array, mode axis first; a tuple is refused, naming `pack_vectors` or `pack_index` and the frame's width |
| Site rows | a Python loop over sites | `xmap`, one site at a time (Nick, O-19, explicitly temporary: "This must be revisited in Part 2") |
| Sweeps | `xscan` (a Python loop) | `xscan` (a real `jax.lax.scan` on jax) |
| Jet terms | `over_orders='loop'` | `over_orders='scan'`: the compiled program does not grow with the order (one jet variable) |
| Padding | none | selected away on entry (`where(mask, x, 0)`), every output selected on exit: padding out is exactly 0 |

The engine never converts a form: packing and unpacking are the caller's (`backend/packing.py`). On the uniform
layout a traced mask raises; under `jit`, pass the frame inside its object, where the masks are static `aux_data`.
Why the masks, the selection and the packed form are as they are: `04_DESIGN_data_space_and_packing.md`.

### 2.6 What the engine checks, and the dtype

**Checks.** The engine checks what it needs to run, and nothing more. Nick set the rule for the backend on
2026-11-16, 20:04 ("The backend is explicitly looser with checking requirements. We make no checking guarantees about
backend functions"; firm), and agreed at 20:15 to the engine's list that follows from it ("Yes, this is the right
reading"). The list today: an unknown kind or name; a jet shape that is not a tuple of
nonnegative integers; entries with jets; a wanted variable whose argument is missing; a held variable of the wrong
shape; the containers of each argument against the layout; and the stacks. **The stack check** (`_check_stacks`,
`_read_K`) requires every operand that carries `W`, `K` or `C` to carry exactly the same axes (tuple equality, not
broadcast compatibility), since a size-1 axis would otherwise broadcast silently into a wrong answer. The orchestrator
added these checks; Nick kept them at the second pause (2026-11-20: "Yes, keep the checks. Strongly agree."; firm).

It checks nothing numerical. Four inconsistent stores give a wrong answer with no error, and wrong centers `Vc` give a
wrong `z`. It does not check a packed sample's widths against the frame (a packed array carries no mode sizes; that
is the caller's precondition, or the frontend's `PackedVectors`, which carries them).

**Dtype.** Numpy or jax is read off every array input (`tree_contains_jax`); one jax input makes the call jax. Every
output has one dtype: the lowest floating precision among the counted inputs (the arrays the closure reads, plus each
held variable that is read or wanted), each cast once. The integer `index` is neither counted nor cast. Nick's reason
(row 5.6): "Lower precision taking priority is because the output will not be more precise than its inputs."

### 2.7 What stays out of the engine

- **The geometry**: the gauge projection, the lift to raw core directions, the tangential curvature, retraction.
  The engine returns blocks before projection and takes an already-lifted direction for `Kp` (Nick agreed, row 4.5,
  2026-11-16).
- **The regularizer** and any loss other than weighted least squares.
- **Derivative data**: converted to Taylor coefficients before any call (section 3.5).
- **Performance plans** (Part 2): no `plan` argument, no chunking, no choice of contraction order; `over_orders` set by
  layout.
- **Numerical checks and safe mode**: frame consistency, centers, zero weights. The backend does not import
  `t3toolbox.safety`.
- **Form conversion** (packing and unpacking) and the oracle's own sums of the data (`y_block_sumsq`,
  `f_resolution`).
- **The ambient transposes and the dense functions**, which keep their own code.
- **A frontend entry.** Nick, 2026-11-16, 20:15: "I would leave the engine to the backend"; "If a use case arises, we
  can add the frontend version at that time" (firm, revisitable on need).

---

## 3. Jets

### 3.1 What a jet is here

A **jet** in `m` variables is an array of Taylor coefficients of a quantity as a polynomial in `s_1 ... s_m`: `m`
leading **jet axes**, the entry at multi-index `(k_1, ..., k_m)` the coefficient of `s_1^k_1 ... s_m^k_m`. It is
truncated by a **box**, each `s_j` up to the power `n_j`, not by total degree.

- **`order`** is the **jet shape**, the tuple of maximum orders `(n_1, ..., n_m)`; `()` means no jets. It is a tuple
  only: an integer raises a `TypeError` (Nick, O-36, 2026-11-17: "Agree. Order is a tuple only."; firm; reconfirmed
  2026-11-20). It is always an argument, never inferred from shapes. Purpose: an integer `0` meaning `()` while `n`
  means `(n,)` would be a silent misreading.
- **The box** is `F = tuple(n + 1 for n in order)`, the jet sizes of a full jet.
- **Jet sizes** are the sizes an actual array has along its jet axes. Beyond them the coefficients are zero; a jet
  axis of size 1 is a variable the array does not depend on. Every slot of a jet axis is data, on both layouts, with
  no mask and no checker (Nick, O-45, 2026-11-17: "Every slot along a jet axis is data."; firm).
- **Declared jet sizes** in the engine: the input `w[i]` has its own; the leaves `xi`, `xi_dot`, `xi_U_dot` have the
  input's clipped to `F`; every other variable has `F`. Blocks, `f` and `Jp_norm_sq` have no jet axes.

Why the box and not total degree: the dual pairing is the corner coefficient of a product, and only the box has a
single corner (at `m = 2`, `n = 2` the top part of a total-degree jet has dimension 3). Data measured up to a total
degree go into the box with weight zero on the unmeasured slots.

Why one jet group of any number of axes: on 2026-11-17 Nick widened the plan from one variable to `m` variables and
had the public interface generalized at once: "I would like to generalize it from the start ... This release is
already mega-breaking, so this is the time to do it." (firm). The letter for the jet axes in contraction strings is
`P` (was `T`, then `A` for an affine axis, then `J`; `P` since 2026-11-22, so that `J` names only the Jacobian; `Q` is
reserved for dual jets in Part 2's typed grammar).

### 3.2 Input jets and `affine_jet`

The inputs are jets themselves. `ww[i]` has shape `F_in_i + W + (N_i,)`, with jet sizes of its own (any number of
slots per axis: a line has two, a curve more). There is no separate direction argument.

`affine_jet(ww, *directions)` (`backend/jets.py`, also at the top level `t3toolbox` and in `t3toolbox.fitting`)
builds the input jet of a point moved along `m` directions, `w + s_1 p_1 + ... + s_m p_m`: jet sizes `(2,) * m`,
slot 0 the point, slot `e_j` the direction `p_j`, other slots zero. It returns the form it is given (a tuple for a
tuple or list, one packed array for a packed array). From the `TuckerTensorTrain.probe` docstring:

    x.probe(ww)                               # order=(): z[i] is W + (N_i,)
    x.probe(affine_jet(ww, pp), (2,))         # three Taylor coefficients along w + s p: (3,) + W + (N_i,)
    x.probe(affine_jet(ww, pp, qq), (1, 1))   # two jet variables, F = (2, 2)
    x.probe(affine_jet(ww, pp))               # the trap: no order, so the jet axis is read as a sample axis

**What became of `pp`.** On 2026-11-15 Nick approved `probe(ww, pp=None, order=0)` ("Perfect."). Two days later,
with the jets generalized, he reversed it: "Definitely I prefer having one ww plus order as the API" (2026-11-17).
So `pp` left every signature, and "affine" stopped being a concept: a line is just a two-slot input jet.

### 3.3 `jet_contract`

`jet_contract(subscripts, *operands, lens, order, over_orders)` in `backend/contractions.py` is the library's grouped
einsum `contract` with one more rule: the group `P` multiplies as truncated polynomials.

- Uppercase letters in the string are groups of zero or more axes: `P` (jets), `W` (samples), `K` (directions), `C`
  (base points). Lowercase letters are single axes. `P` leads every term that has it.
- `lens` is a `GroupLengths(P, W, K, C)` of axis counts, passed whole at every call, so an operand of the wrong rank
  raises (Nick, 2026-11-16, 16:35: "I'm ambivalent regarding lens. Let's go with it."; tentative). It is a hashable
  record of plain ints, so it keys memoized scan bodies and rides as jax static data.
- `order` is the **output's** jet shape, an argument with no default, because it differs between the calls of one
  computation (a leaf against a sweep variable).
- With `P` in the output, the result is the product's coefficients on the box; with no `P` in the output it is the
  one **corner coefficient**, a **readout**: the pairing of a jet with a dual jet stored flipped.
- At `order = ()` it is exactly one `contract` call on the string as written.
- How it is computed: one jet operand is a "ride" (one contraction); in a product the operand with the most slots
  is carried and the others taken one multi-index at a time; in a readout the two largest are folded together.
- `over_orders`: `'scan'` scans a full partner's coefficients (a real `lax.scan` on jax; the compiled program has the
  same size at every order), `'loop'` slices in a Python loop. Both give the same value to rounding. With two or more
  jet variables both loop and the program grows with the box (Nick, O-38, accepted as a loss until Part 2; marker
  `PART 2 (row 5.4, jets in several variables)`). Nick decided the two options on 2026-11-15 ("Let's have two
  options, controllable by the user through the Plan abstraction ... The scan is the default"); in Part 1 the engine
  sets them by layout, and the user's choice waits for Part 2's plan.
- Nothing is reshaped, so every sub-axis of `W`, `K` and `C` can be sharded freely.
- **The contraction order inside a step is not fixed**, on purpose. Numpy's pairwise path pairs the carried jet with
  the core first in most product strings (in one measured step, 7.2e7 flops against 2.0e7 for the cheap order).
  Nick, 2026-11-17: "I lean to defer this to part 2. Make sure it is clearly marked so we don't forget." Markers:
  `PART 2 (row 5.5)` in `contractions.py`, and the one expected-failure test in `tests/test_jet_contract.py`, which
  will fail the day the order is fixed.

Every term of every step is one `jet_contract` call with its string written out at the call site (section 7.3). At
`8530f679`, `backend/sampling_steps.py` makes 92 such calls with 33 distinct strings. (2026.5.0's 188 `contract`
calls with 117 strings were counted over four modules; the two counts are not measured the same way.)

### 3.4 Dual jets and the flip

The data `y` and the residual `r = z - y` have the type of `z`, in forward order; the misfit pairs them slot by slot
with no reversal. Dualization happens once, at the seed: the data metric, then the **flip** of every jet axis,
`w_tilde[k] = b[n-k]² f[n-k]² r[n-k]` (`b` the block weight, `f` the full weight, `n` the corner). Every tilde and
tilde-dot variable is stored flipped, held ones included. The sign is the library's, `r = S(x) - data`. The
formulation is Nick's; he agreed to Claude's three precisions on 2026-11-15 (row 2.4: "1. Agree. 2. No preference ...
Keep the libraries sign convention ... 3. Ok.").

The converters `probe_jet_to_dual_jet`, `apply_jet_to_dual_jet` and their inverses `probe_dual_jet_to_jet`,
`apply_dual_jet_to_jet` are backend-public, not re-exported by the frontend. They are for the engine's `w_tilde` and
held tilde variables, never for a transpose, which takes `c` in forward order (section 5.5). Entries has no jets and
so nothing to flip.

### 3.5 Taylor coefficients only; derivative data

Taylor coefficients are the only form in sampling, fitting and optimization. Nick, 2026-11-15: "Taylor coefficient is
better. It should replace the derivatives ... If we designed the library from first principles knowing what we knew
now, this is what we would have done." (firm). Derivative data are converted once, at the boundary, data and weight
together, by standalone functions; no fitting function, oracle, display or sampling method has a keyword for it (moved
out of fitting by Nick, 2026-11-16, 15:12):

- `probe_derivatives_to_taylor`, `apply_derivatives_to_taylor` (slot `k` divided by `k_1! ... k_m!`) and their
  reverses `probe_taylor_to_derivatives`, `apply_taylor_to_derivatives`;
- `derivative_block_weight_to_taylor` (a weight goes the other way: times `k!`);
- `prepare_probe_derivative_data(order, y, block_weight=None, validation=None)` and its apply twin, which return the
  Taylor data, the Taylor block weight and the converted validation data. With no weight given, the block weight
  returned is the `k!` table, since ones on the derivatives are not ones on the Taylor coefficients.

The functions carry the kind in their names (principle G3, section 7.7). Data passed unconverted are read as Taylor
coefficients, a different problem the library cannot detect (documented in `backend/jets.py`).

### 3.6 Entries has no jets

Entries is order 0 only (Nick, 2026-11-17, 14:44, on a derivative of entries off the grid: "it is not clear what the
function should be"; firm). Its functions take `index` and no `order`; its batch takes `order=()`; the engine raises
on an entries call with jets. The released `entries_derivatives` and its tangent forms are removed. What it computed is
the apply kind at the one-hot jet:

    from t3toolbox import affine_jet, index_to_one_hot
    x.apply(affine_jet(index_to_one_hot(index, x.shape), pp), (n,))

`index_to_one_hot(index, shape)` returns the one-hot vectors in the default float dtype (no `dtype` argument, O-41).
The `index` is numpy's multi-index: a tuple or list of `d` integer arrays of one shape `W` (ragged), or one array
`(d,) + W` (packed).

---

## 4. The reference module

`backend/sampling_definitions.py` says what each sampling variable **is**. It has one function per variable, named
exactly as the variable (37 of them: `w`, `w_tilde`, `xi`, `mu`, ..., `z`, `r`, `Jp`, `g`, `JtJp`, `Kp`, the blocks,
`f`, `r_block_sumsq`, `Jp_norm_sq`), each computed from its definition as one dense contraction of its part of the
network, with no sweep along the chain and no reuse of one variable by another.

**What it is for.** The engine's tests check every variable against it. A user can read it to see what a variable
means, or check a modification of their own against it. It rests on row 9.3, "correct is defined by the
definitions": every variable against its dense subnetwork, jets against the Taylor expansion, transposes against the
dense Jacobian, `Kp` against the second derivative of the dense objective (Nick: "I agree wholeheartedly"; firm).
Shipping it as a public backend module was row 9.7 (Nick, 2026-11-16, 16:03: "Yes, good idea. Let's ship the
definitions as a public reference module.").

**Why it is deliberately dense and simple.** Independence is the point: a bug in the engine should not also be in the
reference. Of the library it uses only `backend.common` and the three dense functions (`dense_probe`, `dense_apply`,
`dense_entries`); a test reads its syntax tree and fails on any other reach into the library. It uses neither
`contract` nor `jet_contract`.

**How it computes.** An edge variable is one `einsum`, summed over the places a direction or a seed can sit. Jets are
evaluated on a grid of complex roots of unity, `M_j = d (a_j - 1) + n_j + 1` nodes in `s_j` (`a_j` the largest input
size, clipped), followed by a discrete Fourier transform: exact for the polynomial and with no loss of digits as the
order grows. `g`, `JtJp` and the blocks come from the dense Jacobian applied to a basis and transposed. `Kp` comes from
the second derivative of `<seed, z>` in the base point's cores: central finite differences on numpy arrays (exact,
the objective being a polynomial along the direction), automatic differentiation on jax arrays; the route is read off
the arrays.

**The price, accepted.** Slow; small problems only; ragged layout only (a uniform `.data` would be misread as four
stores); no `K` or `C` stack (tests compare element by element); real arrays only; at most 16 sites. Its private
`_einsum` passes `optimize='greedy'` on jax too, an exception to the house rule that the jax path omits `optimize`,
made by the orchestrator in P4b because the floor CI leg hung.

Other independent witnesses: the dense functions `dense_probe(T, ww, order=())`, `dense_apply(T, ww, order=())`,
`dense_entries(T, index)` (explicit loops, never `jet_contract`), and a generic graded program used only as a test
twin (`tests/_generic_twin.py`).

---

## 5. Kinds, the batch, the oracle and the fitting layer

### 5.1 The three kinds

The kinds are closed in the sampling layer: three strings, `'probe'`, `'apply'`, `'entries'`, and the output is
called `z` for every kind. The open extension point is the **oracle**, in the fitting layer (Nick, 2026-11-16, 02:22:
"Agree with split. I have been wanting to do something like this for some time."). This answers
`dev/OPEN_QUESTION_extension_surface.md`; that file still has to be given its resolution (owed in P19,
`07_REMAINING_PART1.md`).

Outside the engine, a function whose computation or argument check depends on the kind is split into one function per
kind (`probe_data_metric`, `apply_data_metric`, `entries_data_metric`, ...): principle G3, section 7.7. The engine,
`computed_names`, the oracle, the batch, `pack_batch` and the geometry protocol are the sanctioned generic pieces.

### 5.2 The batch

A **batch** holds the measurements of a fit. `LeastSquaresBatch` (`backend/fitting.py`):

    LeastSquaresBatch(kind, order, sample, y=None, *,
                      block_weight=None, full_weight=None, minibatch_scale=None, drawn_indices=None)

- `kind` and `order` are static (jax `aux_data`): one compiled program per kind and jet shape. Every other field is a
  leaf, so a new weight, a new draw or new data does not recompile.
- `sample` is the input jets (probe, apply) or the index (entries); `y` the data, of the type of `z`, its `C` axes
  allowed to be 1 (data shared by a stack of base points).
- Methods: `data_metric(r)` (the metric of its kind, with its weights and scale), `check(shape, stack_shape=())` (the
  structural checker the frontend calls where a batch enters), `take(indices)` (a draw: gathers over the flat `W`,
  sets `minibatch_scale = n / b` and `drawn_indices`), and the property `n_measurements` (`|W|`).
- Positional arguments stop after `y`, so no positional call can put a scale into a weight.

The frontend has its own class of the same name (`t3toolbox.LeastSquaresBatch`), with the same fields, whose packed
per-mode members are `PackedVectors`. It is made ragged and packed once with `.pack()` for a uniform point; `.data` is
the backend batch. What the weights and the forms mean: `04_DESIGN_data_space_and_packing.md`.

**The kind and the order live in the batch**, since the packing arc (Nick's ruling, in the design he signed off on
2026-11-25; the reason recorded is that the kind is a property of the measurements). This reversed the earlier rule
"the oracle is all static, the batch is all leaves", under which the oracle held them (`LeastSquaresOracle(kind,
order)`, P14).

### 5.3 The oracle and `query`

An **oracle** is the fitting layer's description of an objective: a frozen, value-hashed object with no arrays (it
rides as jax `aux_data`) and one operation:

    oracle.query(frame, batch, want, Vc=None, variations=None, core_directions=None, held=None) -> (values, held)

- `want` names what the optimizer asks for. Required outputs: `f`, `g`, `JtJp`, `Jp_norm_sq`. Optional ones, declared
  in the class attribute `optional_outputs`: `Kp`, `Jp`, `r`, `r_block_sumsq`, `y_block_sumsq`, `f_resolution`.
- `values` are bare: `g`, `JtJp`, `Kp` are blocks before projection; `r`, `Jp` are of the type of `z`.
- `held` goes in and comes out: whatever the oracle wants back at the same frame and batch. The optimizers pass it back
  unread. In a compiled program it has to be something jax can carry (O-30).
- `frame` is a manifold frame or a corewise point, told apart by `frame_form`.

The design history in one line: Nick questioned the stateful form twice, then chose it ("I have a greater appreciation
for your original design with oracle.evaluate. Let's go with that", 2026-11-16, 13:51), and named it ("query is better
than evaluate"). His remark on why state is unavoidable here: "we are trying very hard to avoid state (a worthy goal)
for an operation that is fundamentally about state." The name `Oracle` was accepted for want of a better one ("Oracle
is ok ... I have not thought of anything better").

**`LeastSquaresOracle()`** is the built-in one, with no fields; its objective is `f = ½<r, M r>`, `r = z(x) - y`.
`query` is one engine call with the batch's kind, order, sample, `y` and weights. It also asks for the names of a fixed
**hold list** (`xi`, `mu`, `nu`, `eta`, `r`) that `computed_names` says the call computes anyway, and returns them in
`held`; nothing is computed only to be held. It computes `y_block_sumsq` and `f_resolution` itself, and multiplies by
the batch's minibatch scale `γ` exactly `f`, `g`, `JtJp`, `Jp_norm_sq`, `Kp`, `f_resolution` and the two block sums;
`r` and `Jp` stay plain (O-21, Nick's view as Claude recorded it: a drawn batch is "a self consistent universe" whose
values estimate the full batch's). On a corewise point a direction has one form, so it passes a `variations` it is
given as `core_directions`.

`held` is valid for one frame and one batch: a held `r` belongs to its batch's `y`. Nothing in the record says which
frame or batch it is for, and nothing guards it at run time (documented; jax could not compare batches under `jit`
anyway).

### 5.4 The local model; projection, lift and the exact Hessian

`local_model(geom, oracle, batch, x_cores, regularizer=None, hessian='gauss_newton', curvature_damping=None,
frame=None, centers=None)` in `backend/optimizers.py` builds a **`LocalModel`**: the geometry, oracle, batch and
regularizer at one frame, and the holder of what the oracle computed there (Nick, 2026-11-16, 04:24: "It serves as a
holder for local information at a point"). It takes the frame and centers from `geom.frame(x_cores)`, makes **one**
query (`f`, and `g` in exact mode) and keeps `f` and `held`. It never changes after. Every method is one more query at
the same frame on the same batch with that `held` and a literal `want`:

| Method | Query | Then |
| --- | --- | --- |
| `gradient` | `('g',)` | `Π g` (+ the regularizer's gradient) |
| `jacobian(p)` | `('Jp',)` at `Π p` | needs `Jp` in `optional_outputs` |
| `gn_quadratic(p)` | `('Jp_norm_sq',)` at `Π p` | `<M J Π p, J Π p>` (+ regularizer) |
| `hvp(p)`, Gauss-Newton | `('JtJp',)` at `Π p` | `Π JtJp` (+ regularizer) |
| `hvp(p)`, exact | `('JtJp', 'Kp')`, with `core_directions = L Π p` | `Π [JtJp + Lᵀ(Kp − K_grad) L Π p]` |
| `residual` | `('r',)` | needs `r` in `optional_outputs` |

Here `Π` is the geometry's projection (`geom.project`: the gauge projection on the manifold; the identity, or the mean
over tied factors, on the corewise geometry), `L` the geometry's lift from tangent coordinates to raw core directions
(`geom.lift`, with `geom.lift_transpose`), and `K_grad` the geometry's tangential curvature
(`geom.tangential_curvature`). So the projection, the lift and the tangential term are geometry members; the oracle
supplies `JtJp` and `Kp`; `LocalModel` composes them. This is the layering of row 4.5 (Nick agreed, 2026-11-16): the
engine knows no geometry, and a shared-factor geometry wraps the same pieces. `point_objective(geom, oracle, batch,
x_cores, regularizer=None)` is the objective at a point with no model: one query for `f` at `geom.point_data(x_cores)`
(the point read as a corewise frame), plus the regularizer. Line-search and trust-region trials use it (trial policy
(a), section 8 item 10).

The frontend `t3toolbox.fitting.LocalModel` wraps the backend one with tangents in and out
(`objective_value`, `gradient`, `jacobian`, `gn_quadratic`, `gn_hessian`, `hessian`, `quadratic`,
`curvature_hessian`, `curvature_quadratic`, `evaluate`, `retract`, `residual`), built by
`local_model(geometry, oracle, batch, x, regularizer=None, hessian='gauss_newton', curvature_damping=None,
frame=None)`. A frame the caller supplies is checked in safe mode (orthonormal, consistent, representing `x`, tied on a
shared geometry).

### 5.5 The transposes and the corewise forms

Each backend sampling function is one engine call; nothing else is checked. For probe (apply alike; entries takes
`index` and no `order`):

| Function | What it computes | Engine call |
| --- | --- | --- |
| `t3_probe(x, ww, order=())` | `z(x)` | `want=('z',)` on the corewise point `x` |
| `tv_probe(frame, variations, ww, order=())` | `𝒥p`, bare | `('Jp',)` with `variations` |
| `tv_probe_transpose(frame, ww, c, order=(), sum_over_samples=True)` | `𝒥ᵀc`, blocks at the frame | `('JtJp',)` with `c` held as `Jp` |
| `t3_probe_corewise_tangent(x, ww, core_directions, order=())` | `J ẋ` in the cores | `('Jp',)` with `core_directions`, on `x` |
| `t3_probe_corewise_transpose(x, ww, c, order=(), sum_over_samples=True)` | `Jᵀc` in the cores | `('JtJp',)` with `c` held as `Jp`, on `x` |
| `t3_probe_corewise_hessian(x, ww, c, core_directions, order=(), sum_over_samples=True)` | `d(Jᵀc)[ẋ]`, the second derivative of `<c, z(x)>` | `('Kp',)` with `c` held as `r` |
| `t3_probe_ambient_transpose(ww, c, sum_over_samples=False)` | `z`'s transpose on the full tensor space, as CP factors | its own code |
| `dense_probe(T, ww, order=())` | dense ground truth | its own code |

Uniform twins: `ut3_*` (`backend/ut3_sampling.py`) and `utv_*` (`backend/utv_sampling.py`), on packed arrays.

- **`c` is an element of `Y`**, the space the data metric maps measurements into (`M: Y* → Y`; `z`, `y`, `r` and `Jp`
  live in `Y*`). It is paired with `z` slot by slot, and no metric is applied (sampling audit decision 1, Nick agreed,
  2026-11-21; built in M4, which renamed the argument from `residual`). For the gradient of a weighted fit, pass
  `batch.data_metric(r)`. The typing in full: `04_DESIGN_data_space_and_packing.md`.
- **`sum_over_samples`**: `True` by default on the tangent and corewise transposes and the Hessians (Nick's table,
  2026-11-16, row 3.7: "Confirmed. The table ... is what I want."); `False` by default on the ambient transposes, where
  a sum folds `W` into the CP rank (Nick, the same day, 18:35). The tangent has no flag; `z`, `r`, `Jp` are always per
  sample.
- **The ambient transposes have no jets**, and none are planned (Nick, O-43: "there is no plan to add jetting to
  ambient transposes in the future"; firm).
- **Corewise is first-class** (Nick, 2026-11-20: "a feature people expect, and it should work well rather than be an
  afterthought"; firm): the trio tangent / transpose / Hessian at a point `x = (B, G)`, backend and frontend. The stem
  `_corewise_tangent` was Nick's choice after a signature prototype (O-48). A corewise direction is the pair of core
  tuples, never a `TuckerTensorTrain` (Nick, O-49: "Although the arrays are the same, the meaning is different."; firm;
  a T3's `+` concatenates ranks).
- **Reuse at one frame**, which 2026.5.0 did with `*_from_sweep` functions, is the engine with `held=`.
- The argument order is the same everywhere (rule N16, Nick agreed, 2026-11-16): the object, the sample, what is
  applied (`c`, then `core_directions`), `order=()`, `sum_over_samples`.

### 5.6 What the optimizers need

The optimizers (`gradient_descent`, `mc_sgd`, `adam`, `newton_cg`, all `(geom, oracle, batch, x0, regularizer=None,
...)`) know nothing of what is fitted; `backend/optimizers.py` imports nothing T3-specific. They build a `LocalModel`
per step and ask it for gradients, products and quadratic forms. What they need, declared as protocols in
`backend/optimizers.py`:

- **Of the oracle** (`Oracle`): `query` and `optional_outputs`. `Kp` is needed by `hessian='exact'` and `'switch'`,
  `Jp` by `LocalModel.jacobian`, `r` by `LocalModel.residual`; each is checked structurally where needed. Without
  `f_resolution` the trust-region floor is `eps |f|`. The two block sums feed the display.
- **Of the batch**: nothing for most uses (it is passed through unread). The default draw of `mc_sgd` and `adam`
  (`flat_draw(batch, batch_size)`) needs `n_measurements` and `take`; the frontend calls `check(shape, stack_shape)`
  where a batch enters. A user's `draw(rng)` returns a batch of the same kind and order.
- **Of the geometry** (`Geometry`): `frame(x_cores) -> (frame, centers)`, `base_point`, `stack_shape`, `precompute`,
  `project`, `retract`, `inner`, `point_norm_sq`, `point_tangent`, `point_data`; optionally `zero_point_frame`, the
  start-frame members, and the four exact-mode members (`curvature_precompute`, `lift`, `lift_transpose`,
  `tangential_curvature`).

The frontend optimizers take the same order, `newton_cg(geometry, oracle, batch, x0, regularizer=None, verbose=False,
error_table=True, val_batch=None, ...)`; a validation set is a second batch. The display
(`backend/optimizer_display.make_newton_display(oracle, batch, val_batch=None, ...)`) reads the oracle and batches and
reports the full table of errors per mode and per order; `error_table=False` prints the header lines only (Nick's
addition, O-42).

A fit, frontend (not run):

    from t3toolbox import LeastSquaresOracle, LeastSquaresBatch, local_model, newton_cg
    batch = LeastSquaresBatch('probe', (3,), line, y)             # weights are keyword-only
    x_fit, stats = newton_cg(t3m.MANIFOLD, LeastSquaresOracle(), batch, x)
    model = local_model(t3m.MANIFOLD, LeastSquaresOracle(), batch, x)
    Hg = model.gn_hessian(model.gradient)                        # tangents in and out

and backend (from the `LeastSquaresOracle` and `local_model` doctests):

    from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch
    from t3toolbox.backend.geometry import ManifoldGeometryOps
    import t3toolbox.backend.optimizers as bopt
    b = LeastSquaresBatch('probe', (3,), line, y)
    (f, g), held = LeastSquaresOracle().query(F.data, b, ('f', 'g'))
    model = bopt.local_model(ManifoldGeometryOps(), LeastSquaresOracle(), b, x.data)

### 5.7 The translation of the old optimizer call form, until P17

The frontend optimizers in `t3toolbox/optimizers.py` still accept the 2026.5.0 call form
(`newton_cg(geometry, 'probe', sample, data, x0, order=..., weight=..., chunk_size=...)`), through a decorator
`_translates`. A string in the oracle's position, or a `kind=` keyword, marks the old form; `_old_fit` rebuilds it as
`LeastSquaresOracle()` and a frontend `LeastSquaresBatch`: a plain kind at `order=()`; a derivative kind at order `n` as
`(n,)` on `affine_jet(ww, pp)` with its data and weight through `prepare_*_derivative_data`; `entries_derivatives` as
apply at the one-hot jet; an old custom draw wrapped; `chunk_size` accepted and dropped. It exists so that the suite
stayed green while P16 switched the library (Nick, O-24: "Split. Two commits."; firm). P17 deletes it (`_translates`,
the `_old_*` functions, `_canonical_weight`) and converts every old-form call left in tests, pages and examples. The
work list is in `07_REMAINING_PART1.md`.

---

## 6. The public surface

### 6.1 Frontend

| Object | Sampling methods |
| --- | --- |
| `TuckerTensorTrain` | `probe(ww, order=())`, `apply(ww, order=())`, `entries(index)`; `{probe,apply,entries}_corewise_tangent`, `_corewise_transpose`, `_corewise_hessian`; static `{probe,apply,entries}_ambient_transpose` (15 methods) |
| `UniformTuckerTensorTrain` | the same but the ambient transposes (12); every per-mode argument and result is a `PackedVectors` |
| `T3Tangent`, `UT3Tangent` | `probe(ww, order=())`, `apply(ww, order=())`, `entries(index)`; static `probe_transpose(frame, ww, c, order=(), sum_over_samples=True)` and the apply and entries twins, returning a tangent at `frame`, before projection |

Fitting: `local_model`, `LocalModel`, `LeastSquaresOracle`, `LeastSquaresBatch` (frontend), the optimizers. Data
preparation and jets, reachable from `t3toolbox.fitting` under their backend names so that a fit needs no backend
import (Nick, O-16: "Frontend user must be able to fit their tensors without digging through the backend to find the
helpers"; firm): the derivative converters, the three data metrics, `affine_jet`, `index_to_one_hot`, the block norms,
`equalizing_weight`, the rescalings, `t3_unscale_coordinates`. `affine_jet` and `index_to_one_hot` are also at the top
level. The frontend has no engine, no reference module, no dense functions, and no way to write an oracle (writing an
oracle is backend work).

### 6.2 Backend

| Module | Public sampling names |
| --- | --- |
| `sampling_variables` | `sampling_variables`, `HeldVariables`, `computed_names`, `frame_form`, `frame_shape`, `frame_stack_shape`, `frame_padded_width` |
| `sampling_definitions` | 37 reference functions named as the variables |
| `sampling_steps` | none (`__all__ = []`): steps and terms are private |
| `contractions` | `contract`, `jet_contract`, `GroupLengths` |
| `jets` | the data metrics, dual-jet converters, derivative converters, `affine_jet`, `index_to_one_hot` |
| `probing`, `apply`, `entries` | eight each: `t3_<kind>`, `tv_<kind>`, `tv_<kind>_transpose`, `t3_<kind>_ambient_transpose`, the corewise trio, `dense_<kind>` |
| `ut3_sampling`, `utv_sampling` | the uniform twins (no ambient transposes) |
| `fitting` | `LeastSquaresOracle`, `LeastSquaresBatch` |
| `optimizers` | `Oracle`, `LocalModel`, `local_model`, `point_objective`, `flat_draw`, the four optimizers, `padded_start` |
| `data_preparation`, `packing`, `uniform_fitting` | data preparation; forms and checkers; `pack_batch` (see `04_DESIGN_data_space_and_packing.md`) |

### 6.3 Main changes against 2026.5.0 (outline; the full list is owed to the release notes in P19)

- **Removed**: all of `backend/sampling_derivatives.py` (57 names); every per-variable kernel (`compute_*`,
  `assemble_*`), every sweep-split function (`tv_precompute_*_frame_sweep`, `*_from_sweep`); every `*_derivatives`
  function and method (six methods on each tensor class and each tangent class); the `SamplingKind` hierarchy (20 names)
  and its six uniform twins; `Problem`, `least_squares_problem`, `LeastSquaresSetup`, the six model factories
  (`probe_model`, ...); `chunk_size` and `docs/chunking.md`. In all, by the plan's count, 131 of the 166 public
  backend sampling names. The old kernels were deleted early, at the start of the packing arc (K0), rather than last.
- **Changed**: the argument order (object, sample, what is applied); the transposes' data argument is `c` in `Y` (was
  `residual`, before that `ztildes`); `sum_over_probes` became `sum_over_samples`, with the default flipped to `True`
  on the corewise transposes; `order` is a tuple and an integer raises; one weight became two, `block_weight` and
  `full_weight`; the ragged entries index is numpy's multi-index; the uniform frontend takes `PackedVectors`; the
  optimizers take `(geometry, oracle, batch, x0, regularizer=None, ...)`; the backend geometry's `frame` returns
  `(frame, centers)`.
- **Added**: the engine and its readers; `jet_contract`, `GroupLengths`; the jet and data-preparation helpers;
  the corewise tangent and Hessian methods; the oracle, the batch, `local_model`, `point_objective`; `PackedVectors`;
  the frame consistency residuals.
- **Silent traps for upgrading users**, documented rather than guarded: input jets passed without `order` (section 8,
  item 1); the probe transposes' new positional order (item 7).

---

## 7. The principles behind it

Each with who stated it, how firmly, its purpose and its limit. "Firm" is used only where Nick's own words say so.

### 7.1 Design from first principles; compatibility is not a reason

- **Who, how firm**: Nick, his own words, 2026-11-15, 02:32; firm (ground rules 0.1 to 0.3 of the target agenda:
  "These are the maintainer's"). "We are relying on preserving old behavior as a crutch, instead of doing the hard work
  of deciding what stays and what goes from first principles reasoning. This is a major and breaking change with a
  wide blast radius, there is no way around that, we must embrace it." And: decide the target before the sequencing.
- **Purpose**: the first review round (2026-11-14) had settled questions by "as the library does today" and by
  staging convenience; the result would have kept derivative-normalized jets and twin kernels.
- **Limit**: scope guidance 1.1 to 1.3, in Nick's words "not hard answers but more principles to help guide judgement"
  (tentative): T3-SVD, orthogonalization, T3 addition and the flagship data structures are off limits; frame
  construction, projection, lift and retraction keep their signatures. And Part 1 deliberately computes as the library
  did (sweeps, one site at a time, default contraction order): not as a design reason, but so that performance can be
  decided separately in Part 2, which changes no number (Nick agreed to the split, 2026-11-16: "Ok, let's do it.").

### 7.2 Simple and stateless

- **Who, how firm**: Nick (ground rule 0.7, "keep it simple, avoid state"); in his words "a design principle, not a
  hard rule".
- **Purpose**: code a reader can follow, objects whose behaviour is a function of their inputs: an engine call returns
  exactly `want` (hence `computed_names` over `keep=`); a `LocalModel` never changes after it is built; the oracle has
  no arrays; `HeldVariables.with_values` returns a new record.
- **Limit**: where the operation is about state, the state is made explicit rather than avoided: `held` goes in and out
  of `query` (Nick: "we are trying very hard to avoid state (a worthy goal) for an operation that is fundamentally about
  state").

### 7.3 Contraction strings written out, so the code reads statically

- **Who, how firm**: Nick, 2026-11-14: "This is not for the compiler; it is for the reader of the code" (ground rule
  0.5: immutable basic types, no containers whose contents must be inspected, each array its own argument); and row 5.4,
  2026-11-16, 16:24: "Option A ... so the code is more self-documenting" (firm).
- **Purpose**: a reader sees each contraction at its call site; and the test suites that scan the library's literal
  strings (the sharding sweep, the interpreter's vocabulary) keep working.
- **Limit**: `HeldVariables` is an acknowledged exception (O-8). Two costs were accepted for it: each readout step has
  two bodies (summed and unsummed) so that every literal stays the first argument of its call, and the graph names its
  steps as strings resolved at run time (a test hook, a small loss of static readability). The batch records and the
  union-typed `sample` were never discussed against the rule.

### 7.4 The backend gives checkers, not guarantees; the frontend enforces

- **Who, how firm**: Nick, 2026-11-16, 20:04: the backend makes no checking guarantees but "we must provide the tools"
  (a checker for everything the frontend checks); and O-6: "Backend importing from frontend is not acceptable ...
  There is no such thing as safe mode in the backend." Firm.
- **Purpose**: a backend user takes responsibility for their inputs and gets code that runs under `jit` with nothing
  to switch off; the frontend's safe mode does the numerical checks once, on the host.
- **Limit**: the engine still checks what it needs to run, and the stacks (section 2.6). The matcher plan revises this
  rule for structural checks: every public backend function would call a shape matcher, "minor exceptions ... on a
  case-by-case basis" (Nick, `dev/validator/DECISIONS.md` ruling 2; `08_ROADMAP.md`). The numerical side stands.

### 7.5 Each of the two users can do everything in their own layer

- **Who, how firm**: Nick, 2026-11-16, 19:54: each user "must be able to do all the important operations with tools in
  their own layer"; firm, "within reason". This is the library's backend/frontend razor (`CLAUDE.md`).
- **Purpose**: an important minority works on raw `.data` tuples; nontrivial logic lives in a backend function the
  frontend calls. It reopened the corewise Hessian's frontend methods on 2026-11-20.
- **Limit**: stated exceptions: writing an oracle is backend work; the engine, the reference module and the dense
  functions are backend only.

### 7.6 Tolerance tests for numerical things, exact tests for structural ones

- **Who, how firm**: Nick (ground rule 0.8); and 2026-11-20: "We do not require bitwise identical results." ("not
  changing means not changing to within numerical rounding").
- **Purpose**: contractions can be reordered and sums regrouped freely; tests check numbers against the definitions
  (section 4) and identities (the adjoint identity, `<p, JtJp> = Jp_norm_sq`, `g` the derivative of `f`, held equals
  recomputed, order 0 equals the first slot), and check structure exactly (shapes, masks, error types, which rows ran).
- **Limit**: "the same value" does not cover removing an orthogonalization, which typically changes stability.

### 7.7 One mathematical operation per function (G3)

- **Who, how firm**: Nick chose this position (B) on 2026-11-24 over a one-off split, and signed off the packing design
  on 2026-11-25; the criterion was refined once ("split when the computation, or the structural check of its
  arguments, depends on the kind", not merely when the types differ).
- **Purpose**: signatures that state their types; no silent misreading by structure (a packed probe array was once read
  as apply data, 2026-11-17).
- **Limit**: the engine and `computed_names` are exempt (and from nothing else); the oracle, the batch, `pack_batch`
  and the geometry protocol are sanctioned generic pieces. It reversed Nick's ruling of 2026-11-17 that "a kind
  argument is acceptable and sometimes even desirable". The full statement: `04_DESIGN_data_space_and_packing.md`.

Two more standing requirements shape the layer: a consumer (T3Polynomial first) has to be able to use every addition
without rewriting the optimizers or changing T3Toolbox (Nick, firm; a dry port of its main fit is owed,
`07_REMAINING_PART1.md`); and users control performance, with the target scale being very large sharded problems, so
small CPU timings decide nothing (ground rule 0.6; that work is Part 2).

---

## 8. Known soft spots

Places where the design is unsettled, was reversed more than once, or was marked for revisiting. Each in short; the
full entries, with their sources, are in `09_DECISIONS.md`.

1. **The `order=()` default on the sampling methods.** An integer `order` raises because a misread jet shape is silent
   (O-36), yet input jets passed without `order` are read as one more sample axis and the call passes. The trap is
   shown in docstrings, not caught (Nick agreed to recommendation (b), O-44; firmness not recorded).
2. **Frame consistency as a precondition.** First a diagnostic (2026-11-14), then a safe-mode precondition (row 4.2),
   then narrowed to frames the caller supplies (O-5, O-6). Row 4.1 said wrong centers raise in safe mode; the frontend
   does not check centers. The second review of the first proposal (finding F7) says a precondition here conflicts
   with the library's precondition/caveat test. The backend gives a silent wrong answer on inconsistent stores or
   centers.
3. **Where the corewise operations live** (sampling audit decision 3, pending with Nick since 2026-11-21): methods of the
   point taking raw core pairs (today), or tangent operations of `COREWISE`. Both routes exist: a `T3Tangent` at
   `COREWISE.frame(x) = (B, G, G, G)` computes the same `J ẋ` through the four-store frame, sweeping `G` more than
   once; the frontend `LocalModel` on `COREWISE` presents its tangents at that frame (through `t3_corewise_frame`)
   while its queries run on the point. The `t3_corewise_frame` check-in with Nick waits until after P19.
4. **The name "Hessian"** (audit decision 4, pending): `*_corewise_hessian(x, ww, c, ẋ)` is the objective-free second
   derivative of `<c, z(x)>`, not the Hessian of any fit. Candidates include `*_corewise_transpose_tangent`.
5. **`c` held as `Jp` or `r`.** The transposes and Hessians hand `c` (type `Y`) to the engine in a `Y*` slot; with a
   weight passed, the same route would compute `𝒥ᵀ M c`, a latent hazard. The widening of "held" to an arbitrary vector
   was an orchestrator ruling (P12). Nick ruled the fix, "enter at the right type" (`dev/validator/DECISIONS.md` ruling
   17; firm on the route), as its own slice before P17 (`07_REMAINING_PART1.md`).
6. **The zero tilde names** on apply and entries are unknown names rather than zero rows. Nick: "I'm ambivalent ...
   let's go with your recommendation" (2026-11-20; tentative), now fixed in the code and in what P19 will document as
   "the names of a kind".
7. **The probe transposes' positional order.** An old positional call with `ww` and `c` swapped runs silently at
   `d >= 3`. Nick kept the argument rule over a keyword-only `c` and had the trap documented (P13, Finding A).
8. **Unread arguments are accepted.** A `Vc` given to apply or entries is read by nothing and accepted silently (an
   orchestrator ruling), although the post-review triage of 2026-11-14 had adopted "an unread input is an error". The
   engine also has a documented blind spot: an axis moved between `W` and `K` on every operand at once.
9. **The `kind` argument, three rulings.** One function taking `kind` (Nick, 2026-11-17), then one function per kind
   (G3, 2026-11-24), then G3's criterion refined (2026-11-25). The code is per kind; a reader of the older notes meets
   the first form.
10. **Trial points.** Nick decided three policies with default (b), a frame per trial with its variables held (row 4.3,
    "Add all three as options, default to (b)"); Part 1 builds only (a), scoring trials at raw cores. The default rests
    on an unmeasured estimate that an adjoint pass costs about a forward pass. Part 2.
11. **Performance not yet measured where it matters.** Nick's condition for order 0 as the one-coefficient case of jets
    ("only if order 0 loses no performance") was never measured at scale. On 2026-11-21 the engine measured 2 to 6 times
    slower than the old kernels at scale, and 2 to 3 times faster with the contraction order fixed. Part 1 has no
    chunking, so large jetted fits use more memory until Part 2.
12. **Two objective values per point.** The history reports `point_objective`'s value; the model's `f`, the trust-region
    floor and the display read the frame route. The split broke float32 tests twice (an orchestrator choice in P16).
13. **The regularizer is not scaled on a drawn batch** (the misfit is, by `n/b`). The orchestrator settled this from a
    conflict between plan texts; Nick was told, not asked. `CLAUDE.md` still says the regularizer is scaled.
14. **Smaller unconfirmed details**: which stacks `f`, `Jp_norm_sq` and `r_block_sumsq` keep (row 3.7 details, Claude's);
    the fixed hold list `xi, mu, nu, eta, r` ("as today", Part 2), under which exact mode recomputes `nu_L` and its tilde
    at every `Kp` query; frames the library builds are squashed by default (`squash_tails=True`), never discussed; the
    reference module's `optimize='greedy'` exception.

The old agenda that holds most of these decisions in full is
`dev/archive/graded_messages_2026-12-05/TARGET_DECISIONS.md` (its rows were not amended after 2026-11-19; the latest
dated note wins), with the decision log `REVIEW_DECISIONS.md`, the plan `PART1_PLAN.md` and the audit
`SAMPLING_AUDIT.md` in the same folder.
