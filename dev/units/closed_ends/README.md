# U31. The sampling engine: a closed end's vector goes into the end cores first

Noted 2026-12-30. Prototyped on a copy of the library the same day; nothing is built in the library. It waits until the unit in progress (U25) is complete.

## Why

On the uniform layout every TT core is stored at `r x n x r`, the two end cores included, and the engine takes every slot as real. So a step through an end site costs `W r n r` for each sweep, where the tensor's own end core, `1 x n x r`, would cost `W n r`. Only the engine's work grows with the number of samples `W`, so in a fit this is where the time goes; and with few sites the two ends are a large share of it: two sites of three, or of four.

## The idea

**At an end of the chain that is closed by one vector `b` for every sample, `b` is contracted into the cores of the end site before the rows run.** The site then has a leg of size 1.

It rests on one fact. At such an end, every vector the engine has on the leg is a multiple of `b`, a different one for each sample: the plain start of a sweep is `b`, a seeded start is the seed times `b`, and the dot and tilde starts are zero. So:

| What | Wide, as today | With `b` taken out |
|---|---|---|
| a TT core at the end site, its leg on the end bond | `G[0][a, i, c]` | `sum_a b[a] G[0][a, i, c]`, shape `1 x n x r` |
| a chain's entry on the end bond | `v(w) = c(w) b` | `c(w) = v(w) . e`, with `e = b / (b . b)`, shape `W x 1` |
| a block of the end core, on the way out | | `b` times the block of the core with its leg closed, shape `r x n x r` |

Nothing else changes:

- **The middle sites run as before**, through the engine's own map and scan, with the same bodies. Only the step through site 0 and the step through site `d-1` are taken outside them. Nothing ragged is built.
- **Every variable is stored as before**: one array with the site axis first, at the uniform widths. The forms of size 1 exist only while a step at an end site is evaluated. (One exception, a private node: the step beyond a chain at such an end keeps its leg at size 1; its only reader is the step that closes it.)
- **What is returned is unchanged**, to rounding: a chain's entry on the leg is the wide start, and a block has the whole leg.
- **No mask and no rank is read.** The engine has none, and they may be traced. So a leg with any number of real slots is served, and a change of ranks compiles nothing.
- **No object, class or public function is added.** One setting of the engine, also a field of the fit's plan, turns it off: compiling takes longer with it on.

Whether an end is treated is decided from three facts, each visible without running anything: the layout is uniform and the setting is on; the end's boundary argument is `'ones'` or one vector `(r,)`; no outgoing message is wanted at that end. An end that is open, given a message or a vector for each sample, or asked for an outgoing message runs as today.

## What exists

| File | What it is |
|---|---|
| `report_engine_2026-12-30.html` | The page to read first: the change, how it was checked, the timings, and the decisions that are open. |
| `prototype/engine_change.diff` | The whole change, against `t3toolbox` at commit `ed08206fc`: about 120 lines in `backend/sampling/sampling_variables.py` (four helpers, the driver `_run`, the entry) and four lines in `backend/optimization/fitting.py` (a field of `Plan`, handed to the engine). The declared graph, the rules and the steps are untouched. |
| `prototype/make_engine_copy.py` | Applies the change to a copy of the library; every replacement must occur exactly once. |
| `prototype/checks/` | `e9`: against the dense reference. `e8`: every public variable of every kind, the setting on against off. `e13`: the stacks `K` and `C` together, a closing vector of zeros, a full weight. `e10`: under jax, with chunks and the sites at once, the count of compiled programs, whole Newton runs. |
| `prototype/timings/` | `e11`: one query of a model, the setting off, on, and the three-piece prototype. `e12`: whole fits. The `.txt` files are what they printed. |
| `report_2026-12-30.html`, `prototype/background/three_pieces.py` | Background: the first route to the same saving, outside the engine, by three engine calls that exchange messages. It is not for the library. It stays as a second route to the same numbers, and `e11` times it. |

To run the checks, in an empty scratch folder outside the repository (`REPO` is the repository, `UNIT` this folder):

```
mkdir lib_engine && git -C REPO archive ed08206fc t3toolbox | tar -x -C lib_engine
python UNIT/prototype/make_engine_copy.py
PYTHONPATH=lib_engine python UNIT/prototype/checks/e9_engine_reference.py
PYTHONPATH=lib_engine:UNIT/prototype/background python UNIT/prototype/timings/e11_timing_engine.py on 3 30 12 20000 apply
```

## What the prototype showed

Checked, all to rounding (1e-14 or better): against the dense reference (2,406 comparisons of a variable); the setting on against off for every public variable of the three kinds, at a frame and at a point, with jets, with the stacks `K` and `C` alone and together, at 1 to 5 sites, with ends closed by ones and by a vector (about 12,000 comparisons); one end only, the other open or given a message or a vector for each sample; outgoing messages wanted; held variables made with the setting one way and used the other; under `jax.jit`, with chunks and the sites at once; whole Newton runs.

Measured on one CPU thread (`N = 30`, widths 12, `W = 20000`, double precision, each variant in its own process, repeats within 3%):

| Sites | A Hessian product, apply | probe | Compiling one engine program |
|---|---|---|---|
| 3 | 173 to 77 ms (2.25 times) | 397 to 167 ms (2.4) | 1.1 to 1.5 times as long |
| 4 | 230 to 140 ms (1.65) | 538 to 348 ms (1.55) | 1.3 to 1.8 |
| 6 | 331 to 256 ms (1.3) | 821 to 648 ms (1.25) | 1.3 to 1.7 |

The exact product gains a little more (up to 3.1 times at three sites). Over a whole Newton run most compiling is the geometry's: the run compiled 0 to 26% longer (0 to 2.8 s), and in the four runs timed the first run was not slower in total with the setting on, even at 500 samples. It would be for a run that is short enough. Nothing was measured on a GPU.

## What the unit does

| # | Item | Note |
|---|---|---|
| 1 | Bring the change to the engine as it is then | The diff is against `ed08206fc`; the engine may have moved. The change is local: `_run` and what it calls. |
| 2 | The setting: its name and its default | The maintainer's. In the prototype it is `close_ends_first`, on by default, a working name. |
| 3 | The plan and the other callers | `Plan` has the field and `fit_variables` hands it on. The sampling functions call the engine with its default and gain as they are; whether each takes the setting is a small interface question. `measured_plan` times settings and could time this one. |
| 4 | Two places where the general rule has help | The two closing steps of apply and entries (`close_step`, `mu_close_step`) read the boundary vector themselves and are handled by step name. The list of reads with a TT core's legs is written by hand; the engine's table `_CORE_LEGS` declares the same and could give it. |
| 5 | Tests | The checks here, as tests in the suite: the dense reference with ends closed by a vector and by ones, at one, two and more sites; one end only; the count of compiled programs; a case in `tests/test_dispatch.py`. No contraction string is added, so the tests that count them should not move. |
| 6 | Docs | A paragraph in the engine's module docstring (drafted in the diff), the sampling page's section on how a call runs, the plans page, the changelog. |
| 7 | Not looked at | A batch split over devices, single precision, the edge weights, a GPU. |

## Things to know when taking it up

- **A closing vector that differs between the elements of a stack `C`** has to be written `W + C + (r,)` by the engine's types, which is the form of a vector for each sample: that end then runs as today.
- **The three-piece prototype is 5 to 25% ahead for the probe kind at four and six sites**, and level elsewhere. The cause is not known. A guess, the copies made when the middle sites are sliced out of the arrays a row reads, was tried and ruled out: reading the middle sites by number gave the same times.
- **A row that reads nothing on an end's bond** (`xi`, `z`, the Tucker blocks) runs over all sites as before; only rows that read a TT core or a chain's entry there take the end site on its own.
- **A sweep and a per-site row differ in three ways.** A sweep takes only the end it starts from, by one step before its scan, and nothing has to be put back: its entry on the leg is the start. A per-site row takes both end sites, and a block with the legs of a TT core comes out with the leg at size 1 and is multiplied by `b` onto the whole leg.

## Questions for the maintainer

1. The name of the setting.
2. Its default. On means every uniform call with closed legs gains with no change by the user, and compiles longer.
3. Whether the sampling functions that take `compiled=` also take this setting.

## A sibling idea, not part of this unit

The same treatment of the end sites inside the uniform orthogonalizations and T3-SVD, whose cost does not grow with the samples and so weighs more in gradient and stochastic gradient methods. It is harder there, and is parked: `dev/parked/end_sites_in_orthogonalization_and_t3svd.md`.
