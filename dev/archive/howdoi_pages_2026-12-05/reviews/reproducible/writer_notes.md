# Writer notes: docs/howdoi/reproducible.md

## Proposed landing-page entry

```markdown
**... make my results reproducible?** → [Reproducibility](reproducible.md)

- [seed the random constructors, and why one draw depends on the ones before it](reproducible.md#seed-the-random-state)
- [draw from your own generator instead of the global state](reproducible.md#use-your-own-generator)
- [seed jax arrays, or use jax keys](reproducible.md#jax-arrays)
- [what is the same on another machine, and what is not](reproducible.md#on-another-machine)
- [keep a tangent vector with its own frame](reproducible.md#a-tangent-vector-needs-its-own-frame), and
  [keep a result exactly](reproducible.md#keep-a-result-exactly)
- do it all with the backend functions, for [ragged](reproducible.md#backend-ragged-cores) or
  [uniform](reproducible.md#backend-uniform-supercores) data

toctree entry: `reproducible`
```

## Programs and their dependencies

- `reproducible_seed.py`, `reproducible_generator.py`, `reproducible_machines.py`,
  `reproducible_backend_t3.py`, `reproducible_backend_uniform.py`: numpy and t3toolbox only.
- `reproducible_jax.py`: needs jax.

All four check runs (branch and main exports, the t3toolbox and tttt environments) print "ok".

## Left out, and why

- Optimizers' minibatch `rng` (fitting layer, under change): one sentence and a link.
- `T3Frame.padded` / the aligned padded frame / the zero-point frame have a `seed=` of their own;
  only `T3Frame.padded` is named, as an example of an operation that does not touch the global
  state (the others belong to the fitting layer's rank continuation).
- Sampling operations, jets, packing: out of scope (session rules). `jax.grad`: not relevant.
- A `get_state` / `set_state` recipe for seeding without disturbing other code: the own-generator
  section covers that need more cleanly.

## Library behaviour that surprised me

- No random constructor takes a `seed` or `rng`; every one draws from numpy's global state through
  `t3toolbox.backend.common.randn`. With `use_jax=True` it draws numpy and converts
  (`jnp.array(np.random.randn(*args))`, with the source comment "should convert this to pure jax").
  If that is ever changed to jax keys, `np.random.seed` stops fixing jax draws; the page's jax
  program would then fail, which is the intended prompt.
- `jax.random.normal(jax.random.PRNGKey(0), (4,))` gives different numbers under jax 0.4.30 and
  jax 0.10.2 (checked in the two local environments), while `np.random.seed(0); np.random.randn(2)`
  and `np.random.default_rng(0).standard_normal(2)` are identical under numpy 1.22 and 2.4. The
  page states the jax fact in prose (it cannot print it, since output must match across
  environments).
- One seed gives a different tensor in each layout: `UniformTuckerTensorTrain.randn` draws padded
  supercores, and `TuckerTensorTrain.randn(..., stack_shape=(2,))` draws whole stacked cores, so
  neither matches `TuckerTensorTrain.randn` after the same seed. Shown on the page.
- `MANIFOLD.frame(x)` and `MANIFOLD.frame(x.t3svd()[0])` are frames at the same point, but
  `safety.frames_equal` is False (5 of 5 seeds tried, both exports), so
  `T3Tangent(frame_z, u.variations)` silently represents another tensor. Nothing warns (the
  constructor cannot know). Shown on the page, with `MANIFOLD.transport` as the fix.
- A sign flip of `x`'s cores (Tucker core 0 row 0 and the matching TT slice) gives bit-identical
  frames and `t3svd` outputs to those of `x`: the library's sweeps absorb that particular sign. So
  "cores may differ by signs" can be shown on one machine only through another route to the same
  point (as the page does with `t3svd`), not through a sign flip of the input.
- There is no backend constructor for random uniform variations (already known; the page fills the
  supercores from `ut3_orthogonal_representations`' output, as tangent_vectors.md does).
