# Writer notes: docs/howdoi/tensor_trains.md

## Proposed landing-page entry

**... move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?** → [Tensor trains](tensor_trains.md)

- [the conventions a port must get right](tensor_trains.md#conventions): core layout, Tucker cores
  `(n, N)`, boundary ranks (and tensor rings), mode order
- [convert a tensor train to a T3 and back](tensor_trains.md#tucker-tensor-trains), and
  [round a tensor train](tensor_trains.md#round-a-tensor-train)
- [convert a Tucker decomposition to a T3 and back](tensor_trains.md#from-and-to-a-tucker-decomposition)
- do the same with [uniform T3s](tensor_trains.md#uniform-tucker-tensor-trains), or with the backend
  functions for [T3s](tensor_trains.md#backend-tucker-tensor-trains) and
  [plain tensor trains](tensor_trains.md#backend-plain-tensor-trains)

toctree entry: `tensor_trains`

## Programs

All six need only numpy and t3toolbox (no jax, scipy or optax):
`tensor_trains_conventions.py`, `tensor_trains_t3.py`, `tensor_trains_uniform.py`,
`tensor_trains_backend_t3.py`, `tensor_trains_backend_uniform.py`, `tensor_trains_backend_tt.py`.
`tensor_trains_t3.py` uses only the frontend (the Tucker conversion goes through `t3svd_dense`).

## Left out, and why

- Sampling (`entries`/`apply`/`probe`), jets, fitting: under change (SESSION.md).
- Frontend orthogonalization of a T3: linked as the page `orthogonalize.md` (being written now).
- `tucker_change_core_shapes` (t3_operations): a Tucker-core twin of `tt_change_core_shapes`, but
  about T3s, not plain trains; belongs on a resize page if anywhere.
- The `tt_*` functions' polymorphism over a uniform TT supercore: they do accept one
  (`(d,)+stack+(r,n,r)`), but a uniform T3's TT supercore is a train over the Tucker indices, padded,
  and is not a tensor train of the tensor; showing it would invite misuse. The page routes uniform
  users through `ut3_to_t3`.
- Tangent vectors: one line (`u.to_t3()` then `to_tensor_train`); the task does not exist there.
- No other library is named for its conventions (none can be installed or checked here); the page
  says "many libraries store a factor matrix as N x n".

## Surprises (exact calls)

- Transposed Tucker factors are caught only when `N_i != n_i`. With a square factor,
  `TuckerTensorTrain((S, ...), tt_cores)` vs `((S.T, ...), ...)` both construct without error and
  represent different tensors. Unavoidable from shapes alone, but worth a docstring note.
- `from_tensor_train` on tensor-ring cores (r_0 = r_d > 1) silently gives the open-boundary sum
  rather than the ring's trace. Documented in the class docstring ("vectors of ones"), but a user
  porting from a tensor-ring code will not expect it. No ring conversion helper exists; the page
  shows a slice-and-sum recipe.
- Argument order differs between frontend and backend `t3svd`: frontend `x.t3svd(max_tucker_ranks,
  max_tt_ranks, ...)`, backend `t3svd(x, max_tt_ranks, max_tucker_ranks, ...)`. The page uses
  keywords only.
- The "See Also" of `dense_tucker_svd` names `tt_svd_dense`, `t3_svd_dense`, `t3_svd`, and that of
  `dense_ttsvd` names `t3_svd_dense`, `t3_svd`: none exist under those names (they are
  `dense_ttsvd`, `dense_t3svd`, `t3svd`).
- `tt_change_core_shapes(tt, new_tucker_ranks, new_tt_ranks)`: on a plain tensor train the second
  argument is the mode sizes; the parameter name reflects its use inside a T3.
- `tt_right_orthogonalize` has no docstring.
- `t3_to_ut3` makes the boundary TT ranks 1 on its own (`t3_to_ut3(t3_from_tensor_train(wide))` with
  `r_0 = 2, r_d = 4` gives TT masks summing to `[1 3 2 1]`); not stated in its docstring as far as I saw.
- On a stacked uniform T3, `ux.to_t3().to_tensor_train()` raises `AttributeError` and
  `t3_to_tensor_train(ut3_to_t3(x))` raises `ValueError` (both get a tuple of unstacked T3s); restack
  with `TuckerTensorTrain.stack` / `t3_stack` first (found by the critic).
