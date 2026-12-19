# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The sampling engine: every sampling variable of a Tucker tensor train, from one declared graph.

Sampling a Tucker tensor train at input jets makes a family of intermediate arrays, the *sampling variables*.
Their definitions, one dense function each, and their names are in :py:mod:`t3toolbox.backend.reference.sampling_definitions`.
:py:func:`sampling_variables` computes the ones you ask for by their recurrences, each exactly once, and only those
that what you ask for reads.

**The declared graph** of a kind is plain data: a tuple of rows ``Rule(name, step, reads, needs, carries_K,
start)``.

- ``name``: the variable the row makes; a name with a leading underscore is a private node, which cannot be wanted
  or held. A name may have several rows, its *routes*: the first row whose ``needs``
  are all present is taken. The rows of a name run from the most specific to the least, so the earlier applicable
  row wins. A held variable never changes the route: it is a leaf of the closure, whatever route is taken.
- ``step``: ``(driver, step_name)``. ``step_name`` names a function of
  :py:mod:`t3toolbox.backend.sampling.sampling_steps`, looked up when it runs. The driver says how it runs over the sites:
  ``'site'``, a map over the sites ``i = 0 .. d-1``; ``'left'``, a sweep making the bonds ``0 .. d`` from the start
  value at bond ``0``; ``'right'``, the sweep making them from the start value at bond ``d``; ``'whole'``, once,
  on whole variables.
- ``reads``: the step's arrays, in order, each a name of one of three disjoint namespaces: a variable some row
  makes; a store (``D``, ``U``, ``L``, ``R`` of the frame, and ``G``, the base point's TT cores); an argument of the
  call (``w``, the sample; ``y``; ``block_weight``; ``full_weight``; ``Vc``; the directions; ``b_left``,
  ``b_right``, the boundary vectors). A sweep's carry is its first argument and is not listed; its first read is the
  TT store it sweeps through, and that store's end bond sizes its start value (``R`` for ``nu``, ``G`` for ``nu_L``:
  with tails they differ).
- ``needs``: the facts of the call the row requires: the arguments given (``y``, ``centers``, ``coordinates``,
  ``core_directions``) and the call type (``_manifold``, ``_corewise``).
- ``carries_K``: whether the row runs with the call's stack of directions ``K``, or with ``K = 0``.
- ``start``: for a sweep, its start value, one of three forms: ``'zeros'`` (a tilde, dot or tilde-dot sweep);
  ``(b,)``, the argument of the sweep's end, ``b_left`` for a left sweep and ``b_right`` for a right one (the plain
  grade); or ``(node, b)``, a node of the graph times that argument, written ``node · b`` in the tables (the apply
  kind's seed, which sits on the vector that closes bond ``d``). ``None`` for the other drivers. The forms are
  checked when the graphs are built, at import. A start is not read per site, so its names are not among
  the reads; what a row depends on is its reads and its start's names (``_deps``), and every walk of the graph (the
  closure, the dtype count, the twins, the corewise derivation) reads both.

At a site op, a bond variable is read at the bond its letter says: the left of bond ``i`` (the ``mu`` family) and
the right of bond ``i + 1`` (the ``nu`` family), the table ``_BOND_OFFSET``.

**The base point** is given as its centers, ``centers = (Vc, Hc)``, beside the frame. The rows that treat it as a
Tucker tensor train read the store ``G = (L[0], ..., L[d-2], Hc[d-1])``, made at entry from the frame and the centers
(:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`); the probe kind's ``z`` reads ``Vc``. Those rows
need ``centers``. ``mu``, ``nu``, ``eta`` and the frame's dots read the frame alone, so what is held at a frame does
not depend on the centers. ``G``'s bonds are those of ``L`` but at bond ``d``, which is in ``R``: the size ``rG`` of
the shape table. On the uniform layout ``G`` is the supercore of
:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores` (the last core's right leg in the right basis,
``L``'s masks at bonds ``0 .. d-1`` and ``R``'s at bond ``d``), read in ``L``'s padded width, where ``mu`` meets it;
``G_dot`` is given in the same layout (that of the uniform lift), or already ``L``'s width.

The graph of the probe kind on a manifold frame (the graph of a corewise point is derived from it, below):

| Variable | Driver | Step | Reads | Needs | K | Start |
| --- | --- | --- | --- | --- | --- | --- |
| `xi` | site | `xi_step` | `D`, `w` |  | no |  |
| `mu` | left | `mu_step` | `L`, `xi` |  | no | b_left |
| `nu` | right | `nu_step` | `R`, `xi` |  | no | b_right |
| `nu_L` | right | `nu_step` | `G`, `xi` | `centers` | no | b_right |
| `eta` | site | `eta_step` | `mu`, `U`, `nu` |  | no |  |
| `eta_D` | site | `eta_step` | `mu`, `G`, `nu_L` | `centers` | no |  |
| `z` | site | `z_step` | `eta`, `Vc` | `centers` | no |  |
| `z` | site | `z_step` | `eta_D`, `D` | `_corewise` | no |  |
| `r` | whole | `r_step` | `z`, `y` | `y` | no |  |
| `f` | whole | `f_step` | `r`, `block_weight`, `full_weight` |  | no |  |
| `r_block_sumsq` | whole | `r_block_sumsq_step` | `r`, `block_weight`, `full_weight` |  | no |  |
| `w_tilde` | whole | `w_tilde_step` | `r`, `block_weight`, `full_weight` |  | no |  |
| `xi_tilde` | site | `xi_tilde_step` | `D`, `w_tilde` |  | no |  |
| `mu_tilde` | left | `mu_tilde_step` | `L`, `mu`, `xi`, `xi_tilde` |  | no | zeros |
| `nu_tilde` | right | `nu_tilde_step` | `R`, `nu`, `xi`, `xi_tilde` |  | no | zeros |
| `eta_tilde` | site | `eta_tilde_step` | `mu_tilde`, `mu`, `U`, `nu_tilde`, `nu` |  | no |  |
| `_eta_tilde_top` | site | `eta_tilde_top_step` | `mu_tilde`, `mu`, `U`, `nu_tilde`, `nu`, `w` |  | no |  |
| `nu_L_tilde` | right | `nu_tilde_step` | `G`, `nu_L`, `xi`, `xi_tilde` | `centers` | no | zeros |
| `eta_D_tilde` | site | `eta_tilde_step` | `mu_tilde`, `mu`, `G`, `nu_L_tilde`, `nu_L` | `centers` | no |  |
| `_eta_D_tilde_top` | site | `eta_tilde_top_step` | `mu_tilde`, `mu`, `G`, `nu_L_tilde`, `nu_L`, `w` | `centers` | no |  |
| `V_tilde` | site | `V_tilde_step` | `_eta_D_tilde_top`, `eta_D`, `w`, `w_tilde` | `_corewise` | no |  |
| `V_tilde` | site | `V_tilde_step` | `_eta_tilde_top`, `eta`, `w`, `w_tilde` |  | no |  |
| `H_tilde` | site | `H_tilde_step` | `mu_tilde`, `mu`, `xi_tilde`, `xi`, `nu_L_tilde`, `nu_L` | `_corewise` | no |  |
| `H_tilde` | site | `H_tilde_step` | `mu_tilde`, `mu`, `xi_tilde`, `xi`, `nu_tilde`, `nu` |  | no |  |
| `g` | whole | `g_step` | `V_tilde`, `H_tilde` |  | no |  |
| `xi_U_dot` | site | `xi_dot_step` | `V`, `w` | `coordinates` | yes | |
| `mu_R_dot` | left | `mu_dot_step` | `R`, `mu`, `xi`, `xi_U_dot`, `U`, `H` | `coordinates` | yes | zeros |
| `_frame.nu_L_dot` | right | `nu_dot_step` | `L`, `nu`, `xi`, `xi_U_dot`, `U`, `H` | `coordinates` | yes | zeros |
| `_frame.eta_D_dot` | site | `eta_dot_step` | `mu_R_dot`, `R`, `mu`, `H`, `L`, `_frame.nu_L_dot`, `nu` | `coordinates` | yes | |
| `xi_dot` | site | `xi_dot_step` | `D_dot`, `w` | `core_directions` | yes |  |
| `mu_dot` | left | `mu_dot_step` | `G`, `mu`, `xi`, `xi_dot`, `G`, `G_dot` | `centers`, `core_directions` | yes | zeros |
| `_raw.nu_L_dot` | right | `nu_dot_step` | `G`, `nu_L`, `xi`, `xi_dot`, `G`, `G_dot` | `centers`, `core_directions` | yes | zeros |
| `_raw.eta_D_dot` | site | `eta_dot_step` | `mu_dot`, `G`, `mu`, `G_dot`, `G`, `_raw.nu_L_dot`, `nu_L` | `centers`, `core_directions` | yes |  |
| `nu_L_dot` | whole | `identity_step` | `_raw.nu_L_dot` | `core_directions` | yes |  |
| `nu_L_dot` | whole | `identity_step` | `_frame.nu_L_dot` | `coordinates` | yes | |
| `eta_D_dot` | whole | `identity_step` | `_raw.eta_D_dot` | `core_directions` | yes |  |
| `eta_D_dot` | whole | `identity_step` | `_frame.eta_D_dot` | `coordinates` | yes | |
| `Jp` | site | `Jp_step` | `_frame.eta_D_dot`, `D`, `eta`, `V` | `coordinates` | yes | |
| `Jp` | site | `Jp_step` | `_raw.eta_D_dot`, `D`, `eta_D`, `D_dot` | `core_directions` | yes |  |
| `Jp_norm_sq` | whole | `Jp_norm_sq_step` | `Jp`, `block_weight`, `full_weight` |  | yes |  |
| `xi_tilde_dot` | site | `xi_tilde_dot_step` | `D_dot`, `w_tilde` | `core_directions` | yes |  |
| `mu_tilde_dot` | left | `mu_tilde_dot_step` | `G`, `mu_dot`, `mu_tilde`, `mu`, `xi_tilde_dot`, `xi_dot`, `xi_tilde`, `xi`, `G_dot` | `centers`, `core_directions` | yes | zeros |
| `nu_L_tilde_dot` | right | `nu_tilde_dot_step` | `G`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L`, `xi_tilde_dot`, `xi_dot`, `xi_tilde`, `xi`, `G_dot` | `centers`, `core_directions` | yes | zeros |
| `eta_D_tilde_dot` | site | `eta_tilde_dot_step` | `mu_tilde_dot`, `mu_dot`, `mu_tilde`, `mu`, `G`, `nu_L_tilde_dot`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L`, `G_dot` | `centers`, `core_directions` | yes |  |
| `_eta_D_tilde_dot_top` | site | `eta_tilde_dot_top_step` | `mu_tilde_dot`, `mu_dot`, `mu_tilde`, `mu`, `G`, `nu_L_tilde_dot`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L`, `G_dot`, `w` | `centers`, `core_directions` | yes |  |
| `V_tilde_dot` | site | `V_tilde_dot_step` | `_eta_D_tilde_dot_top`, `_raw.eta_D_dot`, `w`, `w_tilde` | `core_directions` | yes |  |
| `H_tilde_dot` | site | `H_tilde_dot_step` | `mu_tilde_dot`, `mu_dot`, `mu_tilde`, `mu`, `xi_tilde_dot`, `xi_dot`, `xi_tilde`, `xi`, `nu_L_tilde_dot`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L` | `core_directions` | yes |  |
| `Kp` | whole | `g_step` | `V_tilde_dot`, `H_tilde_dot` | `core_directions` | yes |  |
| `JtJp_seed` | whole | `w_tilde_step` | `Jp`, `block_weight`, `full_weight` |  | yes |  |
| `_Jp.xi_tilde` | site | `xi_tilde_step` | `D`, `JtJp_seed` |  | yes |  |
| `_Jp.mu_tilde` | left | `mu_tilde_step` | `L`, `mu`, `xi`, `_Jp.xi_tilde` |  | yes | zeros |
| `_Jp.nu_tilde` | right | `nu_tilde_step` | `R`, `nu`, `xi`, `_Jp.xi_tilde` |  | yes | zeros |
| `_Jp.eta_tilde_top` | site | `eta_tilde_top_step` | `_Jp.mu_tilde`, `mu`, `U`, `_Jp.nu_tilde`, `nu`, `w` |  | yes |  |
| `_Jp.V_tilde` | site | `V_tilde_step` | `_Jp.eta_tilde_top`, `eta`, `w`, `JtJp_seed` |  | yes |  |
| `_Jp.H_tilde` | site | `H_tilde_step` | `_Jp.mu_tilde`, `mu`, `_Jp.xi_tilde`, `xi`, `_Jp.nu_tilde`, `nu` |  | yes |  |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | `coordinates` | yes | |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | `held:Jp` | yes |  |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | `held:JtJp_seed` | yes |  |

**The dot grades and the direction stack.** A direction comes in two forms: ``coordinates = (V, H)``, the frame's form,
and ``core_directions = (D_dot, G_dot)``, the raw form at the base point ``(D, G)``. Their leading axes before the
frame's ``C`` are the one stack of directions ``K`` of the call, read off ``V[0]`` (or ``D_dot[0]``): every ``V[i]``,
``H[i]``, ``D_dot[i]`` and ``G_dot[i]`` must share that ``K + C`` (a structural check at entry; the curvature pairs
element ``k`` of a direction with element ``k`` of its lift). A row with ``K = yes`` runs with the call's ``K``, and its
variable carries ``K`` after ``W``; the others run with ``K = 0``. The two names with both dot forms, ``nu_L_dot`` and
``eta_D_dot``, are route rows over private nodes: the raw ``_raw.*`` when ``core_directions`` is given, else the
frame's ``_frame.*`` (O-12). ``Jp`` reads the frame nodes, ``Kp`` the raw ones; so a call with both directions computes
each family once, ``Jp`` along ``(V, H)`` and the public names along ``(D_dot, G_dot)``, and a held ``nu_L_dot`` is a
leaf for the public name only. ``Jp`` has a raw route too, the direction's output at the base point, taken without
``coordinates``. ``JtJp`` needs ``coordinates`` itself and is not reached from ``core_directions`` alone on a manifold
call: its blocks are the frame's (``V_tilde`` in the ``U`` basis, ``H`` between ``L`` and ``R`` cores), and seeding them
from a raw ``Jp`` would give a mixed product with no use.

**The adjoint seeded by** ``Jp`` (``JtJp``) is the private twin of each row on the residual's path from ``w_tilde`` to
``V_tilde``, ``H_tilde`` and the short node, named ``'_Jp.' + name.lstrip('_')``: the same step and start, the call's
``K``, the seed reading ``Jp`` for ``r``. ``JtJp`` is the twin of ``g``. The full ``eta_tilde`` has no twin. The twin of
``w_tilde`` is public, ``JtJp_seed``: the seed from which ``JtJp`` is made, of type ``Y flipped`` and the shape of
``Jp`` (so it carries ``K``; ``w_tilde`` and ``g`` never do). ``JtJp`` has two more routes, with no direction: from a
held ``Jp`` (``held:Jp``) and from a held ``JtJp_seed`` (``held:JtJp_seed``), each with the stack ``K`` read off the
held value; a direction given as well must have the same ``K``. The transposes take the second: they hold the
flip of their ``c``, an element of ``Y``, as ``JtJp_seed``, where no weight given to the engine reaches it.

**The corewise point** ``(B, G)``: one basis on each edge. It binds the stores ``D = B`` and ``L = G``, and ``G``
itself, and its graph is derived from the manifold one: every row that reads ``U``, ``R``, ``V``, ``H`` or ``Vc``, or a
``_frame.*`` node, is dropped, with every row that reads a dropped name; the rest are renamed, in their names, reads
and needs, by one table (the base point's basis is the only one, so a name loses its basis; the direction is
``core_directions``), and need no ``centers``; then the twins are derived. A corewise point given ``centers``
raises. The rows of a name that need ``_corewise`` (the gradient in the base point's basis) are taken only
there. So each sweep runs once, and a name with a basis is unknown there (O-13). On a corewise point a direction is
passed as ``core_directions``; ``coordinates`` raises.

| On a manifold frame | On a corewise point |
| --- | --- |
| `nu_L` | `nu` |
| `eta_D` | `eta` |
| `nu_L_tilde` | `nu_tilde` |
| `eta_D_tilde` | `eta_tilde` |
| `nu_L_dot` | `nu_dot` |
| `eta_D_dot` | `eta_dot` |
| `nu_L_tilde_dot` | `nu_tilde_dot` |
| `eta_D_tilde_dot` | `eta_tilde_dot` |
| `_raw.nu_L_dot` | `_raw.nu_dot` |
| `_raw.eta_D_dot` | `_raw.eta_dot` |
| `_eta_D_tilde_top` | `_eta_tilde_top` |
| `_eta_D_tilde_dot_top` | `_eta_tilde_dot_top` |
| `coordinates` | `core_directions` |

**The apply kind.** Its output is one number per sample and slot: the left side ``mu`` at bond ``d - 1`` stepped
through the point's last core ``G[d-1] = Hc[d-1]`` and closed by the boundary vector of bond ``d``, ``b_right``
(``mu[d]``, through the frame's ``L[d-1]``, is not the point), and ``Jp`` the direction's left side at bond ``d``,
``mu_R_dot`` or the raw ``mu_dot``, closed likewise. The seed of the adjoint is one number per sample and slot too,
and it sits on that closing vector. So a right side or a trunk is the plain recurrence started from the seed times
``b_right`` (``nu_tilde`` is the jet product of the seed and ``nu``), and a left side or a leaf has no tilde:
``xi_tilde``, ``mu_tilde``, ``xi_tilde_dot`` and ``mu_tilde_dot`` are zero for apply, and are not names of its
graphs (asking for one raises, and the message says so). The tilde-dots are the dot recurrences with the tilde forms
in the plain ones' places, and the blocks have no seed at a leaf. The apply graphs are the plain and dot blocks of
rows shared with the probe kind (with ``r``, ``f``, ``r_block_sumsq``, ``w_tilde`` and ``Jp_norm_sq``, whose whole
steps take the kind) and the apply kind's own rows, its twins included:

| Apply's own row | Driver | Step | Reads | Needs | K | Start |
| --- | --- | --- | --- | --- | --- | --- |
| `z` | whole | `mu_close_step` | `mu`, `G`, `xi`, `b_right` | `centers` | no |  |
| `nu_tilde` | right | `nu_step` | `R`, `xi` |  | no | w_tilde · b_right |
| `eta_tilde` | site | `eta_step` | `mu`, `U`, `nu_tilde` |  | no |  |
| `_eta_tilde_top` | site | `eta_top_step` | `mu`, `U`, `nu_tilde`, `w` |  | no |  |
| `nu_L_tilde` | right | `nu_step` | `G`, `xi` | `centers` | no | w_tilde · b_right |
| `eta_D_tilde` | site | `eta_step` | `mu`, `G`, `nu_L_tilde` | `centers` | no |  |
| `_eta_D_tilde_top` | site | `eta_top_step` | `mu`, `G`, `nu_L_tilde`, `w` | `centers` | no |  |
| `V_tilde` | site | `V_top_step` | `_eta_D_tilde_top`, `w` | `_corewise` | no |  |
| `V_tilde` | site | `V_top_step` | `_eta_tilde_top`, `w` |  | no |  |
| `H_tilde` | site | `H_readout_step` | `mu`, `xi`, `nu_L_tilde` | `_corewise` | no |  |
| `H_tilde` | site | `H_readout_step` | `mu`, `xi`, `nu_tilde` |  | no |  |
| `g` | whole | `g_step` | `V_tilde`, `H_tilde` |  | no |  |
| `Jp` | whole | `close_step` | `mu_R_dot`, `b_right` | `coordinates` | yes | |
| `Jp` | whole | `close_step` | `mu_dot`, `b_right` | `core_directions` | yes |  |
| `nu_L_tilde_dot` | right | `nu_dot_step` | `G`, `nu_L_tilde`, `xi`, `xi_dot`, `G`, `G_dot` | `centers`, `core_directions` | yes | zeros |
| `eta_D_tilde_dot` | site | `eta_dot_step` | `mu_dot`, `G`, `mu`, `G_dot`, `G`, `nu_L_tilde_dot`, `nu_L_tilde` | `centers`, `core_directions` | yes |  |
| `_eta_D_tilde_dot_top` | site | `eta_dot_top_step` | `mu_dot`, `G`, `mu`, `G_dot`, `G`, `nu_L_tilde_dot`, `nu_L_tilde`, `w` | `centers`, `core_directions` | yes |  |
| `V_tilde_dot` | site | `V_top_step` | `_eta_D_tilde_dot_top`, `w` | `core_directions` | yes |  |
| `H_tilde_dot` | site | `H_tilde_step` | `mu_dot`, `mu`, `xi_dot`, `xi`, `nu_L_tilde_dot`, `nu_L_tilde` | `core_directions` | yes |  |
| `Kp` | whole | `g_step` | `V_tilde_dot`, `H_tilde_dot` | `core_directions` | yes |  |
| `JtJp_seed` | whole | `w_tilde_step` | `Jp`, `block_weight`, `full_weight` |  | yes |  |
| `_Jp.nu_tilde` | right | `nu_step` | `R`, `xi` |  | yes | JtJp_seed · b_right |
| `_Jp.eta_tilde_top` | site | `eta_top_step` | `mu`, `U`, `_Jp.nu_tilde`, `w` |  | yes |  |
| `_Jp.V_tilde` | site | `V_top_step` | `_Jp.eta_tilde_top`, `w` |  | yes |  |
| `_Jp.H_tilde` | site | `H_readout_step` | `mu`, `xi`, `_Jp.nu_tilde` |  | yes |  |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | `coordinates` | yes | |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | `held:Jp` | yes |  |
| `JtJp` | whole | `g_step` | `_Jp.V_tilde`, `_Jp.H_tilde` | `held:JtJp_seed` | yes |  |

The corewise point of the apply kind is derived from these rows in the same way as the probe kind's.

**The entries kind** is the apply kind at the unit vectors ``e_index``, with no jets (``order = ()`` only). Its sample
is the integer ``index``, numpy's multi-index: on the ragged layout ``d`` integer arrays of one shape ``W`` (a member
may be a Python integer or a list, read once, on entry), on the uniform layout one integer array ``(d,) + W``, packed
(:py:func:`~t3toolbox.backend.sampling.packing.pack_index`). It
is neither counted for the dtype nor cast. Its rows are derived from the apply kind's by one declared table of steps:

| A step of apply | Its step for entries | What it does |
| --- | --- | --- |
| `xi_step` | `xi_gather_step` | the leaf: the columns of ``D`` at ``index`` (a slice, not a product) |
| `xi_dot_step` | `xi_gather_step` | ``xi_U_dot`` and ``xi_dot``: the columns of ``V`` and ``D_dot`` |
| `V_top_step` | `V_scatter_step` | a block of a Tucker core's shape: a scatter-add into the columns ``index`` |

Every read of ``w`` is a read of ``index``, and the scatter also reads ``D`` for the mode size. ``w`` itself is the
entries kind's own row: the one-hot vectors ``e_index`` (``w_one_hot_step``, reading ``index`` and ``D``), made only
when wanted, in the result dtype; for probe and apply ``'w'`` is the sample as given. At ``order = ()`` the
short form of a trunk's tilde is the whole trunk, so the short nodes go and the blocks read the full ``eta_tilde``,
``eta_D_tilde`` and ``eta_D_tilde_dot`` (its path of the adjoint seeded by ``Jp`` has the full ``eta_tilde``). The
scatter-add is ``W x n`` in memory, not the one-hot product's ``W x N``, and adds duplicate indices up. Its zero
names, its corewise point and its shapes (``z``, ``r``, ``w_tilde``, ``Jp`` and ``JtJp_seed`` are ``W + [K] + C``,
``r_block_sumsq`` a number) are the apply kind's.

**The short form of** ``eta_tilde``. ``V_tilde`` reads only the slots of ``eta_tilde`` that meet the input at the
corner: the top ``a = min(F_in_i, F)`` slots on every jet axis (two for a line). The private node ``_eta_tilde_top``
holds those slots, ``eta_tilde[i][c - a + 1 : c + 1]`` (``c`` the corner), each made by readouts at a lowered corner,
and ``V_tilde`` always reads it. The full ``eta_tilde`` has its own row, run only when it is wanted, so what ``g`` is
never depends on whether ``eta_tilde`` is wanted. ``eta_D_tilde`` (read by the corewise gradient) and
``eta_D_tilde_dot`` (read by ``V_tilde_dot``) have short nodes in the same way.

**The shapes** (ragged layout): a variable at index ``i`` is
``P + W + C + (size,)``, with ``P`` its jet axes (of the declared sizes below), ``W`` the sample stack and ``C`` the
stack of base points; a block (no jet sizes) is ``C`` and the shape of the core it stands for, summed over the
samples (with ``sum_over_samples=False``, ``W`` first: ``W + [K] + C`` and the core's shape).
``F = tuple(n + 1 for n in order)`` and ``F_in_i`` are the jet sizes of ``w[i]``. The tilde variables are dual jets,
stored with every jet axis flipped. For the apply kind ``z``, ``r``, ``w_tilde``, ``Jp`` and ``JtJp_seed`` are one
array each, ``F + W + [K] + C``, with no index and no mode edge, and ``r_block_sumsq`` has the block shape ``F``. The
last column is the variable's type, explained below the table.

| Variable | Index | Jet sizes | Size | Type |
| --- | --- | --- | --- | --- |
| `xi` | site | min(F_in_i, F) | nD_i | P |
| `mu` | bond | F | rL_i | P |
| `nu` | bond | F | rR_i | P |
| `nu_L` | bond | F | rG_i | P |
| `eta` | site | F | nU_i | P |
| `eta_D` | site | F | nD_i | P |
| `z` | mode | F | N_i | Y* |
| `r` | mode | F | N_i | Y* |
| `w_tilde` | mode | F | N_i | Y flipped |
| `xi_tilde` | site | F | nD_i | P* flipped |
| `mu_tilde` | bond | F | rL_i | P* flipped |
| `nu_tilde` | bond | F | rR_i | P* flipped |
| `eta_tilde` | site | F | nU_i | P* flipped |
| `_eta_tilde_top` | site | min(F_in_i, F) | nU_i | P* flipped |
| `V_tilde` | site | none | (nU_i, N_i) | X* |
| `H_tilde` | site | none | (rL_i, nD_i, rR_(i+1)) | X* |
| `xi_U_dot` | site | min(F_in_i, F) | nU_i | P |
| `mu_R_dot` | bond | F | rR_i | P |
| `nu_L_dot` | bond | F | rG_i | P |
| `_frame.nu_L_dot` | bond | F | rL_i | P |
| `eta_D_dot` | site | F | nD_i | P |
| `Jp` | mode | F | N_i | Y* |
| `JtJp_seed` | mode | F | N_i | Y flipped |
| `xi_dot` | site | min(F_in_i, F) | nD_i | P |
| `mu_dot` | bond | F | rG_i | P |
| `nu_L_tilde` | bond | F | rG_i | P* flipped |
| `eta_D_tilde` | site | F | nD_i | P* flipped |
| `_eta_D_tilde_top` | site | min(F_in_i, F) | nD_i | P* flipped |
| `xi_tilde_dot` | site | F | nD_i | P* flipped |
| `mu_tilde_dot` | bond | F | rG_i | P* flipped |
| `nu_L_tilde_dot` | bond | F | rG_i | P* flipped |
| `eta_D_tilde_dot` | site | F | nD_i | P* flipped |
| `_eta_D_tilde_dot_top` | site | min(F_in_i, F) | nD_i | P* flipped |
| `V_tilde_dot` | site | none | (nD_i, N_i) | X* |
| `H_tilde_dot` | site | none | (rG_i, nD_i, rG_(i+1)) | X* |
| `nu_dot` | bond | F | rL_i | P |
| `eta_dot` | site | F | nD_i | P |
| `nu_tilde_dot` | bond | F | rL_i | P* flipped |
| `eta_tilde_dot` | site | F | nD_i | P* flipped |
| `_eta_tilde_dot_top` | site | min(F_in_i, F) | nD_i | P* flipped |

A variable made by a row with ``K = yes`` has ``K`` after ``W`` (``P + W + K + C + (size,)``; a block ``K + C`` and the
core's shape); a private node's shape is its base's. ``f`` (``ℝ``) has the shape ``C``; ``r_block_sumsq`` (``ℝ`` per
block), ``<r, M r>`` per block (weighted as ``f`` is), the block shape ``(d,) + F`` (``F`` for apply);
``Jp_norm_sq`` (``ℝ``) the shape ``K + C``; ``g`` is the pair ``(V_tilde, H_tilde)``, ``JtJp`` the pair of their
twins and ``Kp`` the pair ``(V_tilde_dot, H_tilde_dot)``, each in ``X*``. On a corewise point the sizes of ``R`` and
``U`` are those of ``L`` and ``D``. A bond index runs over ``0 .. d`` (``d + 1`` arrays), a site or a mode index over
``0 .. d-1``.

**The types** (the last column; the letters are the glossary's Symbols). ``P``: a jet on an edge of the network, slot
``k`` the coefficient of ``s^k`` (the plain variables and the dots, linear in the direction). ``Y*``: the measurements,
probe ``P⊗V_i*`` per mode, apply ``P``, entries ``ℝ``. ``Y flipped``: ``w_tilde`` and ``JtJp_seed``, each an element of
``Y`` (probe ``P*⊗V_i``, apply ``P*``, entries ``ℝ``) with every jet axis flipped, slot ``k`` holding the coefficient
``n - k`` of the dual jet. ``P* flipped``: every other tilde variable, a dual jet on an edge, flipped likewise. ``X*``:
a block of the parameters' dual, before any projection. So under ``s_j -> ell_j s_j`` a ``P``
slot ``k`` scales as ``ell^k``, a flipped slot ``k`` as ``ell^-(n-k)``, and a block not at all.

This column is the order factor of a type. The other factor, the legs (which edge a variable sits on, in which basis,
and which way it travels relative to the arrow), is declared in ``_CORE_LEGS`` and ``_leg`` and stated in
``docs/sampling_variables.md``, "Types".

**The boundary: a chain is a segment in an environment.** What the rest of a network contributes at the two end
bonds is the environment's data, ``left_boundary`` and ``right_boundary`` at the entry. Its plain member, the one the
engine takes, is a vector on each end bond: ``b_left`` on bond 0 of ``L`` (``rL[0]``) and ``b_right`` on bond ``d`` of
``R`` (``rR[d]``), arguments of the graph. A start declares only which argument and which node it is made of; the
engine derives every start from the environment's data, and a caller sets none:

| Chain | Closed with ones (the default) | A given vector | The leg open (``None``) |
| --- | --- | --- | --- |
| `mu` | ``mu[0]`` = ones | ``mu[0] = b_left`` (one for all, per base point, or per sample) | the identity on the leg |
| `nu`, `nu_L` | ``nu[d]`` = ones | ``nu[d] = b_right`` | the identity on the leg |
| apply's `nu_tilde`, `nu_L_tilde`, `_Jp.nu_tilde` | the seed times ones | the seed times ``b_right`` | the seed, which carries the legs |
| every dot, tilde-dot and probe tilde sweep | zero | zero | zero |
| apply's ``z`` and ``Jp`` (closings) | the sum over bond ``d`` | contracted with ``b_right`` | the leg kept |

So ``'ones'`` is the chain closed with ones, as a whole tensor is read; a vector per sample is a segment's incoming
message from its neighbour. **The far entry of each chain is the outgoing message**: ``mu[d]`` (and ``nu[0]``) is what
this chain contributes to the environment of a neighbour joined at bond ``d`` (at bond 0), one per sample, computed with
the given boundary data. No step is skipped for being unread on a whole call: the last step of each sweep, and the
terms through a frame's two end cores, are computed alike.

An open leg is the identity laid along the sample stack: its axis runs innermost in ``W``, and on the way out it moves
to its place, after the stacks, the left leg before a variable's own axes and the right one after (for probe, mode
``i``: ``P + W + [K] + C + (r0, N_i, rd)``; for apply ``P + W + [K] + C + (r0, rd)``; each only where open). A value
(``z``, ``r``, ``w_tilde``, ``Jp``, ``JtJp_seed``) carries both legs. Otherwise a plain or dot variable carries the
legs its network reaches (``mu`` the left, ``nu`` the right, ``eta`` both, ``xi`` neither), and a tilde variable the
others: its seed carries both, and an end its network reaches contracts one. A block, ``f`` and the sums contract them.
The cost is the factor ``r0 rd`` (of the open legs) on every sweep; the inputs have an axis of 1 there, so the
leaves are computed once and broadcast. The data ``y``, the full weight and a held
value have the legs in the same places; with a leg open the engine holds only values and the sums.

**Held variables depend on the boundary data they were computed with** (a ``mu`` held from a call closed with ones
is not the ``mu`` of a call with a vector). The engine checks a held variable's shape, which an open leg changes, and
cannot check its values.

**What a call does, in order**: it checks what it needs to run, and nothing more; reads the
layout and the call type from the structure of the frame; takes the closure of what is wanted over the graph, the
held variables its leaves; chooses numpy or jax over every array input and the result dtype, the lowest floating
precision among the arrays the closure reads and the held variables read or wanted, and casts those once; runs the
rows; returns a tuple aligned with ``want``. Every scan and map body is module-level, memoized on ``(step_name, lens,
order, form)`` and, for a block row, its ``keep_W``: a body closes over the record, the box and the form, nothing per
site.

**The stacks.** ``W`` is read once off the sample (``w[0]`` after its jet axes, or the axes of a packed sample between
its jet axes and its edge; for entries off ``index[0]``, or the axes of a packed index after its first), ``C`` by
:py:func:`frame_stack_shape` and ``K`` off ``V[0]`` or ``D_dot[0]`` (off the supercore ``V`` or ``D_dot`` on the
uniform layout); the steps see only their
lengths (``GroupLengths``), and every variable is laid out ``P + W + [K] + C`` and its edge, a block ``[W] + [K] + C``
and its core. Every other operand that carries a stack must have exactly it (``_check_stacks`` for ``W`` and ``C``,
``_read_K`` for ``K``: tuple equality, not broadcast compatibility), since a size-1 axis would broadcast silently. With
``sum_over_samples=False`` the block rows (read off the shape table) keep ``W``: ``g``, ``JtJp`` and ``Kp`` are then
``W + [K] + C``; ``f``, ``r_block_sumsq`` and ``Jp_norm_sq`` are sums, and stay summed over ``W``.

**The ragged layout takes sequences only.** On a ragged frame every per-mode argument is a tuple or a list of ``d``
arrays: the sample (the input jets, or the index), a probe ``y`` and full weight, and a held per-mode variable. One
array there is refused with a ``TypeError`` naming the fix: for vectors
:py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`, since a packed array has lost the mode sizes (the frontend's
``PackedVectors`` is told its ``.unpack()``); for an index
``tuple(index)``, since one array is not numpy's multi-index and its first axis is not read as the mode by guess. An
index's count is checked first (a ``ValueError``, the empty index included), then its members by the one reader of
an index (``packing._require_index_members``, which returns them as arrays: nothing converts a member before it or
again after it): each of an integer dtype that is not bool, all of one shape ``W`` exactly (members of two shapes
would broadcast silently in the gathers), a ``ValueError`` otherwise. The members stay a tuple through the run: the
site rows read ``index[i]``, and nothing stacks them.

**The uniform layout takes the packed form only.** A uniform frame is ``(D, U, L, R, shape, masks)``, today's
uniform frame ``.data``, and a uniform point ``(B, G, shape, masks)``, ``UniformTuckerTensorTrain.data`` (the layout
first, by ``is_ndarray``, then the count). The supercores have the site index ``d`` leading; the masks and ``shape``
are host values, static: a traced mask raises (under ``jit``, pass the frame inside its object, where the masks and
``shape`` are ``aux_data``, or close over them). Every per-mode argument is one array, its mode axis first: the input
jets ``(d,)+F_in+W+(N,)``, the entries index ``(d,)+W`` (an integer dtype, not bool), a probe ``y`` and full weight
``(d,)+F+W+C+(N,)``, a held variable of the type of ``z`` likewise; every direction and center is one supercore.
Anything else is refused on entry with a ``TypeError`` naming the packer and the frame's padded width
(:py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` ``(ww, N=...)``,
:py:func:`~t3toolbox.backend.sampling.packing.pack_index`): the engine never converts a form. The packer brings the modes' jet
axes to their largest size by zero coefficients, which are data; only the mode edge is padding. The sizes are read
off the supercores' own shapes and the packed sample's, not slice by slice. **A packed array carries no mode sizes,
and the engine holds none for it:** the frame's ``shape`` says where each mode's real slots end, and a per-mode
argument packed for other mode sizes at the same ``N`` is accepted with no error and read against them (slots beyond
``N_i`` dropped, missing ones read as zero). Keeping the widths right is the caller's precondition: check the ragged
form with the checkers of :py:mod:`~t3toolbox.backend.sampling.packing` before packing, or use the frontend's
``PackedVectors``, which carries its mode sizes and is checked against the tensor's.

**Masking on the uniform layout.** The engine masks every input on entry: the stores with their own masks; ``V``, ``H``
and ``Vc`` with the frame's coordinate masks; ``G`` and ``G_dot`` with ``G``'s, ``D_dot`` with ``D``'s, never those of a
uniform point the caller holds (a superset at TT slack); every Tucker-shaped input, the sample and probe's ``y`` and
full weight with the shape mask on the mode axis ``N`` (the sample's jet axes untouched: their slots are coefficients);
a held variable with its table's masks. The block weight and apply's and entries' data have no edge and nothing to mask.
A boundary vector is placed in the real slots of its end mask, in order (the mask may have gaps), at the padded width
of the bond it meets; the start values are zero on the padding. The entries kind's numpy index outside
``[-N_i, N_i)`` raises an ``IndexError`` as on ragged, and a negative one counts from ``N_i``; a jax index is not
checked (out of range it reads a zero column). The steps see no mask: the site rows go through ``xmap`` and the sweeps
through ``xscan`` over the leading ``d``, the terms with ``over_orders='scan'``; a whole step acts on one packed array
at once (a map over the modes is one array operation, the mode axis leading). On exit every output is masked by its
table (``_mask_variable``), the ``'w'`` of probe and apply included. A uniform call returns the uniform layout: a
variable is one array, its index leading (``(d,)`` or ``(d + 1,)``). **What a uniform frame must satisfy for the base
point's rows:** the right basis's real slots at bond ``d`` lie within the left basis's padded width, since ``G`` and
``G_dot`` are read in that width (a ``ValueError`` otherwise, when a row reads ``G``). The frames the library packs
satisfy it (:py:func:`~t3toolbox.backend.algebra.ufv_conversions.t3frame_to_ut3frame`'s default ``rL`` covers ``rR`` at
bond ``d``); a frame packed by hand at a narrower ``rL`` does not.

The three kinds are built here, on both layouts, on a manifold frame and on a corewise point.
"""
import dataclasses as dc
import functools
import numbers
import typing as typ
from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.sampling_steps as sampling_steps
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import xappend, xprepend
from t3toolbox.backend.base.type_patterns import Spec
from t3toolbox.backend.sampling.jets import _lowest_precision_dtype, _read_block_weight

if jax_available:
    import jax

__all__ = [
    'sampling_variables',
    'HeldVariables',
    'frame_form',
    'frame_shape',
    'frame_stack_shape',
    'frame_padded_width',
    'computed_names',
]


#####################################################
########    The declared graph    ###################
#####################################################

class Rule(typ.NamedTuple):
    '''One row of the declared graph.'''
    name:       str                         # the variable the row makes
    step:       typ.Tuple[str, str]         # (driver, step_name): 'site' | 'left' | 'right' | 'whole'
    reads:      typ.Tuple[str, ...]         # the step's arrays, in order: variables, stores, arguments
    needs:      typ.FrozenSet[str]          # the facts of the call the row requires
    carries_K:  bool                        # True: the call's K; False: K = 0
    start:      typ.Union[None, str, typ.Tuple[str, ...]] = None
                                            # a sweep's start value: 'zeros', or the names whose product it is (the
                                            #   argument b_left or b_right, after a node); None for the other drivers


_NONE = frozenset()
_VAR = frozenset({'coordinates'})
_COR = frozenset({'core_directions'})
_COREWISE = frozenset({'_corewise'})
_CEN = frozenset({'centers'})               # a row that reads the point: G, or the Tucker centers Vc
_COR_CEN = _COR | _CEN
_ZEROS = 'zeros'                            # the start of a sweep that is zero at its end
_BOUNDARY = {'left': 'b_left', 'right': 'b_right'}  # the argument a sweep's end reads: the environment's plain vector
_HELD_JP = 'held:Jp'                        # the fact of a held Jp, in present for a held Jp only (P12)
_HELD_SEED = 'held:JtJp_seed'               # the fact of a held JtJp_seed, in present for a held JtJp_seed only
_WHOSE_C = {'JtJp_seed': ' (the flipped c of a transpose)', 'w_tilde': ' (the flipped c of a Hessian)'}
                                            # the held slots a wrapper fills with its caller's c, for the refusals

# The rows split into blocks: the plain and dot grades depend only on the frame and the inputs, so every kind shares
# them; the outputs, the seed's adjoint, the direction's output and the curvature are each kind's own. The residual's
# whole rows are shared too: their steps take the kind as a static.
_PLAIN_ROWS = (
    Rule('xi',             ('site', 'xi_step'),             ('D', 'w'),                    _NONE,             False),
    Rule('mu',             ('left', 'mu_step'),             ('L', 'xi'),                   _NONE,             False,
         ('b_left',)),
    Rule('nu',             ('right', 'nu_step'),            ('R', 'xi'),                   _NONE,             False,
         ('b_right',)),
    Rule('nu_L',           ('right', 'nu_step'),            ('G', 'xi'),                   _CEN,              False,
         ('b_right',)),
    Rule('eta',            ('site', 'eta_step'),            ('mu', 'U', 'nu'),             _NONE,             False),
    Rule('eta_D',          ('site', 'eta_step'),            ('mu', 'G', 'nu_L'),           _CEN,              False),
)

_RESIDUAL_ROWS = (
    Rule('r',              ('whole', 'r_step'),             ('z', 'y'),                    frozenset({'y'}),  False),
    Rule('f',              ('whole', 'f_step'),             ('r', 'block_weight', 'full_weight'),
                                                                                           _NONE,             False),
    Rule('r_block_sumsq',  ('whole', 'r_block_sumsq_step'), ('r', 'block_weight', 'full_weight'),
                                                                                           _NONE,             False),
    Rule('w_tilde',        ('whole', 'w_tilde_step'),       ('r', 'block_weight', 'full_weight'),
                                                                                           _NONE,             False),
)

_DOT_ROWS = (
    # the dot grade, the frame's form: the direction (V, H) at one site, summed over the sites
    Rule('xi_U_dot',       ('site', 'xi_dot_step'),         ('V', 'w'),                    _VAR,              True),
    Rule('mu_R_dot',       ('left', 'mu_dot_step'),         ('R', 'mu', 'xi', 'xi_U_dot', 'U', 'H'),
                                                                                           _VAR,              True, 'zeros'),
    Rule('_frame.nu_L_dot', ('right', 'nu_dot_step'),       ('L', 'nu', 'xi', 'xi_U_dot', 'U', 'H'),
                                                                                           _VAR,              True, 'zeros'),
    Rule('_frame.eta_D_dot', ('site', 'eta_dot_step'),      ('mu_R_dot', 'R', 'mu', 'H', 'L', '_frame.nu_L_dot', 'nu'),
                                                                                           _VAR,              True),
    # the dot grade, the raw form: the direction (D_dot, G_dot) at the base point, every other core a G core
    Rule('xi_dot',         ('site', 'xi_dot_step'),         ('D_dot', 'w'),                _COR,              True),
    Rule('mu_dot',         ('left', 'mu_dot_step'),         ('G', 'mu', 'xi', 'xi_dot', 'G', 'G_dot'),
                                                                                           _COR_CEN,          True, 'zeros'),
    Rule('_raw.nu_L_dot',  ('right', 'nu_dot_step'),        ('G', 'nu_L', 'xi', 'xi_dot', 'G', 'G_dot'),
                                                                                           _COR_CEN,          True, 'zeros'),
    Rule('_raw.eta_D_dot', ('site', 'eta_dot_step'),        ('mu_dot', 'G', 'mu', 'G_dot', 'G', '_raw.nu_L_dot', 'nu_L'),
                                                                                           _COR_CEN,          True),
    # the two names with both forms (O-12): the raw form when core_directions is given, else the frame's
    Rule('nu_L_dot',       ('whole', 'identity_step'),      ('_raw.nu_L_dot',),            _COR,              True),
    Rule('nu_L_dot',       ('whole', 'identity_step'),      ('_frame.nu_L_dot',),          _VAR,              True),
    Rule('eta_D_dot',      ('whole', 'identity_step'),      ('_raw.eta_D_dot',),           _COR,              True),
    Rule('eta_D_dot',      ('whole', 'identity_step'),      ('_frame.eta_D_dot',),         _VAR,              True),
)

_DOT_SUM_ROWS = (
    Rule('Jp_norm_sq',     ('whole', 'Jp_norm_sq_step'),    ('Jp', 'block_weight', 'full_weight'),
                                                                                           _NONE,             True),
)

_PROBE_Z_ROWS = (
    Rule('z',              ('site', 'z_step'),              ('eta', 'Vc'),                 _CEN,              False),
    Rule('z',              ('site', 'z_step'),              ('eta_D', 'D'),                _COREWISE,         False),
)

_PROBE_ADJOINT_ROWS = (
    # the tilde grade: the residual's adjoint
    Rule('xi_tilde',       ('site', 'xi_tilde_step'),       ('D', 'w_tilde'),              _NONE,             False),
    Rule('mu_tilde',       ('left', 'mu_tilde_step'),       ('L', 'mu', 'xi', 'xi_tilde'), _NONE,             False, 'zeros'),
    Rule('nu_tilde',       ('right', 'nu_tilde_step'),      ('R', 'nu', 'xi', 'xi_tilde'), _NONE,             False, 'zeros'),
    Rule('eta_tilde',      ('site', 'eta_tilde_step'),      ('mu_tilde', 'mu', 'U', 'nu_tilde', 'nu'),
                                                                                           _NONE,             False),
    Rule('_eta_tilde_top', ('site', 'eta_tilde_top_step'),  ('mu_tilde', 'mu', 'U', 'nu_tilde', 'nu', 'w'),
                                                                                           _NONE,             False),
    Rule('nu_L_tilde',     ('right', 'nu_tilde_step'),      ('G', 'nu_L', 'xi', 'xi_tilde'),
                                                                                           _CEN,              False, 'zeros'),
    Rule('eta_D_tilde',    ('site', 'eta_tilde_step'),      ('mu_tilde', 'mu', 'G', 'nu_L_tilde', 'nu_L'),
                                                                                           _CEN,              False),
    Rule('_eta_D_tilde_top', ('site', 'eta_tilde_top_step'), ('mu_tilde', 'mu', 'G', 'nu_L_tilde', 'nu_L', 'w'),
                                                                                           _CEN,              False),
    # the blocks: on a corewise point in the base point's basis (the routes renamed into its g), else the frame's
    Rule('V_tilde',        ('site', 'V_tilde_step'),        ('_eta_D_tilde_top', 'eta_D', 'w', 'w_tilde'),
                                                                                           _COREWISE,         False),
    Rule('V_tilde',        ('site', 'V_tilde_step'),        ('_eta_tilde_top', 'eta', 'w', 'w_tilde'),
                                                                                           _NONE,             False),
    Rule('H_tilde',        ('site', 'H_tilde_step'),        ('mu_tilde', 'mu', 'xi_tilde', 'xi', 'nu_L_tilde', 'nu_L'),
                                                                                           _COREWISE,         False),
    Rule('H_tilde',        ('site', 'H_tilde_step'),        ('mu_tilde', 'mu', 'xi_tilde', 'xi', 'nu_tilde', 'nu'),
                                                                                           _NONE,             False),
    Rule('g',              ('whole', 'g_step'),             ('V_tilde', 'H_tilde'),        _NONE,             False),
)

_PROBE_JP_ROWS = (
    # the direction's output: through the frame's form when coordinates is given, else the raw form at the base point
    Rule('Jp',             ('site', 'Jp_step'),             ('_frame.eta_D_dot', 'D', 'eta', 'V'),
                                                                                           _VAR,              True),
    Rule('Jp',             ('site', 'Jp_step'),             ('_raw.eta_D_dot', 'D', 'eta_D', 'D_dot'),
                                                                                           _COR,              True),
)

_PROBE_CURVATURE_ROWS = (
    # the tilde-dot grade: the direction (raw form) and the residual's seed, both, at the base point
    Rule('xi_tilde_dot',   ('site', 'xi_tilde_dot_step'),   ('D_dot', 'w_tilde'),          _COR,              True),
    Rule('mu_tilde_dot',   ('left', 'mu_tilde_dot_step'),   ('G', 'mu_dot', 'mu_tilde', 'mu', 'xi_tilde_dot', 'xi_dot',
                                                             'xi_tilde', 'xi', 'G_dot'),   _COR_CEN,          True, 'zeros'),
    Rule('nu_L_tilde_dot', ('right', 'nu_tilde_dot_step'),  ('G', '_raw.nu_L_dot', 'nu_L_tilde', 'nu_L', 'xi_tilde_dot',
                                                             'xi_dot', 'xi_tilde', 'xi', 'G_dot'),
                                                                                           _COR_CEN,          True, 'zeros'),
    Rule('eta_D_tilde_dot', ('site', 'eta_tilde_dot_step'), ('mu_tilde_dot', 'mu_dot', 'mu_tilde', 'mu', 'G',
                                                             'nu_L_tilde_dot', '_raw.nu_L_dot', 'nu_L_tilde', 'nu_L',
                                                             'G_dot'),                     _COR_CEN,          True),
    Rule('_eta_D_tilde_dot_top', ('site', 'eta_tilde_dot_top_step'),
                                                            ('mu_tilde_dot', 'mu_dot', 'mu_tilde', 'mu', 'G',
                                                             'nu_L_tilde_dot', '_raw.nu_L_dot', 'nu_L_tilde', 'nu_L',
                                                             'G_dot', 'w'),                _COR_CEN,          True),
    Rule('V_tilde_dot',    ('site', 'V_tilde_dot_step'),    ('_eta_D_tilde_dot_top', '_raw.eta_D_dot', 'w', 'w_tilde'),
                                                                                           _COR,              True),
    Rule('H_tilde_dot',    ('site', 'H_tilde_dot_step'),    ('mu_tilde_dot', 'mu_dot', 'mu_tilde', 'mu', 'xi_tilde_dot',
                                                             'xi_dot', 'xi_tilde', 'xi', 'nu_L_tilde_dot',
                                                             '_raw.nu_L_dot', 'nu_L_tilde', 'nu_L'),
                                                                                           _COR,              True),
    Rule('Kp',             ('whole', 'g_step'),             ('V_tilde_dot', 'H_tilde_dot'), _COR,             True),
)

_PROBE_ROWS = (_PLAIN_ROWS + _PROBE_Z_ROWS + _RESIDUAL_ROWS + _PROBE_ADJOINT_ROWS + _DOT_ROWS + _PROBE_JP_ROWS
               + _DOT_SUM_ROWS + _PROBE_CURVATURE_ROWS)

# The apply kind: its output is the left side at bond d closed by the boundary vector of the end bond, and the seed
# of its adjoint sits on that vector. So a right side or a trunk is the plain recurrence started from the seed times
# the vector (a start that is a node times an argument), and a left side or a leaf has no tilde (xi_tilde, mu_tilde
# and their tilde-dots are zero, and are not names of the kind: _ZERO_NAMES). The tilde-dots are the dot recurrences
# with the tilde forms in the plain ones' places; the blocks have no seed at a leaf.
_APPLY_Z_ROWS = (
    Rule('z',              ('whole', 'mu_close_step'),      ('mu', 'G', 'xi', 'b_right'),  _CEN,              False),
)

_APPLY_ADJOINT_ROWS = (
    Rule('nu_tilde',       ('right', 'nu_step'),            ('R', 'xi'),                   _NONE,             False,
         ('w_tilde', 'b_right')),
    Rule('eta_tilde',      ('site', 'eta_step'),            ('mu', 'U', 'nu_tilde'),       _NONE,             False),
    Rule('_eta_tilde_top', ('site', 'eta_top_step'),        ('mu', 'U', 'nu_tilde', 'w'),  _NONE,             False),
    Rule('nu_L_tilde',     ('right', 'nu_step'),            ('G', 'xi'),                   _CEN,              False,
         ('w_tilde', 'b_right')),
    Rule('eta_D_tilde',    ('site', 'eta_step'),            ('mu', 'G', 'nu_L_tilde'),     _CEN,              False),
    Rule('_eta_D_tilde_top', ('site', 'eta_top_step'),      ('mu', 'G', 'nu_L_tilde', 'w'), _CEN,             False),
    Rule('V_tilde',        ('site', 'V_top_step'),          ('_eta_D_tilde_top', 'w'),     _COREWISE,         False),
    Rule('V_tilde',        ('site', 'V_top_step'),          ('_eta_tilde_top', 'w'),       _NONE,             False),
    Rule('H_tilde',        ('site', 'H_readout_step'),      ('mu', 'xi', 'nu_L_tilde'),    _COREWISE,         False),
    Rule('H_tilde',        ('site', 'H_readout_step'),      ('mu', 'xi', 'nu_tilde'),      _NONE,             False),
    Rule('g',              ('whole', 'g_step'),             ('V_tilde', 'H_tilde'),        _NONE,             False),
)

_APPLY_JP_ROWS = (
    # the direction's output: mu_R_dot (or the raw mu_dot) at bond d, closed by the boundary vector of its end bond
    Rule('Jp',             ('whole', 'close_step'),         ('mu_R_dot', 'b_right'),       _VAR,              True),
    Rule('Jp',             ('whole', 'close_step'),         ('mu_dot', 'b_right'),         _COR,              True),
)

_APPLY_CURVATURE_ROWS = (
    Rule('nu_L_tilde_dot', ('right', 'nu_dot_step'),        ('G', 'nu_L_tilde', 'xi', 'xi_dot', 'G', 'G_dot'),
                                                                                           _COR_CEN,          True, 'zeros'),
    Rule('eta_D_tilde_dot', ('site', 'eta_dot_step'),       ('mu_dot', 'G', 'mu', 'G_dot', 'G', 'nu_L_tilde_dot',
                                                             'nu_L_tilde'),                _COR_CEN,          True),
    Rule('_eta_D_tilde_dot_top', ('site', 'eta_dot_top_step'),
                                                            ('mu_dot', 'G', 'mu', 'G_dot', 'G', 'nu_L_tilde_dot',
                                                             'nu_L_tilde', 'w'),           _COR_CEN,          True),
    Rule('V_tilde_dot',    ('site', 'V_top_step'),          ('_eta_D_tilde_dot_top', 'w'), _COR,              True),
    Rule('H_tilde_dot',    ('site', 'H_tilde_step'),        ('mu_dot', 'mu', 'xi_dot', 'xi', 'nu_L_tilde_dot',
                                                             'nu_L_tilde'),                _COR,              True),
    Rule('Kp',             ('whole', 'g_step'),             ('V_tilde_dot', 'H_tilde_dot'), _COR,             True),
)

_APPLY_ROWS = (_PLAIN_ROWS + _APPLY_Z_ROWS + _RESIDUAL_ROWS + _APPLY_ADJOINT_ROWS + _DOT_ROWS + _APPLY_JP_ROWS
               + _DOT_SUM_ROWS + _APPLY_CURVATURE_ROWS)

# The entries kind: the apply kind at the unit vectors e_index, with no jets. Its rows are derived from apply's by one
# declared table of steps: the leaves are gathers (a slice of the core at index, not a product) and the blocks of a
# Tucker core's shape scatter-adds (into the columns index; the step reads D for the mode size); the input w is read
# as index; and at order () the short form of a trunk's tilde is the whole trunk, so the short nodes go and their
# readers read the full node.
_ENTRIES_STEPS = {'xi_step': 'xi_gather_step', 'xi_dot_step': 'xi_gather_step', 'V_top_step': 'V_scatter_step'}
_ENTRIES_SIZED = frozenset({'V_scatter_step'})          # a step that also reads D, for the mode size N
_ENTRIES_FULL = {'_eta_tilde_top': 'eta_tilde', '_eta_D_tilde_top': 'eta_D_tilde',
                 '_eta_D_tilde_dot_top': 'eta_D_tilde_dot'}


def _entries(rows: typ.Tuple[Rule, ...]) -> typ.Tuple[Rule, ...]:
    '''The entries kind's rows, derived from the apply kind's by the table of steps. Its invariants raise a
    ``RuntimeError``: every row that reads the input has its step in the table, and no derived row reads ``w`` or a
    short node.'''
    out = []
    for rule in rows:
        if rule.name in _ENTRIES_FULL:                  # a short node: at order () it is the full trunk
            continue
        reads = tuple(_ENTRIES_FULL.get(read, read) for read in rule.reads)
        step = rule.step
        if 'w' in reads:
            if step[1] not in _ENTRIES_STEPS:
                raise RuntimeError('the entries kind has no step for %r, which reads the input' % (step[1],))
            step = (step[0], _ENTRIES_STEPS[step[1]])
            reads = tuple('index' if read == 'w' else read for read in reads)
            reads += ('D',) if step[1] in _ENTRIES_SIZED else ()
        out.append(rule._replace(step=step, reads=reads))
    for rule in out:
        if set(_deps(rule)) & ({'w'} | set(_ENTRIES_FULL)):
            raise RuntimeError('the entries row %r reads the input jets or a short node' % (rule.name,))
    return tuple(out)


# The names a kind does not have, though the definitions give them, and why (the message of an unknown name says so):
# for apply and entries the seed is on the vector that closes bond d, which a left side or a leaf never reaches, so
# their tilde variables are zero.
_ZERO_NAMES = {
    'apply': frozenset({'xi_tilde', 'mu_tilde', 'xi_tilde_dot', 'mu_tilde_dot'}),
    'entries': frozenset({'xi_tilde', 'mu_tilde', 'xi_tilde_dot', 'mu_tilde_dot'}),
}
_ZERO_REASON = {
    'apply': 'the seed sits on the vector that closes bond d, which a left side or a leaf never reaches',
    'entries': 'the seed sits on the vector that closes bond d, which a left side or a leaf never reaches',
}


def _made(graph: typ.Tuple[Rule, ...]) -> typ.Tuple[str, ...]:
    '''The variables a graph makes, each once, in the order of their first row; private nodes included.'''
    return tuple(dict.fromkeys(rule.name for rule in graph))


def _public(graph: typ.Tuple[Rule, ...]) -> typ.Tuple[str, ...]:
    '''The public variables a graph makes: those that can be wanted and held.'''
    return tuple(name for name in _made(graph) if not name.startswith('_'))


def _deps(rule: Rule) -> typ.Tuple[str, ...]:
    '''What a row depends on: its reads, and the names its start is the product of (a start is not read per site,
    so it is not among the reads). Every walk of the graph reads them: the closure, the dtype count, the twins and the
    corewise derivation.'''
    return rule.reads + (rule.start if isinstance(rule.start, tuple) else ())


# The adjoint seeded by Jp (row 3.3; JtJp): a private twin of every row on the path from the seed to the blocks,
# named twin(name), with the same step and the call's K, its start renamed when it names a node on the path; JtJp is
# the twin of g. No twin of the full eta_tilde (nothing reads it, and a private name cannot be wanted). One table of
# the paths, keyed like _GRAPHS, each in its graph's own names (on a corewise point, the names after the rename).
_JP_PATHS = {
    ('probe', '_manifold'): ('w_tilde', 'xi_tilde', 'mu_tilde', 'nu_tilde', '_eta_tilde_top', 'V_tilde', 'H_tilde'),
    ('probe', '_corewise'): ('w_tilde', 'xi_tilde', 'mu_tilde', 'nu_tilde', '_eta_tilde_top', 'V_tilde', 'H_tilde'),
    ('apply', '_manifold'): ('w_tilde', 'nu_tilde', '_eta_tilde_top', 'V_tilde', 'H_tilde'),
    ('apply', '_corewise'): ('w_tilde', 'nu_tilde', '_eta_tilde_top', 'V_tilde', 'H_tilde'),
    ('entries', '_manifold'): ('w_tilde', 'nu_tilde', 'eta_tilde', 'V_tilde', 'H_tilde'),
    ('entries', '_corewise'): ('w_tilde', 'nu_tilde', 'eta_tilde', 'V_tilde', 'H_tilde'),
}


def _twin(name: str) -> str:
    '''The name of the twin, in the adjoint seeded by ``Jp``, of a row on the residual's path: private, but for the
    twin of ``w_tilde``, the public ``JtJp_seed``.'''
    return 'JtJp_seed' if name == 'w_tilde' else '_Jp.' + name.lstrip('_')


def _jp_twins(
        graph:      typ.Tuple[Rule, ...],
        path:       typ.Tuple[str, ...],    # the residual's rows on the path to the blocks, in this graph's names
        direction:  str,                    # the argument the direction comes in: 'coordinates' | 'core_directions'
        call:       str,                    # the call type of this graph: '_manifold' | '_corewise'
) -> typ.Tuple[Rule, ...]:
    '''The rows of the adjoint seeded by ``Jp``, derived from the residual's: each read on the path renamed by
    ``_twin`` (and a start node on it), the seed reading ``Jp`` for ``r``, the call's ``K``; and ``JtJp``, the twin of
    ``g``, which needs the direction itself (so that a call without it names ``JtJp``, not a chain of private
    nodes).'''
    rename = lambda read: _twin(read) if read in path else ('Jp' if read == 'r' else read)
    out, jtjp = [], None
    other = '_corewise' if call == '_manifold' else '_manifold'
    for rule in graph:
        if other in rule.needs:                         # a route of the other call type has no twin here
            continue
        if rule.name in path:
            start = tuple(map(rename, rule.start)) if isinstance(rule.start, tuple) else rule.start
            out.append(rule._replace(name=_twin(rule.name), reads=tuple(map(rename, rule.reads)), carries_K=True,
                                     start=start))
        elif rule.name == 'g':
            jtjp = rule._replace(name='JtJp', reads=tuple(map(rename, rule.reads)), carries_K=True,
                                 needs=rule.needs | {direction})
    # two more routes, with no direction: from a held Jp, and from a held JtJp_seed (the transposes' route)
    return tuple(out) + (jtjp, jtjp._replace(needs=(jtjp.needs - {direction}) | {_HELD_JP}),
                         jtjp._replace(needs=(jtjp.needs - {direction}) | {_HELD_SEED}))


# The corewise point (B, G): one basis on each edge. Its graph is derived from the manifold rows of its kind: every
# row that reads (or starts from) the frame's other stores (U, R), the frame's form of a direction (V, H), the Tucker
# centers or a frame node is dropped, with every row that depends on a dropped name; the rest are renamed, in their
# names, reads, starts AND needs, by one table (the base point's basis is the only one, so its names lose their basis;
# the direction is core_directions), and lose the need of centers (a point is given its cores: L and G are both its
# TT cores); then the twins are derived from the result.
_COREWISE_RENAME = {
    'nu_L': 'nu', 'eta_D': 'eta', 'nu_L_tilde': 'nu_tilde', 'eta_D_tilde': 'eta_tilde',
    'nu_L_dot': 'nu_dot', 'eta_D_dot': 'eta_dot', 'nu_L_tilde_dot': 'nu_tilde_dot', 'eta_D_tilde_dot': 'eta_tilde_dot',
    '_raw.nu_L_dot': '_raw.nu_dot', '_raw.eta_D_dot': '_raw.eta_dot',
    '_eta_D_tilde_top': '_eta_tilde_top', '_eta_D_tilde_dot_top': '_eta_tilde_dot_top',
    'coordinates': 'core_directions',
}
_COREWISE_DROP = frozenset({'U', 'R', 'V', 'H', 'Vc'})


def _corewise(
        rows:  typ.Tuple[Rule, ...],        # a kind's manifold rows, without their twins
        kind:  str,                         # whose path of the adjoint seeded by Jp the twins follow
) -> typ.Tuple[Rule, ...]:
    '''The graph of a corewise call, derived from a kind's manifold rows. Its invariants raise a ``RuntimeError``
    (never an ``assert``, which ``python -O`` removes).'''
    names = {r.name for r in rows}
    dropped_rows = set()
    while True:
        alive = {rule.name for k, rule in enumerate(rows) if k not in dropped_rows}
        more = {k for k, rule in enumerate(rows) if k not in dropped_rows and (
            rule.name.startswith('_frame.') or '_manifold' in rule.needs or set(_deps(rule)) & _COREWISE_DROP
            or any(dep not in alive and dep in names for dep in _deps(rule)))}
        if not more:
            break
        dropped_rows |= more
    kept = [rule for k, rule in enumerate(rows) if k not in dropped_rows]
    rename = lambda name: _COREWISE_RENAME.get(name, name)
    unrenamed = {rule.name for rule in kept if rule.name not in _COREWISE_RENAME}
    for rule in kept:                                    # a rename never lands on a name a surviving row keeps
        if rule.name in _COREWISE_RENAME and rename(rule.name) in unrenamed:
            raise RuntimeError('the corewise rename of %r lands on the surviving %r' % (rule.name, rename(rule.name)))
    renamed = tuple(rule._replace(name=rename(rule.name), reads=tuple(map(rename, rule.reads)),
                                  needs=frozenset(map(rename, rule.needs)) - _CEN,
                                  start=tuple(map(rename, rule.start)) if isinstance(rule.start, tuple)
                                  else rule.start) for rule in kept)
    path = _JP_PATHS[kind, '_corewise']
    if not set(path) <= {rule.name for rule in renamed}:
        raise RuntimeError('the corewise path of the adjoint seeded by Jp of the %s kind is incomplete' % kind)
    return renamed + _jp_twins(renamed, path, 'core_directions', '_corewise')


def _manifold(
        rows:  typ.Tuple[Rule, ...],        # a kind's manifold rows, without their twins
        kind:  str,
) -> typ.Tuple[Rule, ...]:
    '''The graph of a manifold call: the rows and the twins along the kind's path.'''
    path = _JP_PATHS[kind, '_manifold']
    if not set(path) <= {rule.name for rule in rows}:
        raise RuntimeError('the path of the adjoint seeded by Jp of the %s kind is incomplete' % kind)
    return rows + _jp_twins(rows, path, 'coordinates', '_manifold')


# The entries kind's own row: its input vectors w, the one-hot vectors of index by their definition (for the probe and
# apply kinds the sample is the input vectors, so 'w' is the sample as given and has no row).
_ENTRIES_OWN_ROWS = (
    Rule('w',              ('whole', 'w_one_hot_step'),     ('index', 'D'),                _NONE,             False),
)
_ENTRIES_ROWS = _ENTRIES_OWN_ROWS + _entries(_APPLY_ROWS)
_ROWS = {'probe': _PROBE_ROWS, 'apply': _APPLY_ROWS, 'entries': _ENTRIES_ROWS}
_GRAPHS = {}
for _kind, _rows in _ROWS.items():
    _GRAPHS[_kind, '_manifold'] = _manifold(_rows, _kind)
    _GRAPHS[_kind, '_corewise'] = _corewise(_rows, _kind)
    for _call in ('_manifold', '_corewise'):         # a zero name is not a name of the kind's graphs
        _clash = _ZERO_NAMES.get(_kind, frozenset()) & set(_made(_GRAPHS[_kind, _call]))
        if _clash:
            raise RuntimeError('the %s kind makes %s, declared zero for it' % (_kind, sorted(_clash)))
        for _rule in _GRAPHS[_kind, _call]:          # a sweep's start is one of the three forms; no other row has one
            _end = _BOUNDARY.get(_rule.step[0])
            _ok = (_rule.start is None if _end is None else _rule.start == _ZEROS or _rule.start == (_end,) or (
                isinstance(_rule.start, tuple) and len(_rule.start) == 2 and _rule.start[1] == _end
                and _rule.start[0] in _made(_GRAPHS[_kind, _call])))
            if not _ok:
                raise RuntimeError('the %s row %r declares the start %r: a sweep starts from %r, (%r,) or (node, %r)'
                                   % (_kind, _rule.name, _rule.start, _ZEROS, _end, _end))
del _kind, _rows, _call, _clash, _rule, _end, _ok
_PROBE_GRAPH = _GRAPHS['probe', '_manifold']
_PROBE_COREWISE_GRAPH = _GRAPHS['probe', '_corewise']
_KINDS = ('probe', 'apply', 'entries')

_STORES = frozenset({'D', 'U', 'L', 'R', 'G'})              # the stores of a manifold frame, and the point's TT cores
                                                            #   G = (L[0], ..., L[d-2], Hc[d-1]), made at entry
_ARGUMENTS = frozenset({'w', 'index', 'y', 'block_weight', 'full_weight', 'Vc', 'V', 'H', 'D_dot', 'G_dot',
                        'b_left', 'b_right'})       # what a row may read but
                                                    # the stores: 'w' the sample (input jets) or 'index' (the entries
                                                    # kind's grid points); Vc the Tucker centers; V, H the coordinates;
                                                    # D_dot, G_dot the core directions; b_left, b_right the boundary
                                                    # vectors (the plain member of the environment's data at the ends)
_INTEGER_ARGUMENTS = frozenset({'index'})           # integer: it indexes; never counted for the dtype, never cast

# The direction operands and the masks P11 masks each with on the uniform layout: the frame's coordinate masks for the
# frame's form and the Tucker centers, the store's own masks for a core direction (the frame's D, and G's: the frame's
# left masks with the right mask at bond d; never those of a uniform point the caller holds, a superset at TT slack).
_DIRECTION_MASKS = {'V': 'coordinates', 'H': 'coordinates', 'Vc': 'coordinates', 'D_dot': 'D', 'G_dot': 'G'}
_DRIVERS = ('site', 'left', 'right', 'whole')

# A site op at site i reads the left of bond i (the mu family) and the right of bond i + 1 (the nu family).
_BOND_OFFSET = {'mu': 0, 'nu': 1}


def _base(name: str) -> str:
    '''The name of a private node with its prefix and leading underscore taken off: what its letter and its table
    entry are read from (``'_Jp.mu_tilde'`` -> ``'mu_tilde'``, ``'_frame.nu_L_dot'`` -> ``'nu_L_dot'``,
    ``'_eta_tilde_top'`` -> ``'eta_tilde_top'``).'''
    return name.split('.', 1)[-1].lstrip('_')


def _letter(name: str) -> str:
    '''The letter of a variable (its side): ``mu``, ``nu``, ``xi``, ``eta``, ...'''
    return _base(name).split('_')[0]


def _table_name(name: str) -> str:
    '''The entry of ``_SHAPES`` a variable's shape is read from: its own, or its base's (a twin, a frame node).'''
    if name in _SHAPES:
        return name
    base = _base(name)
    return base if base in _SHAPES else '_' + base

# name: (index, jet sizes, size). The index: 'bond' (0 .. d), 'site' or 'mode' (0 .. d-1). The jet sizes: 'F';
# 'leaf' (the input's, clipped to F); or 'none' (a block: no jet axes and no W). The size of the last axis at index i,
# or for a block the shape of the core it stands for ('V': (nUi, Ni); 'H': (rLi, nDi, rR(i+1)); 'HG': G[i]'s). 'rG' is
# the bond sizes of the point's TT cores G: rL at bonds 0 .. d-1, rR at bond d (G[d-1] is the last TT center).
_SHAPES = {
    'xi':              ('site', 'leaf', 'nD'),
    'mu':              ('bond', 'F',    'rL'),
    'nu':              ('bond', 'F',    'rR'),
    'nu_L':            ('bond', 'F',    'rG'),
    'eta':             ('site', 'F',    'nU'),
    'eta_D':           ('site', 'F',    'nD'),
    'z':               ('mode', 'F',    'N'),
    'r':               ('mode', 'F',    'N'),
    'w_tilde':         ('mode', 'F',    'N'),
    'xi_tilde':        ('site', 'F',    'nD'),
    'mu_tilde':        ('bond', 'F',    'rL'),
    'nu_tilde':        ('bond', 'F',    'rR'),
    'eta_tilde':       ('site', 'F',    'nU'),
    '_eta_tilde_top':  ('site', 'leaf', 'nU'),
    'V_tilde':         ('site', 'none', 'V'),
    'H_tilde':         ('site', 'none', 'H'),
    'xi_U_dot':        ('site', 'leaf', 'nU'),
    'mu_R_dot':        ('bond', 'F',    'rR'),
    'nu_L_dot':        ('bond', 'F',    'rG'),
    '_frame.nu_L_dot': ('bond', 'F',    'rL'),
    'eta_D_dot':       ('site', 'F',    'nD'),
    'Jp':              ('mode', 'F',    'N'),
    'JtJp_seed':       ('mode', 'F',    'N'),
    'xi_dot':          ('site', 'leaf', 'nD'),
    'mu_dot':          ('bond', 'F',    'rG'),
    'nu_L_tilde':      ('bond', 'F',    'rG'),
    'eta_D_tilde':     ('site', 'F',    'nD'),
    '_eta_D_tilde_top': ('site', 'leaf', 'nD'),
    'xi_tilde_dot':    ('site', 'F',    'nD'),
    'mu_tilde_dot':    ('bond', 'F',    'rG'),
    'nu_L_tilde_dot':  ('bond', 'F',    'rG'),
    'eta_D_tilde_dot': ('site', 'F',    'nD'),
    '_eta_D_tilde_dot_top': ('site', 'leaf', 'nD'),
    'V_tilde_dot':     ('site', 'none', 'VD'),
    'H_tilde_dot':     ('site', 'none', 'HG'),
    # the names of a corewise point (its sizes: the R and U sizes are those of L and D there)
    'nu_dot':          ('bond', 'F',    'rL'),
    'eta_dot':         ('site', 'F',    'nD'),
    'nu_tilde_dot':    ('bond', 'F',    'rL'),
    'eta_tilde_dot':   ('site', 'F',    'nD'),
    '_eta_tilde_dot_top': ('site', 'leaf', 'nD'),
}

# What differs by kind: the type of z. The apply kind's output, its residual, its seed and its direction's output are
# one array each (the index 'one': no index and no mode edge), P+W+[K]+C.
_KIND_SHAPES = {
    'apply': {'z': ('one', 'F', None), 'r': ('one', 'F', None), 'w_tilde': ('one', 'F', None),
              'Jp': ('one', 'F', None), 'JtJp_seed': ('one', 'F', None)},
    'entries': {'z': ('one', 'F', None), 'r': ('one', 'F', None), 'w_tilde': ('one', 'F', None),
                'Jp': ('one', 'F', None), 'JtJp_seed': ('one', 'F', None)},
}

# What differs by the form of the direction: nu_L_dot, a route over both forms, is the frame's form on a call with no
# core_directions, whose bond d is in the L basis (the raw form's is in G's, the R basis).
_FRAME_DOT_SHAPES = {'nu_L_dot': '_frame.nu_L_dot'}

# The legs: the network factor of a type (``docs/sampling_variables.md``, "Types"). A leg of an array is
# ``(edge, offset, basis, sign)``. The edge is 'bond', 'tucker' or 'mode'. The offset says which one, relative to the
# site i: 0 for bond i, Tucker edge i and mode edge i; 1 for bond i + 1. The basis is the store the edge is written in:
# 'L' or 'R' on a bond, 'D' or 'U' on a Tucker edge, 'N' on a mode edge (which has one basis). The sign is '-' where
# the edge's arrow leaves the array (a plain index) and '+' where it enters (a dual index). An arrow shows the way a
# vector travels, and every arrow of a frame points away from its store, towards the hole: as a map from its '+' legs
# to its '-' leg, a frame core M has M M^T = I. A contraction is well typed when its two ends are one edge in one basis
# with opposite signs. The engine does not read these tables. They are the declaration: ``tests/test_sampling_typed.py``
# checks them against what the engine computes, and checks the docs page against them.
_CORE_LEGS = {                                          # a core at site i: one leg per axis, in the order of its axes
    'D': (('tucker', 0, 'D', '-'), ('mode',   0, 'N', '+')),
    'U': (('bond',   0, 'L', '+'), ('tucker', 0, 'U', '-'), ('bond', 1, 'R', '+')),
    'L': (('bond',   0, 'L', '+'), ('tucker', 0, 'D', '+'), ('bond', 1, 'L', '-')),
    'R': (('bond',   0, 'R', '-'), ('tucker', 0, 'D', '+'), ('bond', 1, 'R', '+')),
    'V': (('tucker', 0, 'U', '+'), ('mode',   0, 'N', '+')),                          # a hole: every arrow enters
    'H': (('bond',   0, 'L', '+'), ('tucker', 0, 'D', '+'), ('bond', 1, 'R', '+')),   # a hole
}
_CORE_LEGS.update(Vc=_CORE_LEGS['V'], Hc=_CORE_LEGS['H'])                              # the centers
# The point's TT cores G and the raw direction G_dot: G[i] = L[i] for i < d-1; G[d-1] = Hc[d-1] has the legs of H, its
# right leg bond d in R (an end bond), as the end entries of the point's chains (nu_L[d], mu_dot[d], ...) are.
_CORE_LEGS.update(D_dot=_CORE_LEGS['D'], G=_CORE_LEGS['L'], G_dot=_CORE_LEGS['L'])
# A block has the legs of the core it stands for, every sign flipped. On a corewise point the cores are D and L.
_BLOCK_CORES = {'V_tilde': 'V', 'H_tilde': 'H', 'V_tilde_dot': 'D', 'H_tilde_dot': 'G'}
_COREWISE_BLOCK_CORES = {'V_tilde': 'D', 'H_tilde': 'L', 'V_tilde_dot': 'D', 'H_tilde_dot': 'L'}
_USUAL_BASIS = {'mu': ('bond', 'L'), 'nu': ('bond', 'R'), 'xi': ('tucker', 'D'), 'eta': ('tucker', 'U')}
_MODE_SIGNS = {'w': '-', 'w_tilde': '-', 'JtJp_seed': '-',           # plain: they point into the network
               'z': '+', 'y': '+', 'r': '+', 'Jp': '+'}              # dual: they point out of it
_MANIFOLD_NAME = {corewise: manifold for manifold, corewise in _COREWISE_RENAME.items()
                  if not manifold.startswith('_') and manifold != 'coordinates'}      # 'nu' -> 'nu_L', ...


def _leg(
        name:      str,                  # a variable on a bond, a Tucker edge or a mode edge
        corewise:  bool = False,         # the name is a corewise point's, which carries no basis
) -> typ.Tuple[str, str, str]:           # (edge, basis, sign)
    '''The leg of a variable, from its name. On a bond or a Tucker edge the letter gives the edge and the usual basis;
    **a name with no basis travels with the arrows (``'-'``), and a name that carries a basis travels against them
    (``'+'``)**; the grade changes nothing. A corewise point's name is read as the manifold name it stands for (``nu``
    there is ``nu_L``). On the mode edge the sign is ``_MODE_SIGNS``'s.'''
    base = _base(name)
    if base.endswith('_top'):
        base = base[:-len('_top')]
    if corewise:
        base = _MANIFOLD_NAME.get(base, base)
    if base in _MODE_SIGNS:
        return 'mode', 'N', _MODE_SIGNS[base]
    parts = base.split('_')
    edge, usual = _USUAL_BASIS[parts[0]]
    basis = parts[1] if len(parts) > 1 and parts[1] in ('L', 'R', 'D', 'U') else None
    return edge, basis or usual, '-' if basis is None else '+'


def _block_legs(
        name:      str,                  # 'V_tilde' | 'H_tilde' | 'V_tilde_dot' | 'H_tilde_dot'
        corewise:  bool = False,
) -> typ.Tuple[typ.Tuple[str, int, str, str], ...]:     # one leg per axis of the block
    '''The legs of a block: those of the core it stands for, every sign flipped.'''
    core = (_COREWISE_BLOCK_CORES if corewise else _BLOCK_CORES)[_base(name)]
    return tuple((edge, offset, basis, '-' if sign == '+' else '+') for edge, offset, basis, sign in _CORE_LEGS[core])



@functools.lru_cache(maxsize=None)
def _closure(
        kind:     str,
        want:     typ.Tuple[str, ...],      # the wanted variables (not 'w')
        held:     typ.FrozenSet[str],       # the filled slots of held: leaves of the closure
        present:  typ.FrozenSet[str],       # the facts of the call: the arguments given and the call type
) -> typ.Tuple[Rule, ...]:                  # the rows to run, in dependency order
    '''The rows that make what is wanted, from the declared graph of ``kind``: for each name not held, its first
    row whose ``needs`` are present, after the rows of the variables it reads. Raises a ``ValueError`` when no row
    of a needed name applies, naming what is missing and through which variables it was needed.'''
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
            missing = sorted({fact for rule in rows[name] for fact in rule.needs - present     # a held variable
                              if fact not in (_HELD_JP, _HELD_SEED) and not fact.startswith('_')})   # or a call type
                                                                                         # is not an argument
            through = (' (needed through %s)' % ' -> '.join(chain + (name,))) if chain else ''
            raise ValueError('sampling_variables: %r needs the argument %s, which was not given%s'
                             % (name, ' or '.join(missing), through))
        for dep in _deps(rule):
            visit(dep, chain + (name,))
        done.add(name)
        out.append(rule)

    for name in want:
        visit(name, ())
    return tuple(out)


# Every public name of a corewise point is reachable there, with the direction as core_directions and data (a missing
# row raises from the closure, at import).
for _kind in _ROWS:
    for _name in _public(_GRAPHS[_kind, '_corewise']):
        _closure(_kind, (_name,), frozenset(), frozenset({'_corewise', 'y', 'core_directions'}))
del _kind, _name


def _names(
        kind:  str,                         # 'probe' | 'apply' | 'entries'
        call:  str,                         # '_manifold' | '_corewise'
) -> typ.Tuple[str, ...]:
    '''The names a call of ``kind`` on that call type accepts in ``want``: the public variables of its graph, in the
    order of their first row, and ``'w'`` (a row of the entries kind's graph; for the other kinds the sample as
    given). (Private for now: a public reader is a new name, for the maintainer.)'''
    public = _public(_GRAPHS[kind, call])
    return public if 'w' in public else public + ('w',)


#####################################################
########    Held variables    #######################
#####################################################

@dc.dataclass(frozen=True, eq=False)
class HeldVariables:
    """Sampling variables kept at one frame, to be handed back to :py:func:`sampling_variables` as ``held=``.

    One slot per public computed variable of the engine's graphs (``w``, the sample, and the private nodes
    excepted); a slot is ``None`` when not held. Each holds the variable as the engine returns it: a tuple over its
    index with the shapes of the module's table, one array for ``f`` and ``r_block_sumsq``, the pair of tuples for
    ``g``. It reads like a dictionary over its filled slots: ``held['mu']``, ``'mu' in held``, ``held.keys()``,
    iteration and ``len``. An unknown name raises, at construction, in :py:meth:`with_values` and at lookup.
    :py:meth:`with_values` returns a new record; a record is never changed in place.

    It checks no shape: the engine checks every held variable it is handed, at every call, against the shapes of its
    table, and trusts the values. A held variable depends on the boundary data of the call that made it
    (``left_boundary``, ``right_boundary``): hand it back only to a call with the same. Where jax is importable it is
    a registered pytree: the filled slots are the leaves, the set of filled slots is the static structure. It refuses
    ``==`` and is unhashable, as every array-carrying class of the library is: compare the slots you mean.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.sampling_variables import HeldVariables
    >>> held = HeldVariables(mu=(np.ones((3, 1)), np.ones((3, 2)), np.ones((3, 1))))
    >>> print(held.keys(), 'mu' in held, 'nu' in held, len(held))
    ('mu',) True False 1
    >>> held2 = held.with_values(r=(np.zeros((3, 4)),))
    >>> print(held.keys(), held2.keys())
    ('mu',) ('mu', 'r')
    >>> held['nu']                                      # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    KeyError: "HeldVariables: the slot 'nu' is not filled"
    """
    xi:             typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=min(F_in_i,F)+W+C+(nDi,)
    mu:             typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+C+(rLi,)
    nu:             typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+C+(rRi,)
    nu_L:           typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+C+(rGi,)
    eta:            typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+C+(nUi,)
    eta_D:          typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+C+(nDi,)
    z:              typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+C+(Ni,)
    r:              typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+C+(Ni,)
    f:              typ.Optional[NDArray] = None                    # shape=C
    r_block_sumsq:  typ.Optional[NDArray] = None                    # shape=(d,)+F
    w_tilde:        typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+C+(Ni,), flipped
    xi_tilde:       typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+C+(nDi,), flipped
    mu_tilde:       typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+C+(rLi,), flipped
    nu_tilde:       typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+C+(rRi,), flipped
    eta_tilde:      typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+C+(nUi,), flipped
    nu_L_tilde:     typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+C+(rGi,), flipped
    eta_D_tilde:    typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+C+(nDi,), flipped
    V_tilde:        typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=C+(nUi,Ni)
    H_tilde:        typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=C+(rLi,nDi,rR(i+1))
    g:              typ.Optional[typ.Tuple] = None                  # (V_tilde, H_tilde)
    xi_U_dot:       typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=min(F_in_i,F)+W+K+C+(nUi,)
    mu_R_dot:       typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+K+C+(rRi,)
    xi_dot:         typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=min(F_in_i,F)+W+K+C+(nDi,)
    mu_dot:         typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+K+C+(rGi,)
    nu_L_dot:       typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+K+C+(rGi,)
    eta_D_dot:      typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+K+C+(nDi,)
    Jp:             typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+K+C+(Ni,)
    Jp_norm_sq:     typ.Optional[NDArray] = None                    # shape=K+C
    xi_tilde_dot:   typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+K+C+(nDi,), flipped
    mu_tilde_dot:   typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+K+C+(rGi,), flipped
    nu_L_tilde_dot: typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+K+C+(rGi,), flipped
    eta_D_tilde_dot: typ.Optional[typ.Sequence[NDArray]] = None     # len=d,   elm_shape=F+W+K+C+(nDi,), flipped
    V_tilde_dot:    typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=K+C+(nDi,Ni)
    H_tilde_dot:    typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=K+C+(rGi,nDi,rG(i+1))
    Kp:             typ.Optional[typ.Tuple] = None                  # (V_tilde_dot, H_tilde_dot)
    JtJp_seed:      typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+K+C+(Ni,), flipped
    JtJp:           typ.Optional[typ.Tuple] = None                  # the pair of blocks, K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1))
    # the names of a corewise point that a manifold call spells with a basis
    nu_dot:         typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+K+C+(ri,)
    eta_dot:        typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+K+C+(ni,)
    nu_tilde_dot:   typ.Optional[typ.Sequence[NDArray]] = None      # len=d+1, elm_shape=F+W+K+C+(ri,), flipped
    eta_tilde_dot:  typ.Optional[typ.Sequence[NDArray]] = None      # len=d,   elm_shape=F+W+K+C+(ni,), flipped

    @classmethod
    def slots(cls) -> typ.Tuple[str, ...]:
        '''Every slot, filled or not.'''
        return tuple(field.name for field in dc.fields(cls))

    def _require_slot(self, name: str) -> None:
        if name not in self.slots():
            raise KeyError('HeldVariables: %r is not a variable that can be held; the slots are %s'
                           % (name, ', '.join(self.slots())))

    def keys(self) -> typ.Tuple[str, ...]:
        '''The filled slots, in the order of the slots.'''
        return tuple(name for name in self.slots() if getattr(self, name) is not None)

    def __getitem__(self, name: str):
        self._require_slot(name)
        value = getattr(self, name)
        if value is None:
            raise KeyError('HeldVariables: the slot %r is not filled' % (name,))
        return value

    def __contains__(self, name) -> bool:
        return name in self.keys()

    def __iter__(self):
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def __eq__(self, other):
        if self is other:
            return True
        raise TypeError('HeldVariables does not define ==: compare the slots you mean (`a is b` is identity)')

    __hash__ = None

    def with_values(self, **values) -> 'HeldVariables':
        '''A new record with these slots set (``None`` empties a slot); this one is unchanged.'''
        unknown = sorted(set(values) - set(self.slots()))
        if unknown:
            raise TypeError('HeldVariables.with_values: %s %s not a variable that can be held; the slots are %s'
                            % (', '.join(map(repr, unknown)), 'is' if len(unknown) == 1 else 'are',
                               ', '.join(self.slots())))
        return dc.replace(self, **values)


if jax_available:
    jax.tree_util.register_pytree_node(
        HeldVariables,
        lambda held: (tuple(getattr(held, name) for name in held.keys()), held.keys()),
        lambda names, values: HeldVariables(**dict(zip(names, values))),
    )


#####################################################
########    The setting of a call    ################
#####################################################

class _Setting(typ.NamedTuple):
    '''What the shapes of a call are made of, read once from the frame, the sample and the jet shape.'''
    d:      int
    order:  typ.Tuple[int, ...]
    box:    typ.Tuple[int, ...]             # F
    F_in:   typ.Tuple[typ.Tuple[int, ...], ...]     # the jet sizes of each input, len=d
    W:      typ.Tuple[int, ...]
    C:      typ.Tuple[int, ...]
    sizes:  typ.Dict[str, typ.Tuple[int, ...]]      # 'rL', 'rR', 'rG' (len=d+1), 'nD', 'nU', 'N' (len=d)
    K:      typ.Tuple[int, ...] = ()        # the stack of directions, read off coordinates
    with_K: typ.FrozenSet[str] = frozenset()        # the variables whose rows carry K
    kind:   str = 'probe'
    keep_W: bool = False                    # sum_over_samples=False: a block keeps W, W+[K]+C+core
    masks:  typ.Optional[typ.Dict[str, NDArray]] = None    # the uniform layout's mask families; None on ragged
    frame_dot: bool = False                 # no core_directions: nu_L_dot is the frame's form (_FRAME_DOT_SHAPES)
    legs:   typ.Tuple[typ.Tuple[str, int], ...] = ()       # the open boundary legs, ('L', r0) then ('R', rd)


def _bonds(
        tt: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='stack[i]+(r[i], n[i], r[i+1])')],
) -> Annotated[Tuple[int, ...], Spec(value='(r[0],...,r[d])')]:  # stack[i] is C, read here before it is checked
    '''The sizes of the bonds 0 .. d in the basis of the TT cores ``tt``.'''
    return tuple(np.shape(G)[-3] for G in tt) + (np.shape(tt[-1])[-1],)


def _core_shapes(
        cores:    Annotated[RaggedOrUniform, Spec(len='d')],  # d cores; or a supercore, the d cores in one array
        uniform:  bool,
) -> List[Tuple[int, Tuple[int, ...]]]:                         # (i, the axes of core i)
    '''The shapes of the cores of a store, a direction or the sample, for the readers and the checks: each core's on
    the ragged layout; on the uniform one the supercore read whole, once (its slices share one shape, named as slice
    0), so that no read is a slice per mode. On the uniform layout only one array reaches here: a tuple or a list
    is refused on entry (:py:func:`_require_uniform_engine_arguments`).'''
    if uniform:
        return [(0, tuple(np.shape(cores))[1:])]
    return [(i, tuple(np.shape(core))) for i, core in enumerate(cores)]


def _read_K(
        coordinates:      typ.Optional[typ.Tuple],  # (V, H), elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1)); or None
        core_directions:  typ.Optional[typ.Tuple],  # (D_dot, G_dot), the shapes of D and G with K+C; or None
        C:                typ.Tuple[int, ...],      # the stack of base points, read off the frame
        uniform:          bool = False,             # the uniform layout: each operand one supercore, read whole
) -> typ.Tuple[int, ...]:                           # K, the stack of directions; () with no direction
    '''The one stack of directions of the call, read off ``V[0]`` (or ``D_dot[0]`` with no coordinates; on the uniform
    layout off the supercore, read whole, its slices sharing one shape); every
    ``V[i]``, ``H[i]``, ``D_dot[i]`` and ``G_dot[i]`` must have the prefix ``K + C`` and the rank of its core
    (structural: a ``ValueError``, naming the operand). A size-1 axis where another operand has more would otherwise
    broadcast in a contraction and give a wrong answer with no error; and the curvature pairs element ``k`` of a
    direction with element ``k`` of its lift, so both directions share one ``K``.'''
    operands = []
    if coordinates is not None:
        operands += [('V', coordinates[0], 2), ('H', coordinates[1], 3)]
    if core_directions is not None:
        operands += [('D_dot', core_directions[0], 2), ('G_dot', core_directions[1], 3)]
    if not operands:
        return None
    name0, cores0, core_ndim0 = operands[0]
    if uniform:                                         # each supercore whole: (d,) + K + C + the core's axes
        shape0 = tuple(np.shape(cores0))
        K = tuple(shape0[1:max(len(shape0) - core_ndim0 - len(C), 1)])
        for name, cores, core_ndim in operands:
            shape = tuple(np.shape(cores))
            if len(shape) != 1 + len(K) + len(C) + core_ndim or shape[1:1 + len(K) + len(C)] != K + C:
                raise ValueError('sampling_variables: the directions must share one stack of directions K and the '
                                 "frame's stack C: %s has shape %s, where %s gives K = %s and the frame C = %s, so "
                                 '(d,) + K + C + (the %d axes of the core) is expected'
                                 % (name, shape, name0, K, C, core_ndim))
        return K
    shape0 = _core_shapes(cores0, uniform)[0][1]
    K = tuple(shape0[:max(len(shape0) - core_ndim0 - len(C), 0)])
    for name, cores, core_ndim in operands:
        for i, shape in _core_shapes(cores, uniform):
            if len(shape) != len(K) + len(C) + core_ndim or shape[:len(K) + len(C)] != K + C:
                raise ValueError('sampling_variables: the directions must share one stack of directions K and the '
                                 "frame's stack C: %s[%d] has shape %s, where %s[0] gives K = %s and the frame C = %s, "
                                 'so K + C + (the %d axes of the core) is expected'
                                 % (name, i, shape, name0, K, C, core_ndim))
    return K


def _read_setting(
        kind:             str,
        stores:           typ.Dict[str, typ.Sequence[NDArray]],   # D, U, L, R; or on a corewise point D, L only
        C:                typ.Tuple[int, ...],                    # the stack of base points (frame_stack_shape)

        sample:           typ.Union[typ.Sequence[NDArray], NDArray],   # the input jets; or the entries kind's index,
                                                                       #   its members arrays: ragged len=d,
                                                                       #   elm_shape=W; uniform (d,)+W

        order:            typ.Tuple[int, ...],
        coordinates:      typ.Optional[typ.Tuple] = None,
        graph:            typ.Tuple[Rule, ...] = (),
        core_directions:  typ.Optional[typ.Tuple] = None,
        keep_W:           bool = False,
        masks:            typ.Optional[typ.Dict[str, NDArray]] = None,
        held_seed:        typ.Any = None,           # a held JtJp_seed, else a held Jp: K is read off it when no
                                                    #   direction gives one
        held_seed_name:   str = 'Jp',               # its name, for the message

        legs:             typ.Tuple[typ.Tuple[str, int], ...] = (),    # the open boundary legs, L then R
) -> _Setting:
    D, L = stores['D'], stores['L']
    U, R = stores.get('U', L), stores.get('R', L)       # a corewise point: one basis on each edge
    m = len(order)
    uniform = masks is not None
    if uniform:                                         # the supercores' and the packed sample's own shapes, d leading
        d = int(np.shape(D)[0])
        if kind == 'entries':
            F_in, W = ((),) * d, tuple(np.shape(sample)[1:])
        else:
            F_in, W = (tuple(np.shape(sample)[1:1 + m]),) * d, tuple(np.shape(sample)[1 + m:-1])
        sizes = dict(rL=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),
                     rR=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),
                     rG=(np.shape(L)[-1],) * (d + 1),          # G is read in L's padded width
                     nD=(np.shape(D)[-2],) * d, nU=(np.shape(U)[-2],) * d, N=(np.shape(D)[-1],) * d)
    else:
        d = len(D)
        if kind == 'entries':                           # the grid points: no jets
            F_in, W = ((),) * d, tuple(np.shape(sample[0]))
        else:
            F_in, W = tuple(tuple(np.shape(w)[:m]) for w in sample), tuple(np.shape(sample[0])[m:-1])
        sizes = dict(rL=_bonds(L), rR=_bonds(R), nD=tuple(np.shape(B)[-2] for B in D),
                     nU=tuple(np.shape(G)[-2] for G in U), N=tuple(np.shape(B)[-1] for B in D))
        sizes['rG'] = sizes['rL'][:-1] + sizes['rR'][-1:]      # G[d-1] = Hc[d-1]: its right leg in the R basis
    K = _read_K(coordinates, core_directions, C, uniform)
    if held_seed is not None:                           # K + C after the jets and W, before the mode edge (probe)
        ragged = isinstance(held_seed, (tuple, list))
        shape = tuple(np.shape(held_seed[0] if kind == 'probe' and ragged else held_seed))
        lead = 1 if kind == 'probe' and not ragged else 0           # packed: its mode axis first, read whole
        held_K = shape[lead + m + len(W):len(shape) - len(C) - len(legs) - (1 if kind == 'probe' else 0)]
        if K is None:
            K = held_K
        elif held_K != K:
            raise ValueError('sampling_variables: the held %s has the stack of directions K = %s, where the '
                             'directions give K = %s' % (held_seed_name, held_K, K))
    return _Setting(
        d=d, order=order, box=tuple(n + 1 for n in order),
        F_in=F_in, W=W, C=C,
        sizes=sizes,
        K=() if K is None else K, with_K=frozenset(rule.name for rule in graph if rule.carries_K),
        kind=kind, keep_W=keep_W, masks=masks, frame_dot=core_directions is None, legs=legs)


def _check_stacks(
        setting:  _Setting,
        stores:   typ.Dict[str, typ.Sequence[NDArray]],     # D, U, L, R; or on a corewise point D, L

        sample:   typ.Union[typ.Sequence[NDArray], NDArray],   # the input jets; or the entries kind's index, its
                                                               #   members arrays: ragged len=d, uniform (d,)+W

        centers:          typ.Optional[typ.Tuple] = None,           # (Vc, Hc), or None
        coordinates:      typ.Optional[typ.Tuple] = None,           # (V, H), or None
        core_directions:  typ.Optional[typ.Tuple] = None,           # (D_dot, G_dot), or None
) -> None:
    '''The stacks ``W`` and ``C`` are read once, ``W`` off the sample and ``C`` by :py:func:`frame_stack_shape` (on
    the uniform layout each supercore and the packed sample read whole, once); every other operand that
    carries one must have exactly it (tuple equality, not broadcast compatibility): ``C`` as the prefix of every core
    of every store and of every center, ``W`` after the jet axes of every ``w[i]``. A size-1 axis where another
    operand has more would otherwise broadcast in a contraction and give a wrong answer with no error (as for ``K``,
    ``_read_K``); and on the ragged layout every input's mode size ``N_i`` that of ``D[i]`` (a size-1 mode axis would
    broadcast too; the packed sample's ``N`` is checked on the uniform layout); and the core axes of every direction
    and of the centers exactly the sizes the stores give (P12a, round 1): ``V[i]`` and ``Vc[i]`` ``(nU_i, N_i)``,
    ``H[i]`` and ``Hc[i]`` ``(rL_i, nD_i, rR_(i+1))``, ``D_dot[i]`` ``(nD_i, N_i)`` and ``G_dot[i]`` the shape of
    ``G[i]``, ``(rG_i, nD_i, rG_(i+1))`` (on a corewise point, its own; on the uniform layout, the supercores' padded
    sizes). Structural: a ``ValueError`` naming the
    operand. ``y`` and the two weights are checked by ``_check_data_space`` (``packing``'s rule core) and
    ``jets._read_block_weight`` (where they allow a size of 1, it is meant), the members of a ragged index on entry
    (``packing._require_index_members``); the jet sizes of a sample are not checked beyond their count (the checkers of
    :py:mod:`~t3toolbox.backend.sampling.packing` read them, on the ragged form). Its cost is about ``5d`` comparisons of short
    integer tuples per call, at trace time only under ``jit``. (A removable
    check, pending O-18: delete this function, its one call and its test class.)'''
    C, W, m = setting.C, setting.W, len(setting.order)
    uniform = setting.masks is not None
    core_ndim = {'D': 2, 'U': 3, 'L': 3, 'R': 3}
    operands = [(name, cores, core_ndim[name]) for name, cores in stores.items() if name != 'G']
    if centers is not None:
        operands += [('Vc', centers[0], 2), ('Hc', centers[1], 3)]
    for name, cores, ndim in operands:
        if uniform:                                     # each supercore whole: (d,) + C + the core's axes
            shape = tuple(np.shape(cores))
            if len(shape) != 1 + len(C) + ndim or shape[0] != setting.d or shape[1:1 + len(C)] != C:
                raise ValueError("sampling_variables: every supercore must have the frame's d and its stack C, read "
                                 'off D: %s has shape %s, where d = %d and C = %s, so (d,) + C + (the %d axes of the '
                                 'core) is expected' % (name, shape, setting.d, C, ndim))
            continue
        for i, shape in _core_shapes(cores, uniform):
            if len(shape) != len(C) + ndim or shape[:len(C)] != C:
                raise ValueError('sampling_variables: every core must have the stack C of the frame, read off D[0]: '
                                 '%s[%d] has shape %s, where C = %s, so C + (the %d axes of the core) is expected'
                                 % (name, i, shape, C, ndim))
    sizes = setting.sizes
    trailing = {
        'V': lambda i: (sizes['nU'][i], sizes['N'][i]), 'Vc': lambda i: (sizes['nU'][i], sizes['N'][i]),
        'H': lambda i: (sizes['rL'][i], sizes['nD'][i], sizes['rR'][i + 1]),
        'Hc': lambda i: (sizes['rL'][i], sizes['nD'][i], sizes['rR'][i + 1]),
        'D_dot': lambda i: (sizes['nD'][i], sizes['N'][i]),
        'G_dot': lambda i: (sizes['rG'][i], sizes['nD'][i], sizes['rG'][i + 1]),
    }
    directions = [('Vc', centers[0]), ('Hc', centers[1])] if centers is not None else []
    if coordinates is not None:
        directions += [('V', coordinates[0]), ('H', coordinates[1])]
    if core_directions is not None:
        directions += [('D_dot', core_directions[0]), ('G_dot', core_directions[1])]
    for name, cores in directions:
        if uniform:                                     # each supercore whole, its core axes the padded sizes
            shape, expected = tuple(np.shape(cores)), trailing[name](0)
            if not shape or shape[0] != setting.d or shape[len(shape) - len(expected):] != expected:
                raise ValueError("sampling_variables: every direction must have the frame's d and its core sizes: %s "
                                 'has shape %s, where d = %d and the stores give the core axes %s'
                                 % (name, shape, setting.d, expected))
            continue
        if len(cores) != setting.d:
            raise ValueError('sampling_variables: %s has %d cores, where the frame has d = %d'
                             % (name, len(cores), setting.d))
        for i, shape in _core_shapes(cores, uniform):
            expected = trailing[name](i)
            if shape[len(shape) - len(expected):] != expected:
                raise ValueError('sampling_variables: every direction must have the core sizes of the frame: %s[%d] '
                                 'has shape %s, where the stores give the core axes %s'
                                 % (name, i, shape, expected))
    if setting.kind != 'entries':
        for i, shape in _core_shapes(sample, uniform):
            if len(shape) != m + len(W) + 1 or shape[m:-1] != W:
                raise ValueError('sampling_variables: every input must have the sample stack W, read off w[0]: w[%d] '
                                 'has shape %s, where W = %s, so %d jet axes, W and the mode edge are expected'
                                 % (i, shape, W, m))
            if setting.masks is None and shape[-1] != np.shape(stores['D'][i])[-1]:     # ragged: N_i read off D[i]
                raise ValueError('sampling_variables: every input must have its mode size N_i, read off D[%d]: w[%d] '
                                 'has shape %s, where N_%d = %d' % (i, i, shape, i, np.shape(stores['D'][i])[-1]))
    if setting.masks is not None:                       # uniform: the masks' C, the packed sample's d and N
        for family, mask in setting.masks.items():
            if family != 'N' and tuple(np.shape(mask)[1:-1]) != C:
                raise ValueError('sampling_variables: every mask must have the stack C of the frame: the %s mask has '
                                 'shape %s, where C = %s' % (family, np.shape(mask), C))
        if setting.kind != 'entries':
            d, N = setting.d, np.shape(stores['D'])[-1]
            if np.shape(sample)[0] != d or np.shape(sample)[-1] != N:
                raise ValueError("sampling_variables: the packed sample must have the frame's d and N: it has shape "
                                 '%s, where d = %d and N = %d' % (np.shape(sample), d, N))


def _check_data_space(
        setting:   _Setting,

        value:     typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight, as given

        size_one:  typ.Tuple[str, ...],     # ('C',) for y, ('W', 'C') for the full weight
        what:      str,                     # 'the data y' or 'the full weight', for the messages
) -> None:
    '''``y`` or the full weight against ``z``'s shape by the rule core of :py:mod:`~t3toolbox.backend.sampling.packing`
    (``packing._check_against_z``, the one statement of the rule, the checkers' and the oracle's too), the shapes read
    off the setting: a probe object mode by mode against ``N_i`` on a ragged frame and whole against
    ``(d,) + F + W + C + (N,)`` on a uniform one; an apply or entries object whole. Structural, static.'''
    kind, F, W, C = setting.kind, setting.box, setting.W, setting.C
    left, right = _leg_axes(setting, ('L', 'R'))        # an open leg is an axis of z: left before the edge, right after
    if kind == 'probe' and setting.masks is None:
        expected, first = tuple(F + W + C + left + (n,) + right for n in setting.sizes['N']), len(F)
    elif kind == 'probe':
        expected, first = (setting.d,) + F + W + C + left + (setting.sizes['N'][0],) + right, 1 + len(F)
    else:
        expected, first = F + W + C + left + right, len(F)
    start = first if 'W' in size_one else first + len(W)
    packing._check_against_z(kind, value, expected, tuple(range(start, first + len(W) + len(C))), size_one, what,
                             '(F = %s, W = %s, C = %s)' % (F, W, C))


def _entry(name: str, kind: str, frame_dot: bool = False) -> typ.Tuple[str, str, typ.Optional[str]]:
    '''The entry of the shape table of a variable for ``kind``: the kind's own (``_KIND_SHAPES``), else ``_SHAPES``;
    with ``frame_dot`` (a call with no ``core_directions``) a route's frame form (``_FRAME_DOT_SHAPES``).'''
    table = _table_name(name)
    if frame_dot:
        table = _FRAME_DOT_SHAPES.get(table, table)
    return _KIND_SHAPES.get(kind, {}).get(table, _SHAPES[table])


def _shape(
        name:     str,
        i:        typ.Optional[int],
        setting:  _Setting,
) -> typ.Tuple[int, ...]:
    '''The shape of the variable ``name`` at index ``i``, from the table ``_SHAPES`` (``i`` None for ``f``,
    ``r_block_sumsq`` and a variable of the index ``'one'``, which have no index).'''
    if name == 'f':
        return setting.C
    if name == 'r_block_sumsq':
        return ((setting.d,) if setting.kind == 'probe' else ()) + setting.box
    K = setting.K if name in setting.with_K else ()
    if name == 'Jp_norm_sq':
        return K + setting.C
    index, jets, size = _entry(name, setting.kind, setting.frame_dot)
    left, right = _leg_axes(setting, _carried(name, setting.kind))
    if index == 'one':
        return setting.box + setting.W + K + setting.C + left + right
    sizes = setting.sizes
    if jets == 'none':
        core = {'V':  lambda: (sizes['nU'][i], sizes['N'][i]),
                'H':  lambda: (sizes['rL'][i], sizes['nD'][i], sizes['rR'][i + 1]),
                'VD': lambda: (sizes['nD'][i], sizes['N'][i]),
                'HG': lambda: (sizes['rG'][i], sizes['nD'][i], sizes['rG'][i + 1])}[size]()
        return (setting.W if setting.keep_W else ()) + K + setting.C + core
    jet_sizes = tuple(min(a, f) for a, f in zip(setting.F_in[i], setting.box)) if jets == 'leaf' else setting.box
    return jet_sizes + setting.W + K + setting.C + left + (sizes[size][i],) + right


def _count(name: str, setting: _Setting) -> int:
    '''How many arrays an indexed variable has: ``d + 1`` for a bond variable, ``d`` otherwise.'''
    return setting.d + 1 if _SHAPES[_table_name(name)][0] == 'bond' else setting.d


def _expected(name: str, setting: _Setting) -> typ.Any:
    '''The shapes of the whole variable ``name``, in its form: a shape for ``f``, ``r_block_sumsq`` and a variable
    of the index ``'one'`` (the apply kind's ``z``, ...), a tuple of shapes over the index for an indexed variable, the
    pair of those of ``V_tilde`` and ``H_tilde`` for ``g``.'''
    if name in ('g', 'JtJp', 'Kp'):
        blocks = {'g': ('V_tilde', 'H_tilde'), 'JtJp': (_twin('V_tilde'), _twin('H_tilde')),
                  'Kp': ('V_tilde_dot', 'H_tilde_dot')}[name]
        return tuple(_expected(block, setting) for block in blocks)
    if name in ('f', 'r_block_sumsq', 'Jp_norm_sq') or _entry(name, setting.kind)[0] == 'one':
        return _shape(name, None, setting)
    if setting.masks is not None:                       # uniform: one array, the index leading
        return (_count(name, setting),) + _shape(name, 0, setting)
    return tuple(_shape(name, i, setting) for i in range(_count(name, setting)))


def _is_block(name: str, kind: str) -> bool:
    '''Whether a variable is a block (no jet axes; summed over the samples unless ``sum_over_samples=False``): read off
    the shape table, so the rows a ``keep_W`` reaches are not a declared set of their own.'''
    table = _table_name(name)
    return table in _SHAPES and _entry(name, kind)[1] == 'none'


def _check_form(where: str, value: typ.Any, expected: typ.Any, per: typ.Optional[str] = None) -> None:
    '''``value`` has the form of ``expected``: one array of the shape ``expected`` (a tuple of ints), or a
    sequence of the length of ``expected`` (a tuple of such), entry by entry. Where one array is due, a tuple or a
    list is a ``TypeError``, and so is the frontend's ``PackedVectors`` (told its ``.array``, recognised by its type's
    name). A held indexed variable on a ragged frame (``expected`` a tuple) given as one array is a ``TypeError``
    stating its count and what its tuple runs over (``per``: ``'site'``, ``'bond'``, or ``'blocks'`` for the pair of
    ``g``, ``JtJp`` and ``Kp``); a per-mode variable, of the type of ``z``, is refused on entry in the other layout's
    form (:py:func:`sampling_variables`, beside ``y``). A wrong length or shape is a ``ValueError``.'''
    if all(isinstance(n, int) for n in expected):
        if isinstance(value, (tuple, list)):            # a container where one array is due
            raise TypeError('sampling_variables: the held %s is one array of shape %s; got a %s of length %d'
                            % (where, expected, type(value).__name__, len(value)))
        if type(value).__name__ == 'PackedVectors':     # the frontend's class, by its type's name
            raise TypeError('sampling_variables: the held %s is one array of shape %s; got a PackedVectors (%s)'
                            % (where, expected, 'its .array is the packed array' if per is not None else
                               'the held %s has no mode axis; a PackedVectors holds a per-mode object' % where))
        if tuple(np.shape(value)) != expected:
            raise ValueError('sampling_variables: the held %s has shape %s; expected %s'
                             % (where, tuple(np.shape(value)), expected))
        return
    if is_ndarray(value):                               # an indexed variable, held on a ragged frame: the container
        raise TypeError('sampling_variables: on a ragged frame the held %s is a tuple or a list of %d %s; got one '
                        'array (uniform)' % (where, len(expected), _PER[per]))
    if not isinstance(value, (tuple, list)) or len(value) != len(expected):
        raise ValueError('sampling_variables: the held %s must be a tuple of %d; got %s'
                         % (where, len(expected), type(value).__name__ if not isinstance(value, (tuple, list))
                            else 'a %s of length %d' % (type(value).__name__, len(value))))
    for i, (item, shape) in enumerate(zip(value, expected)):
        _check_form('%s[%d]' % (where, i), item, shape, 'site' if per == 'blocks' else None)


# What a held variable's tuple runs over, in the words of E5's message (a per-mode variable has its own message).
_PER = {'site': 'arrays, one per core',
        'bond': 'arrays, one per bond (the two ends included)',
        'blocks': 'tuples (the blocks of the Tucker cores, those of the TT cores)'}


def _per(name: str, kind: str) -> typ.Optional[str]:
    '''What a held variable's tuple runs over: its index in the shape table (``'mode'``, ``'site'``, ``'bond'``),
    ``'blocks'`` for the pair of ``g``, ``JtJp`` and ``Kp``; None for a variable held as one array.'''
    if name in ('g', 'JtJp', 'Kp'):
        return 'blocks'
    if name in ('f', 'r_block_sumsq', 'Jp_norm_sq'):
        return None
    index = _entry(name, kind)[0]
    return None if index == 'one' else index


def _check_held(held: 'HeldVariables', setting: _Setting) -> None:
    '''Every filled slot has the form and the shapes of the table. Structural: raises a ``ValueError`` (a ``TypeError``
    for a wrong container).'''
    for name in held.keys():
        _check_form(name, held[name], _expected(name, setting), _per(name, setting.kind))


#####################################################
########    The boundary    #########################
#####################################################
# A chain is a segment in an environment: what the rest of the network contributes at the two end bonds is the
# environment's data, given at the entry as left_boundary and right_boundary. The engine takes its plain member, a
# vector on each end bond, b_left and b_right in the graph: the start of the plain sweeps, and what the apply
# kind's value and seed close bond d with. 'ones' (the default) closes the chain with ones; an array is that vector,
# one per base point or one per sample; None leaves the leg open. An open leg is run as the identity laid along the
# sample stack: its axis is computed as samples, innermost in W (the inputs have an axis of 1 there: the leaves are
# computed once and broadcast), and moved to its place on the way out (left before a variable's own axes, right
# after), or contracted where the variable does not carry it.

def _leg_rule(name: str, kind: str) -> typ.Dict[str, str]:
    '''What a variable does with each open leg, ``'L'`` and ``'R'``: ``'carried'``, an axis of the variable;
    ``'summed'``, contracted (its seed's leg met the network there); or ``'constant'``, the variable does not depend on
    it. A value (of the type of ``z``: ``z``, ``r``, ``w_tilde``, ``Jp``, ``JtJp_seed``) carries both; a block and a
    sum contract both; ``w`` depends on neither. Otherwise the letter says which ends the variable's network reaches:
    ``mu`` the left, ``nu`` the right, ``eta`` both, ``xi`` neither. A plain or dot variable carries the legs its
    network reaches and does not depend on the others; a tilde variable sums the legs its network reaches, since its
    seed carries both legs and an end its network reaches contracts one, and carries the others.'''
    if name == 'w':
        return {'L': 'constant', 'R': 'constant'}
    if name in ('f', 'r_block_sumsq', 'Jp_norm_sq', 'g', 'JtJp', 'Kp') or _is_block(name, kind):
        return {'L': 'summed', 'R': 'summed'}
    if _entry(name, kind)[0] in ('mode', 'one'):
        return {'L': 'carried', 'R': 'carried'}
    reach = {'mu': {'L'}, 'nu': {'R'}, 'eta': {'L', 'R'}, 'xi': set()}[_letter(name)]
    if 'tilde' in _base(name):
        return {leg: 'summed' if leg in reach else 'carried' for leg in ('L', 'R')}
    return {leg: 'carried' if leg in reach else 'constant' for leg in ('L', 'R')}


def _carried(name: str, kind: str) -> typ.FrozenSet[str]:
    '''The open legs a variable carries (:py:func:`_leg_rule`).'''
    return frozenset(leg for leg, rule in _leg_rule(name, kind).items() if rule == 'carried')


def _leg_axes(
        setting:  _Setting,
        carried:  typ.Collection[str],      # of 'L', 'R'
) -> typ.Tuple[typ.Tuple[int, ...], typ.Tuple[int, ...]]:      # the axes before and after a variable's own
    '''The leg axes a variable has: the left leg's size if it carries it and it is open, and the right's.'''
    sizes = dict(setting.legs)
    return tuple(sizes[side] for side in ('L',) if side in carried and side in sizes), \
        tuple(sizes[side] for side in ('R',) if side in carried and side in sizes)


def _leg_sizes(
        stores:  Dict[str, Any],                   # D, U, L, R; or D, L on a corewise point
        masks:   Optional[Dict[str, NDArray]],     # the uniform families; None on ragged
) -> Annotated[Tuple[int, int], Spec(value='(rL[0], rR[d])')]:  # the sizes of the left leg and the right
    '''The sizes of the chain's own legs: bond 0 of ``L`` and bond ``d`` of ``R`` (of the point's cores on a corewise
    point); on the uniform layout the number of real slots of the end masks, which must be one across ``C``.'''
    if masks is None:
        L, R = stores['L'], stores.get('R', stores['L'])
        return int(np.shape(L[0])[-3]), int(np.shape(R[-1])[-1])
    return (np.shape(ut3_masking.ut3_end_slots(np.asarray(masks['left'][0], dtype=bool), 'left'))[-2],
            np.shape(ut3_masking.ut3_end_slots(np.asarray(masks['right'][-1], dtype=bool), 'right'))[-2])


def _check_boundary(
        boundary:  typ.Union[NDArray, None, str],   # a boundary argument as given
        side:      str,                             # 'left' | 'right'
        size:      int,                             # the leg's size (uniform: its real slots)
        W:         typ.Tuple[int, ...],
        C:         typ.Tuple[int, ...],
) -> None:
    '''A boundary argument is ``'ones'``, ``None`` or a vector of the leg's size with no stack, the stack ``C`` or
    ``W + C``. Structural: a ``ValueError`` for a wrong shape or string, a ``TypeError`` for anything else.'''
    if tt_operations.tt_boundary_is_open(boundary) or isinstance(boundary, str):
        return
    allowed = ((size,), C + (size,), W + C + (size,))
    if tuple(np.shape(boundary)) not in allowed:
        raise ValueError('sampling_variables: the %s boundary vector has shape %s; the leg has size %d, so it is one '
                         'of (r,), C + (r,), W + C + (r,) = %s, with C = %s the stack of base points and W = %s the '
                         'samples' % (side, tuple(np.shape(boundary)), size, sorted(set(allowed), key=len), C, W))


def _boundary_vector(
        boundary: Union[
            None, Literal['ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,) | W+C+(r,)')]
        ],  # a boundary argument, checked
        side:     str,                             # 'left' | 'right'
        size:     int,                             # the leg's size r (uniform: its real slots)
        setting:  _Setting,                        # the call's, with W the samples (no legs)
        dtype:    Any,
        xnp,
) -> Annotated[NDArray, Spec(shape='~W+~legs+~C+(width,)')]:  # W's axes, the open legs and C's each its size or 1;
                                                               #   width r, or on the uniform layout the bond's padded
                                                               #   width
    '''The vector the sweeps start from at one end, in the engine's layout: the sample stack (its axes 1 where the
    vector is the same for every sample), then one axis per open leg, ``C`` and the leg. ``'ones'`` is ones; an open
    leg is the identity, laid along its own axis of the legs. On the uniform layout it is placed in the real slots of
    the end mask, in order, at the bond's padded width.'''
    nW, nC, legs = len(setting.W), len(setting.C), [leg for leg, _ in setting.legs]
    ones = (1,) * len(legs)
    if boundary is None:                                # open: the identity, on this leg's own axis
        at = legs.index(side[0].upper())
        shape = (1,) * nW + tuple(size if j == at else 1 for j in range(len(legs))) + (1,) * nC + (size,)
        b = xnp.asarray(np.eye(size).reshape(shape), dtype=dtype)
    elif isinstance(boundary, str):                     # 'ones'
        b = xnp.ones((1,) * (nW + len(legs) + nC) + (size,), dtype=dtype)
    else:
        b = xnp.asarray(boundary, dtype=dtype)
        if np.ndim(b) == nW + nC + 1:                   # one per sample
            b = xnp.reshape(b, setting.W + ones + np.shape(b)[nW:])
        else:                                           # one per base point, or one for all
            b = xnp.reshape(b, (1,) * (nW + len(legs) + nC + 1 - np.ndim(b)) + np.shape(b))
    if setting.masks is None:
        return b
    mask = setting.masks['left'][0] if side == 'left' else setting.masks['right'][-1]
    E = ut3_masking.ut3_end_slots(np.asarray(mask, dtype=bool), side)            # host, C+(size, width)
    E = xnp.asarray(E.reshape((1,) * (nW + len(legs)) + E.shape), dtype=dtype)
    return xnp.sum(b[..., None] * E, axis=-2)


def _each_array(value: typ.Any, fn: typ.Callable) -> typ.Any:
    '''``fn`` on every array of a value: an array, or nested tuples and lists of them.'''
    if isinstance(value, (tuple, list)):
        return tuple(_each_array(item, fn) for item in value)
    return fn(value)


def _legs_out(
        name:     str,                      # the variable
        value:    typ.Any,                  # as the engine made it, the open legs innermost in W
        setting:  _Setting,                 # the call's, with W the samples and its open legs
) -> typ.Any:                               # with the legs it carries in place, the others contracted
    '''A variable with its legs in place, by :py:func:`_leg_rule`: each leg it carries after its stacks, the left one
    before its own axes and the right one after; a leg it sums, summed; a leg it does not depend on, read at index 0.'''
    if not setting.legs or name in ('f', 'r_block_sumsq', 'Jp_norm_sq'):
        return value
    kind, uniform, nl = setting.kind, setting.masks is not None, len(setting.legs)
    block = name in ('g', 'JtJp', 'Kp') or (name != 'w' and _is_block(name, kind))
    if block:
        if not setting.keep_W:                          # summed over the samples, the legs among them
            return value
        before, n_edge, lead = len(setting.W), 0, int(uniform)
    else:
        one = name != 'w' and _entry(name, kind)[0] == 'one'
        before, n_edge, lead = len(setting.order) + len(setting.W), 0 if one else 1, 0 if one else int(uniform)
    rule = _leg_rule(name, kind)

    def out(x):
        xnp, _, _ = get_backend(False, is_jax_ndarray(x))
        base = lead + before
        for j in reversed(range(nl)):
            leg = setting.legs[j][0]
            if rule[leg] == 'summed':
                x = xnp.sum(x, axis=base + j)
            elif rule[leg] == 'constant':
                x = x[(slice(None),) * (base + j) + (0,)]
        kept = [leg for leg, _ in setting.legs if rule[leg] == 'carried']
        n = np.ndim(x)
        to = [n - 1 if leg == 'R' else n - 1 - n_edge - ('R' in kept) for leg in kept]
        return xnp.moveaxis(x, [base + j for j in range(len(kept))], to) if kept else x
    return _each_array(value, out)


def _legs_in(
        value:    typ.Any,                  # of the type of z, as given: its legs in place
        setting:  _Setting,                 # the call's, with W the samples and its open legs
        lead:     int,                      # 1 for a packed probe object (the mode axis), else 0
) -> typ.Any:                               # the legs innermost in W, as the engine runs them
    '''An object of the type of ``z`` (``y``, the full weight, a held value) with its open legs moved in among the
    samples: the inverse of :py:func:`_legs_out` for a variable that carries both legs.'''
    if not setting.legs or value is None or (not isinstance(value, (tuple, list)) and np.ndim(value) == 0):
        return value
    nl, n_edge = len(setting.legs), 1 if setting.kind == 'probe' else 0
    base = lead + len(setting.order) + len(setting.W)

    def into(x):
        xnp, _, _ = get_backend(False, is_jax_ndarray(x))
        x = xnp.asarray(x)
        n, open_right = np.ndim(x), 'R' in dict(setting.legs)
        place = {'L': n - 1 - n_edge - open_right,      # the left leg: just before the value's own axes
                 'R': n - 1}                            # the right leg: after them, last
        return xnp.moveaxis(x, [place[leg] for leg, _ in setting.legs], [base + j for j in range(nl)])
    return _each_array(value, into)


#####################################################
########    Running the rows    #####################
#####################################################

@functools.lru_cache(maxsize=None)
def _site_body(
        step_name:  str,
        lens:       contractions.GroupLengths,
        order:      typ.Tuple[int, ...],
        form:       str,
        keep_W:     typ.Optional[bool] = None,  # a block row's flag; None for any other row (not passed)
):
    '''The map body of a site step: one stable object per statics (scan and map bodies close over hashable
    statics only: the record, the box, the form and a block's ``keep_W``, nothing per site).'''
    statics = dict(lens=lens, order=order, form=form) if keep_W is None else dict(lens=lens, order=order, form=form,
                                                                                    keep_W=keep_W)
    def body(x):
        return (getattr(sampling_steps, step_name)(*x, **statics),)
    return body


@functools.lru_cache(maxsize=None)
def _sweep_body(step_name: str, lens: contractions.GroupLengths, order: typ.Tuple[int, ...], form: str):
    '''The scan body of a sweep step: the carry first, then the site's arrays.'''
    def body(carry, x):
        new = getattr(sampling_steps, step_name)(carry, *x, lens=lens, order=order, form=form)
        return new, (new,)
    return body


def _with_end(
        bonds:     Annotated[RaggedOrUniform, Spec(len='d', elm_shape='stack+(s[i],)')],  # the d bonds a sweep made
        start:     Annotated[NDArray, Spec(shape='stack+(t,)')],                          # its start value
        at_start:  bool,                                                                  # True: the start is bond 0 (a
                                                                                          #   left sweep); False: bond d
) -> Annotated[RaggedOrUniform, Spec(len='d+1', elm_shape='stack+(r[i],)')]:  # the d + 1 bonds: r = (t,)+s, or s+(t,)
    '''The one place a sweep's result is joined to its start value.'''
    return xprepend(start, bonds) if at_start else xappend(bonds, start)


def _at_sites(name: str, value: typ.Any, d: int) -> typ.Any:
    '''What a site op reads of a variable at the sites 0 .. d-1: a bond variable at the bond its letter says.'''
    if _table_name(name) in _SHAPES and _SHAPES[_table_name(name)][0] == 'bond':
        offset = _BOND_OFFSET[_letter(name)]
        return value[offset:offset + d]
    return value


def _run(
        rule:     Rule,
        values:   typ.Dict[str, typ.Any],   # every variable made or held so far, the stores and the arguments
        lens:     contractions.GroupLengths,
        setting:  _Setting,
        form:     str,
        dtype:    typ.Any,
        xnp, xmap, xscan,
) -> typ.Any:
    driver, step_name = rule.step
    args = [values[name] for name in rule.reads]
    order = setting.order
    if driver == 'whole':
        return getattr(sampling_steps, step_name)(*args, lens=lens, order=order, form=form, kind=setting.kind)
    per_site = tuple(_at_sites(name, arg, setting.d) for name, arg in zip(rule.reads, args))
    if driver == 'site':
        keep_W = setting.keep_W if _is_block(rule.name, setting.kind) else None     # a block row: summed or not
        return xmap(_site_body(step_name, lens, order, form, keep_W), per_site)[0]
    store = args[0]                                         # a sweep's first read: the TT store it sweeps through
    at_start = driver == 'left'
    size = np.shape(store[0])[-3] if at_start else np.shape(store[-1])[-1]
    stacks = setting.W + (setting.K if rule.carries_K else ()) + tuple(np.shape(store[0])[:-3])     # W + [K] + C
    if rule.start == _ZEROS:                                # the three forms, checked at import
        start = sampling_steps.start_zeros(setting.box, setting.W, stacks[len(setting.W):], size, dtype, xnp)
    elif len(rule.start) == 1:                              # (b,): the boundary vector of the sweep's end
        start = sampling_steps.start_vector(values[rule.start[0]], setting.box, stacks, size, lens, dtype, xnp)
    else:                                                   # (node, b): a node times it
        start = sampling_steps.start_seeded(values[rule.start[0]], values[rule.start[1]], lens, size, xnp)
    if setting.masks is not None:                           # uniform: the start on the real slots of the end bond only
        bond = setting.masks[_STORE_FAMILY[rule.reads[0]]][0 if at_start else -1]       # C+(size,)
        start = start * bond.reshape((1,) * (np.ndim(start) - bond.ndim) + bond.shape)
    body = _sweep_body(step_name, lens, order, form)
    if at_start:
        _, (bonds,) = xscan(body, start, per_site)
        return _with_end(bonds, start, at_start=True)
    _, (bonds,) = xscan(body, start, tuple(arg[::-1] for arg in per_site))
    return _with_end(bonds[::-1], start, at_start=False)


def _leaves(value: typ.Any) -> typ.List[typ.Any]:
    '''The arrays of a value: an array, or nested tuples and lists of them; ``None`` has none.'''
    if value is None:
        return []
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in _leaves(item)]
    return [value]


def _cast(value: typ.Any, dtype: typ.Any, xnp) -> typ.Any:
    '''An array, or nested tuples and lists of them, cast to ``dtype`` by ``xnp``.'''
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return tuple(_cast(item, dtype, xnp) for item in value)
    return xnp.asarray(value, dtype=dtype)


#####################################################
########    The uniform layout    ###################
#####################################################
# A uniform call masks once on entry, every input with the masks of the object it is defined at, and re-masks the
# core-shaped outputs on exit; the steps between see no mask. The masks are host numpy, static structure, never
# traced (docs/contributor/uniform_pytree_composition.md). A family is a mask over one kind of edge: 'down', 'up'
# (the Tucker edges, (d,)+C+(n,)), 'left', 'right' (the bonds, (d+1,)+C+(r,)), 'G' (the bonds of the point's TT cores:
# 'left' at bonds 0 .. d-1 and 'right' at bond d, both padded to the wider of the two), and 'N' (the mode axis, (d, N),
# from the static shape). On a corewise point (B, G) the up family is the down one and the right and G the left one.

# The masks of each input, one per trailing (core) axis: (family, part), the part of a bond family 'lo' (bonds
# 0 .. d-1, the left leg of a TT core) or 'hi' (bonds 1 .. d); a site family whole. Every Tucker-shaped input has the
# shape mask on N beside its rank mask (the coordinate masks are rank masks only).
_TUCKER = (('down', None), ('N', None))
_UNIFORM_MASKS = {
    'D': _TUCKER, 'D_dot': _TUCKER,
    'U': (('left', 'lo'), ('up', None), ('right', 'hi')),
    'L': (('left', 'lo'), ('down', None), ('left', 'hi')),
    'G': (('G', 'lo'), ('down', None), ('G', 'hi')), 'G_dot': (('G', 'lo'), ('down', None), ('G', 'hi')),
    'R': (('right', 'lo'), ('down', None), ('right', 'hi')),
    'V': (('up', None), ('N', None)), 'Vc': (('up', None), ('N', None)),
    'H': (('left', 'lo'), ('down', None), ('right', 'hi')),
    'w': (('N', None),), 'y': (('N', None),), 'full_weight': (('N', None),),
}
# A variable's mask, by the size of its table entry: a bond, site or mode variable over its edge; a block over the
# axes of the core it stands for ('V' and 'VD' with the shape mask on N).
_SIZE_MASKS = {
    'rL': (('left', None),), 'rR': (('right', None),), 'rG': (('G', None),), 'nD': (('down', None),),
    'nU': (('up', None),), 'N': (('N', None),),
    'V': _UNIFORM_MASKS['V'], 'H': _UNIFORM_MASKS['H'], 'VD': _TUCKER, 'HG': _UNIFORM_MASKS['G'],
}
_STORE_FAMILY = {'L': 'left', 'R': 'right', 'G': 'G'}   # the bond family of the store a sweep goes through


def _families(
        frame: typ.Tuple,  # (D, U, L, R, shape, masks) or (B, G, shape, masks)
) -> typ.Dict[str, NDArray]:                # the mask families, host numpy
    """The mask families of a uniform frame or point, checked to be concrete (a traced mask raises)."""
    if len(frame) == 6:
        shape, (down, up, left, right) = frame[4], frame[5]
    else:
        shape, (down, left) = frame[2], frame[3]
        up, right = down, left
    require_concrete_masks(down, up, left, right)
    width = np.shape(left)[-1]                                  # the point's cores G, read in L's padded width
    fit = lambda mask: np.pad(np.asarray(mask, dtype=bool), [(0, 0)] * (np.ndim(mask) - 1)
                              + [(0, max(width - np.shape(mask)[-1], 0))])[..., :width]
    G = np.concatenate([fit(left[:-1]), fit(right[-1:])], axis=0)
    return dict(down=down, up=up, left=left, right=right, G=G,
                N=prefix_mask(np.asarray(shape), np.shape(frame[0])[-1]))


def _masked(
        x:      Annotated[NDArray, Spec(shape='(l,)+stack+core')],  # l = d or d+1; stack ends in C; core: one axis per
                                                                    #   entry of spec
        spec:   Tuple,                                              # one (family, part) per trailing core axis
        masks:  Dict[str, NDArray],                                 # the families, host numpy
) -> Annotated[NDArray, Spec(shape='(l,)+stack+core')]:  # x masked: x's dtype and array module
    """``x`` masked by the masks of ``spec``, each a host array ``(lead,) + C + (size,)`` (``N``'s with no ``C``)
    placed on its axis, right-aligned against the stacks so that a ``W`` or ``K`` before ``C`` broadcasts, and their
    AND formed on the host. The result has ``x``'s dtype and array module. No mask, no change."""
    if not spec:
        return x
    n_core = len(spec)
    n_stack = np.ndim(x) - 1 - n_core
    total = None
    for j, (family, part) in enumerate(spec):
        mask = np.asarray(masks[family], dtype=bool)     # host bool, for the AND (a 0/1 float mask runs, as before)
        mask = mask[:-1] if part == 'lo' else (mask[1:] if part == 'hi' else mask)
        stack = mask.shape[1:-1]
        mask = mask.reshape(mask.shape[:1] + (1,) * (n_stack - len(stack)) + stack + (1,) * j + mask.shape[-1:]
                            + (1,) * (n_core - 1 - j))
        total = mask if total is None else total & mask
    xnp, _, _ = get_backend(False, is_jax_ndarray(x))
    x = xnp.asarray(x)
    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))


def _mask_variable(
        name:     str,
        value:    typ.Any,                  # a variable of the uniform layout, or a pair of blocks
        setting:  _Setting,
) -> typ.Any:
    """A variable, a block or a pair of blocks masked by its table entry; ``'w'`` (the sample as read,
    or the entries kind's one-hot vectors) on ``N``; a variable of no index or with no padded axis (the apply kind's
    ``z``, ``f``, the sums) as it is."""
    if name == 'w':
        return _masked(value, _UNIFORM_MASKS['w'], setting.masks)
    if name in ('g', 'JtJp', 'Kp'):
        blocks = {'g': ('V_tilde', 'H_tilde'), 'JtJp': (_twin('V_tilde'), _twin('H_tilde')),
                  'Kp': ('V_tilde_dot', 'H_tilde_dot')}[name]
        return tuple(_mask_variable(block, part, setting) for block, part in zip(blocks, value))
    if name in ('f', 'r_block_sumsq', 'Jp_norm_sq') or _table_name(name) not in _SHAPES:
        return value
    index, _, size = _entry(name, setting.kind, setting.frame_dot)
    if index == 'one':
        return value
    return _masked(value, _SIZE_MASKS[size], setting.masks)


def _uniform_index(
        index:  Annotated[NDArray, Spec(tags='int', shape='(d,)+W')],       # the entries kind's grid points
        shape:  Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],  # the real mode sizes
) -> Annotated[NDArray, Spec(tags='int', shape='(d,)+W')]:  # the index, a negative one wrapped by its real N[i]
    """The entries kind's index on a padded ``D``: one array whose dtype is integer and not bool, else a
    ``ValueError`` (a bool array would be read as 0 and 1; only the dtype is read, so this holds under ``jax.jit``).
    A tuple or a list is refused before this (:py:func:`_require_uniform_engine_arguments`): one array has one
    dtype. As on the ragged layout, a numpy index outside ``[-N_i, N_i)`` raises an ``IndexError`` (on the
    padded layout it would read a masked column, a silent zero), and a negative one counts from ``N_i``, not from the
    padded ``N``. A jax index (maybe traced) cannot be checked for its range: one out of range reads a zero column."""
    dtype = np.dtype(index.dtype)                                                       # the dtype only: under jit too
    if not np.issubdtype(dtype, np.integer):                                            # bool is not an np.integer
        raise ValueError('sampling_variables: the entries index must be an integer array; got dtype %s' % dtype)
    sizes = np.asarray(shape).reshape((len(shape),) + (1,) * (np.ndim(index) - 1))
    if not is_jax_ndarray(index):
        array = np.asarray(index)
        bad = (array >= sizes) | (array < -sizes)
        if bad.any():
            mode = int(np.argwhere(bad)[0][0])
            raise IndexError('sampling_variables: index %d is out of range for mode %d of size %d'
                             % (int(array[bad][0]), mode, int(shape[mode])))
        return np.where(array < 0, array + sizes, array)
    import jax.numpy as jnp
    return jnp.where(index < 0, index + sizes, index)


#####################################################
########    The engine    ###########################
#####################################################

def _closure_facts(
        kind:             str,
        frame:            typ.Tuple,
        want:             typ.Sequence[str],
        order:            typ.Any,
        y:                typ.Any,
        coordinates:      typ.Any,
        core_directions:  typ.Any,
        centers:          typ.Any,
        held:             typ.Any,
) -> typ.Tuple:                             # (order, want, uniform, call, held_names, w_given, rules)
    '''The facts of a call that decide what it computes, and its closure: the one reading shared by
    :py:func:`sampling_variables` and :py:func:`computed_names`, so the two cannot diverge. It checks what can be
    checked from the arguments' presence and the frame's structure (the kind, the jet shape, ``want``'s type and names,
    ``held``'s type, the frame's form, a direction's form and centers on a corewise point, the form of ``centers``,
    and a wanted name's missing argument, from the closure) and reads no array.'''
    if kind not in _KINDS:
        raise ValueError('sampling_variables: unknown sampling kind %r; expected one of %s' % (kind, _KINDS))
    order = contractions._read_order(order, 'sampling_variables')
    if kind == 'entries' and order != ():
        raise ValueError('sampling_variables: the entries kind has no jets: its order is (), got %r' % (order,))
    if isinstance(want, str):
        raise TypeError('sampling_variables: want is a sequence of names, not one name; got %r' % (want,))
    want = tuple(want)
    if held is not None and not isinstance(held, HeldVariables):
        raise TypeError('sampling_variables: held is a HeldVariables or None; got a %s' % type(held).__name__)
    layout, call_name = frame_form(frame)               # the layout and the call type, from the frame's structure
    uniform, call = layout == 'uniform', '_' + call_name
    if call == '_corewise' and coordinates is not None:
        raise ValueError('sampling_variables: a corewise point has one form of a direction, the raw one: pass it as '
                         'core_directions, not coordinates')
    if call == '_corewise' and centers is not None:
        raise ValueError('sampling_variables: a corewise point is given its own cores; centers are for a frame')
    if centers is not None and (not isinstance(centers, (tuple, list)) or len(centers) != 2):
        raise TypeError('sampling_variables: centers is the pair (Vc, Hc), the Tucker and the TT centers; got %s'
                        % packing._given(centers))
    names = _names(kind, call)
    unknown = [name for name in want if name not in names]
    if unknown:
        zero = [name for name in unknown if name in _ZERO_NAMES.get(kind, ())]
        why = (' (%s %s zero for the %s kind: %s)' % (', '.join(map(repr, zero)), 'is' if len(zero) == 1 else 'are',
                                                       kind, _ZERO_REASON[kind])) if zero else ''
        raise ValueError('sampling_variables: unknown variable %s for the %s kind on a %s call%s; the names are %s'
                         % (', '.join(map(repr, unknown)), kind, call.lstrip('_'), why, ', '.join(names)))
    given = {'y': y, 'centers': centers, 'coordinates': coordinates, 'core_directions': core_directions}
    held_names = frozenset(held.keys()) if held is not None else frozenset()
    present = (frozenset(name for name, value in given.items() if value is not None) | {call}
               | ({_HELD_JP} if 'Jp' in held_names else frozenset())
               | ({_HELD_SEED} if 'JtJp_seed' in held_names else frozenset()))
    w_given = 'w' not in _made(_GRAPHS[kind, call])    # probe, apply: 'w' is the sample as given, no row
    rules = _closure(kind, tuple(name for name in want if not (name == 'w' and w_given)), held_names, present)
    return order, want, uniform, call, held_names, w_given, rules


def frame_shape(
        frame:  typ.Tuple,                  # any of the four forms (frame_form)
) -> typ.Tuple[int, ...]:                   # the mode sizes (N_0, ..., N_(d-1))
    '''The mode sizes ``(N_0, ..., N_(d-1))`` of the tensors a frame (or a corewise point) is for, for any of its four
    forms (:py:func:`frame_form`): read off the last axis of each Tucker core on the ragged layout, and on the
    uniform layout the static ``shape`` element (the second to last; the supercore's ``N`` is a padded width, not a
    mode size). It raises as :py:func:`frame_form` does.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.sampling_variables import frame_shape
    >>> B = (np.ones((2, 4)), np.ones((2, 5)))
    >>> G = (np.ones((1, 2, 2)), np.ones((2, 2, 1)))
    >>> frame_shape((B, G)), frame_shape((B, G, G, G))
    ((4, 5), (4, 5))
    >>> Bsc, Gsc = np.ones((2, 2, 6)), np.ones((2, 2, 2, 2))        # supercores padded to N = 6
    >>> frame_shape((Bsc, Gsc, (4, 5), None)), frame_shape((Bsc, Gsc, Gsc, Gsc, (4, 5), None))
    ((4, 5), (4, 5))
    '''
    layout, _ = frame_form(frame)
    if layout == 'uniform':
        return tuple(int(n) for n in frame[-2])
    return tuple(int(np.shape(core)[-1]) for core in frame[0])


def frame_stack_shape(
        frame:  typ.Tuple,                  # any of the four forms (frame_form)
) -> typ.Tuple[int, ...]:                   # C, the stack of base points
    '''The stack of base points ``C`` of a frame or a corewise point, for any of its four forms (:py:func:`frame_form`):
    the leading axes of the first Tucker core (``D[0]``, or ``B[0]`` of a point) on the ragged layout, the axes after
    the mode axis of the Tucker supercore on the uniform one; Python ints. It raises as :py:func:`frame_form` does.
    With :py:func:`frame_shape` it is what the data checkers of :py:mod:`~t3toolbox.backend.sampling.packing` need from a
    frame, and with :py:func:`frame_padded_width` what the packers need of a uniform one. The data and the full weight
    cannot give ``C``: shared by the stack, their ``C`` axes may be 1.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.sampling_variables import frame_stack_shape
    >>> B = (np.ones((5, 2, 4)), np.ones((5, 2, 5)))                # C = (5,)
    >>> G = (np.ones((5, 1, 2, 2)), np.ones((5, 2, 2, 1)))
    >>> frame_stack_shape((B, G)), frame_stack_shape((B, G, G, G))
    ((5,), (5,))
    >>> Bsc, Gsc = np.ones((2, 5, 2, 6)), np.ones((2, 5, 2, 2, 2))  # supercores: d leads, then C
    >>> frame_stack_shape((Bsc, Gsc, (4, 5), None))
    (5,)
    '''
    layout, _ = frame_form(frame)
    if layout == 'uniform':
        return tuple(int(n) for n in np.shape(frame[0])[1:-2])
    return tuple(int(n) for n in np.shape(frame[0][0])[:-2])


def frame_padded_width(
        frame:  typ.Tuple,                  # a uniform frame (D, U, L, R, shape, masks) or point (B, G, shape, masks)
) -> int:                                   # N, the padded width of the supercores' mode axis, >= max(shape)
    '''The padded width ``N`` of a uniform frame or point: the last axis of its Tucker supercore, to which every
    per-mode object of the uniform layout is packed (``N >= max(shape)``; a uniform tensor may be padded wider than its
    largest mode). With :py:func:`frame_shape` and :py:func:`frame_stack_shape` it is what a backend user needs to
    check and pack data for a frame: :py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` ``(ww,
    N=frame_padded_width(frame))``. A ragged frame or point has no padded width (its per-mode objects are never
    packed): a ``TypeError``. Anything else raises as :py:func:`frame_form` does. A Python int, read from a static
    shape, so it runs under ``jax.jit``.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.sampling_variables import frame_padded_width
    >>> Bsc, Gsc = np.ones((2, 2, 6)), np.ones((2, 2, 2, 2))        # supercores padded to N = 6
    >>> frame_padded_width((Bsc, Gsc, (4, 5), None)), frame_padded_width((Bsc, Gsc, Gsc, Gsc, (4, 5), None))
    (6, 6)
    >>> B, G = (np.ones((2, 4)), np.ones((2, 5))), (np.ones((1, 2, 2)), np.ones((2, 2, 1)))
    >>> frame_padded_width((B, G))                                  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: frame_padded_width: a ragged frame or point has no padded width ...
    '''
    layout, _ = frame_form(frame)
    if layout != 'uniform':
        raise TypeError('frame_padded_width: a ragged frame or point has no padded width (its per-mode objects are '
                        'tuples or lists of d arrays, never packed); got a ragged one (tuples of cores)')
    return int(np.shape(frame[0])[-1])


def computed_names(
        kind:              str,                              # 'probe' | 'apply' | 'entries'
        frame:             typ.Tuple,                        # any of the four forms (frame_form)
        sample:            typ.Any,                          # accepted and not read (None allowed)
        want:              typ.Sequence[str],                # variable names
        order:             typ.Tuple[int, ...] = (),
        y:                 typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
                                                             # presence only
        block_weight:      typ.Optional[typ.Union[NDArray, float]] = None,   # not read
        full_weight:       typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
                                                             # not read
        coordinates:       typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # presence only
        core_directions:   typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # presence only
        centers:           typ.Optional[typ.Tuple] = None,   # presence only
        sum_over_samples:  bool = True,                      # not read
        held:              typ.Optional[HeldVariables] = None,   # its filled slots

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # not read
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # not read
) -> typ.FrozenSet[str]:                                     # the public names the call would compute
    '''The names of the variables a call of :py:func:`sampling_variables` with these arguments would compute: a pure
    query, which computes nothing. Its arguments are exactly an engine call's, so ``computed_names(*args, **kwargs)``
    and ``sampling_variables(*args, **kwargs)`` take the same ones.

    It reads the facts the engine reads, through the engine's own reading and its cached closure: which of ``y``,
    ``centers``, ``coordinates`` and ``core_directions`` are given (presence only, never the values), the call type
    of the frame (:py:func:`frame_form`), and ``held``'s filled slots. The sample, the two weights, the jet sizes
    and every value are not read. It raises where the engine raises on those facts, with the engine's messages.

    It returns the **public** names (the graph's private nodes are internals), as a ``frozenset``. A name that
    ``held`` fills is not in it, wanted or not: the engine reuses it and does not compute it. The sample ``'w'`` is not
    in it either. A route is chosen from the call's facts, never from ``want``, so wanting a name the call computes
    anyway adds no work: an oracle that holds what is free adds to ``want`` the names it would like to hold that this
    returns.

    Examples
    --------
    A line search asks for ``f`` alone, a gradient step for ``f`` and ``g``; the second computes more:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> from t3toolbox.backend.sampling.sampling_variables import computed_names, sampling_variables, HeldVariables
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> ww, y = ([np.random.randn(3, N) for N in x.shape] for _ in range(2))
    >>> line_search = computed_names('probe', frame, ww, ('f',), y=y, centers=centers)
    >>> sorted(line_search)
    ['eta', 'f', 'mu', 'nu', 'r', 'xi', 'z']
    >>> sorted(computed_names('probe', frame, ww, ('f', 'g'), y=y, centers=centers) - line_search)    # what g adds
    ['H_tilde', 'V_tilde', 'g', 'mu_tilde', 'nu_tilde', 'w_tilde', 'xi_tilde']

    The pattern of an oracle that holds what is free: one dictionary of arguments for both calls, the hold-list names
    the call computes anyway added to ``want``, and split off:

    >>> args = dict(y=y, centers=centers)
    >>> hold = ('xi', 'mu', 'nu', 'eta', 'r')
    >>> want = ('f',)
    >>> extras = tuple(n for n in hold if n in computed_names('probe', frame, ww, want, **args) and n not in want)
    >>> *values, = sampling_variables('probe', frame, ww, want + extras, **args)
    >>> held = HeldVariables(**dict(zip(extras, values[len(want):])))
    >>> print(extras, held.keys())
    ('xi', 'mu', 'nu', 'eta', 'r') ('xi', 'mu', 'nu', 'eta', 'r')
    '''
    rules = _closure_facts(kind, frame, want, order, y, coordinates, core_directions, centers, held)[-1]
    return frozenset(rule.name for rule in rules if not rule.name.startswith('_'))


def frame_form(
        frame:  typ.Tuple,                  # (D, U, L, R) or (B, G); uniform: + (shape, masks) after the cores
) -> typ.Tuple[
        str,                                # the layout: 'ragged' | 'uniform'
        str,                                # the call: 'manifold' (a frame) | 'corewise' (a point)
]:
    '''The form of a frame: its layout and the call it makes, read from its structure alone.

    The layout first, from the type of ``frame[0]`` (a tuple of cores on the ragged layout, a supercore on the uniform
    one), then the count: a ragged frame has four stores ``(D, U, L, R)`` and a corewise point two ``(B, G)``; a
    uniform frame six elements ``(D, U, L, R, shape, masks)`` and a uniform point four ``(B, G, shape, masks)``. **A
    count of four is a ragged frame or a uniform point**, which only the layout tells apart. The engine reads a frame
    with this function, and so should an oracle that passes a direction in the form the call takes (on a corewise
    point, as ``core_directions``). Anything else raises a ``ValueError``.

    **Then each store's container**, the first excepted (it gave the layout): on the uniform layout every other store
    is one array (a list or a tuple of padded slices, or of ragged cores, is a ``TypeError`` naming ``np.stack`` and
    the converter of a whole ragged frame or point); on the ragged layout a tuple or a list (one array is a
    ``TypeError`` naming ``tuple(...)`` and the converter of a whole uniform frame or point). Every reader of a frame
    calls this first, so a mixed frame is refused before any shape is read.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.sampling_variables import frame_form
    >>> B, G = (np.ones((2, 4)),), (np.ones((1, 2, 1)),)
    >>> frame_form((B, G)), frame_form((B, G, G, G))
    (('ragged', 'corewise'), ('ragged', 'manifold'))
    >>> frame_form((np.ones((1, 2, 4)), np.ones((1, 1, 2, 1)), (4,), None))      # four elements, uniform: a point
    ('uniform', 'corewise')
    '''
    if not isinstance(frame, (tuple, list)) or not frame:
        raise ValueError('sampling_variables: the frame is a tuple of stores; got a %s' % type(frame).__name__)
    uniform = is_ndarray(frame[0])                      # the layout first, then the count
    counts = {(False, 2): 'corewise', (False, 4): 'manifold', (True, 4): 'corewise', (True, 6): 'manifold'}
    if (uniform, len(frame)) not in counts:
        raise ValueError('sampling_variables: a ragged frame has four stores (D, U, L, R), or a corewise point two '
                         '(B, G); a uniform frame six elements (D, U, L, R, shape, masks), or a uniform point four '
                         '(B, G, shape, masks); got %d on the %s layout'
                         % (len(frame), 'uniform' if uniform else 'ragged'))
    manifold = counts[uniform, len(frame)] == 'manifold'
    names = ('D', 'U', 'L', 'R') if manifold else ('B', 'G')
    for name, store in zip(names[1:], frame[1:len(names)]):     # the first store gave the layout: each other one's form
        if uniform and not is_ndarray(store):
            raise TypeError("sampling_variables: a uniform %s are supercores, one array each (its layout is read off "
                            "the first, %s); got %s as %s; stack padded slices with np.stack(%s), and convert a "
                            "ragged %s whole with %s"
                            % ("frame's stores" if manifold else "point's cores", names[0], name,
                               packing._given(store), name, 'frame' if manifold else 'point',
                               'ufv_conversions.t3frame_to_ut3frame' if manifold else 'ut3_conversions.t3_to_ut3'))
        if not uniform and not isinstance(store, (tuple, list)):
            raise TypeError("sampling_variables: a ragged %s are tuples or lists of d cores (its layout is read off "
                            "the first, %s); got %s as %s; for d cores of one shape pass tuple(%s), and convert a "
                            "uniform %s whole with %s"
                            % ("frame's stores" if manifold else "point's cores", names[0], name,
                               packing._given(store), name, 'frame' if manifold else 'point',
                               'ufv_conversions.ut3frame_to_t3frame' if manifold else 'ut3_conversions.ut3_to_t3'))
    return ('uniform' if uniform else 'ragged'), counts[uniform, len(frame)]


def _require_layout(
        frame:     typ.Tuple,               # a frame or a point, as the function was given it
        layout:    str,                     # 'ragged' | 'uniform': the layer of the function
        function:  str,                     # the function, 't3_probe', for the message
        twin:      str,                     # its twin of the other layer, 'ut3_sampling.ut3_probe'
) -> None:
    '''The layer of a sampling function, fixed: ``frame_form(frame)[0]`` must be ``layout``, else a ``TypeError``
    naming the twin. The engine serves both layers and reads the layer off the frame; each typed function on top of it
    is one layer's, and calls this first, with its twin's name written out.'''
    if frame_form(frame)[0] == layout:
        return
    if layout == 'ragged':
        raise TypeError("%s is the ragged layer's function: its point or frame is tuples of cores (a "
                        "TuckerTensorTrain's .data, a T3Frame's); got a uniform one (supercores); for a uniform object "
                        'call %s' % (function, twin))
    raise TypeError("%s is the uniform layer's function: its point or frame is supercores (a "
                    "UniformTuckerTensorTrain's .data, a UT3Frame's); got a ragged one (tuples of cores); for a ragged "
                    'object call %s' % (function, twin))


def _require_ragged_engine_sample(
        kind:    str,                                    # 'probe' | 'apply' | 'entries'
        sample:  typ.Union[                              # ww: the input jets, len=d, elm_shape=F_in_i+W+(Ni,);
                     typ.Sequence[typ.Union[             #   entries: index^d, len=d, elm_shape=W; a member an array,
                         NDArray,                        #   an integer or a (nested) list (its members are not read
                         numbers.Integral,               #   here); one array: refused
                         typ.Sequence]],
                     NDArray,
                 ],
        d:       int,                                    # the frame's number of modes
        order:   typ.Tuple[int, ...],                    # the jet shape, m = len(order): the words for a number
) -> None:
    '''The sample on a ragged frame, as the engine reads it on entry: a tuple or a list (one array, packed, is a
    ``TypeError`` naming the fix), and an entries index of ``d`` members (a ``ValueError``); the input jets' members by
    ``packing._is_member`` (a ``TypeError``), and a member with no axis, a number, in the words of the engine's rank
    check of an input (a ``ValueError``); the entries index's after (``packing._require_index_members``). Also
    called by :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresOracle.query` for the sums of the data it
    computes without the engine, so that a batch is refused alike whatever is asked of it. Not to be confused with
    the parse of the data checkers of ``packing``, in their words and with no count.'''
    if packing._form(sample) != 'ragged':
        if kind == 'entries':
            raise TypeError('sampling_variables: on a ragged frame the entries index is a tuple or a list of %d '
                            "integer arrays, each of shape W (numpy's multi-index); for one array of shape (d,)+W, "
                            'pass tuple(index); got %s' % (d, packing._given(sample)))
        raise TypeError('sampling_variables: on a ragged frame the input jets are a tuple or a list of %d arrays, one '
                        'per mode%s' % (d, packing._ragged_refusal_end(sample)))
    if kind == 'entries' and len(sample) != d:
        raise ValueError('sampling_variables: the entries index has one member per mode, d = %d; got %d'
                         % (d, len(sample)))
    if kind != 'entries':                               # the input jets' members, by the layer's rule (F6)
        for i, w in enumerate(sample):
            if not packing._is_member(w):
                raise TypeError('sampling_variables: every input is one array (numpy or jax); w[%d] is a %s'
                                % (i, type(w).__name__))
            if np.ndim(w) == 0:                         # a number: the words of _check_stacks' rank check
                raise ValueError('sampling_variables: every input must have the sample stack W, read off w[0]: w[%d] '
                                 'has shape (), where W = %s, so %d jet axes, W and the mode edge are expected'
                                 % (i, tuple(np.shape(sample[0])[len(order):-1]), len(order)))


# The core axes of a direction, in the words of the refusal of a ragged one on a uniform frame.
_DIRECTION_CORES = {'V': '(nU,N)', 'H': '(rL,nD,rR)', 'D_dot': '(nD,N)', 'G_dot': '(rG,nD,rG)', 'Vc': '(nU,N)',
                    'Hc': '(rL,nD,rR)'}


def _require_uniform_engine_arguments(
        kind:             str,                  # 'probe' | 'apply' | 'entries'
        frame:            typ.Tuple,            # a uniform frame or point: its padded width N, for the fixes
        sample:           typ.Any,              # as given, to be refused if it is not one array
        order:            typ.Tuple[int, ...],  # read: the jet shape, m = len(order)
        y:                typ.Any = None,       # as given, or None
        full_weight:      typ.Any = None,       # as given, or None
        centers:          typ.Any = None,       # (Vc, Hc) as given, or None
        coordinates:      typ.Any = None,       # (V, H) as given, or None
        core_directions:  typ.Any = None,       # (D_dot, G_dot) as given, or None
        held:             typ.Optional[HeldVariables] = None,
) -> None:
    '''The arguments on a uniform frame, as the engine reads them on entry, before any shape is read: every per-mode
    argument one array (the sample; a probe ``y`` and full weight; a held variable of the type of ``z``) and every
    direction and center one supercore, else a ``TypeError`` naming the packer with the frame's padded width, or the
    converters for a direction, with the frame's widths (``packing._packed_refusal_end``: the frontend's
    ``PackedVectors`` is told its ``.array``); then the packed sample's rank, the mode axis, the jet axes and the edge
    at least (a ``ValueError``).
    Also called by :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresOracle.query` for the sums of the data it computes
    without the engine, with the sample alone, as :py:func:`_require_ragged_engine_sample` is on a ragged frame.'''
    N, m, end = frame_padded_width(frame), len(order), packing._packed_refusal_end
    if packing._form(sample) != 'uniform':
        if kind == 'entries':
            raise TypeError('sampling_variables: on a uniform frame the entries index is one integer array, (d,)+W'
                            + end(sample, "pack numpy's multi-index with packing.pack_index(index)"))
        raise TypeError('sampling_variables: on a uniform frame the input jets are one packed array, (d,)+F_in+W+(N,)'
                        + end(sample, 'pack them once with packing.pack_vectors(ww, N=%d%s)'
                              % (N, ', len_P=%d' % m if order else '')))
    if kind == 'probe':
        for what, name, given in (('y', 'y', y), ('the full weight', 'full_weight', full_weight)):
            if given is not None and packing._form(given) != 'uniform':
                raise TypeError('sampling_variables: on a uniform frame %s of the probe kind is one packed array, '
                                '(d,)+F+W+C+(N,)%s' % (what, end(given, 'pack it with packing.pack_vectors(%s, N=%d)'
                                                                   % (name, N))))
    for name in (() if held is None else held.keys()):     # a held variable of the type of z, likewise
        if _per(name, kind) == 'mode' and packing._form(held[name]) != 'uniform':
            word = 'c' if name in ('JtJp_seed', 'w_tilde') else name    # a transpose or a Hessian holds its c there
            raise TypeError('sampling_variables: on a uniform frame the held %s is one packed array, '
                            '(d,)+F+W+[K]+C+(N,)%s'
                            % (name, end(held[name], 'pack it with packing.pack_vectors(%s, N=%d)' % (word, N))))
    manifold = len(frame) == 6
    widths = dict(N=N, nD=np.shape(frame[0])[-2], nU=np.shape(frame[1 if manifold else 0])[-2],
                  rL=np.shape(frame[2 if manifold else 1])[-3], rR=np.shape(frame[3 if manifold else 1])[-3])
    widths['rG'] = widths['rL']
    for names, given, fix in ((('V', 'H'), coordinates, "a UT3Tangent's .coordinates is (V, H), and "
                               'ufv_conversions.t3coordinates_to_ut3coordinates(coordinates, N=%(N)d, nD=%(nD)d, '
                               'nU=%(nU)d, rL=%(rL)d, rR=%(rR)d) converts ragged coordinates at this frame\'s widths'
                               % widths),
                              (('D_dot', 'G_dot'), core_directions, "a uniform tensor's .data[:2] is (D_dot, G_dot), "
                               'and ut3_conversions.t3_to_ut3(direction, N=%(N)d, n=%(nD)d, r=%(rG)d) converts a '
                               "ragged one at this frame's widths" % widths),
                              (('Vc', 'Hc'), centers, "a UT3BasePoint's .centers is (Vc, Hc), and "
                               'ufv_conversions.t3coordinates_to_ut3coordinates(centers, N=%(N)d, nD=%(nD)d, '
                               'nU=%(nU)d, rL=%(rL)d, rR=%(rR)d) converts ragged centers at this frame\'s widths'
                               % widths)):
        what, stack = ('the center', 'C') if names[0] == 'Vc' else ('the direction', 'K+C')
        for name, supercore in zip(names, () if given is None else given):
            if packing._form(supercore) != 'uniform':
                raise TypeError('sampling_variables: on a uniform frame %s %s is one supercore, (d,)+%s+%s%s'
                                % (what, name, stack, _DIRECTION_CORES[name], end(supercore, fix)))
    if kind != 'entries' and np.ndim(sample) < 2 + m:
        raise ValueError('sampling_variables: the packed sample must have the mode axis, the %d jet axes of the jet '
                         'shape and the edge: it has shape %s, so (d,) + F_in + W + (N,) with at least %d axes is '
                         'expected' % (m, np.shape(sample), 2 + m))


def _point_cores(
        frame: Tuple,  # a manifold frame, ragged (D, U, L, R) or uniform (D, U, L, R, shape, masks)
        centers: Tuple[
            Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
        uniform: bool,
) -> Annotated[
    RaggedOrUniform, Spec(name='G', len='d', elm_shape='C+(rG[i], nD[i], rG[i+1])')
]:  # G[i] = L[i] for i < d-1, G[d-1] = Hc[d-1]; rG = rL but rG[d] = rR[d]; uniform: in L's padded width
    """The base point's TT cores ``G = (L[0], ..., L[d-2], Hc[d-1])``: those of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`, or on the uniform layout those of
    :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores` in the left basis's padded width
    (:py:func:`_in_the_left_width`)."""
    if not uniform:
        return fv_operations.fv_point_cores(frame, centers)[1]
    return _in_the_left_width(ufv_operations.ufv_point_cores(frame, centers)[1], frame, 'G')


def _in_the_left_width(
        G: Annotated[NDArray, Spec(len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],  # in the layout of ufv_point_cores

        frame: Tuple[
            Annotated[NDArray, Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[NDArray, Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[NDArray, Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[NDArray, Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape', value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', len='d',   elm_shape='C+(nD[i],)')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', len='d',   elm_shape='C+(nU[i],)')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', len='d+1', elm_shape='C+(rL[i],)')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', len='d+1', elm_shape='C+(rR[i],)')],
                ],
                Spec(name='masks')
            ],
        ],  # the uniform frame
        what: str,  # 'G' | 'G_dot', for the message
) -> Annotated[NDArray, Spec(len='d', elm_shape='K+C+(rL[i], nD[i], rL[i+1])')]:  # G in the left basis's padded width
    """A supercore of the point's TT cores, padded to ``r = max(rL, rR)`` (:py:func:`ufv_point_cores`' layout), read in
    the left basis's padded width ``rL``, in which ``mu`` meets it: the slots beyond ``rL`` are cut. They are padding
    when the right basis's real slots at bond ``d`` lie within ``rL`` (a structural check on the host masks, a
    ``ValueError`` otherwise); a supercore no wider than ``rL`` is returned as it is."""
    rL = np.shape(frame[2])[-1]
    if np.shape(G)[-1] == rL:
        return G
    right = np.asarray(frame[5][3])
    if np.any(right[-1][..., rL:]):
        raise ValueError('sampling_variables: on a uniform frame the point\'s TT cores are read in the left basis\'s '
                         'padded width rL = %d, and the right basis has real slots at bond d beyond it; pack the '
                         'frame with a left width rL at least the right basis\'s size at bond d '
                         '(ufv_conversions.t3frame_to_ut3frame does by default)' % rL)
    if np.shape(G)[-1] < rL:                            # another width: the structural checks name it
        return G
    return G[..., :rL, :, :rL]


def sampling_variables(
        kind:              str,                              # 'probe' | 'apply' | 'entries'
        frame:             typ.Tuple,                        # the base point (D, U, L, R), four tuples of d arrays; or
                                                             #   the point (B, G): X
        sample:            typ.Union[                        # ww: P_in_i⊗V_i, the input jets, len=d,
                               typ.Sequence[typ.Union[       #   elm_shape=F_in_i+W+(Ni,); entries: index^d, len=d,
                                   NDArray,                  #   elm_shape=W, an integer dtype (not bool), one W
                                   numbers.Integral,         #   exactly, a member an array, an integer or a
                                   typ.Sequence]],           #   (nested) list; on the uniform layout one array,
                               NDArray,                      #   (d,)+F_in+W+(N,) or (d,)+W
                           ],
        want:              typ.Sequence[str],                # variable names; the return is aligned with them

        order:             typ.Tuple[int, ...] = (),         # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        y:                 typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
                                                             # the data: Y*, z's shape, only its C axes may be 1:
                                                             #   probe len=d, elm_shape=F+W+C+(Ni,), or uniform
                                                             #   (d,)+F+W+C+(N,); apply F+W+C; entries W+C
        block_weight:      typ.Optional[typ.Union[NDArray, float]] = None,   # one per block, exact: probe (d,)+F;
                                                                             #   apply F; entries (); None = ones
        full_weight:       typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
                                                             # one per measured number: y's form, z's shape, its W
                                                             #   and C axes 1 or full, never K; None = ones
        coordinates:       typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # X, (V, H): len=d each, elm_shapes K+C+(nUi,Ni),
                                                             #   K+C+(rLi,nDi,rR(i+1)); uniform two supercores
        core_directions:   typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # X, (D_dot, G_dot): the shapes of D, G with K+C
        centers:           typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # (Vc, Hc): len=d each, elm_shapes C+(nUi,Ni),
                                                             #   C+(rLi,nDi,rR(i+1)); uniform two supercores
        sum_over_samples:  bool = True,                      # on the blocks; False: W joins their stack, W+K+C
        held:              typ.Optional[HeldVariables] = None,   # held variables; shapes checked, values trusted

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # the environment's data at bond 0:
                                                                                     #   a vector, (r0,) | C+(r0,) |
                                                                                     #   W+C+(r0,); None: open
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # at bond d: (rd,) | C+(rd,) |
                                                                                     #   W+C+(rd,); None: open
) -> typ.Tuple[typ.Any, ...]:                                # aligned with want; types and shapes in the module's table
    """The sampling variables ``want`` of a Tucker tensor train at a frame, sampled at input jets.

    Each variable is computed by its recurrence over the sites, once, and only the variables that what is wanted
    reads (the closure over the declared graph, in the module docstring). Held variables are used, not recomputed (cast
    once to the result dtype, like any counted input); their shapes are checked against the table of the module docstring, their values trusted.

    The engine checks what it needs in order to run, and nothing more: an unknown kind or name raises; a jet shape
    that is not a tuple of nonnegative integers raises; an entries call with jets raises; a wanted variable whose
    argument is missing raises (``r`` without ``y`` or a held ``r``), and so does a held variable of the wrong
    shape. On a ragged frame every per-mode argument is a tuple or a list (one array: a ``TypeError`` naming
    ``tuple(index)`` or :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`), and an index has exactly
    ``d`` members of an integer dtype (not bool) and one shape ``W`` (a ``ValueError``). On a uniform frame every
    per-mode argument is one array and every direction and center one supercore (anything else: a ``TypeError``
    naming :py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` or
    :py:func:`~t3toolbox.backend.sampling.packing.pack_index` with the frame's padded width). The stacks are
    checked: every core, every center and every input has exactly the ``C`` of ``D[0]`` and the ``W`` of ``w[0]``,
    and every direction the ``K + C`` of the first (a size-1 axis would broadcast silently); on a ragged frame every
    input's mode size is ``D[i]``'s; ``y`` has ``z``'s shape but for ``C`` axes of 1, the full weight ``z``'s shape
    but for ``W`` and ``C`` axes of 1, the ``d`` arrays of a probe ``y`` or full weight agree in everything but the
    edge, and the block weight has the block shape exactly, or a ``ValueError`` (a block weight given as a tuple or
    a list: a ``TypeError``). It does not check the jet sizes of the sample beyond their count, nor the widths of a
    packed sample (the checkers of :py:mod:`~t3toolbox.backend.sampling.packing` do, on the ragged form; the rule of
    ``y`` and the full weight is theirs (``packing``'s rule core), stated once), nor anything numerical: four
    inconsistent stores give a wrong answer, with no error.

    Numpy or jax is read off every array input. Every output is in one dtype: the lowest floating precision among the
    counted inputs (jax over numpy), which are cast to it once. The counted inputs are the arrays the computation
    reads, and every held variable that a row reads or that is wanted (a wanted held variable is an output: it is
    returned cast). A held variable neither read nor wanted is not counted and not returned; an argument nothing
    wanted reads does not count either. For probe and apply the sample ``w``, when wanted, is returned as given, not
    cast (on the uniform layout its padding selected to zero); for entries ``w`` is a row of the graph (the one-hot
    vectors, reading ``index`` and ``D``), in the result dtype.

    Parameters
    ----------
    kind: str
        ``'probe'``, ``'apply'`` or ``'entries'``. The kind decides the output's type: probe, one array per mode with
        the mode edge open; apply, one number per sample and slot; entries, one number per grid point (no jets).
    frame: tuple
        ``(D, U, L, R)``, each ``len=d``: ``D[i]`` of shape ``C+(nDi, Ni)``, ``U[i]`` ``C+(rLi, nUi, rR(i+1))``,
        ``L[i]`` ``C+(rLi, nDi, rL(i+1))``, ``R[i]`` ``C+(rRi, nDi, rR(i+1))``. The base point is given by ``centers``.
        Or a corewise point ``(B, G)``, the cores of a Tucker tensor train: one basis on each edge, and the names
        without a basis (the module docstring). On the uniform layout ``(D, U, L, R, shape, masks)`` or
        ``(B, G, shape, masks)``: supercores with ``d`` leading, the static ``shape`` and host masks.
    sample: sequence of NDArray, or NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, with ``len(order)`` leading jet axes. For
        ``'entries'``, the grid points ``index``, numpy's multi-index: ``d`` integer arrays of one shape ``W`` (a
        member may be a Python integer or a list), never cast and not counted for the dtype. On the ragged layout a
        tuple or a list, never one array. On the uniform layout one array, never a tuple or a list: the input jets
        packed, ``(d,)+F_in+W+(N,)`` (:py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` with ``len_P=len(order)``),
        the index ``(d,)+W`` (:py:func:`~t3toolbox.backend.sampling.packing.pack_index`).
    want: sequence of str
        The names wanted (the module's graph, and ``'w'``, the input vectors: for probe and apply the sample as
        given; for entries the one-hot vectors ``e_index`` of its definition, made only when wanted, in the result
        dtype).
    order: tuple of int
        The jet shape. ``()`` for no jets.
    y: sequence of NDArray or NDArray, optional
        The data, of the type of ``z``, with ``z``'s shape exactly but that each ``C`` axis may be 1 (data shared by
        a stack): probe ``len=d`` (a tuple or a list on the ragged layout), ``elm_shape=F+W+C+(Ni,)``; apply
        ``shape=F+W+C``; entries ``shape=W+C``. The ``d`` arrays of a probe ``y`` have one pattern of size-1 ``C`` axes.
        Needed for ``r`` and what reads it. On the uniform layout probe data are one packed array,
        ``(d,)+F+W+C+(N,)``, its padding anything.
    block_weight: NDArray, optional
        One number per block, exactly the block shape: probe ``shape=(d,)+F`` (a mode at a slot), apply ``F`` (a
        slot), entries ``()`` (all of the data); one array (a number for entries), the same on both layouts, never a
        tuple or a list (a ``TypeError``). It sits on the leading axes of ``r`` (row ``i`` on the jet axes of mode
        ``i``), so it needs no placement against a stack of directions. ``None`` is ones.
    full_weight: sequence of NDArray or NDArray, optional
        One number per measured number, of the type of ``z``: ``z``'s shape, but that each ``W`` and each ``C`` axis
        may be 1 (the same for every sample, or every element of the stack); never the stack of directions ``K`` (the
        engine places it against ``Jp``). For probe the form of ``y`` (on the uniform layout one packed array
        ``(d,)+F+W+C+(N,)``, its padding anything), the ``d`` arrays with one pattern of size-1 ``W`` and ``C`` axes.
        ``None`` is
        ones. The two weights multiply: the rows that read them apply ``block_weight**2 * full_weight**2`` (the data
        metric at ``gamma = 1``).
    coordinates: tuple, optional
        The direction in the frame's form, ``(V, H)``: ``V[i]`` of shape ``K+C+(nUi, Ni)``, ``H[i]``
        ``K+C+(rLi, nDi, rR(i+1))``, the stack of directions ``K`` the same for all. Needed for the dot variables,
        ``Jp``, ``Jp_norm_sq`` and ``JtJp``.
    core_directions: tuple, optional
        The direction in the raw form at the base point, ``(D_dot, G_dot)``, with the shapes of ``D`` and of the
        point's TT cores ``G`` and the stack ``K`` in front (the same ``K`` as ``coordinates``). Needed for the raw
        dots, the tilde-dot variables and ``Kp``; on a corewise point, the only form of a direction.
    sum_over_samples: bool
        On the blocks (``V_tilde``, ``H_tilde``, ``V_tilde_dot``, ``H_tilde_dot``, and so ``g``, ``JtJp``, ``Kp``):
        ``True`` sums them over the samples; ``False`` keeps one block per sample, ``W`` first, ``W + [K] + C`` and the
        core's shape. ``f``, ``r_block_sumsq`` and ``Jp_norm_sq`` are sums and ignore it.
    centers: tuple, optional
        The base point at the frame, ``(Vc, Hc)``: ``Vc[i]`` of shape ``C+(nUi, Ni)``, ``Hc[i]``
        ``C+(rLi, nDi, rR(i+1))`` (on the uniform layout two supercores). The base point's TT cores are
        ``G = (L[0], ..., L[d-2], Hc[d-1])``, and the probe kind's ``z[i]`` is ``z_term(eta[i], Vc[i])``. Needed for
        ``z`` and what is made from it, and for every variable of the base point (``nu_L``, ``eta_D``, the raw dots
        and the tilde-dots); not on a corewise point, which is given its cores.
    held: HeldVariables, optional
        Variables computed earlier at this frame and sample, and with the same boundary data: a held variable depends
        on it, and only its shape is checked (on the uniform layout one array each, its padding selected away on
        entry). With a leg open only values and sums are held.
    left_boundary, right_boundary: 'ones', NDArray or None
        The environment's data at bond 0 and at bond ``d`` (the module docstring, "The boundary"). The engine takes
        its plain member: a vector of the leg's size, ``rL[0]`` and ``rR[d]`` (on a corewise point ``r[0]`` and
        ``r[d]``; on the uniform layout the real slots of the end mask), with no stack, the stack ``C`` or ``W + C``
        (one per sample: a neighbour's outgoing ``mu`` or ``nu``). ``'ones'`` is the vector of ones; ``None`` leaves the
        leg open, an axis of every value. The plain sweeps start from it, and apply's ``z`` and ``Jp`` close with the
        right one.

    Returns
    -------
    tuple
        One entry per name of ``want``: a tuple over the index for an indexed variable (``d + 1`` bonds, or ``d``
        sites or modes), an array for ``f`` and ``r_block_sumsq``, and for the apply and entries kinds' ``z``,
        ``r``, ``w_tilde``, ``Jp`` and ``JtJp_seed``. An open leg is an axis of each variable that carries it (the
        module docstring, "The boundary").

    Raises
    ------
    ValueError
        For what the engine cannot run, as listed above; for ``centers`` given on a corewise point; on a uniform
        frame whose right basis has real slots at bond ``d`` beyond the left basis's padded width, when a row reads
        the base point; for a boundary vector of another length or stack, a string other than ``'ones'``, an end mask
        whose real length differs across ``C``, and a held variable that is not a value or a sum with a leg open.
    TypeError
        If ``order`` is not a tuple of integers, ``held`` is not a ``HeldVariables``, a boundary argument is not
        ``'ones'``, ``None`` or an array, a block weight is a tuple or a
        list, an apply or entries ``y`` or full weight is a tuple or a list, a held variable whose form is one array is
        a sequence, or a per-mode argument (or, on a uniform frame, a direction or a center) is not in the form of the
        frame's layout: one array on a ragged frame, a tuple or a list on a uniform one, or a store of the frame is in
        the other layout's form than its first (one array among the ragged layout's tuples, a tuple or a list among the
        uniform layout's supercores), or a member of a ragged sample is not an array.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.sampling_variables as sv
    >>> from t3toolbox.backend.sampling.jets import affine_jet
    >>> rng = np.random.default_rng(0)
    >>> N, nD, nU, rL, rR = (4, 5, 6), (2, 3, 2), (3, 2, 3), (1, 2, 3, 1), (1, 3, 2, 1)
    >>> D = [rng.standard_normal((nD[i], N[i])) for i in range(3)]
    >>> U = [rng.standard_normal((rL[i], nU[i], rR[i + 1])) for i in range(3)]
    >>> L = [rng.standard_normal((rL[i], nD[i], rL[i + 1])) for i in range(3)]
    >>> R = [rng.standard_normal((rR[i], nD[i], rR[i + 1])) for i in range(3)]
    >>> frame = (D, U, L, R)
    >>> Vc = [rng.standard_normal((nU[i], N[i])) for i in range(3)]       # the base point's centers (Vc, Hc)
    >>> Hc = [rng.standard_normal((rL[i], nD[i], rR[i + 1])) for i in range(3)]
    >>> ww = [rng.standard_normal((7, n)) for n in N]                   # W = (7,)
    >>> z, mu = sv.sampling_variables('probe', frame, ww, ('z', 'mu'), centers=(Vc, Hc))
    >>> print([zi.shape for zi in z], [m.shape for m in mu])
    [(7, 4), (7, 5), (7, 6)] [(7, 1), (7, 2), (7, 3), (7, 1)]

    ``mu`` reads the frame alone; ``z`` reads the point, and asking for it without the centers says so:

    >>> sv.sampling_variables('probe', frame, ww, ('z',))              # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: sampling_variables: 'z' needs the argument centers, which was not given

    With jets along the line ``ww + s pp``, at the jet shape ``(3,)``, and the misfit against data:

    >>> pp = [rng.standard_normal((7, n)) for n in N]
    >>> y = [rng.standard_normal((4, 7, n)) for n in N]                  # F + W + (Ni,)
    >>> line = affine_jet(ww, pp)                                         # F_in = (2,)
    >>> z, xi, f = sv.sampling_variables('probe', frame, line, ('z', 'xi', 'f'), order=(3,), y=y, centers=(Vc, Hc))
    >>> print([zi.shape for zi in z], [x.shape for x in xi], f.shape)    # the leaves keep the line's two slots
    [(4, 7, 4), (4, 7, 5), (4, 7, 6)] [(2, 7, 2), (2, 7, 3), (2, 7, 2)] ()

    A held variable is used, not recomputed; ``r`` needs ``y`` or a held ``r``:

    >>> held = sv.HeldVariables(z=z)
    >>> (r,) = sv.sampling_variables('probe', frame, line, ('r',), order=(3,), y=y, held=held)
    >>> print(all(bool(np.allclose(ri, zi - yi)) for ri, zi, yi in zip(r, z, y)))
    True
    >>> sv.sampling_variables('probe', frame, ww, ('f',), centers=(Vc, Hc))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: sampling_variables: 'r' needs the argument y, which was not given (needed through f -> r)

    The apply kind: one number per sample and slot; its data ``F + W``:

    >>> y_apply = rng.standard_normal((4, 7))                             # F + W
    >>> z, f, g = sv.sampling_variables('apply', frame, line, ('z', 'f', 'g'), order=(3,), y=y_apply,
    ...                                 centers=(Vc, Hc))
    >>> print(z.shape, f.shape, [V.shape for V in g[0]])
    (4, 7) () [(3, 4), (2, 5), (3, 6)]

    Its ``z`` is ``mu`` at bond ``d - 1`` stepped through the last center ``Hc[d-1]`` and closed by the ones:

    >>> z, mu, xi = sv.sampling_variables('apply', frame, ww, ('z', 'mu', 'xi'), centers=(Vc, Hc))
    >>> print(bool(np.allclose(z, np.einsum('Wa,aib,Wi->W', mu[2], Hc[2], xi[2]))))
    True

    Its left sides and leaves have no tilde (the seed sits on bond ``d``); asking for one says so:

    >>> sv.sampling_variables('apply', frame, ww, ('mu_tilde',))      # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: sampling_variables: unknown variable 'mu_tilde' for the apply kind on a manifold call ('mu_tilde' is
    zero for the apply kind: ...); the names are ...

    The entries kind, at integer grid points ``index`` (numpy's multi-index: ``d`` members of one shape ``W``, no
    jets): ``apply`` at the unit vectors.

    >>> from t3toolbox.backend.sampling.jets import index_to_one_hot
    >>> index = ([0, 3, 3], [1, 1, 4], [5, 0, 2])                         # d members, each of shape W = (3,)
    >>> z, xi = sv.sampling_variables('entries', frame, index, ('z', 'xi'), centers=(Vc, Hc))
    >>> print(z.shape, [x.shape for x in xi])                             # the leaves are columns of D
    (3,) [(3, 2), (3, 3), (3, 2)]
    >>> (z1,) = sv.sampling_variables('apply', frame, index_to_one_hot(index, N), ('z',), centers=(Vc, Hc))
    >>> print(bool(np.allclose(z, z1)))
    True
    >>> sv.sampling_variables('entries', frame, np.array(index), ('xi',))  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: sampling_variables: on a ragged frame the entries index is a tuple or a list of d integer arrays, ...
    """
    # 1. to 3. the facts of the call and its closure: the one reading computed_names shares
    facts = _closure_facts(kind, frame, want, order, y, coordinates, core_directions, centers, held)
    order, want, uniform, call, held_names, w_given, rules = facts
    stores = dict(zip(('D', 'L') if call == '_corewise' else ('D', 'U', 'L', 'R'), frame))
    read = {name for rule in rules for name in _deps(rule)}
    d = len(frame[0])
    if not uniform:                                     # the ragged layout takes sequences only, refused on entry
        _require_ragged_engine_sample(kind, sample, d, order)   # the container, the members, an index's count
        for what, given in (('y', y), ('the full weight', full_weight)):
            if kind == 'probe' and given is not None and packing._form(given) != 'ragged':
                raise TypeError('sampling_variables: on a ragged frame %s of the probe kind is a tuple or a list of d '
                                'arrays, one per mode%s' % (what, packing._ragged_refusal_end(given)))
        for name in (() if held is None else held.keys()):     # a held variable of the type of z, likewise
            if _per(name, kind) == 'mode' and packing._form(held[name]) != 'ragged':
                raise TypeError('sampling_variables: on a ragged frame the held %s%s is a tuple or a list of %d '
                                'arrays, one per mode%s' % (name, _WHOSE_C.get(name, ''), d,
                                                            packing._ragged_refusal_end(held[name])))
        if kind == 'entries':                           # then the members: read once, kept as a tuple
            sample = packing._require_index_members(sample, 'sampling_variables: ')
    else:                                               # the packed form only, refused before any shape is read
        _require_uniform_engine_arguments(kind, frame, sample, order, y, full_weight, centers, coordinates,
                                          core_directions, held)
        if call == '_manifold' and core_directions is not None:     # G_dot in ufv_point_cores' layout, or rL wide
            core_directions = (core_directions[0], _in_the_left_width(core_directions[1], frame, 'G_dot'))
        if kind == 'entries':                           # the index's length d: what the engine reads the sample by
            if np.ndim(sample) < 1 or np.shape(sample)[0] != d:
                raise ValueError('sampling_variables: the entries kind\'s index has one row per mode, shape (d,) + W '
                                 'with d = %d; got shape %s' % (d, np.shape(sample)))
    masks = None
    if uniform:                                         # the families; the index checked as on ragged
        masks = _families(frame)
        if kind == 'entries':
            sample = _uniform_index(sample, frame[-2])
    graph = _GRAPHS[kind, call]
    for boundary in (left_boundary, right_boundary):    # the type and the string first: 'ones', None or an array
        tt_operations.tt_boundary_is_open(boundary)
    sizes = _leg_sizes(stores, masks)
    legs = tuple((leg, size) for leg, size, boundary in zip('LR', sizes, (left_boundary, right_boundary))
                 if boundary is None)
    seed_name = next((name for name in ('JtJp_seed', 'Jp') if held is not None and name in held), None)
    setting = _read_setting(kind, stores, frame_stack_shape(frame), sample, order, coordinates, graph,
                            core_directions, keep_W=not sum_over_samples, masks=masks,
                            held_seed=None if seed_name is None else held[seed_name], held_seed_name=seed_name,
                            legs=legs)
    _check_stacks(setting, stores, sample, centers, coordinates, core_directions)
    for side, size, boundary in zip(('left', 'right'), sizes, (left_boundary, right_boundary)):
        _check_boundary(boundary, side, size, setting.W, setting.C)
    if call == '_corewise':                             # a point: its TT cores are G, and L for the shared rows
        stores['G'] = stores['L']
    elif 'G' in read:                                   # the point's TT cores, from the frame and the centers
        stores['G'] = _point_cores(frame, centers, uniform)
    for given, size_one, what in ((y, ('C',), 'the data y'), (full_weight, ('W', 'C'), 'the full weight')):
        if given is not None:                           # packing's rule core, its words, on both layouts
            _check_data_space(setting, given, size_one, what)
    _read_block_weight(block_weight, ((setting.d,) if kind == 'probe' else ()) + setting.box, kind, order,
                       'sampling_variables')
    if held is not None:
        if legs:                                        # an open leg: only a value is held, with its legs
            chains = [name for name in held_names if _per(name, kind) not in ('mode', None)]
            if chains:
                raise ValueError('sampling_variables: with a boundary leg open the engine holds only variables of the '
                                 'type of z (z, r, w_tilde, Jp, JtJp_seed) and the sums; got %s held. Leave them out '
                                 'of held: they are recomputed' % ', '.join(map(repr, sorted(chains))))
        _check_held(held, setting)

    # 4. numpy or jax, and the result dtype over the arrays the closure reads; those are cast once
    held_values = {name: held[name] for name in held_names}
    given = tuple(boundary for boundary in (left_boundary, right_boundary) if is_ndarray(boundary))
    use_jax = tree_contains_jax((frame, sample, y, block_weight, full_weight, coordinates, core_directions, centers,
                                 tuple(held_values.values()), given))
    xnp, xmap, xscan = get_backend(uniform, use_jax)
    given_sample, inner = sample, setting
    if legs:                                            # an open leg runs as samples: W + the open legs
        inner = setting._replace(W=setting.W + tuple(size for _, size in legs))
        lead = 1 if uniform else 0                      # a packed sample, probe y and full weight: the mode axis
        # the sample does not depend on the legs: size-1 axes, so the leaves are computed over W and broadcast
        widen = lambda x, n: xnp.reshape(x, np.shape(x)[:n] + (1,) * len(legs) + np.shape(x)[n:])
        n_sample = (lead if uniform else 0) + (0 if kind == 'entries' else len(order)) + len(setting.W)
        sample = (widen(sample, n_sample) if uniform else
                  tuple(widen(xnp.asarray(member), n_sample) for member in sample))
        y = _legs_in(y, setting, lead if kind == 'probe' else 0)
        full_weight = _legs_in(full_weight, setting, lead if kind == 'probe' else 0)
        held_values = {name: value if name in ('f', 'r_block_sumsq', 'Jp_norm_sq') else
                       _legs_in(value, setting, lead if kind == 'probe' else 0) for name, value in held_values.items()}
    V, H = coordinates if coordinates is not None else (None, None)
    D_dot, G_dot = core_directions if core_directions is not None else (None, None)
    inputs = dict(stores, y=y, block_weight=block_weight, full_weight=full_weight,
                  Vc=None if centers is None else centers[0], V=V, H=H, D_dot=D_dot, G_dot=G_dot,
                  b_left=left_boundary if is_ndarray(left_boundary) else None,
                  b_right=right_boundary if is_ndarray(right_boundary) else None,
                  **{('index' if kind == 'entries' else 'w'): sample})
    held_counted = held_names & (read | set(want))         # a held variable read by a row, or wanted (an output)
    floating = (read & set(inputs)) - _INTEGER_ARGUMENTS   # the integer index is neither counted nor cast
    if uniform:                                         # select once, before the dtype and the cast: every input by
        for name in floating:                           # the object it is defined at, a held variable by its table
            if name in ('y', 'full_weight') and kind != 'probe':     # apply's and entries' have no N edge
                continue
            if name in _UNIFORM_MASKS and inputs[name] is not None:  # None is ones; the block weight has no edge (no
                inputs[name] = _masked(inputs[name], _UNIFORM_MASKS[name], masks)    # entry in _UNIFORM_MASKS)
        for name in held_counted:
            held_values[name] = _mask_variable(name, held_values[name], inner)
    counted = [inputs[name] for name in sorted(floating)] + [held_values[name] for name in sorted(held_counted)]
    dtype = _lowest_precision_dtype(xnp, *[leaf for value in counted for leaf in _leaves(value)])
    if dtype is None:
        dtype = np.dtype(xnp.result_type(float))
    values = {name: _cast(inputs[name], dtype, xnp) for name in floating}
    values.update({name: inputs[name] if isinstance(inputs[name], tuple) else xnp.asarray(inputs[name])
                   for name in (read & set(inputs)) & _INTEGER_ARGUMENTS})     # a ragged index: the reader's tuple
    values.update({name: _cast(held_values[name], dtype, xnp) for name in held_counted})
    for name, side, size, boundary in zip(('b_left', 'b_right'), ('left', 'right'), sizes,
                                          (left_boundary, right_boundary)):
        if name in read:                                # the start of the plain sweeps at that end
            values[name] = _boundary_vector(boundary, side, size, setting, dtype, xnp)

    # 5. to 7. run the rows
    m = len(order)
    lens = contractions.GroupLengths(P=m, W=len(inner.W), K=len(inner.K), C=len(inner.C))
    lens_no_K = dc.replace(lens, K=0)
    form = 'scan' if uniform else 'loop'                   # over the orders: a real scan on the uniform layout
    for rule in rules:
        values[rule.name] = _run(rule, values, lens if rule.carries_K else lens_no_K, inner, form, dtype,
                                 xnp, xmap, xscan)

    # 8. the return, aligned with want; on the uniform layout every output selected, the 'w' echo included; the open
    #    legs in their places
    out = tuple(given_sample if (name == 'w' and w_given) else values[name] for name in want)
    if uniform:
        out = tuple(_mask_variable(name, value, inner) for name, value in zip(want, out))
    return tuple(value if (name == 'w' and w_given) else _legs_out(name, value, setting)
                 for name, value in zip(want, out))
