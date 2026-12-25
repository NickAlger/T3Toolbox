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
  ``'site'``, a map over the sites ``i = 0 .. d-1``; ``'left'``, a sweep making what arrives at
  each site from the left, from the start value at bond ``0``; ``'right'``, the same from the right, from the start value
  at bond ``d``; ``'last'`` and ``'first'``, one step beyond such a chain, through the last site or the first; ``'whole'``,
  once, on whole variables.
- ``reads``: the step's arrays, in order, each a name of one of three disjoint namespaces: a variable some row
  makes; a store (``D``, ``U``, ``L``, ``R`` of the frame, and ``G``, the base point's TT cores); an argument of the
  call (``w``, the sample; ``y``; ``block_weight``; ``full_weight``; ``Vc``; the directions; ``b_left``,
  ``b_right`` and their moving parts, what arrives at the ends). A sweep's carry is its first argument and is not listed; its first read is the
  TT store it sweeps through, and that store's end bond sizes its start value (``R`` for ``nu``, ``G`` for ``nu_L``:
  with tails they differ).
- ``needs``: the facts of the call the row requires: the arguments given (``y``, ``centers``, ``coordinates``,
  ``core_directions``) and the call type (``_manifold``, ``_corewise``).
- ``carries_K``: whether the row runs with the call's stack of directions ``K``, or with ``K = 0``.
- ``start``: for a sweep, its start value: ``(b,)``, a coefficient of the message that arrives at the sweep's end, of the
  sweep's own grade (``b_left``, ``b_left_dot``, ``b_left_tilde``, ``b_left_tilde_dot``, and ``b_right`` likewise; zero
  where the message has none); or ``(node, b)``, a node of the graph times one, written ``node · b`` in the tables (the
  apply kind's seed, which multiplies what arrives at bond ``d``). ``None`` for the other drivers. The forms are
  checked when the graphs are built, at import. A start is not read per site, so its names are not among
  the reads; what a row depends on is its reads and its start's names (``_deps``), and every walk of the graph (the
  closure, the dtype count, the twins, the corewise derivation) reads both.

Entry ``i`` of a chain is what arrives at site ``i``: in the ``mu`` family from the left, at bond ``i``; in the ``nu``
family from the right, at bond ``i + 1`` (the table ``_BOND_OFFSET``). So a chain has ``d`` entries, and what leaves the
piece at a chain's far end is none of them. That is a private node ``_out.<name>``, made by a step beyond the chain when
something reads it: an outgoing message, or the ``Jp`` of apply and entries. Its rows are derived (``_with_ends``) and
not in the tables below.

**The base point** is given as its centers, ``centers = (Vc, Hc)``, beside the frame. The rows that treat it as a
Tucker tensor train read the store ``G = (L[0], ..., L[d-2], Hc[d-1])``, made at entry from the frame and the centers
(:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`); the probe kind's ``z`` reads ``Vc``. Those rows
need ``centers``. ``mu``, ``nu``, ``eta`` and the frame's dots read the frame alone, so what is held at a frame does
not depend on the centers. ``G``'s bonds are those of ``L`` but at bond ``d``, which is in ``R``: the size ``rG`` of
the shape table. On the uniform layout ``G`` is the supercore of
:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores` (the last core's right leg in the right basis,
``L``'s masks at bonds ``0 .. d-1`` and ``R``'s at bond ``d``), read in ``L``'s padded width, where ``mu`` meets it;
``G_dot`` and ``Kp``'s second part are in the point's layout, that of the uniform lift.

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
| `r_block_norm_sq` | whole | `r_block_norm_sq_step` | `r`, `block_weight`, `full_weight` |  | no |  |
| `y_norm_sq` | whole | `y_norm_sq_step` | `y`, `block_weight`, `full_weight` | `y` | no |  |
| `y_block_norm_sq` | whole | `r_block_norm_sq_step` | `y`, `block_weight`, `full_weight` | `y` | no |  |
| `w_tilde` | whole | `w_tilde_step` | `r`, `block_weight`, `full_weight` |  | no |  |
| `xi_tilde` | site | `xi_tilde_step` | `D`, `w_tilde` |  | no |  |
| `mu_tilde` | left | `mu_tilde_step` | `L`, `mu`, `xi`, `xi_tilde` |  | no | b_left_tilde |
| `nu_tilde` | right | `nu_tilde_step` | `R`, `nu`, `xi`, `xi_tilde` |  | no | b_right_tilde |
| `eta_tilde` | site | `eta_tilde_step` | `mu_tilde`, `mu`, `U`, `nu_tilde`, `nu` |  | no |  |
| `_eta_tilde_top` | site | `eta_tilde_top_step` | `mu_tilde`, `mu`, `U`, `nu_tilde`, `nu`, `w` |  | no |  |
| `nu_L_tilde` | right | `nu_tilde_step` | `G`, `nu_L`, `xi`, `xi_tilde` | `centers` | no | b_right_tilde |
| `eta_D_tilde` | site | `eta_tilde_step` | `mu_tilde`, `mu`, `G`, `nu_L_tilde`, `nu_L` | `centers` | no |  |
| `_eta_D_tilde_top` | site | `eta_tilde_top_step` | `mu_tilde`, `mu`, `G`, `nu_L_tilde`, `nu_L`, `w` | `centers` | no |  |
| `V_tilde` | site | `V_tilde_step` | `_eta_D_tilde_top`, `eta_D`, `w`, `w_tilde` | `_corewise` | no |  |
| `V_tilde` | site | `V_tilde_step` | `_eta_tilde_top`, `eta`, `w`, `w_tilde` |  | no |  |
| `H_tilde` | site | `H_tilde_step` | `mu_tilde`, `mu`, `xi_tilde`, `xi`, `nu_L_tilde`, `nu_L` | `_corewise` | no |  |
| `H_tilde` | site | `H_tilde_step` | `mu_tilde`, `mu`, `xi_tilde`, `xi`, `nu_tilde`, `nu` |  | no |  |
| `g` | whole | `g_step` | `V_tilde`, `H_tilde` |  | no |  |
| `xi_U_dot` | site | `xi_dot_step` | `V`, `w` | `coordinates` | yes | |
| `mu_R_dot` | left | `mu_dot_step` | `R`, `mu`, `xi`, `xi_U_dot`, `U`, `H` | `coordinates` | yes | b_left_dot |
| `_frame.nu_L_dot` | right | `nu_dot_step` | `L`, `nu`, `xi`, `xi_U_dot`, `U`, `H` | `coordinates` | yes | b_right_dot |
| `_frame.eta_D_dot` | site | `eta_dot_step` | `mu_R_dot`, `R`, `mu`, `H`, `L`, `_frame.nu_L_dot`, `nu` | `coordinates` | yes | |
| `xi_dot` | site | `xi_dot_step` | `D_dot`, `w` | `core_directions` | yes |  |
| `mu_dot` | left | `mu_dot_step` | `G`, `mu`, `xi`, `xi_dot`, `G`, `G_dot` | `centers`, `core_directions` | yes | b_left_dot |
| `_raw.nu_L_dot` | right | `nu_dot_step` | `G`, `nu_L`, `xi`, `xi_dot`, `G`, `G_dot` | `centers`, `core_directions` | yes | b_right_dot |
| `_raw.eta_D_dot` | site | `eta_dot_step` | `mu_dot`, `G`, `mu`, `G_dot`, `G`, `_raw.nu_L_dot`, `nu_L` | `centers`, `core_directions` | yes |  |
| `nu_L_dot` | whole | `identity_step` | `_raw.nu_L_dot` | `core_directions` | yes |  |
| `nu_L_dot` | whole | `identity_step` | `_frame.nu_L_dot` | `coordinates` | yes | |
| `eta_D_dot` | whole | `identity_step` | `_raw.eta_D_dot` | `core_directions` | yes |  |
| `eta_D_dot` | whole | `identity_step` | `_frame.eta_D_dot` | `coordinates` | yes | |
| `Jp` | site | `Jp_step` | `_frame.eta_D_dot`, `D`, `eta`, `V` | `coordinates` | yes | |
| `Jp` | site | `Jp_step` | `_raw.eta_D_dot`, `D`, `eta_D`, `D_dot` | `core_directions` | yes |  |
| `Jp_norm_sq` | whole | `Jp_norm_sq_step` | `Jp`, `block_weight`, `full_weight` |  | yes |  |
| `xi_tilde_dot` | site | `xi_tilde_dot_step` | `D_dot`, `w_tilde` | `core_directions` | yes |  |
| `mu_tilde_dot` | left | `mu_tilde_dot_step` | `G`, `mu_dot`, `mu_tilde`, `mu`, `xi_tilde_dot`, `xi_dot`, `xi_tilde`, `xi`, `G_dot` | `centers`, `core_directions` | yes | b_left_tilde_dot |
| `nu_L_tilde_dot` | right | `nu_tilde_dot_step` | `G`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L`, `xi_tilde_dot`, `xi_dot`, `xi_tilde`, `xi`, `G_dot` | `centers`, `core_directions` | yes | b_right_tilde_dot |
| `eta_D_tilde_dot` | site | `eta_tilde_dot_step` | `mu_tilde_dot`, `mu_dot`, `mu_tilde`, `mu`, `G`, `nu_L_tilde_dot`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L`, `G_dot` | `centers`, `core_directions` | yes |  |
| `_eta_D_tilde_dot_top` | site | `eta_tilde_dot_top_step` | `mu_tilde_dot`, `mu_dot`, `mu_tilde`, `mu`, `G`, `nu_L_tilde_dot`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L`, `G_dot`, `w` | `centers`, `core_directions` | yes |  |
| `V_tilde_dot` | site | `V_tilde_dot_step` | `_eta_D_tilde_dot_top`, `_raw.eta_D_dot`, `w`, `w_tilde` | `core_directions` | yes |  |
| `H_tilde_dot` | site | `H_tilde_dot_step` | `mu_tilde_dot`, `mu_dot`, `mu_tilde`, `mu`, `xi_tilde_dot`, `xi_dot`, `xi_tilde`, `xi`, `nu_L_tilde_dot`, `_raw.nu_L_dot`, `nu_L_tilde`, `nu_L` | `core_directions` | yes |  |
| `Kp` | whole | `g_step` | `V_tilde_dot`, `H_tilde_dot` | `core_directions` | yes |  |
| `JtJp_seed` | whole | `w_tilde_step` | `Jp`, `block_weight`, `full_weight` |  | yes |  |
| `_Jp.xi_tilde` | site | `xi_tilde_step` | `D`, `JtJp_seed` |  | yes |  |
| `_Jp.mu_tilde` | left | `mu_tilde_step` | `L`, `mu`, `xi`, `_Jp.xi_tilde` |  | yes | b_left_tilde |
| `_Jp.nu_tilde` | right | `nu_tilde_step` | `R`, `nu`, `xi`, `_Jp.xi_tilde` |  | yes | b_right_tilde |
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

**The corewise point** ``(B, G)``: one basis on each edge. It stands for the frame ``(B, G, G, G)`` with the centers
``(B, G)``: a call at that frame with those centers, the direction given as ``coordinates``, computes the same
variables, so the arguments of a corewise call have the types of a frame's, with ``nU = nD`` and ``rR = rG = rL``.
It binds the stores ``D = B`` and ``L = G``, and ``G`` itself, and its graph is derived from the manifold one: every row that reads ``U``, ``R``, ``V``, ``H`` or ``Vc``, or a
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
(the step through the frame's ``L[d-1]`` is not the point), and ``Jp`` the direction's left side at bond ``d``, what
``mu_R_dot`` or the raw ``mu_dot`` sends out there, closed likewise. The seed of the adjoint is one number per sample and slot too,
and it sits on that closing vector. So a right side or a trunk is the plain recurrence started from the seed times
``b_right`` (``nu_tilde`` is the jet product of the seed and ``nu``), and a left side or a leaf has no tilde:
``xi_tilde``, ``mu_tilde``, ``xi_tilde_dot`` and ``mu_tilde_dot`` are zero for apply, and are not names of its
graphs (asking for one raises, and the message says so). The tilde-dots are the dot recurrences with the tilde forms
in the plain ones' places, and the blocks have no seed at a leaf. The apply graphs are the plain and dot blocks of
rows shared with the probe kind (with ``r``, ``f``, ``r_block_norm_sq``, ``w_tilde`` and ``Jp_norm_sq``, whose whole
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
| `Jp` | whole | `close_moving_step` | `_out.mu_R_dot`, `b_right`, `_out.mu`, `b_right_dot` | `coordinates`, `incoming_right:dot` | yes | |
| `Jp` | whole | `close_moving_step` | `_out.mu_dot`, `b_right`, `_out.mu`, `b_right_dot` | `core_directions`, `incoming_right:dot` | yes | |
| `Jp` | whole | `close_step` | `_out.mu_R_dot`, `b_right` | `coordinates` | yes | |
| `Jp` | whole | `close_step` | `_out.mu_dot`, `b_right` | `core_directions` | yes |  |
| `nu_L_tilde_dot` | right | `nu_dot_step` | `G`, `nu_L_tilde`, `xi`, `xi_dot`, `G`, `G_dot` | `centers`, `core_directions` | yes | w_tilde · b_right_dot |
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
``r_block_norm_sq`` a number) are the apply kind's.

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
array each, ``F + W + [K] + C``, with no index and no mode edge, and ``r_block_norm_sq`` has the block shape ``F``. The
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
core's shape); a private node's shape is its base's. ``f`` (``ℝ``) has the shape ``C``; ``r_block_norm_sq`` (``ℝ`` per
block), ``<r, M r>`` per block (weighted as ``f`` is), the block shape ``(d,) + F`` (``F`` for apply);
``y_norm_sq`` and ``y_block_norm_sq``, the data's own ``<y, M y>`` per element of ``C`` and per block (a ``y``
shared by the stack counted once per base point), the shapes of ``f`` and ``r_block_norm_sq``;
``Jp_norm_sq`` (``ℝ``) the shape ``K + C``; ``g`` is the pair ``(V_tilde, H_tilde)``, ``JtJp`` the pair of their
twins and ``Kp`` the pair ``(V_tilde_dot, H_tilde_dot)``, each in ``X*``. On a corewise point the sizes of ``R`` and
``U`` are those of ``L`` and ``D``. Every index runs over ``0 .. d-1``. The size at index
``i`` of a ``mu`` is that of bond ``i``, of a ``nu`` that of bond ``i + 1``.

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

**The boundary: a chain is a segment in an environment.** What the rest of a network contributes at an end bond is a
*message* (:py:class:`BoundaryMessage`): ``incoming_left`` at bond 0 and ``incoming_right`` at bond ``d``. It is one polynomial in ``e1``, which
moves the cores along the direction, and ``e2``, which moves the inputs along the seed, with ``e1^2 = e2^2 = 0``. Its fields
are the coefficients of ``1, e1, e2, e1 e2``, ``None`` where one is zero.

| Field: the coefficient of | At the left | Its leg at a frame | At the right | Its leg at a frame | Stacks |
| --- | --- | --- | --- | --- | --- |
| ``plain``: ``1`` | ``mu`` | ``rL[0]`` | ``nu`` | ``rR[d]`` | ``F + W + C`` |
| ``dot``: ``e1`` | ``mu_dot`` | ``rR[0]`` | ``nu_dot`` | ``rL[d]`` | ``F + W + K + C`` |
| ``tilde``: ``e2`` | ``mu_tilde`` | ``rL[0]`` | ``nu_tilde`` | ``rR[d]`` | ``F + W + C``; for ``JtJp``, ``F + W + K + C`` |
| ``tilde_dot``: ``e1 e2`` (a corewise point) | ``mu_tilde_dot`` | ``rL[0]`` | ``nu_tilde_dot`` | ``rR[d]`` | ``F + W + K + C`` |

One vector (``(r,)`` or ``W + C + (r,)``) is the message that does not move, constant in the jets; ``'ones'`` is the
vector of ones, the chain closed as a whole tensor is read; ``'open'`` is the identity, the leg left open. Each sweep
starts from the coefficient of its own grade, so what a caller gives is always the data of some environment, never the start
of one sweep. For apply and entries the seed is one array, given to every piece: it multiplies what arrives at bond ``d``, so
their tilde sweeps start from the seed times the plain and the dot parts, and no tilde part is read. Their ``z`` and
``Jp`` close bond ``d`` with what arrives there; where it has a dot part, ``Jp`` is ``mu_dot nu + mu nu_dot``. A part
that the call does not read passes unread.

**What a piece sends** is asked for in ``want``: ``'outgoing_right'`` at bond ``d`` and ``'outgoing_left'`` at bond 0, in the
form of an incoming message, so that one piece's ``outgoing_right`` is the next one's ``incoming_left``. The parts that move
in the call are filled: the dot where a direction is given, the tilde (of the probe kind) where a seed is (``y``, a held
seed, or ``Jp`` when ``JtJp`` is asked for), and at a corewise point the tilde-dot where both are.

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
order, form, first_pairs)`` and, for a block row, its ``keep_W``: a body closes over the record, the box, the form and the
table of first pairs, nothing per site.

**Which two operands first** (``first_pairs``). A step's term is a contraction of two or three operands, and one of three is
run as two contractions of two. ``first_pairs`` maps the string of a term, as it is written in
:py:mod:`t3toolbox.backend.sampling.sampling_steps` (``THREE_OPERAND_STEPS`` lists them), to the pair contracted first, for
every contraction made for that string; a string that is not in it follows the default rule of
:py:func:`~t3toolbox.backend.base.contractions.contract`. The values are the same to rounding.

**How a step runs over the jet orders, and a map over the sites** (``over_orders``, ``sites_at_once``). ``over_orders`` is
that of :py:func:`~t3toolbox.backend.base.contractions.jet_contract`, given to every step: ``None`` is ``'scan'`` on the uniform
layout and ``'loop'`` on the ragged one. With ``sites_at_once`` the ``'site'`` rows of a uniform jax call run over all the sites at
once (``jax.vmap`` of the same body, compiled once per body and shapes), where they are otherwise a sequential scan; the sweeps
stay sequential. The values are the same to rounding.

**Samples in sequence** (``chunk_ndim=k``). With ``W = W_seq + W_once`` and ``len(W_once) = k``, the call is made on each chunk
(a slice of the sample along ``W_seq``), one after another, and the chunks are combined: the sums over samples (``f``, the
norms, the blocks) add up, and what keeps ``W`` is written into place. Every reduction over the samples is a plain sum and
nothing couples two samples, so this is the same function. A chunk is an ordinary call, so it holds for everything on this
page. numpy runs a loop; jax one ``lax.scan``.

**One compiled program for a call on jax arrays**, in sequence or not, memoized on the call's statics, the masks by their
contents (``_program_in_sequence``); jax compiles it again for other shapes and dtypes. A call with all its samples at once and
no mesh runs operation by operation with ``compiled=False``, under ``jax.disable_jit()``, and where it is given a traced array:
it is then already a part of the caller's program (or, under an eager ``jax.grad`` or ``jax.vmap``, of its trace).

**Samples on several devices** (``mesh``). By the same identity the first axis of ``W`` may be split over the devices of a
``jax.sharding.Mesh``: inside ``jax.shard_map`` each device makes the call on its own samples (``chunk_ndim`` applies to them),
``psum`` adds the sums over the devices, and what keeps ``W`` stays where its samples are. No sample changes device: an array
with sample axes must be laid out this way when it comes in, which is checked where the array is concrete. The program is
jitted, one per call's statics, mesh and shapes.

**The stacks.** ``W`` is read once off the sample (``w[0]`` after its jet axes, or the axes of a packed sample between
its jet axes and its edge; for entries off ``index[0]``, or the axes of a packed index after its first), ``C`` by
:py:func:`frame_stack_shape` and ``K`` off ``V[0]`` or ``D_dot[0]`` (off the supercore ``V`` or ``D_dot`` on the
uniform layout); the steps see only their
lengths (``GroupLengths``), and every variable is laid out ``P + W + [K] + C`` and its edge, a block ``[W] + [K] + C``
and its core. Every other operand that carries a stack must have exactly it (the parse of the call,
``_parse_arguments``: equality, not broadcast compatibility), since a size-1 axis would broadcast silently. With
``sum_over_samples=False`` the block rows (read off the shape table) keep ``W``: ``g``, ``JtJp`` and ``Kp`` are then
``W + [K] + C``; ``f``, ``r_block_norm_sq``, ``Jp_norm_sq``, ``y_norm_sq`` and ``y_block_norm_sq`` are sums, and stay
summed over ``W``.

**The ragged layout takes sequences only.** On a ragged frame every per-mode argument is a tuple or a list of ``d``
arrays: the sample (the input jets, or the index), a probe ``y`` and full weight, and a held per-mode variable. One
array there is refused with a ``TypeError`` naming the fix: for vectors
:py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`, since a packed array has lost the mode sizes (the frontend's
``PackedVectors`` is told its ``.unpack()``); for an index
``tuple(index)``, since one array is not numpy's multi-index and its first axis is not read as the mode by guess. An
index is parsed like every argument (``_ARGUMENT_TYPES``): one member per mode (the empty index included), each of
an integer dtype that is not bool, all of one shape ``W`` exactly (members of two shapes would broadcast silently in
the gathers), a ``ValueError`` otherwise. It stays a tuple through the run: the site rows read ``index[i]``, and
nothing stacks them.

**The uniform layout takes the packed form only.** A uniform frame is ``(D, U, L, R, shape, masks)``, today's
uniform frame ``.data``, and a uniform point ``(B, G, shape, masks)``, ``UniformTuckerTensorTrain.data`` (the layout
first, by ``is_ndarray``, then the count). The supercores have the site index ``d`` leading; the masks and ``shape``
are host values, static: a traced mask raises (under ``jit``, pass the frame inside its object, where the masks and
``shape`` are ``aux_data``, or close over them). Every per-mode argument is one array, its mode axis first: the input
jets ``(d,)+F_in+W+(N,)``, the entries index ``(d,)+W`` (an integer dtype, not bool), a probe ``y``
``(d,)+F+W+C+(N,)`` and full weight ``(d,)+F+C+(N,)``, a held variable of the type of ``z`` likewise;
every direction and center is one supercore. Anything else is refused on entry with a ``TypeError`` naming the packer and the
frame's padded width (:py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` ``(ww, N=...)``,
:py:func:`~t3toolbox.backend.sampling.packing.pack_index`): the engine never converts a form. The packer brings the modes'
jet axes to their largest size by zero coefficients, which are data; only the mode edge is padding. The sizes are read off
the supercores' own shapes and the packed sample's, not slice by slice. **A packed array carries no mode sizes, and the
engine holds none for it:** the frame's ``shape`` says where each mode's real slots end, and a per-mode argument packed for
other mode sizes at the same ``N`` is accepted with no error and read against them (slots beyond ``N_i`` dropped, missing
ones read as zero). Keeping the widths right is the caller's precondition: check the ragged form with the checkers of
:py:mod:`~t3toolbox.backend.sampling.packing` before packing, or use the frontend's ``PackedVectors``, which carries its mode
sizes and is checked against the tensor's.

**Masking on the uniform layout.** The engine masks every input on entry: the stores with their own masks; ``V``, ``H``
and ``Vc`` with the frame's coordinate masks; ``G`` and ``G_dot`` with ``G``'s, ``D_dot`` with ``D``'s, never those of a
uniform point the caller holds (a superset at TT slack); every Tucker-shaped input, the sample and probe's ``y`` and
full weight with the shape mask on the mode axis ``N`` (the sample's jet axes untouched: their slots are coefficients);
a held variable with its table's masks. The block weight and apply's and entries' data have no edge and nothing to mask.
A boundary vector is placed in the real slots of its end mask, in order (the mask may have gaps), at the padded width
of the bond it meets; the start values are zero on the padding. The entries kind's numpy index outside
``[-N_i, N_i)`` raises an ``IndexError`` as on ragged, and a negative one counts from ``N_i``; a jax index is not
checked (out of range it reads a zero column). The steps see no mask: the site rows go through ``xmap`` and the sweeps
through ``xscan`` over the leading ``d``, the terms with ``over_orders='scan'`` unless the call says otherwise; a whole step acts on one packed array
at once (a map over the modes is one array operation, the mode axis leading). On exit every output is masked by its
table (``_mask_variable``), the ``'w'`` of probe and apply included. A uniform call returns the uniform layout: a
variable is one array, its index leading (``(d,)``). **What a uniform frame must satisfy for the base
point's rows:** the right basis's real slots at bond ``d`` lie within the left basis's padded width, since ``G`` and
``G_dot`` are read in that width (a ``ValueError`` otherwise, when a row reads ``G``). The frames the library packs
satisfy it (:py:func:`~t3toolbox.backend.algebra.ufv_conversions.t3frame_to_ut3frame`'s default ``rL`` covers ``rR`` at
bond ``d``); a frame packed by hand at a narrower ``rL`` does not.

The three kinds are built here, on both layouts, on a manifold frame and on a corewise point.
"""
import dataclasses as dc
import functools
import numbers
from typing import (Annotated, Any, Callable, Collection, Dict, FrozenSet, Iterator, List, Literal, Mapping, NamedTuple,
                    Optional, Sequence, Tuple, Union)

import numpy as np

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.sampling_steps as sampling_steps
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import readonly_mask_copies, vary_alike, xappend, xprepend
from t3toolbox.backend.base.type_patterns import (Spec, TypeMatch, TypePattern, match_types, signature_patterns,
                                                  tuple_pattern, type_pattern)
from t3toolbox.backend.sampling.jets import _lowest_precision_dtype, _read_block_weight, _with_axes_of_1

if jax_available:
    import jax

__all__ = [
    'sampling_variables',
    'HeldVariables',
    'BoundaryMessage',
    'frame_form',
    'frame_shape',
    'frame_stack_shape',
    'frame_padded_width',
    'computed_names',
]


#####################################################
########    The declared graph    ###################
#####################################################

class Rule(NamedTuple):
    '''One row of the declared graph.'''
    name:       str                         # the variable the row makes
    step:       Tuple[Literal['site', 'left', 'right', 'last', 'first', 'whole'], str]   # (driver, step_name)
    reads:      Tuple[str, ...]             # the step's arrays, in order: variables, stores, arguments
    needs:      FrozenSet[str]              # the facts of the call the row requires
    carries_K:  bool                        # True: the call's K; False: K = 0
    start:      Union[None, str, Tuple[str, ...]] = None
                                            # a sweep's start value: 'zeros', or the names whose product it is (the
                                            #   argument b_left or b_right, after a node); None for the other drivers


_NONE = frozenset()
_VAR = frozenset({'coordinates'})
_COR = frozenset({'core_directions'})
_COREWISE = frozenset({'_corewise'})
_CEN = frozenset({'centers'})               # a row that reads the point: G, or the Tucker centers Vc
_COR_CEN = _COR | _CEN
# The arguments a sweep's end reads: the coefficients of 1, e1, e2, e1 e2 of the incoming message, zero where it has none.
_BOUNDARY = {side: tuple('b_%s%s' % (side, grade) for grade in ('', '_dot', '_tilde', '_tilde_dot')) for side in ('left', 'right')}
_MOVING_RIGHT = 'incoming_right:dot'        # the fact of an incoming message at bond d with a dot part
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

_OUT = '_out.'                              # the prefix of a chain's outgoing end


def _with_ends(rows: Tuple[Rule, ...]) -> Tuple[Rule, ...]:
    '''The rows of a kind, and for each chain a private row for its outgoing end: one more step, through the last site
    for a left sweep and the first for a right one. It is what the chain sends to a neighbour, and no entry of it.'''
    beyond = {'left': 'last', 'right': 'first'}
    return rows + tuple(Rule(_OUT + rule.name, (beyond[rule.step[0]], rule.step[1]), (rule.name,) + rule.reads,
                             rule.needs, rule.carries_K) for rule in rows if rule.step[0] in beyond)


_SUMS = ('f', 'r_block_norm_sq', 'Jp_norm_sq', 'y_norm_sq', 'y_block_norm_sq')   # numbers: no index, no legs, no mask

_RESIDUAL_ROWS = (
    Rule('r',              ('whole', 'r_step'),             ('z', 'y'),                    frozenset({'y'}),  False),
    Rule('f',              ('whole', 'f_step'),             ('r', 'block_weight', 'full_weight'),
                                                                                           _NONE,             False),
    Rule('r_block_norm_sq',  ('whole', 'r_block_norm_sq_step'), ('r', 'block_weight', 'full_weight'),
                                                                                           _NONE,             False),
    Rule('y_norm_sq',        ('whole', 'y_norm_sq_step'),       ('y', 'block_weight', 'full_weight'),
                                                                                           frozenset({'y'}),  False),
    Rule('y_block_norm_sq',  ('whole', 'r_block_norm_sq_step'), ('y', 'block_weight', 'full_weight'),
                                                                                           frozenset({'y'}),  False),
    Rule('w_tilde',        ('whole', 'w_tilde_step'),       ('r', 'block_weight', 'full_weight'),
                                                                                           _NONE,             False),
)

_DOT_ROWS = (
    # the dot grade, the frame's form: the direction (V, H) at one site, summed over the sites
    Rule('xi_U_dot',       ('site', 'xi_dot_step'),         ('V', 'w'),                    _VAR,              True),
    Rule('mu_R_dot',       ('left', 'mu_dot_step'),         ('R', 'mu', 'xi', 'xi_U_dot', 'U', 'H'),
                                                                                           _VAR,              True, ('b_left_dot',)),
    Rule('_frame.nu_L_dot', ('right', 'nu_dot_step'),       ('L', 'nu', 'xi', 'xi_U_dot', 'U', 'H'),
                                                                                           _VAR,              True, ('b_right_dot',)),
    Rule('_frame.eta_D_dot', ('site', 'eta_dot_step'),      ('mu_R_dot', 'R', 'mu', 'H', 'L', '_frame.nu_L_dot', 'nu'),
                                                                                           _VAR,              True),
    # the dot grade, the raw form: the direction (D_dot, G_dot) at the base point, every other core a G core
    Rule('xi_dot',         ('site', 'xi_dot_step'),         ('D_dot', 'w'),                _COR,              True),
    Rule('mu_dot',         ('left', 'mu_dot_step'),         ('G', 'mu', 'xi', 'xi_dot', 'G', 'G_dot'),
                                                                                           _COR_CEN,          True, ('b_left_dot',)),
    Rule('_raw.nu_L_dot',  ('right', 'nu_dot_step'),        ('G', 'nu_L', 'xi', 'xi_dot', 'G', 'G_dot'),
                                                                                           _COR_CEN,          True, ('b_right_dot',)),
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
    Rule('mu_tilde',       ('left', 'mu_tilde_step'),       ('L', 'mu', 'xi', 'xi_tilde'), _NONE,             False, ('b_left_tilde',)),
    Rule('nu_tilde',       ('right', 'nu_tilde_step'),      ('R', 'nu', 'xi', 'xi_tilde'), _NONE,             False, ('b_right_tilde',)),
    Rule('eta_tilde',      ('site', 'eta_tilde_step'),      ('mu_tilde', 'mu', 'U', 'nu_tilde', 'nu'),
                                                                                           _NONE,             False),
    Rule('_eta_tilde_top', ('site', 'eta_tilde_top_step'),  ('mu_tilde', 'mu', 'U', 'nu_tilde', 'nu', 'w'),
                                                                                           _NONE,             False),
    Rule('nu_L_tilde',     ('right', 'nu_tilde_step'),      ('G', 'nu_L', 'xi', 'xi_tilde'),
                                                                                           _CEN,              False, ('b_right_tilde',)),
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
                                                             'xi_tilde', 'xi', 'G_dot'),   _COR_CEN,          True, ('b_left_tilde_dot',)),
    Rule('nu_L_tilde_dot', ('right', 'nu_tilde_dot_step'),  ('G', '_raw.nu_L_dot', 'nu_L_tilde', 'nu_L', 'xi_tilde_dot',
                                                             'xi_dot', 'xi_tilde', 'xi', 'G_dot'),
                                                                                           _COR_CEN,          True, ('b_right_tilde_dot',)),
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

_PROBE_ROWS = _with_ends(_PLAIN_ROWS + _PROBE_Z_ROWS + _RESIDUAL_ROWS + _PROBE_ADJOINT_ROWS + _DOT_ROWS + _PROBE_JP_ROWS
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
    # where the right end moves too, the product rule: the left's dot times the right, and the left times the right's dot
    Rule('Jp',             ('whole', 'close_moving_step'),  ('_out.mu_R_dot', 'b_right', '_out.mu', 'b_right_dot'),
                                                                                           _VAR | {_MOVING_RIGHT}, True),
    Rule('Jp',             ('whole', 'close_moving_step'),  ('_out.mu_dot', 'b_right', '_out.mu', 'b_right_dot'),
                                                                                           _COR | {_MOVING_RIGHT}, True),
    # the direction's output: mu_R_dot (or the raw mu_dot) at bond d, closed by the boundary vector of its end bond
    Rule('Jp',             ('whole', 'close_step'),         ('_out.mu_R_dot', 'b_right'),  _VAR,              True),
    Rule('Jp',             ('whole', 'close_step'),         ('_out.mu_dot', 'b_right'),    _COR,              True),
)

_APPLY_CURVATURE_ROWS = (
    Rule('nu_L_tilde_dot', ('right', 'nu_dot_step'),        ('G', 'nu_L_tilde', 'xi', 'xi_dot', 'G', 'G_dot'),
                                                                                           _COR_CEN,          True, ('w_tilde', 'b_right_dot')),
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

_APPLY_ROWS = _with_ends(_PLAIN_ROWS + _APPLY_Z_ROWS + _RESIDUAL_ROWS + _APPLY_ADJOINT_ROWS + _DOT_ROWS + _APPLY_JP_ROWS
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


def _entries(rows: Tuple[Rule, ...]) -> Tuple[Rule, ...]:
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


def _made(graph: Tuple[Rule, ...]) -> Tuple[str, ...]:
    '''The variables a graph makes, each once, in the order of their first row; private nodes included.'''
    return tuple(dict.fromkeys(rule.name for rule in graph))


def _public(graph: Tuple[Rule, ...]) -> Tuple[str, ...]:
    '''The public variables a graph makes: those that can be wanted and held.'''
    return tuple(name for name in _made(graph) if not name.startswith('_'))


def _deps(rule: Rule) -> Tuple[str, ...]:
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
    if name.startswith(_OUT):
        return _OUT + _twin(name[len(_OUT):])
    return 'JtJp_seed' if name == 'w_tilde' else '_Jp.' + name.lstrip('_')


def _jp_twins(
        graph:      Tuple[Rule, ...],
        path:       Tuple[str, ...],                            # the residual's rows on the path to the blocks, by this
                                                                #   graph's names
        direction:  Literal['coordinates', 'core_directions'],  # the argument the direction comes in
        call:       Literal['_manifold', '_corewise'],          # the call type of this graph
) -> Tuple[Rule, ...]:
    '''The rows of the adjoint seeded by ``Jp``, derived from the residual's: each read on the path renamed by
    ``_twin`` (and a start node on it), the seed reading ``Jp`` for ``r``, the call's ``K``; and ``JtJp``, the twin of
    ``g``, which needs the direction itself (so that a call without it names ``JtJp``, not a chain of private
    nodes).'''
    path = tuple(path) + tuple(_OUT + name for name in path)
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
        rows:  Tuple[Rule, ...],                      # a kind's manifold rows, without their twins
        kind:  Literal['probe', 'apply', 'entries'],  # whose path of the adjoint seeded by Jp the twins follow
) -> Tuple[Rule, ...]:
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
    def rename(name):
        out = _OUT if name.startswith(_OUT) else ''
        return out + _COREWISE_RENAME.get(name[len(out):], name[len(out):])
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
        rows:  Tuple[Rule, ...],                      # a kind's manifold rows, without their twins
        kind:  Literal['probe', 'apply', 'entries'],
) -> Tuple[Rule, ...]:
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
            _ok = (_rule.start is None if _end is None else isinstance(_rule.start, tuple) and _rule.start[-1] in _end
                   and (len(_rule.start) == 1 or len(_rule.start) == 2 and _rule.start[0] in _made(_GRAPHS[_kind, _call])))
            if not _ok:
                raise RuntimeError('the %s row %r declares the start %r: a sweep starts from %r, (%r,) or (node, %r)'
                                   % (_kind, _rule.name, _rule.start, _ZEROS, _end, _end))
del _kind, _rows, _call, _clash, _rule, _end, _ok
_PROBE_GRAPH = _GRAPHS['probe', '_manifold']
_PROBE_COREWISE_GRAPH = _GRAPHS['probe', '_corewise']
_KINDS = ('probe', 'apply', 'entries')

_STORES = frozenset({'D', 'U', 'L', 'R', 'G'})              # the stores of a manifold frame, and the point's TT cores
                                                            #   G = (L[0], ..., L[d-2], Hc[d-1]), made at entry
# What a row may read but the stores: 'w' the sample (input jets) or 'index' (the entries kind's grid points); Vc the Tucker
# centers; V, H the coordinates; D_dot, G_dot the core directions; and the parts of the messages that arrive at the ends.
_ARGUMENTS = frozenset({'w', 'index', 'y', 'block_weight', 'full_weight', 'Vc', 'V', 'H', 'D_dot', 'G_dot'}).union(
    *_BOUNDARY.values())
_INTEGER_ARGUMENTS = frozenset({'index'})           # integer: it indexes; never counted for the dtype, never cast

# The direction operands and the masks P11 masks each with on the uniform layout: the frame's coordinate masks for the
# frame's form and the Tucker centers, the store's own masks for a core direction (the frame's D, and G's: the frame's
# left masks with the right mask at bond d; never those of a uniform point the caller holds, a superset at TT slack).
_DIRECTION_MASKS = {'V': 'coordinates', 'H': 'coordinates', 'Vc': 'coordinates', 'D_dot': 'D', 'G_dot': 'G'}
_DRIVERS = ('site', 'left', 'right', 'last', 'first', 'whole')

# Entry i of a chain is what arrives at site i: of the mu family from the left, at bond i; of the nu family from the
# right, at bond i + 1.
_BOND_OFFSET = {'mu': 0, 'nu': 1}


def _base(name: str) -> str:
    '''The name of a private node with its prefix and leading underscore taken off: what its letter and its table
    entry are read from (``'_Jp.mu_tilde'`` -> ``'mu_tilde'``, ``'_frame.nu_L_dot'`` -> ``'nu_L_dot'``,
    ``'_eta_tilde_top'`` -> ``'eta_tilde_top'``).'''
    return name.rsplit('.', 1)[-1].lstrip('_')


def _letter(name: str) -> str:
    '''The letter of a variable (its side): ``mu``, ``nu``, ``xi``, ``eta``, ...'''
    return _base(name).split('_')[0]


def _table_name(name: str) -> str:
    '''The entry of ``_SHAPES`` a variable's shape is read from: its own, or its base's (a twin, a frame node).'''
    if name in _SHAPES:
        return name
    base = _base(name)
    return base if base in _SHAPES else '_' + base

# name: (index, jet sizes, size). The index i = 0 .. d-1 of a 'site', a 'mode' or a 'bond' (the one that meets site i:
# bond i for the mu family, bond i + 1 for the nu family). The jet sizes: 'F';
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
# right leg bond d in R (an end bond), as the end entries of the point's chains (nu_L[d-1], mu_dot[d], ...) are.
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
) -> Tuple[str, str, str]:               # its edge, its basis and its sign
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
) -> Tuple[Tuple[str, int, str, str], ...]:             # one leg per axis of the block
    '''The legs of a block: those of the core it stands for, every sign flipped.'''
    core = (_COREWISE_BLOCK_CORES if corewise else _BLOCK_CORES)[_base(name)]
    return tuple((edge, offset, basis, '-' if sign == '+' else '+') for edge, offset, basis, sign in _CORE_LEGS[core])



@functools.lru_cache(maxsize=None)
def _closure(
        kind:     Literal['probe', 'apply', 'entries'],
        want:     Tuple[str, ...],                       # the wanted variables (not 'w')
        held:     FrozenSet[str],                        # the filled slots of held: leaves of the closure
        present:  FrozenSet[str],                        # the facts of the call: the arguments given and the call type
) -> Tuple[Rule, ...]:                      # the rows to run, in dependency order
    '''The rows that make what is wanted, from the declared graph of ``kind``: for each name not held, its first
    row whose ``needs`` are present, after the rows of the variables it reads. Raises a ``ValueError`` when no row
    of a needed name applies, naming what is missing and through which variables it was needed.'''
    graph = _GRAPHS[kind, '_corewise' if '_corewise' in present else '_manifold']
    rows: Dict[str, List[Rule]] = {}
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
                              if fact not in (_HELD_JP, _HELD_SEED, _MOVING_RIGHT) and not fact.startswith('_')})   # or a call type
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
        kind:  Literal['probe', 'apply', 'entries'],
        call:  Literal['_manifold', '_corewise'],
) -> Tuple[str, ...]:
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
    index with the shapes of the module's table, one array for ``f`` and ``r_block_norm_sq``, the pair of tuples for
    ``g``. It reads like a dictionary over its filled slots: ``held['mu']``, ``'mu' in held``, ``held.keys()``,
    iteration and ``len``. An unknown name raises, at construction, in :py:meth:`with_values` and at lookup.
    :py:meth:`with_values` returns a new record; a record is never changed in place.

    It checks no shape: the engine checks every held variable it is handed, at every call, against the shapes of its
    table, and trusts the values. A held variable depends on the boundary data of the call that made it
    (``incoming_left``, ``incoming_right``): hand it back only to a call with the same. Where jax is importable it is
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
    # Comments and not types: which axes are W, and which K and C, only the call says that a record is handed to.
    # Those marked "by kind" differ by kind: for probe, len=d, elm_shape=F+W+C+(N[i],); for apply and entries one array,
    # F+W+C; with K, F+W+K+C. (A closed boundary leg is not shown; an open one adds its axis, as in the output. A block
    # made with sum_over_samples=False has W first.)
    xi:               Optional[RaggedOrUniform] = None  # len=d, elm_shape=F_leaf[i]+W+C+(nD[i],); F_leaf[i] = min(F_in[i], F)
    mu:               Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(rL[i],)
    nu:               Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(rR[i+1],)
    nu_L:             Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(rG[i+1],)
    eta:              Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(nU[i],)
    eta_D:            Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(nD[i],)
    z:                Optional[RaggedOrUniform] = None  # by kind
    r:                Optional[RaggedOrUniform] = None  # by kind
    f:                Optional[NDArray] = None          # shape=C
    r_block_norm_sq:  Optional[NDArray] = None          # shape=D+F; D: probe (d,), else ()
    y_norm_sq:        Optional[NDArray] = None          # shape=C
    y_block_norm_sq:  Optional[NDArray] = None          # shape=D+F; D: probe (d,), else ()
    w_tilde:          Optional[RaggedOrUniform] = None  # by kind, flipped
    xi_tilde:         Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(nD[i],); flipped
    mu_tilde:         Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(rL[i],); flipped
    nu_tilde:         Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(rR[i+1],); flipped
    eta_tilde:        Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(nU[i],); flipped
    nu_L_tilde:       Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(rG[i+1],); flipped
    eta_D_tilde:      Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+C+(nD[i],); flipped
    V_tilde:          Optional[RaggedOrUniform] = None  # len=d, elm_shape=C+(nU[i], N[i])
    H_tilde:          Optional[RaggedOrUniform] = None  # len=d, elm_shape=C+(rL[i], nD[i], rR[i+1])
    g:                Optional[Tuple[RaggedOrUniform, RaggedOrUniform]] = None  # each len=d, elm_shapes C+(nU[i], N[i]), C+(rL[i], nD[i], rR[i+1])
    xi_U_dot:         Optional[RaggedOrUniform] = None  # len=d, elm_shape=F_leaf[i]+W+K+C+(nU[i],); F_leaf[i] = min(F_in[i], F)
    mu_R_dot:         Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(rR[i],)
    xi_dot:           Optional[RaggedOrUniform] = None  # len=d, elm_shape=F_leaf[i]+W+K+C+(nD[i],); F_leaf[i] = min(F_in[i], F)
    mu_dot:           Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(rG[i],)
    nu_L_dot:         Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(rG[i+1],)
    eta_D_dot:        Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(nD[i],)
    Jp:               Optional[RaggedOrUniform] = None  # by kind, with K
    Jp_norm_sq:       Optional[NDArray] = None          # shape=K+C
    xi_tilde_dot:     Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(nD[i],); flipped
    mu_tilde_dot:     Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(rG[i],); flipped
    nu_L_tilde_dot:   Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(rG[i+1],); flipped
    eta_D_tilde_dot:  Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(nD[i],); flipped
    V_tilde_dot:      Optional[RaggedOrUniform] = None  # len=d, elm_shape=K+C+(nD[i], N[i])
    H_tilde_dot:      Optional[RaggedOrUniform] = None  # len=d, elm_shape=K+C+(rG[i], nD[i], rG[i+1])
    Kp:               Optional[Tuple[RaggedOrUniform, RaggedOrUniform]] = None  # each len=d, elm_shapes K+C+(nD[i], N[i]), K+C+(rG[i], nD[i], rG[i+1])
    JtJp_seed:        Optional[RaggedOrUniform] = None  # by kind, with K, flipped
    JtJp:             Optional[Tuple[RaggedOrUniform, RaggedOrUniform]] = None  # each len=d, elm_shapes K+C+(nU[i], N[i]), K+C+(rL[i], nD[i], rR[i+1])
    # the names of a corewise point that a manifold call spells with a basis
    nu_dot:           Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(r[i+1],)
    eta_dot:          Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(n[i],)
    nu_tilde_dot:     Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(r[i+1],); flipped
    eta_tilde_dot:    Optional[RaggedOrUniform] = None  # len=d, elm_shape=F+W+K+C+(n[i],); flipped

    @classmethod
    def slots(cls) -> Tuple[str, ...]:
        '''Every slot, filled or not.'''
        return tuple(field.name for field in dc.fields(cls))

    def _require_slot(self, name: str) -> None:
        if name not in self.slots():
            raise KeyError('HeldVariables: %r is not a variable that can be held; the slots are %s'
                           % (name, ', '.join(self.slots())))

    def keys(self) -> Tuple[str, ...]:
        '''The filled slots, in the order of the slots.'''
        return tuple(name for name in self.slots() if getattr(self, name) is not None)

    def __getitem__(self, name: str) -> Any:
        self._require_slot(name)
        value = getattr(self, name)
        if value is None:
            raise KeyError('HeldVariables: the slot %r is not filled' % (name,))
        return value

    def __contains__(self, name: str) -> bool:
        return name in self.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        raise TypeError('HeldVariables does not define ==: compare the slots you mean (`a is b` is identity)')

    __hash__ = None

    def with_values(self, **values: Any) -> 'HeldVariables':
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


@dc.dataclass(frozen=True, eq=False)
class BoundaryMessage:
    """What one piece of a chain sends to its neighbour at an end bond, in a sampling function.

    It is one polynomial, in ``e1``, which moves the cores along the direction, and ``e2``, which moves the inputs along the
    seed, with ``e1^2 = e2^2 = 0``. Its fields are the coefficients of ``1, e1, e2, e1 e2``, ``None`` where one is zero. A
    boundary vector, which does not move, is the message with a ``plain`` part alone.

    It goes in as ``incoming_left`` or ``incoming_right``, and :py:func:`sampling_variables` gives one for each of
    ``'outgoing_left'`` and ``'outgoing_right'``. A function reads the parts it needs, and the others pass unread. Which leg a
    part is on, and its size, only the call says that it is handed to: the call checks the parts it reads
    (:py:mod:`~t3toolbox.backend.sampling.sampling_variables`, "The boundary"). Where jax is importable it is a registered
    pytree. It refuses ``==`` and is unhashable, as every array-carrying class of the library is.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
    >>> message = BoundaryMessage(np.ones((5, 2)), dot=np.zeros((5, 3)))        # 5 samples; legs of size 2 and 3
    >>> message.dot.shape, message.tilde
    ((5, 3), None)
    >>> message
    BoundaryMessage(plain=(5, 2), dot=(5, 3))
    """
    plain:      Optional[NDArray] = None  # shape=F+W+C+(r,)
    dot:        Optional[NDArray] = None  # shape=F+W+K+C+(r,); at a frame r is the leg's size in the other basis
    tilde:      Optional[NDArray] = None  # shape=F+W+C+(r,), or F+W+K+C+(r,) for JtJp; flipped, as the tilde variables
    tilde_dot:  Optional[NDArray] = None  # shape=F+W+K+C+(r,); flipped; at a corewise point

    def __post_init__(self):
        for name, part in zip(self.parts._fields, self.parts):
            if part is not None and not is_ndarray(part):
                raise TypeError('BoundaryMessage: %s is an array, or None where it is zero; got a %s' % (name, type(part).__name__))

    @property
    def parts(self) -> '_Parts':
        '''The four parts in order, as a tuple.'''
        return _Parts(self.plain, self.dot, self.tilde, self.tilde_dot)

    def __repr__(self) -> str:
        return 'BoundaryMessage(%s)' % ', '.join('%s=%s' % (name, np.shape(part)) for name, part in
                                                 zip(self.parts._fields, self.parts) if part is not None)

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        raise TypeError('BoundaryMessage does not define ==: compare the parts you mean (`a is b` is identity)')

    __hash__ = None


class _Parts(NamedTuple):
    plain:      Optional[NDArray]
    dot:        Optional[NDArray]
    tilde:      Optional[NDArray]
    tilde_dot:  Optional[NDArray]


def _message_of(parts: Sequence[Any]) -> BoundaryMessage:  # unchecked: a pytree's leaves may be jax's own placeholders
    message = object.__new__(BoundaryMessage)
    for name, part in zip(_Parts._fields, parts):
        object.__setattr__(message, name, part)
    return message


if jax_available:
    jax.tree_util.register_pytree_node(BoundaryMessage, lambda message: (tuple(message.parts), None), lambda _, parts: _message_of(parts))


#####################################################
########    The setting of a call    ################
#####################################################

class _Setting(NamedTuple):
    '''What the shapes of a call are made of, read once from the frame, the sample and the jet shape.'''
    d:      int
    order:  Tuple[int, ...]
    box:    Tuple[int, ...]                 # F
    F_in:   Tuple[Tuple[int, ...], ...]             # the jet sizes of each input, len=d
    W:      Tuple[int, ...]
    C:      Tuple[int, ...]
    sizes:  Dict[str, Tuple[int, ...]]              # 'rL', 'rR', 'rG' (len=d+1), 'nD', 'nU', 'N' (len=d)
    K:      Tuple[int, ...] = ()            # the stack of directions, read off coordinates
    with_K: FrozenSet[str] = frozenset()            # the variables whose rows carry K
    kind:   Literal['probe', 'apply', 'entries'] = 'probe'
    keep_W: bool = False                    # sum_over_samples=False: a block keeps W, W+[K]+C+core
    masks:  Optional[Dict[str, NDArray]] = None            # the uniform layout's mask families; None on ragged
    frame_dot: bool = False                 # no core_directions: nu_L_dot is the frame's form (_FRAME_DOT_SHAPES)
    legs:   Tuple[Tuple[str, int], ...] = ()               # the open boundary legs, ('L', r0) then ('R', rd)


def _read_setting(
        s:               TypeMatch,                          # the parse of the call (_parse_arguments)
        kind:            Literal['probe', 'apply', 'entries'],
        call:            Literal['_manifold', '_corewise'],
        order:           Tuple[int, ...],
        graph:           Tuple[Rule, ...],
        frame_dot:       bool,                               # no core_directions were given
        keep_W:          bool,
        masks:           Optional[Dict[str, NDArray]],       # the uniform layout's mask families; None on ragged
        legs:            Tuple[Tuple[str, int], ...],        # the open boundary legs, L then R
        held_seed:       Any = None,                         # a held JtJp_seed, else a held Jp: K is read off it when
                                                             #   no direction gives one
        held_seed_name:  Optional[str] = None,               # its name, for the message
) -> _Setting:
    '''The setting of a call, from its parse: ``d``, the stacks and the jet sizes as the parse solved them, and the
    sizes under the engine's letters. A corewise point ``(B, G)`` stands for the frame ``(B, G, G, G)``, so its two
    ranks stand for all (``rR = rG = rL``, ``nU = nD``); at a frame ``rG`` is ``rL`` but ``rR`` at bond ``d``. On the uniform layout
    a size is the frame's padded width, the same at every mode (``G`` is read in ``L``'s). The stack of directions
    ``K`` is the parse's when a direction is given; otherwise it is read off a held ``JtJp_seed`` or ``Jp``, whose
    shape the table gives (a direction given as well must have the same ``K``: a ``ValueError``).'''
    d, m, W, C = s['d'], len(order), s['W'], s['C']
    r_right, n_up = ('rR', 'nU') if call == '_manifold' else ('rL', 'nD')
    if masks is None:
        sizes = dict(rL=s['rL'], rR=s[r_right], nD=s['nD'], nU=s[n_up], N=s['N'])
        sizes['rG'] = sizes['rL'][:-1] + sizes['rR'][-1:]      # G[d-1] = Hc[d-1]: its right leg in the R basis
    else:
        pads = s.pads['frame']
        sizes = dict(rL=(pads['rL'],) * (d + 1), rR=(pads[r_right],) * (d + 1), rG=(pads['rL'],) * (d + 1),
                     nD=(pads['nD'],) * d, nU=(pads[n_up],) * d, N=(pads['N'],) * d)
    K = s.sizes.get('K')                                # None: no direction was given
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
        F_in=((),) * d if kind == 'entries' else tuple(s['F_in']), W=W, C=C,
        sizes=sizes,
        K=() if K is None else K, with_K=frozenset(rule.name for rule in graph if rule.carries_K),
        kind=kind, keep_W=keep_W, masks=masks, frame_dot=frame_dot, legs=legs)


def _check_padded_widths(
        setting:  _Setting,  # of a uniform call: its sizes are the frame's widths
        sample:   NDArray,   # the packed input jets, or the index

        centers: Optional[Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)')],
        ]] = None,
        coordinates: Optional[Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)')],
        ]] = None,
        core_directions: Optional[Tuple[
            Annotated[NDArray, Spec(name='D_dot', space='X', shape='(d,)+K+C+(nD, N)')],
            Annotated[NDArray, Spec(name='G_dot', space='X', shape='(d,)+K+C+(rG, nD, rG)')],
        ]] = None,  # rG = max(rL, rR), the padded width of the point's cores
) -> None:
    '''On the uniform layout every argument is padded to the frame's widths: the packed input jets to its ``N``, and
    the core axes of every center and direction to those of the stores. The language compares an argument's padded
    width with the true sizes only, never the padded widths of two arguments (``docs/type_patterns.md``, section 5),
    so the parse leaves this rule to be checked here. ``G_dot`` is in the layout of the point's cores
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`): both its bond axes ``max(rL, rR)`` wide,
    which :py:func:`_in_the_left_width` then cuts. Structural: a ``ValueError`` naming the argument and the widths.'''
    width = {name: sizes[0] for name, sizes in setting.sizes.items()}
    width['rG'] = max(width['rL'], width['rR'])
    expected = {'Vc': ('nU', 'N'), 'Hc': ('rL', 'nD', 'rR'), 'V': ('nU', 'N'), 'H': ('rL', 'nD', 'rR'),
                'D_dot': ('nD', 'N'), 'G_dot': ('rG', 'nD', 'rG')}
    operands = [] if setting.kind == 'entries' else [('sample', sample, ('N',))]
    for argument, names, given in (('centers', ('Vc', 'Hc'), centers), ('coordinates', ('V', 'H'), coordinates),
                                   ('core_directions', ('D_dot', 'G_dot'), core_directions)):
        if given is not None:
            operands += [('%s.%s' % (argument, name), part, expected[name]) for name, part in zip(names, given)]
    for where, array, letters in operands:
        widths, got = tuple(width[letter] for letter in letters), tuple(np.shape(array)[-len(letters):])
        if got != widths:
            fix = ('; pack the sample with packing.pack_vectors(ww, N=%d)' % width['N']) if where == 'sample' else (
                '; rG = max(rL, rR), the layout of ufv_point_cores' if where.endswith('G_dot') else '')
            raise ValueError("sampling_variables: on a uniform frame every argument is padded to the frame's widths: "
                             '%s has shape %s, where the frame gives the last %s (%s) = %s%s'
                             % (where, tuple(np.shape(array)), 'axis' if len(widths) == 1 else 'axes',
                                ', '.join(letters), widths, fix))


def _check_data_space(
        setting:   _Setting,
        value:     Union[Sequence[NDArray], NDArray, numbers.Number],  # y or the full weight, as given
        what:      Literal['the data y', 'the full weight'],
) -> None:
    '''``y`` against ``z``'s shape, or the full weight against that shape without ``W``, by the rule core of
    :py:mod:`~t3toolbox.backend.sampling.packing`
    (``packing._check_against_z``, the one statement of the rule, and the checkers' too), the shapes read
    off the setting: a probe object mode by mode against ``N_i`` on a ragged frame and whole against
    ``(d,) + F + W + C + (N,)`` on a uniform one; an apply or entries object whole. Structural, static.'''
    kind, F, C = setting.kind, setting.box, setting.C
    W = setting.W if what == 'the data y' else ()
    left, right = _leg_axes(setting, ('L', 'R'))        # an open leg is an axis of z: left before the edge, right after
    if kind == 'probe' and setting.masks is None:
        expected, first = tuple(F + W + C + left + (n,) + right for n in setting.sizes['N']), len(F)
    elif kind == 'probe':
        expected, first = (setting.d,) + F + W + C + left + (setting.sizes['N'][0],) + right, 1 + len(F)
    else:
        expected, first = F + W + C + left + right, len(F)
    start = first + len(W)
    packing._check_against_z(kind, value, expected, tuple(range(start, start + len(C))), what,
                             '(F = %s, W = %s, C = %s)' % (F, setting.W, C))


def _entry(
        name:       str,
        kind:       Literal['probe', 'apply', 'entries'],
        frame_dot:  bool = False,
) -> Tuple[
    Literal['bond', 'site', 'mode', 'one'],  # the index
    Literal['F', 'leaf', 'none'],            # the jet sizes
    Optional[str],                           # the size
]:
    '''The entry of the shape table of a variable for ``kind``: the kind's own (``_KIND_SHAPES``), else ``_SHAPES``;
    with ``frame_dot`` (a call with no ``core_directions``) a route's frame form (``_FRAME_DOT_SHAPES``).'''
    table = _table_name(name)
    if frame_dot:
        table = _FRAME_DOT_SHAPES.get(table, table)
    return _KIND_SHAPES.get(kind, {}).get(table, _SHAPES[table])


def _shape(
        name:     str,
        i:        Optional[int],
        setting:  _Setting,
) -> Tuple[int, ...]:
    '''The shape of the variable ``name`` at index ``i``, from the table ``_SHAPES`` (``i`` None for ``f``,
    ``r_block_norm_sq`` and a variable of the index ``'one'``, which have no index).'''
    if name in ('f', 'y_norm_sq'):
        return setting.C
    if name in ('r_block_norm_sq', 'y_block_norm_sq'):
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
    at = i + _BOND_OFFSET[_letter(name)] if index == 'bond' else i
    return jet_sizes + setting.W + K + setting.C + left + (sizes[size][at],) + right


def _expected(name: str, setting: _Setting) -> Tuple:  # a shape, or a tuple of these over the index
    '''The shapes of the whole variable ``name``, in its form: a shape for ``f``, ``r_block_norm_sq`` and a variable
    of the index ``'one'`` (the apply kind's ``z``, ...), a tuple of shapes over the index for an indexed variable, the
    pair of those of ``V_tilde`` and ``H_tilde`` for ``g``.'''
    if name in ('g', 'JtJp', 'Kp'):
        blocks = {'g': ('V_tilde', 'H_tilde'), 'JtJp': (_twin('V_tilde'), _twin('H_tilde')),
                  'Kp': ('V_tilde_dot', 'H_tilde_dot')}[name]
        return tuple(_expected(block, setting) for block in blocks)
    if name in _SUMS or _entry(name, setting.kind)[0] == 'one':
        return _shape(name, None, setting)
    if setting.masks is not None:                       # uniform: one array, the index leading
        return (setting.d,) + _shape(name, 0, setting)
    return tuple(_shape(name, i, setting) for i in range(setting.d))


def _is_block(name: str, kind: Literal['probe', 'apply', 'entries']) -> bool:
    '''Whether a variable is a block (no jet axes; summed over the samples unless ``sum_over_samples=False``): read off
    the shape table, so the rows a ``keep_W`` reaches are not a declared set of their own.'''
    table = _table_name(name)
    return table in _SHAPES and _entry(name, kind)[1] == 'none'


def _check_form(
        where:     str,                                     # the held variable, for the messages
        value:     Any,                                     # as given
        expected:  Tuple,                                   # its shape, or a tuple of these over its index (_expected)
        per:       Optional[Literal['mode', 'site', 'bond', 'blocks']] = None,
) -> None:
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
        if packing._is_packed_vectors(value):     # the frontend's class, by its type's name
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
        'bond': 'arrays, one per site (what arrives there)',
        'blocks': 'tuples (the blocks of the Tucker cores, those of the TT cores)'}


def _per(name: str, kind: Literal['probe', 'apply', 'entries']) -> Optional[Literal['mode', 'site', 'bond', 'blocks']]:
    '''What a held variable's tuple runs over: its index in the shape table (``'mode'``, ``'site'``, ``'bond'``),
    ``'blocks'`` for the pair of ``g``, ``JtJp`` and ``Kp``; None for a variable held as one array.'''
    if name in ('g', 'JtJp', 'Kp'):
        return 'blocks'
    if name in _SUMS:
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
# environment's data, given at the entry as incoming_left and incoming_right. The engine takes its plain member, a
# vector on each end bond, b_left and b_right in the graph: the start of the plain sweeps, and what the apply
# kind's value and seed close bond d with. 'ones' (the default) closes the chain with ones; an array is that vector,
# one per base point or one per sample; 'open' leaves it open. An open leg is run as the identity laid along the
# sample stack: its axis is computed as samples, innermost in W (the inputs have an axis of 1 there: the leaves are
# computed once and broadcast), and moved to its place on the way out (left before a variable's own axes, right
# after), or contracted where the variable does not carry it.

def _leg_rule(
        name:  str,
        kind:  Literal['probe', 'apply', 'entries'],
) -> Dict[Literal['L', 'R'], Literal['carried', 'summed', 'constant']]:
    '''What a variable does with each open leg, ``'L'`` and ``'R'``: ``'carried'``, an axis of the variable;
    ``'summed'``, contracted (its seed's leg met the network there); or ``'constant'``, the variable does not depend on
    it. A value (of the type of ``z``: ``z``, ``r``, ``w_tilde``, ``Jp``, ``JtJp_seed``) carries both; a block and a
    sum contract both; ``w`` depends on neither. Otherwise the letter says which ends the variable's network reaches:
    ``mu`` the left, ``nu`` the right, ``eta`` both, ``xi`` neither. A plain or dot variable carries the legs its
    network reaches and does not depend on the others; a tilde variable sums the legs its network reaches, since its
    seed carries both legs and an end its network reaches contracts one, and carries the others.'''
    if name == 'w':
        return {'L': 'constant', 'R': 'constant'}
    if name in _SUMS + ('g', 'JtJp', 'Kp') or _is_block(name, kind):
        return {'L': 'summed', 'R': 'summed'}
    if _entry(name, kind)[0] in ('mode', 'one'):
        return {'L': 'carried', 'R': 'carried'}
    reach = {'mu': {'L'}, 'nu': {'R'}, 'eta': {'L', 'R'}, 'xi': set()}[_letter(name)]
    if 'tilde' in _base(name):
        return {leg: 'summed' if leg in reach else 'carried' for leg in ('L', 'R')}
    return {leg: 'carried' if leg in reach else 'constant' for leg in ('L', 'R')}


def _carried(name: str, kind: Literal['probe', 'apply', 'entries']) -> FrozenSet[Literal['L', 'R']]:
    '''The open legs a variable carries (:py:func:`_leg_rule`).'''
    return frozenset(leg for leg, rule in _leg_rule(name, kind).items() if rule == 'carried')


def _leg_axes(
        setting:  _Setting,
        carried:  Collection[str],          # of 'L', 'R'
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:                  # the axes before and after a variable's own
    '''The leg axes a variable has: the left leg's size if it carries it and it is open, and the right's.'''
    sizes = dict(setting.legs)
    return tuple(sizes[side] for side in ('L',) if side in carried and side in sizes), \
        tuple(sizes[side] for side in ('R',) if side in carried and side in sizes)


def _leg_sizes(
        stores:  Dict[str, Any],                   # D, U, L, R; or D, L on a corewise point
        masks:   Optional[Dict[str, NDArray]],     # the uniform families; None on ragged

        boundaries: Tuple[Union[Literal['open', 'ones'], NDArray], Union[Literal['open', 'ones'], NDArray]],  # the two arguments
) -> Annotated[Tuple[int, int], Spec(value='(rL[0], rR[d])')]:  # the sizes of the left leg and the right
    '''The sizes of the chain's own legs: bond 0 of ``L`` and bond ``d`` of ``R`` (of the point's cores on a corewise
    point); on the uniform layout the number of real slots of the end masks, which must be one across ``C`` for an open leg or a
    vector. A leg closed with ones may have another length at each element: then the largest.'''
    if masks is None:
        L, R = stores['L'], stores.get('R', stores['L'])
        return int(np.shape(L[0])[-3]), int(np.shape(R[-1])[-1])
    sizes = []
    for side, mask, boundary in zip(('left', 'right'), (masks['left'][0], masks['right'][-1]), boundaries):
        mask = np.asarray(mask, dtype=bool)
        sizes.append(int(mask.sum(axis=-1).max(initial=0)) if isinstance(boundary, str) and boundary == 'ones'
                     else np.shape(ut3_masking.ut3_end_slots(mask, side))[-2])
    return sizes[0], sizes[1]


def _boundary_vector(
        boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')]
        ],  # a boundary argument, checked
        side:     Literal['left', 'right'],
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
    if tt_operations.tt_boundary_is_open(boundary):     # the identity, on this leg's own axis
        at = legs.index(side[0].upper())
        shape = (1,) * nW + tuple(size if j == at else 1 for j in range(len(legs))) + (1,) * nC + (size,)
        b = xnp.asarray(np.eye(size).reshape(shape), dtype=dtype)
    elif isinstance(boundary, str):                     # 'ones'
        b = xnp.ones((1,) * (nW + len(legs) + nC) + (size,), dtype=dtype)
    else:
        b = xnp.asarray(boundary, dtype=dtype)
        if np.ndim(b) == 1:                             # one for all
            b = xnp.reshape(b, (1,) * (nW + len(legs) + nC) + np.shape(b))
        else:                                           # one per sample and base point
            b = xnp.reshape(b, setting.W + ones + np.shape(b)[nW:])
    if setting.masks is None:
        return b
    mask = np.asarray(setting.masks['left'][0] if side == 'left' else setting.masks['right'][-1], dtype=bool)
    if isinstance(boundary, str) and boundary == 'ones':     # 1 on the real slots of each element
        return xnp.asarray(mask.reshape((1,) * (nW + len(legs)) + mask.shape), dtype=dtype)
    E = ut3_masking.ut3_end_slots(mask, side)            # host, C+(size, width)
    E = xnp.asarray(E.reshape((1,) * (nW + len(legs)) + E.shape), dtype=dtype)
    return xnp.sum(b[..., None] * E, axis=-2)


def _parts_read(
        message:  Any,                                    # incoming_left or incoming_right, as given
        end:      Literal['left', 'right'],
        rules:    Tuple[Rule, ...],                       # the rows the call runs
        call:     Literal['_manifold', '_corewise'],
) -> Any:                                                 # a message's _Parts, None for those nothing reads; else as given
    '''The parts of a message that this call reads: the others pass unread.'''
    if not isinstance(message, BoundaryMessage):
        return message
    read = {name for rule in rules for name in _deps(rule)}
    kept = _Parts(*(part if name in read else None for part, name in zip(message.parts, _BOUNDARY[end])))
    if call == '_manifold' and (kept.tilde_dot is not None or kept.dot is not None and any(
            name.startswith('_raw.') or _table_name(name) == 'mu_dot' for name in (rule.name for rule in rules))):
        raise ValueError('sampling_variables: incoming_%s moves along core_directions, which is for a corewise point (D, G); '
                         'at a frame give the direction as coordinates' % end)
    if kept.tilde is not None and len({rule.name.startswith('_Jp.') for rule in rules if rule.start is not None
                                    and rule.start[-1] == _BOUNDARY[end][2]}) == 2:
        raise ValueError('sampling_variables: this call has two seeds, the residual (g) and Jp (JtJp), and incoming_%s has '
                         'one tilde part; ask for the two in two calls' % end)
    return kept


def _part_leg(
        k:        int,                                    # which part: the coefficient of 1, e1, e2 or e1 e2
        side:     Literal['left', 'right'],
        setting:  _Setting,
        call:     Literal['_manifold', '_corewise'],
) -> Tuple[
    int,                                                             # the leg's size; uniform: the padded width
    Optional[Annotated[NDArray, Spec(shape='C+(r, width)')]],        # uniform: the real slots, host; None on ragged
]:
    '''The leg a part of an incoming message is on. A dot part at a frame is in the other basis.'''
    family = {'left': 'right', 'right': 'left'}[side] if k == 1 and call == '_manifold' else side
    end = 0 if side == 'left' else -1
    size = setting.sizes[{'left': 'rL', 'right': 'rR'}[family]][end]
    if setting.masks is None:
        return size, None
    return size, ut3_masking.ut3_end_slots(np.asarray(setting.masks[family][end], dtype=bool), side)


def _part_K(
        k:        int,                                    # which part, and its name in the graph
        name:     str,
        rules:    Tuple[Rule, ...],                       # the rows the call runs
        setting:  _Setting,
) -> Tuple[int, ...]:                                     # its stack of directions: () for one that carries none
    '''The stack of directions of a part: a dot part has it, and a tilde part where the sweep it starts carries it.'''
    return setting.K if k in (1, 3) or any(rule.carries_K and rule.start == (name,) for rule in rules) and k else ()


def _check_message_part(
        part:     NDArray,                                # as given
        k:        int,
        side:     Literal['left', 'right'],
        K:        Tuple[int, ...],                        # its stack of directions (_part_K)
        leg:      Tuple[int, Optional[NDArray]],          # its leg (_part_leg)
        setting:  _Setting,
) -> None:
    '''A part of an incoming message has exactly the shape the call reads it in: a ``ValueError`` otherwise.'''
    size, E = leg
    expected = setting.box + setting.W + K + setting.C + (size if E is None else np.shape(E)[-2],)
    if np.shape(part) != expected:
        raise ValueError('sampling_variables: incoming_%s.%s has shape %s, where this call needs %s: %s and the leg\'s %ssize'
                         % (side, _Parts._fields[k], np.shape(part), expected, 'F+W+K+C' if K else 'F+W+C',
                            '' if E is None else 'real '))


def _message_part(
        part:     Optional[Annotated[NDArray, Spec(shape='F+W+K+C+(r,)')]],  # as given; None: zero
        k:        int,                                    # which: the coefficient of 1, e1, e2 or e1 e2
        side:     Literal['left', 'right'],
        K:        Tuple[int, ...],                        # its stack of directions: () for one that carries none
        setting:  _Setting,                               # the call's, with W the samples (no legs)
        call:     Literal['_manifold', '_corewise'],
        dtype:    Any,
        xnp,
) -> Optional[Annotated[NDArray, Spec(shape='F+W+legs+K+C+(width,)')]]:  # width as _boundary_vector's
    '''One part of an incoming message in the engine's layout: an axis per open leg after the samples and, on the
    uniform layout, the real slots of the end mask at the padded width. A dot part at a frame is in the other basis.'''
    if part is None and k > 0:
        return None
    m, nW, nC, legs = len(setting.order), len(setting.W), len(setting.C), tuple(size for _, size in setting.legs)
    size, E = _part_leg(k, side, setting, call)
    if part is None:                                       # no plain part: zero, and the other parts may be there
        return xnp.zeros(setting.box + setting.W + legs + setting.C + (size,), dtype=dtype)
    _check_message_part(part, k, side, K, (size, E), setting)
    x = xnp.asarray(part, dtype=dtype)
    at = m + nW
    x = xnp.reshape(x, np.shape(x)[:at] + (1,) * len(legs) + np.shape(x)[at:])
    x = xnp.broadcast_to(x, np.shape(x)[:at] + legs + np.shape(x)[at + len(legs):])
    if E is None:
        return x
    return xnp.sum(x[..., None] * xnp.asarray(E, dtype=dtype), axis=-2)


def _each_array(value: Any, fn: Callable[[NDArray], NDArray]) -> Any:
    '''``fn`` on every array of a value: an array, or nested tuples and lists of them.'''
    if isinstance(value, (tuple, list)):
        return tuple(_each_array(item, fn) for item in value)
    return fn(value)


def _legs_out(
        name:     str,                      # the variable
        value:    Any,                      # as the engine made it, the open legs innermost in W
        setting:  _Setting,                 # the call's, with W the samples and its open legs
) -> Any:                                   # with the legs it carries in place, the others contracted
    '''A variable with its legs in place, by :py:func:`_leg_rule`: each leg it carries after its stacks, the left one
    before its own axes and the right one after; a leg it sums, summed; a leg it does not depend on, read at index 0.'''
    if not setting.legs or name in _SUMS:
        return value
    kind, uniform, nl = setting.kind, setting.masks is not None, len(setting.legs)
    block = name in ('g', 'JtJp', 'Kp') or (name != 'w' and _is_block(name, kind))
    if block:
        if not setting.keep_W:                          # summed over the samples, the legs among them
            return value
        before, n_edge, lead = len(setting.W), 0, int(uniform)
    else:
        one = name != 'w' and _entry(name, kind)[0] == 'one'
        lead = int(uniform and not one and not name.startswith(_OUT))      # an outgoing end is one array
        before, n_edge = len(setting.order) + len(setting.W), 0 if one else 1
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


def _real_slots(
        node:   str,                                                    # a chain's outgoing end, a node of the graph
        value:  Annotated[NDArray, Spec(shape='F+W+K+C+(r,)')],         # as the engine made it, r the padded width
        graph:  Tuple[Rule, ...],
        masks:  Optional[Dict[str, NDArray]],                           # the uniform families; None on ragged
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(k,)')]:  # k = the bond's real length, as an incoming message has it
    '''The outgoing end of a uniform chain at its real slots, in order; a ragged one as it is.'''
    if masks is None:
        return value
    rule = next(rule for rule in graph if rule.name == node)
    side = 'right' if rule.step[0] == 'last' else 'left'
    mask = masks[_STORE_FAMILY[rule.reads[1]]][-1 if side == 'right' else 0]
    xnp, _, _ = get_backend(False, is_jax_ndarray(value))
    E = xnp.asarray(ut3_masking.ut3_end_slots(mask, side), dtype=value.dtype)              # host, C+(k, r)
    return xnp.sum(value[..., None, :] * E, axis=-1)


def _over_stack(
        y:        Any,                                   # the data as given: each C axis 1 or full; None
        setting:  _Setting,
        kind:     Literal['probe', 'apply', 'entries'],
) -> Any:                                   # each array with the full stack C, as z has it
    '''The data with each of its ``C`` axes at the stack's size: data shared by the stack (size-1 ``C`` axes) is the
    same data at every base point, so a sum over the stack counts it once per base point. The ``C`` axes are the last
    before the mode edge (probe: one axis; apply and entries: none).'''
    if y is None or not setting.C:
        return y
    edge = 1 if kind == 'probe' else 0
    xnp, _, _ = get_backend(False, tree_contains_jax(y))

    def full(a):
        shape = np.shape(a)
        if len(shape) == 0:
            return a
        n = len(shape) - edge - len(setting.C)
        return xnp.broadcast_to(xnp.asarray(a), shape[:n] + tuple(setting.C) + shape[len(shape) - edge:])
    return _each_array(y, full)


def _legs_in(
        value:    Any,                      # of the type of z, as given: its legs in place
        setting:  _Setting,                 # the call's, with W the samples and its open legs
        lead:     int,                      # 1 for a packed probe object (the mode axis), else 0
) -> Any:                                   # the legs innermost in W, as the engine runs them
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
        step_name:    str,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        keep_W:       Optional[bool] = None,      # a block row's flag; None for any other row (not passed)
) -> Callable:
    '''The map body of a site step: one stable object per statics (scan and map bodies close over hashable
    statics only: the record, the box, the form, the first pairs and a block's ``keep_W``, nothing per site).'''
    statics = dict(lens=lens, order=order, form=form, first_pairs=first_pairs)
    if keep_W is not None:
        statics['keep_W'] = keep_W

    def body(x):
        return (getattr(sampling_steps, step_name)(*x, **statics),)
    return body


@functools.lru_cache(maxsize=None)
def _sweep_body(
        step_name:    str,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Callable:
    '''The scan body of a sweep step: the carry first, then the site's arrays.'''
    def body(carry, x):
        new = getattr(sampling_steps, step_name)(carry, *x, lens=lens, order=order, form=form, first_pairs=first_pairs)
        return new, (new,)
    return body


@functools.lru_cache(maxsize=None)
def _at_all_sites(body: Callable) -> Callable:              # body: a _site_body, one object per statics
    '''The map of a site step over all the sites at once: one stable compiled function per body, so that a second eager call
    traces nothing.'''
    return jax.jit(jax.vmap(body))


def _read_first_pairs(
        first_pairs:  Any,                          # as given: a mapping, its items, or None
) -> Tuple[Tuple[str, Tuple[int, int]], ...]:  # its items, sorted: hashable, and one for equal tables
    '''The table of first pairs. A key that is not a three-operand string of the steps would be ignored, so it raises.'''
    table = dict(() if first_pairs is None else first_pairs)
    for string, pair in table.items():
        if string not in sampling_steps.THREE_OPERAND_STEPS:
            raise ValueError('sampling_variables: first_pairs names %r, which is not a three-operand string of the steps; '
                             'they are %s' % (string, ', '.join(sorted(sampling_steps.THREE_OPERAND_STEPS))))
        if pair not in ((0, 1), (0, 2), (1, 2)):
            raise ValueError('sampling_variables: first_pairs[%r] is one of (0, 1), (0, 2), (1, 2); got %r' % (string, pair))
    return tuple(sorted(table.items()))


def _run(
        rule:           Rule,
        values:         Dict[str, Any],         # every variable made or held so far, the stores and the arguments
        lens:           contractions.GroupLengths,
        setting:        _Setting,
        form:           Literal['loop', 'scan'],
        first_pairs:    Tuple[Tuple[str, Tuple[int, int]], ...],
        sites_at_once:  bool,                   # True only on the uniform layout with jax arrays
        dtype:          Any,
        xnp, xmap, xscan,
) -> Any:
    driver, step_name = rule.step
    args = [values[name] for name in rule.reads]
    order = setting.order
    if driver == 'whole':
        return getattr(sampling_steps, step_name)(*args, lens=lens, order=order, form=form, first_pairs=first_pairs,
                                                  kind=setting.kind)
    if driver == 'site':
        keep_W = setting.keep_W if _is_block(rule.name, setting.kind) else None     # a block row: summed or not
        body = _site_body(step_name, lens, order, form, first_pairs, keep_W)
        return (_at_all_sites(body)(tuple(args)) if sites_at_once else xmap(body, tuple(args)))[0]
    if driver in ('last', 'first'):                         # one step beyond a chain: args[0] is the chain
        site = -1 if driver == 'last' else 0
        chain, *others = args
        out = _sweep_body(step_name, lens, order, form, first_pairs)(chain[site], tuple(arg[site] for arg in others))[0]
        if setting.masks is None:
            return out
        bond = setting.masks[_STORE_FAMILY[rule.reads[1]]][-1 if driver == 'last' else 0]      # C+(size,)
        return out * bond.reshape((1,) * (np.ndim(out) - bond.ndim) + bond.shape)
    store = args[0]                                         # a sweep's first read: the TT store it sweeps through
    at_start = driver == 'left'
    size = np.shape(store[0])[-3] if at_start else np.shape(store[-1])[-1]
    stacks = setting.W + (setting.K if rule.carries_K else ()) + tuple(np.shape(store[0])[:-3])     # W + [K] + C
    *node, b = [values[name] for name in rule.start]        # (b,), or (node, b): a node times it; checked at import
    if b is None:
        start = sampling_steps.start_zeros(setting.box, setting.W, stacks[len(setting.W):], size, dtype, xnp)
    elif node:
        start = sampling_steps.start_seeded(node[0], b, stacks, lens, size, order, form, first_pairs, xnp)
    else:
        start = sampling_steps.start_vector(b, setting.box, stacks, size, lens, dtype, xnp)
    if setting.masks is not None:                           # uniform: the start on the real slots of the end bond only
        bond = setting.masks[_STORE_FAMILY[rule.reads[0]]][0 if at_start else -1]       # C+(size,)
        start = start * bond.reshape((1,) * (np.ndim(start) - bond.ndim) + bond.shape)
    body = _sweep_body(step_name, lens, order, form, first_pairs)        # d - 1 steps: the one beyond is a row of its own (_OUT)
    one = (start,) if setting.masks is None else start[None]
    if at_start:
        if setting.d == 1:
            return one
        return xprepend(start, xscan(body, start, tuple(arg[:-1] for arg in args))[1][0])
    if setting.d == 1:
        return one
    return xappend(xscan(body, start, tuple(arg[:0:-1] for arg in args))[1][0][::-1], start)


def _leaves(value: Any) -> List[NDArray]:
    '''The arrays of a value: an array, or nested tuples and lists of them; ``None`` has none.'''
    if value is None:
        return []
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in _leaves(item)]
    return [value]


def _cast(value: Any, dtype: Any, xnp) -> Any:
    '''An array, or nested tuples and lists of them, cast to ``dtype`` by ``xnp``.'''
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return tuple(_cast(item, dtype, xnp) for item in value)
    return xnp.asarray(value, dtype=dtype)


#####################################################
########    The samples in parts    #################
#####################################################
# chunk_ndim: with W = W_seq + W_once, the call is the combination, over the index s of W_seq, of the same call on the slice s
# of the sample. That is applied as it stands: every argument that carries W is sliced, sampling_variables is called on
# the slice, and its outputs are added up or written into place. Where W sits in an argument or an output is read
# off its declared shape (_sample_axis). Nothing is transposed or reshaped whole: one slice is read and one written at a time.

@dc.dataclass(frozen=True, eq=False)
class _CallInParts(ValueHashedFields):
    '''A call on jax, or run on parts of the sample (in sequence over ``W_seq``, or one on each device), but for its arrays: static, and
    hashed by value, the masks included, so that equal calls share one compiled program (:py:func:`_program_in_sequence`,
    :py:func:`_program_on_devices`).'''
    W_seq:     Tuple[int, ...]                      # (): the samples all at once, or the parts are the devices'
    arrays:    Tuple[str, ...]                      # the arguments given as arrays, by name
    axes:      Tuple[Any, ...]                      # aligned with arrays: the axis where W starts, None where there is no W;
                                                    #   or a tuple of these over the argument's members
    combined:  Tuple[Any, ...]                      # aligned with want: the axis where W starts, 'sum', or 'same'; or a pair
    statics:   Tuple[Tuple[str, Any], ...]          # the arguments that are not arrays: (name, value)
    tail:      Tuple[Any, ...]                      # a uniform frame's shape and masks; () on ragged
    held:      Tuple[str, ...]                      # the names of the held variables


def _axes_in_sequence(
        chunk_ndim:  int,                           # as given
        W:           Tuple[int, ...],
) -> Tuple[int, ...]:                               # W_seq: the axes of W before the last chunk_ndim
    if isinstance(chunk_ndim, bool) or not isinstance(chunk_ndim, numbers.Integral):
        raise TypeError('sampling_variables: chunk_ndim is the number of sample axes in a chunk, an integer, or None '
                        'for all of them; got %r' % (chunk_ndim,))
    if chunk_ndim < 0:
        raise ValueError('sampling_variables: chunk_ndim is the number of sample axes in a chunk, 0 or more; got %d' % chunk_ndim)
    return W[:max(len(W) - chunk_ndim, 0)]


def _sample_axis(
        name:     str,                              # a variable, or an outgoing message (an incoming one has its layout)
        setting:  _Setting,
) -> Optional[int]:
    '''The axis at which the sample stack ``W`` starts in each array of a variable, read off its declared shape with ``W``
    marked; None if it keeps no ``W``. The sample has its axes where its leaf ``xi`` has them; ``y`` is of the type of ``z``.'''
    marked = setting._replace(W=('W',))
    shape = _shape('mu', 0, marked) if name in _OUTGOING else _expected('xi' if name == 'w' else name, marked)
    while shape and isinstance(shape[0], tuple):    # over the index, or a pair of blocks: alike in all of them
        shape = shape[0]
    return shape.index('W') if 'W' in shape else None


def _how_combined(
        name:     str,                              # a wanted variable
        held:     FrozenSet[str],
        rules:    Tuple[Rule, ...],                 # the rows the call runs
        setting:  _Setting,
) -> Union[None, int, str, Tuple]:
    '''How a variable is made from its slices: an axis, where ``W`` starts, for one that keeps ``W`` (each slice is written
    into place); ``'sum'`` for a sum over the samples; ``'same'`` for a held sum, which every slice returns as it was
    given. A pair of blocks goes block by block, since one of the two may be held.'''
    axis = _sample_axis(name, setting)
    if axis is not None:
        return axis
    if name in held:
        return 'same'
    reads = next((rule.reads for rule in rules if rule.name == name and rule.step[1] == 'g_step'), None)
    return 'sum' if reads is None else tuple(_how_combined(block, held, rules, setting) for block in reads)


def _each(
        fn:      Callable,                          # (how, array, ...) -> array
        how:     Any,                               # one for all the arrays below, or a tuple of them over the members
        *trees:  Any,                               # nested tuples and lists of arrays, of one structure
) -> Any:                                           # the tree of fn's values; None stays None
    if trees[0] is None:
        return None
    if isinstance(trees[0], (tuple, list)):
        hows = how if isinstance(how, tuple) else (how,) * len(trees[0])
        return tuple(_each(fn, *members) for members in zip(hows, *trees))
    return fn(how, *trees)


def _multi_index(
        t:      Union[int, NDArray],                # a position in the flattened stack; traced in a scan
        W_seq:  Tuple[int, ...],
) -> Tuple[Union[int, NDArray], ...]:               # its index in W_seq, the last axis fastest
    s = []
    for size in reversed(W_seq):
        s.append(t % size)
        t = t // size
    return tuple(reversed(s))


def _slice_at(
        x:     Annotated[NDArray, Spec(shape='A+~W_seq+B')],
        axis:  Optional[int],                       # the length of A; None: x has no W
        s:     Tuple[Union[int, NDArray], ...],     # an index in W_seq
) -> Annotated[NDArray, Spec(shape='A+B')]:         # the slice s; an axis of 1 is the same for every s
    if axis is None:
        return x
    shape, end = np.shape(x), axis + len(s)
    s = tuple(0 if size == 1 else i for i, size in zip(s, shape[axis:end]))
    if not is_jax_ndarray(x):
        return np.asarray(np.asarray(x)[(slice(None),) * axis + s])
    starts = (0,) * axis + s + (0,) * (len(shape) - end)
    return jax.lax.dynamic_slice(x, starts, shape[:axis] + (1,) * len(s) + shape[end:]).reshape(shape[:axis] + shape[end:])


def _nothing_yet(
        how:    Union[int, str],                    # _how_combined's
        part:   Any,                                # a slice's output, or its shape and dtype
        W_seq:  Tuple[int, ...],
        xnp,
) -> NDArray:                                       # zeros of the shape of the whole output
    shape = tuple(part.shape)
    return xnp.zeros(shape if isinstance(how, str) else shape[:how] + W_seq + shape[how:], dtype=part.dtype)


def _with_slice(
        how:   Union[int, str],                     # _how_combined's
        out:   NDArray,                             # what the slices before this one made
        part:  NDArray,                             # this slice's output
        s:     Tuple[Union[int, NDArray], ...],     # its index in W_seq
) -> NDArray:                                       # out with part added, or written into place (numpy: out itself)
    if how == 'sum':
        out += part                                 # numpy: in out itself, which stays an array at C = ()
        return out
    if how == 'same':
        return part
    if not is_jax_ndarray(out):
        out[(slice(None),) * how + s] = part
        return out
    shape = np.shape(part)
    starts = (0,) * how + s + (0,) * (len(shape) - how)
    return jax.lax.dynamic_update_slice(out, part.reshape(shape[:how] + (1,) * len(s) + shape[how:]), starts)


def _on_slice(
        call:    _CallInParts,
        arrays:  Tuple[Any, ...],                   # aligned with call.arrays: the whole arguments
        s:       Tuple[Union[int, NDArray], ...],   # an index in W_seq
) -> Tuple[Any, ...]:                               # aligned with want; a message as the tuple of its parts
    '''The same call on the slice ``s`` of the sample.'''
    return _on_part(call, _each(lambda axis, x: _slice_at(x, axis, s), call.axes, arrays))


def _on_part(
        call:    _CallInParts,
        arrays:  Tuple[Any, ...],                   # aligned with call.arrays: the arguments, with a part of the samples
) -> Tuple[Any, ...]:                               # aligned with want; a message as the tuple of its parts
    given = dict(zip(call.arrays, arrays))
    for end in ('incoming_left', 'incoming_right'):
        if isinstance(given.get(end), tuple):
            given[end] = BoundaryMessage(*given[end])
    held = HeldVariables(**dict(zip(call.held, given.pop('held'))))
    out = sampling_variables(frame=given.pop('frame') + call.tail, held=held, **given, **dict(call.statics))
    return tuple(tuple(value.parts) if isinstance(value, BoundaryMessage) else value for value in out)


@functools.lru_cache(maxsize=512)       # bounded: on the uniform layout every new set of masks is a new program
def _program_in_sequence(call: _CallInParts) -> Callable:       # the arrays, whole -> the outputs, whole
    '''One stable compiled function per call: the zeros and the scan over the slices. The zeros are made inside it, so that the
    outputs are in memory once, written into place; given to a compiled scan as its start, they would be there beside its result.
    With all the samples at once it is the call itself, with no zeros and no scan. Inside a caller's trace it is a part of the
    caller's program (``inline``).'''
    def body(carry, t):                             # closes over the statics alone: the arrays are in the carry, unchanged
        arrays, out = carry
        s = _multi_index(t, call.W_seq)
        part = _on_slice(call, arrays, s)
        return (arrays, _each(lambda how, a, p: _with_slice(how, a, p, s), call.combined, out, part)), None

    def program(arrays):
        if not call.W_seq:
            return _on_part(call, arrays)
        shapes = jax.eval_shape(lambda arrays: _on_slice(call, arrays, (0,) * len(call.W_seq)), arrays)

        def start(how, part):       # inside shard_map all but a held sum, returned as it was given, differ from device to device
            zeros = _nothing_yet(how, part, call.W_seq, jax.numpy)
            return zeros if how == 'same' else vary_alike(zeros, arrays)
        init = (arrays, _each(start, call.combined, shapes))
        return jax.lax.scan(body, init, jax.numpy.arange(int(np.prod(call.W_seq))))[0][1]
    return jax.jit(program, inline=True)


def _run_in_sequence(
        call:     _CallInParts,
        arrays:   Tuple[Any, ...],                  # aligned with call.arrays: the whole arguments
        use_jax:  bool,
) -> Tuple[Any, ...]:                               # aligned with want; a message as the tuple of its parts
    '''The call on every slice, combined: a loop on numpy, one compiled program on jax.'''
    if use_jax:
        return _program_in_sequence(call)(arrays)
    out = None
    for t in range(int(np.prod(call.W_seq))):
        s = _multi_index(t, call.W_seq)
        part = _on_slice(call, arrays, s)
        if out is None:
            out = _each(lambda how, p: _nothing_yet(how, p, call.W_seq, np), call.combined, part)
        out = _each(lambda how, a, p: _with_slice(how, a, p, s), call.combined, out, part)
    return out


# mesh: the first axis of W is split over the devices of a mesh, and each makes the call on its own part.

def _split_at(
        axis:  Union[None, int, str],               # where W starts; None or a word ('sum', 'same'): replicated
        mesh:  'jax.sharding.Mesh',
) -> 'jax.sharding.PartitionSpec':                  # the layout with W's first axis split over all the axes of the mesh
    P = jax.sharding.PartitionSpec
    return P(*(None,) * axis, mesh.axis_names) if isinstance(axis, int) else P()


def _check_mesh(
        mesh:  Any,                                 # as given
        W:     Tuple[int, ...],
) -> None:
    if not jax_available or not isinstance(mesh, jax.sharding.Mesh):
        raise TypeError('sampling_variables: mesh is a jax.sharding.Mesh, or None; got a %s' % type(mesh).__name__)
    if not hasattr(jax.lax, 'pcast'):       # a limitation: this is one compiled program for each call, and the CPU compiler
        raise NotImplementedError(          #   of jax 0.4.30 did not finish on some with jets
            'sampling_variables: mesh needs a newer jax, one that has jax.lax.pcast; this is jax %s' % jax.__version__)
    if not W or W[0] % mesh.size:
        raise ValueError('sampling_variables: with a mesh the first axis of the sample stack is split evenly over its %d '
                         'devices; the sample has the stack W = %s' % (mesh.size, W))


def _check_layout(
        name:   str,                                # the argument, for the message
        x:      Any,                                # one of its arrays
        axis:   Optional[int],                      # where W starts; None: x has no samples
        split:  bool,                               # False: the first axis of W is 1 here, and broadcasts
        mesh:   'jax.sharding.Mesh',
) -> None:
    '''An array with sample axes is laid out as the devices will read it, so that jax moves no sample. A traced array does not
    tell its layout, and passes.'''
    if axis is None or isinstance(x, jax.core.Tracer):
        return
    if not split:
        ok = not is_jax_ndarray(x) or x.sharding.is_fully_replicated
    else:
        ok = is_jax_ndarray(x) and jax.sharding.NamedSharding(mesh, _split_at(axis, mesh)).is_equivalent_to(x.sharding, x.ndim)
    if not ok:
        raise ValueError(
            'sampling_variables: %s, of shape %s, must be %s; it is %s. No sample is moved between devices here: place the '
            'array with jax.device_put(array, jax.sharding.NamedSharding(mesh, %s)) first'
            % (name, tuple(np.shape(x)), 'split along its axis %d, the first sample axis, over the devices of the mesh' % axis
               if split else 'the same on every device, its first sample axis being 1',
               'laid out as %s' % (x.sharding,) if is_jax_ndarray(x) else 'not a jax array', _split_at(axis if split else None, mesh)))


@functools.lru_cache(maxsize=None)
def _program_on_devices(
        call:   _CallInParts,
        mesh:   'jax.sharding.Mesh',
        split:  Tuple[Any, ...],                    # aligned with call.arrays: the axis split in each array, None: replicated
) -> Callable:                                      # the arrays, whole -> the outputs, whole
    '''One stable compiled function per call. jax's check of what may differ between the devices stays on: it refuses an output
    said to be replicated that was not added up.'''
    def on_one_device(arrays):
        out = _on_part(call, arrays)
        return _each(lambda how, x: jax.lax.psum(x, mesh.axis_names) if how == 'sum' else x, call.combined, out)

    layouts = lambda axes: jax.tree_util.tree_map(lambda axis: _split_at(axis, mesh), axes, is_leaf=lambda axis: axis is None)
    return jax.jit(jax.shard_map(on_one_device, mesh=mesh, in_specs=(layouts(split),), out_specs=layouts(call.combined)))


def _run_on_devices(
        call:    _CallInParts,
        arrays:  Tuple[Any, ...],                   # aligned with call.arrays: the whole arguments
        mesh:    'jax.sharding.Mesh',
        W:       Tuple[int, ...],
) -> Tuple[Any, ...]:                               # aligned with want; a message as the tuple of its parts
    '''The call on every device's samples, combined.'''
    def split_axis(name, axis, value):              # the axis split in each array of an argument; checks its layout
        if value is None:
            return None
        if isinstance(value, (tuple, list)):
            axes = axis if isinstance(axis, tuple) else (axis,) * len(value)
            names = call.held if name == 'held' else getattr(value, '_fields', range(len(value)))
            return tuple(split_axis('%s[%r]' % (name, k), a, v) for k, a, v in zip(names, axes, value))
        split = axis is not None and (np.shape(value)[axis] == W[0])
        _check_layout(name, value, axis, split, mesh)
        return axis if split else None
    split = tuple(split_axis(*argument) for argument in zip(call.arrays, call.axes, arrays))
    as_tuples = _each(lambda axis, x: x, call.axes, arrays)
    return _program_on_devices(call, mesh, split)(as_tuples)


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
        frame: Union[
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],  # a frame: D, U, L, R, shape, masks
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                    # a point: B, G, shape, masks
        ],
) -> Dict[Literal['down', 'up', 'left', 'right', 'G', 'N'], NDArray]:  # the mask families, host numpy
    """The mask families of a uniform frame or point, checked to be concrete (a traced mask raises)."""
    if len(frame) == 6:
        shape, (down, up, left, right) = frame[4], frame[5]
    else:
        shape, (down, left) = frame[2], frame[3]
        up, right = down, left
    require_concrete_masks(down, up, left, right)
    width = np.shape(left)[-1]                                  # the point's cores G, read in L's padded width
    fit = lambda mask: np.pad(mask, [(0, 0)] * (np.ndim(mask) - 1)
                              + [(0, max(width - np.shape(mask)[-1], 0))])[..., :width]
    G = np.concatenate([fit(left[:-1]), fit(right[-1:])], axis=0)
    return dict(down=down, up=up, left=left, right=right, G=G,
                N=prefix_mask(np.asarray(shape), np.shape(frame[0])[-1]))


def _masked(
        x:      Annotated[NDArray, Spec(shape='(d,)+stack+core')],      # stack ends in C; core: one axis per
                                                                        #   entry of spec
        spec:   Tuple[Tuple[str, Optional[Literal['lo', 'hi']]], ...],  # one (family, part) per trailing core axis
        masks:  Dict[str, NDArray],                                     # the families, host numpy
) -> Annotated[NDArray, Spec(shape='(d,)+stack+core')]:  # x masked: x's dtype and array module
    """``x`` masked by the masks of ``spec``, each a host array ``(lead,) + C + (size,)`` (``N``'s with no ``C``)
    placed on its axis, right-aligned against the stacks so that a ``W`` or ``K`` before ``C`` broadcasts, and their
    AND formed on the host. The result has ``x``'s dtype and array module. No mask, no change."""
    if not spec:
        return x
    n_core = len(spec)
    n_stack = np.ndim(x) - 1 - n_core
    total = None
    for j, (family, part) in enumerate(spec):
        mask = masks[family]                             # host bool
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
        value:    Any,                      # a variable of the uniform layout, or a pair of blocks
        setting:  _Setting,
) -> Any:
    """A variable, a block or a pair of blocks masked by its table entry; ``'w'`` (the sample as read,
    or the entries kind's one-hot vectors) on ``N``; a variable of no index or with no padded axis (the apply kind's
    ``z``, ``f``, the sums) as it is."""
    if name == 'w':
        return _masked(value, _UNIFORM_MASKS['w'], setting.masks)
    if name in ('g', 'JtJp', 'Kp'):
        blocks = {'g': ('V_tilde', 'H_tilde'), 'JtJp': (_twin('V_tilde'), _twin('H_tilde')),
                  'Kp': ('V_tilde_dot', 'H_tilde_dot')}[name]
        return tuple(_mask_variable(block, part, setting) for block, part in zip(blocks, value))
    if name in _SUMS or _table_name(name) not in _SHAPES:
        return value
    index, _, size = _entry(name, setting.kind, setting.frame_dot)
    if index == 'one':
        return value
    if index == 'bond':                                 # bonds 0 .. d-1 of the mu family, 1 .. d of the nu family
        return _masked(value, ((_SIZE_MASKS[size][0][0], 'lo' if _letter(name) == 'mu' else 'hi'),), setting.masks)
    return _masked(value, _SIZE_MASKS[size], setting.masks)


def _uniform_index(
        index:  Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # the entries kind's grid points
        shape:  Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],              # the real mode sizes
) -> Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')]:  # the index, a negative one wrapped by its real N[i]
    """The entries kind's index on a padded ``D``, its range read by the real mode sizes. That it is one array of an
    integer dtype (not bool) is the parse's (:py:func:`_parse_arguments`). As on the ragged layout, a numpy index
    outside ``[-N_i, N_i)`` raises an ``IndexError`` (on the padded layout it would read a masked column, a silent
    zero), and a negative one counts from ``N_i``, not from the padded ``N``. A jax index (maybe traced) cannot be
    checked for its range: one out of range reads a zero column."""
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

_OUTGOING = {'outgoing_right': 'mu', 'outgoing_left': 'nu'}     # what a piece sends, by the end it leaves at: the letter


def _message_nodes(
        side:     Literal['outgoing_left', 'outgoing_right'],
        kind:     Literal['probe', 'apply', 'entries'],
        present:  FrozenSet[str],                             # the facts of the call: the arguments given, the call type
        made:     FrozenSet[str],                             # the variables the rest of the call makes or holds
) -> Tuple[Optional[str], ...]:  # len=4: the nodes of the coefficients of 1, e1, e2, e1 e2; None for none
    '''The four coefficients of an outgoing message, as nodes of the graph: those that move in this call. A direction
    moves the cores (e1, the dot); a seed moves the inputs of the probe kind (e2, the tilde): ``Jp``'s when the call
    makes the adjoint seeded by it, else the residual's. For apply and entries the seed is one array that every piece
    is given, and each forms the tilde from it: none is sent. The tilde-dot is defined on a corewise point.'''
    letter, manifold = _OUTGOING[side], '_manifold' in present
    if manifold and 'core_directions' in present:
        raise ValueError('sampling_variables: %s with core_directions is for a corewise point (D, G); at a frame give '
                         'the direction as coordinates' % side)
    dot = {('mu', True): 'mu_R_dot', ('nu', True): '_frame.nu_L_dot', ('mu', False): 'mu_dot',
           ('nu', False): '_raw.nu_dot'}[letter, manifold]
    moves = bool({'coordinates', 'core_directions'} & present)
    by_Jp, by_r = 'JtJp_seed' in made, 'w_tilde' in made
    if kind != 'probe':
        tilde = None
    elif by_Jp and by_r:
        raise ValueError('sampling_variables: %s: this call has two seeds, the residual (g) and Jp (JtJp), so two tilde '
                         'messages; ask for the two in two calls' % side)
    else:
        tilde = _twin(letter + '_tilde') if by_Jp else letter + '_tilde' if by_r or 'y' in present else None
    both = letter + '_tilde_dot' if moves and tilde == letter + '_tilde' and not manifold else None
    return tuple(node and _OUT + node for node in (letter, dot if moves else None, tilde, both))


def _closure_facts(
        kind:             str,              # as given: checked here
        frame:            Tuple,            # as given: frame_form reads its form
        want:             Sequence[str],    # as given: checked here
        order:            Any,              # as given: read here
        y:                Any,              # presence only
        coordinates:      Any,              # presence only
        core_directions:  Any,              # presence only
        centers:          Any,              # that it is a pair, and its presence
        held:             Any,              # that it is a HeldVariables or None, and its filled slots
        incoming_right:   Any,              # whether it is a message with a dot part
) -> Tuple[
    Tuple[int, ...],                    # order, read
    Tuple[str, ...],                    # want
    bool,                               # uniform: the frame's layout
    Literal['_manifold', '_corewise'],  # call
    FrozenSet[str],                     # the names held
    bool,                               # w_given: 'w' is the sample as given, not a row of the graph
    Dict[str, Tuple[Optional[str], ...]],  # the outgoing messages wanted: each the nodes of its four coefficients
    Tuple[Rule, ...],                   # the rows to run, in dependency order
]:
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
    names = _names(kind, call) + tuple(_OUTGOING)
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
               | ({_HELD_SEED} if 'JtJp_seed' in held_names else frozenset())
               | ({_MOVING_RIGHT} if isinstance(incoming_right, BoundaryMessage) and incoming_right.dot is not None
                  else frozenset()))
    w_given = 'w' not in _made(_GRAPHS[kind, call])    # probe, apply: 'w' is the sample as given, no row
    variables = tuple(name for name in want if name not in _OUTGOING and not (name == 'w' and w_given))
    rules = _closure(kind, variables, held_names, present)
    messages = {}
    if set(want) & set(_OUTGOING):
        made = frozenset(rule.name for rule in rules) | held_names
        messages = {name: _message_nodes(name, kind, present, made) for name in want if name in _OUTGOING}
        nodes = tuple(node for message in messages.values() for node in message if node is not None)
        rules = _closure(kind, variables + nodes, held_names, present)
    return order, want, uniform, call, held_names, w_given, messages, rules


def frame_shape(
        frame: Union[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]],  # a frame: D, U, L, R
            Tuple[Sequence[NDArray], Sequence[NDArray]],                                        # a corewise point: B, G
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],    # a uniform frame
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                      # a uniform point
        ],                                                                                      # any of the four forms
) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:  # the mode sizes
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
        frame: Union[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]],  # a frame: D, U, L, R
            Tuple[Sequence[NDArray], Sequence[NDArray]],                                        # a corewise point: B, G
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],    # a uniform frame
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                      # a uniform point
        ],                                                                                      # any of the four forms
) -> Annotated[Tuple[int, ...], Spec(value='C')]:  # the stack of base points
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
        frame: Union[
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],  # a uniform frame
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                    # a uniform point
        ],                                                                                    # a ragged one is refused
) -> int:  # N, the padded width of the supercores' mode axis, >= max(shape)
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
        kind: Literal['probe', 'apply', 'entries'],
        frame: Union[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]],  # a frame: D, U, L, R
            Tuple[Sequence[NDArray], Sequence[NDArray]],                                        # a corewise point: B, G
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],    # a uniform frame
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                      # a uniform point
        ],                                                                                      # its form is read
        sample: Union[
            Sequence[NDArray],                        # probe, apply: the input jets, one array per mode
            Sequence[Union[NDArray, int]],            # entries: the index, numpy's multi-index
            NDArray,                                  # on a uniform frame: either, as one array
        ],                                            # not read (None allowed)
        want: Sequence[str],  # variable names

        order:         Tuple[int, ...] = (),                                            # the jet shape
        y:             Union[None, Sequence[NDArray], NDArray, numbers.Number] = None,  # presence only
        block_weight:  Union[None, NDArray, float] = None,                              # not read
        full_weight:   Union[None, Sequence[NDArray], NDArray, numbers.Number] = None,  # not read

        coordinates:      Optional[Tuple[RaggedOrUniform, RaggedOrUniform]] = None,  # presence only
        core_directions:  Optional[Tuple[RaggedOrUniform, RaggedOrUniform]] = None,  # presence only
        centers:          Optional[Tuple[RaggedOrUniform, RaggedOrUniform]] = None,  # presence only

        sum_over_samples:  bool = True,                     # not read
        held:              Optional[HeldVariables] = None,  # its filled slots

        incoming_left:   Union[Literal['open', 'ones'], NDArray] = 'ones',  # not read
        incoming_right:  Union[Literal['open', 'ones'], NDArray] = 'ones',  # not read

        chunk_ndim:     Optional[int] = None,                      # not read
        mesh:           Optional['jax.sharding.Mesh'] = None,      # not read
        first_pairs:    Any = None,                                # not read
        over_orders:    Optional[Literal['loop', 'scan']] = None,  # not read
        sites_at_once:  bool = False,                              # not read
        compiled:       bool = True,                               # not read
) -> FrozenSet[str]:  # the public names the call would compute
    '''The names of the variables a call of :py:func:`sampling_variables` with these arguments would compute: a pure
    query, which computes nothing. Its arguments are exactly an engine call's, so ``computed_names(*args, **kwargs)``
    and ``sampling_variables(*args, **kwargs)`` take the same ones.

    It reads the facts the engine reads, through the engine's own reading and its cached closure: which of ``y``,
    ``centers``, ``coordinates`` and ``core_directions`` are given (presence only, never the values), the call type
    of the frame (:py:func:`frame_form`), and ``held``'s filled slots. The sample, the two weights, the jet sizes,
    the settings of how the call runs and every value are not read. It raises where the engine raises on those facts, with the engine's messages.

    It returns the **public** names (the graph's private nodes are internals), as a ``frozenset``. A name that
    ``held`` fills is not in it, wanted or not: the engine reuses it and does not compute it. The sample ``'w'`` is not
    in it either. A route is chosen from the call's facts, never from ``want``, so wanting a name the call computes
    anyway adds no work: a caller that holds what is free adds to ``want`` the names it would like to hold that this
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

    The pattern of a caller that holds what is free (:py:func:`~t3toolbox.backend.optimization.fitting.fit_variables`): one dictionary of arguments for both calls, the hold-list names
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
    rules = _closure_facts(kind, frame, want, order, y, coordinates, core_directions, centers, held, incoming_right)[-1]
    return frozenset(rule.name for rule in rules if not rule.name.startswith('_'))


def frame_form(
        frame: Union[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]],  # a frame: D, U, L, R
            Tuple[Sequence[NDArray], Sequence[NDArray]],                                        # a corewise point: B, G
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],    # a uniform frame
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                      # a uniform point
        ],                                                                                      # told apart here
) -> Tuple[
    Literal['ragged', 'uniform'],     # the layout
    Literal['manifold', 'corewise'],  # the call: a frame, or a point
]:
    '''The form of a frame: its layout and the call it makes, read from its structure alone.

    The layout first, from the type of ``frame[0]`` (a tuple of cores on the ragged layout, a supercore on the uniform
    one), then the count: a ragged frame has four stores ``(D, U, L, R)`` and a corewise point two ``(B, G)``; a
    uniform frame six elements ``(D, U, L, R, shape, masks)`` and a uniform point four ``(B, G, shape, masks)``. **A
    count of four is a ragged frame or a uniform point**, which only the layout tells apart. The engine reads a frame
    with this function, and so should a caller that passes a direction in the form the call takes (on a corewise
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


def _require_data_form(
        kind:         Literal['probe', 'apply', 'entries'],
        uniform:      bool,                             # the frame's layout
        d:            int,                              # the frame's number of modes
        N:            Optional[int],                    # a uniform frame's padded width, for the fixes; else None
        y:            Any = None,                       # as given, or None
        full_weight:  Any = None,                       # as given, or None
        held:         Optional[HeldVariables] = None,
) -> None:
    '''The per-mode data of a call in the form of the frame's layout, refused before any of their shapes is read: a
    probe ``y`` and full weight, and every held variable of the type of ``z``. On a ragged frame each is a tuple or a
    list (one array: a ``TypeError`` naming :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`); on a
    uniform frame one packed array (a tuple or a list: a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` with the frame's padded width; the frontend's
    ``PackedVectors`` is told its ``.array``). Their shapes are checked after, by the rule of ``y`` and the full weight
    (:py:func:`_check_data_space`) and by the table (:py:func:`_check_held`); the sample, the centers and the
    directions are the parse's (:py:func:`_parse_arguments`).'''
    per_mode_held = [name for name in (() if held is None else held.keys()) if _per(name, kind) == 'mode']
    if not uniform:
        for what, given in (('y', y), ('the full weight', full_weight)):
            if kind == 'probe' and given is not None and packing._form(given) != 'ragged':
                raise TypeError('sampling_variables: on a ragged frame %s of the probe kind is a tuple or a list of d '
                                'arrays, one per mode%s' % (what, packing._ragged_refusal_end(given)))
        for name in per_mode_held:
            if packing._form(held[name]) != 'ragged':
                raise TypeError('sampling_variables: on a ragged frame the held %s%s is a tuple or a list of %d '
                                'arrays, one per mode%s' % (name, _WHOSE_C.get(name, ''), d,
                                                            packing._ragged_refusal_end(held[name])))
        return
    end = packing._packed_refusal_end
    if kind == 'probe':
        for what, name, given in (('y', 'y', y), ('the full weight', 'full_weight', full_weight)):
            if given is not None and packing._form(given) != 'uniform':
                raise TypeError('sampling_variables: on a uniform frame %s of the probe kind is one packed array, '
                                '(d,)+F+%sC+(N,)%s' % (what, 'W+' if name == 'y' else '',
                                                       end(given, 'pack it with packing.pack_vectors(%s, N=%d)' % (name, N))))
    for name in per_mode_held:
        if packing._form(held[name]) != 'uniform':
            word = 'c' if name in ('JtJp_seed', 'w_tilde') else name    # a transpose or a Hessian holds its c there
            raise TypeError('sampling_variables: on a uniform frame the held %s is one packed array, '
                            '(d,)+F+W+[K]+C+(N,)%s'
                            % (name, end(held[name], 'pack it with packing.pack_vectors(%s, N=%d)' % (word, N))))


def _point_cores(
        frame: Union[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]],  # D, U, L, R
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],    # D, U, L, R, shape, masks
        ],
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
        G: Annotated[NDArray, Spec(shape='(d,)+K+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],  # in the layout of ufv_point_cores

        frame: Tuple[
            Annotated[NDArray, Spec(name='down',  shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up',    shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left',  shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right', shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape', value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],  # the uniform frame
        what: Literal['G', 'G_dot'],  # for the message
) -> Annotated[NDArray, Spec(shape='(d,)+K+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')]:  # G in the left basis's padded width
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
    if np.shape(G)[-1] < rL:                            # narrower: the entry has refused it
        return G
    return G[..., :rL, :, :rL]


def _parse_arguments(
        kind:             Literal['probe', 'apply', 'entries'],
        frame:            Tuple,                    # in one of the four forms: frame_form reads which
        sample:           Any,                      # as given
        order:            Tuple[int, ...],          # the jet shape, read (contractions._read_order)
        centers:          Any = None,               # as given, or None
        coordinates:      Any = None,               # as given, or None
        core_directions:  Any = None,               # as given, or None
        incoming_left:    Any = 'ones',             # as given
        incoming_right:   Any = 'ones',             # as given
) -> TypeMatch:                                     # d, the stacks W, K, C, the jet sizes F_in and every size
    '''The parse of an engine call: the frame and the sample against their rows of ``_ARGUMENT_TYPES`` (picked by the
    frame's form, :py:func:`frame_form`, and the kind), every other argument against the type the entry's signature
    states (:py:func:`_annotated_types`), and all of them against each other (``match_types``): one
    ``d``, one stack ``C`` on every core, center and direction, one ``W`` on every input, one ``K`` on every
    direction, every size that of the frame's stores, a boundary vector of its leg's size with no stack, ``C`` or
    ``W + C``, and each in the form of the frame's layout. A refusal names the argument as the caller wrote it and ends
    with the way out (:py:func:`~t3toolbox.backend.sampling.packing._notes`: the packer with the frame's padded width,
    the converter, ``tuple(index)``). Then the one rule the patterns do not state: on the ragged layout the right bond
    of ``G_dot[i]`` is that of the point's TT cores, ``rL[i+1]`` below bond ``d`` and ``rR[d]`` at it (``rL[d]`` on a
    corewise point). On the uniform layout two more are the entry's own (:py:func:`_check_padded_widths`, and the
    real length of a boundary vector).

    :py:func:`~t3toolbox.backend.optimization.fitting.fit_variables` calls it too, with the frame and the
    sample alone, for the sums of the data it computes without the engine, so that a batch is refused alike whatever
    is asked of it.'''
    layout, call = frame_form(frame)
    types = dict(_annotated_types(call), frame=_ARGUMENT_TYPES['frame', layout, call],
                 sample=_ARGUMENT_TYPES['sample', 'index' if kind == 'entries' else 'jets'])
    given = dict(frame=frame, sample=sample, centers=centers, coordinates=coordinates,
                 core_directions=core_directions, incoming_left=incoming_left, incoming_right=incoming_right)
    point, sample_name = 'frame' if call == 'manifold' else 'x', 'index' if kind == 'entries' else 'ww'
    notes = packing._notes(layout, None, order=order, centers=centers, coordinates=coordinates,
                           core_directions=core_directions, **{point: frame, sample_name: sample})
    notes = {'sample' if name == sample_name else name: note for name, note in notes.items()}
    s = match_types('sampling_variables', given={'F': tuple(n + 1 for n in order)}, notes=notes, first=('frame',),
                    **{name: (value, types[name]) for name, value in given.items()
                       if value is not None or name.endswith('_boundary')})      # an absent argument is not read
    if layout == 'uniform':
        widths = _ARGUMENT_TYPES['widths', call]
        match_types('sampling_variables', **{'frame': (frame, widths)})
    if layout == 'ragged' and core_directions is not None:
        last = s['rR' if call == 'manifold' else 'rL'][s['d']]     # bond d of G: R's (a point's R is its G)
        for i in range(s['d']):                         # the right bond of G_dot[i] is G[i]'s
            rG = s['rL'][i + 1] if i + 1 < s['d'] else last
            if s['rG'][i + 1] != rG:
                raise ValueError("sampling_variables: core_directions.G_dot[%d] has shape %s, where the point's TT "
                                 'core G[%d] has the axes (%d, %d, %d)%s'
                                 % (i, tuple(np.shape(core_directions[1][i])), i, s['rL'][i], s['nD'][i], rG,
                                    ': G = (L[0], ..., L[d-2], Hc[d-1]), so its bonds are those of L but the last, '
                                    'which is that of R' if call == 'manifold' else ''))
    return s


@functools.lru_cache(maxsize=None)
def _annotated_types(
        call: Literal['manifold', 'corewise'],  # what the frame is
) -> Dict[str, TypePattern]:  # argument -> its type, for the parse
    '''The types that :py:func:`sampling_variables` states in its annotations (the centers, the two forms of a
    direction, the two boundary arguments), in the frame's letters. A corewise point ``(B, G)`` stands for the frame
    ``(B, G, G, G)``, whose right basis is its left one: there the right boundary's leg ``rR[d]`` is ``rL[d]``.'''
    types = dict(signature_patterns(sampling_variables))
    if call == 'corewise':
        types['incoming_right'] = types['incoming_right'].renamed(rR='rL')
    return types


# The types of the two arguments of the entry whose type depends on the call, as type patterns
# (docs/type_patterns.md); every other argument states its type in the entry's signature. The entry parses its call
# with one row for the frame and one for the sample, and with the signature's patterns (_parse_arguments).
#   ('frame', layout, object): a frame has four stores, a corewise point (B, G) two, and on the uniform layout
#     either is followed by the static shape and the masks. A corewise point stands for the frame (B, G, G, G), so
#     its row is in the frame's letters: nD and rL (there nU = nD and rR = rG = rL).
#   ('widths', object): the uniform frame once more, in the uniform notation.
#   ('sample', what): the input jets of the probe and apply kinds, or the index of the entries kind.
# "ragged or uniform": one form in one call, the frame's, so that every argument is in the layout of the frame (a
# tuple or a list of d arrays, or one array with the mode axis first).
_ARGUMENT_TYPES = {
    ('frame', 'ragged',  'manifold'): 'ragged or uniform, (D, U, L, R), each len=d, elm_shapes C+(nD[i], N[i]), '
                                      'C+(rL[i], nU[i], rR[i+1]), C+(rL[i], nD[i], rL[i+1]), C+(rR[i], nD[i], rR[i+1])',
    ('frame', 'ragged',  'corewise'): 'ragged or uniform, (B, G), each len=d, elm_shapes C+(nD[i], N[i]), '
                                      'C+(rL[i], nD[i], rL[i+1])',
    ('frame', 'uniform', 'manifold'): tuple_pattern(
        D='ragged or uniform, len=d, elm_shape=C+(nD[i], N[i])',
        U='ragged or uniform, len=d, elm_shape=C+(rL[i], nU[i], rR[i+1])',
        L='ragged or uniform, len=d, elm_shape=C+(rL[i], nD[i], rL[i+1])',
        R='ragged or uniform, len=d, elm_shape=C+(rR[i], nD[i], rR[i+1])',
        shape='value=(N[0],...,N[d-1])',
        masks=tuple_pattern(down='HOST bool, shape=(d,)+C+(nD,), value=mnD',
                            up='HOST bool, shape=(d,)+C+(nU,), value=mnU',
                            left='HOST bool, shape=(d+1,)+C+(rL,), value=mrL',
                            right='HOST bool, shape=(d+1,)+C+(rR,), value=mrR')),
    ('frame', 'uniform', 'corewise'): tuple_pattern(
        B='ragged or uniform, len=d, elm_shape=C+(nD[i], N[i])',
        G='ragged or uniform, len=d, elm_shape=C+(rL[i], nD[i], rL[i+1])',
        shape='value=(N[0],...,N[d-1])',
        masks=tuple_pattern(tucker='HOST bool, shape=(d,)+C+(nD,), value=mnD',
                            tt='HOST bool, shape=(d+1,)+C+(rL,), value=mrL')),
    # what the rows above do not compare, being written for both layouts: the padded widths of the stores and the masks
    ('widths', 'manifold'): tuple_pattern(
        D='shape=(d,)+C+(nD, N), real=(mnD[i], N[i])',
        U='shape=(d,)+C+(rL, nU, rR), real=(mrL[i], mnU[i], mrR[i+1])',
        L='shape=(d,)+C+(rL, nD, rL), real=(mrL[i], mnD[i], mrL[i+1])',
        R='shape=(d,)+C+(rR, nD, rR), real=(mrR[i], mnD[i], mrR[i+1])',
        shape='value=(N[0],...,N[d-1])',
        masks=tuple_pattern(down='HOST bool, shape=(d,)+C+(nD,), value=mnD',
                            up='HOST bool, shape=(d,)+C+(nU,), value=mnU',
                            left='HOST bool, shape=(d+1,)+C+(rL,), value=mrL',
                            right='HOST bool, shape=(d+1,)+C+(rR,), value=mrR')),
    ('widths', 'corewise'): tuple_pattern(
        B='shape=(d,)+C+(nD, N), real=(mnD[i], N[i])',
        G='shape=(d,)+C+(rL, nD, rL), real=(mrL[i], mnD[i], mrL[i+1])',
        shape='value=(N[0],...,N[d-1])',
        masks=tuple_pattern(tucker='HOST bool, shape=(d,)+C+(nD,), value=mnD',
                            tt='HOST bool, shape=(d+1,)+C+(rL,), value=mrL')),
    ('sample', 'jets'):  'ragged or uniform, len=d, elm_shape=F_in[i]+W+(N[i],)',
    ('sample', 'index'): 'int, ragged or uniform, len=d, elm_shape=W',
}
_ARGUMENT_TYPES = {key: type_pattern(row) if isinstance(row, str) else row for key, row in _ARGUMENT_TYPES.items()}


def sampling_variables(
        kind: Literal['probe', 'apply', 'entries'],
        frame: Union[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]],  # a frame: D, U, L, R
            Tuple[Sequence[NDArray], Sequence[NDArray]],                                        # a corewise point: B, G
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],    # a uniform frame
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                      # a uniform point
        ],  # X; type: _ARGUMENT_TYPES; a point (B, G) stands for the frame (B, G, G, G)
        sample: Union[
            Sequence[NDArray],                        # probe, apply: the input jets, one array per mode
            Sequence[Union[NDArray, int]],            # entries: the index, numpy's multi-index
            NDArray,                                  # on a uniform frame: either, as one array
        ],                                            # P⊗V_i or index^d; type: _ARGUMENT_TYPES
        want: Sequence[str],  # variable names; the return is aligned with them

        order: Tuple[int, ...] = (),  # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ..., n_m + 1)
        y: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+~C+[(rL[0],)]+(N[i],)+[(rR[d],)]')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+W+~C+[(rL[0],)]+edge+[(rR[d],)]')],
        ] = None,  # Y*, the data, of the type of z; lead, edge: (d,), (N,) for packed probe data; (), () for apply and entries
        block_weight: Optional[
            Annotated[Union[NDArray, float], Spec(shape='D+F')]
        ] = None,  # one number per block; D: probe (d,), else (); None = ones
        full_weight: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~C+[(rL[0],)]+(N[i],)+[(rR[d],)]')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+~C+[(rL[0],)]+edge+[(rR[d],)]')],
        ] = None,  # one number per measured number of one sample; None = ones

        coordinates: Optional[Tuple[
            Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ]] = None,  # a direction in the frame's form
        core_directions: Optional[Tuple[
            Annotated[RaggedOrUniform, Spec(name='D_dot', space='X', len='d', elm_shape='K+C+(nD[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rG[i+1])')],
        ]] = None,  # a direction as cores at the point (D, G); rG, the bonds of G: rG[i] = rL[i], but rG[d] = rR[d]
        centers: Optional[Tuple[
            Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ]] = None,  # the base point at a frame

        sum_over_samples:  bool = True,                     # on the blocks; False: they keep the sample stack
        held:              Optional[HeldVariables] = None,  # variables computed earlier here; shapes: the table _SHAPES

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | W+C+(rL[0],)')], BoundaryMessage
        ] = 'ones',  # what arrives at bond 0; the parts of a message that a call reads: the module's table
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | W+C+(rR[d],)')], BoundaryMessage
        ] = 'ones',  # the same at bond d

        chunk_ndim: Optional[int] = None,  # a chunk is the last chunk_ndim axes of W, contracted at once; None = all of W
        mesh: Optional['jax.sharding.Mesh'] = None,  # the devices over which the first axis of W is split; None = not split
        first_pairs: Union[
            None, Mapping[str, Tuple[int, int]], Tuple[Tuple[str, Tuple[int, int]], ...]
        ] = None,  # string of a step -> the two operands contracted first; or its items, which are hashable; None = {}
        over_orders:    Optional[Literal['loop', 'scan']] = None,  # products of jets; None = 'scan' if uniform, else 'loop'
        sites_at_once:  bool = False,  # the per-site maps on the uniform layout with jax arrays; elsewhere nothing changes
        compiled:       bool = True,  # the plain call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[Any, ...]:  # aligned with want; the form and shape of each variable: the table _SHAPES
    """The sampling variables ``want`` of a Tucker tensor train at a frame, sampled at input jets.

    Each variable is computed by its recurrence over the sites, once, and only the variables that what is wanted
    reads (the closure over the declared graph, in the module docstring). Held variables are used, not recomputed (cast
    once to the result dtype, like any counted input); their shapes are checked against the table of the module docstring, their values trusted.

    The engine checks what it needs in order to run, and nothing more: an unknown kind or name raises; a jet shape
    that is not a tuple of nonnegative integers raises; an entries call with jets raises; a wanted variable whose
    argument is missing raises (``r`` without ``y`` or a held ``r``), and so does a held variable of the wrong
    shape. The frame, the sample, the centers, the directions and the boundary vectors are parsed against their types
    (the signature's; ``_ARGUMENT_TYPES``, beside this function, for the frame and the sample), and a refusal names
    the argument as it was passed (``frame.U[1]``, ``frame.G[0]`` of a point, ``sample[2]``, ``coordinates.H``). On a ragged frame every per-mode argument is a tuple or a list (one array: a
    ``TypeError`` naming
    ``tuple(index)`` or :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`), and an index has exactly
    ``d`` members of an integer dtype (not bool) and one shape ``W`` (a ``ValueError``). On a uniform frame every
    per-mode argument is one array and every direction and center one supercore (anything else: a ``TypeError``
    naming :py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` or
    :py:func:`~t3toolbox.backend.sampling.packing.pack_index` with the frame's padded width). The stacks are
    checked: every core, every center and every input has exactly the ``C`` of ``D[0]`` and the ``W`` of ``w[0]``,
    and every direction the ``K + C`` of the first (a size-1 axis would broadcast silently); the sample, the centers
    and the directions have one member per mode and the sizes of the frame's stores (on a uniform frame, its padded
    widths); ``y`` has ``z``'s shape but for ``C`` axes of 1, the full weight that shape
    without the sample axes ``W``, the ``d`` arrays of a probe ``y`` or full weight agree in everything but the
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
        Or a corewise point ``(B, G)``, the cores of a Tucker tensor train: it stands for the frame ``(B, G, G, G)``
        with the centers ``(B, G)``, under the names without a basis (the module docstring, "The corewise point"), so
        every other argument has the type it has at a frame. On the uniform layout ``(D, U, L, R, shape, masks)`` or
        ``(B, G, shape, masks)``: supercores with ``d`` leading, the static ``shape`` and host masks.
    sample: sequence of NDArray, or NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, with ``len(order)`` leading jet axes. For
        ``'entries'``, the grid points ``index``, numpy's multi-index: ``d`` integer arrays of one shape ``W`` (a
        member may be a Python integer or a list), never cast and not counted for the dtype. On the ragged layout a
        tuple or a list, never one array. On the uniform layout one array, never a tuple or a list: the input jets
        packed, ``(d,)+F_in+W+(N,)`` (:py:func:`~t3toolbox.backend.sampling.packing.pack_vectors` with ``len_P=len(order)``),
        the index ``(d,)+W`` (:py:func:`~t3toolbox.backend.sampling.packing.pack_index`).
    want: sequence of str
        The names wanted (the module's graph; ``'outgoing_left'`` and ``'outgoing_right'``, what the chain sends to its
        neighbours; and ``'w'``, the input vectors: for probe and apply the sample as given; for entries the one-hot vectors ``e_index`` of its definition, made only when wanted, in the result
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
        One number per measured number of one sample, the same for every sample: ``z``'s shape without the sample axes
        ``W``, but that each ``C`` axis may be 1 (the same for every element of the stack); never the stack of
        directions ``K``. Probe: the form of ``y``, ``elm_shape=F+C+(Ni,)`` (on the uniform layout one packed array
        ``(d,)+F+C+(N,)``, its padding anything), the ``d`` arrays with one pattern of size-1 ``C`` axes; apply
        ``F+C``; entries ``C``. ``None`` is ones. The two weights multiply: the rows that read them apply
        ``block_weight**2 * full_weight**2`` (the data metric at ``gamma = 1``).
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
        core's shape. the sums (``f``, ``r_block_norm_sq``, ``Jp_norm_sq``, ``y_norm_sq``, ``y_block_norm_sq``) ignore it.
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
    incoming_left, incoming_right: 'ones', 'open', NDArray or BoundaryMessage
        What the rest of the network contributes at bond 0 and at bond ``d`` (the module docstring, "The boundary"): a
        :py:class:`BoundaryMessage`; one vector of the leg's size (``(r,)``, or ``W + C + (r,)``, one per sample), which does not move; ``'ones'``,
        the vector of ones; or ``'open'``, the leg open, an axis of every value. On the uniform layout an array has the
        leg's real length. A neighbour's outgoing message goes in as it is. Parts the call does not read are not looked at.
    chunk_ndim: int, optional
        A chunk is the last ``chunk_ndim`` axes of the sample stack ``W``: they are contracted at once, and the axes before
        them are run in sequence. ``None``, or ``len(W)`` and more: the whole stack at once. ``0``: one sample at a time. It
        changes the memory and the time of the call, and its values only by rounding.
    mesh: jax.sharding.Mesh, optional
        The devices over which the samples are split: the first axis of ``W``, in equal contiguous parts, over all the axes of
        the mesh. Each device makes the call on its own samples (``chunk_ndim`` applies to them). See "Samples on several
        devices" below. ``None``: not split. A limitation: it needs a jax with ``jax.lax.pcast``, which 0.4.30 has not.
    first_pairs: mapping, optional
        For a three-operand string of the steps (``sampling_steps.THREE_OPERAND_STEPS``), such as
        ``'PWCa,Caib,P~WCi->PWCb'``: the two operands contracted first, ``(0, 1)``, ``(0, 2)`` or ``(1, 2)``. A string that is
        not in it follows the default rule, the pair with the smallest intermediate result
        (:py:func:`~t3toolbox.backend.base.contractions.contract`). It changes the memory and the time of the call, and its
        values only by rounding.
    over_orders: str, optional
        How two full jets are multiplied: ``'loop'`` over the orders, or ``'scan'`` over them
        (:py:func:`~t3toolbox.backend.base.contractions.jet_contract`). ``None`` is ``'scan'`` on the uniform layout and ``'loop'``
        on the ragged one. It trades run time against compile time: the loop tends to run faster on a GPU, and its
        compiled program grows with the order. The values are the same to rounding.
    sites_at_once: bool
        How the uniform layout with jax arrays computes what each site makes on its own, such as ``xi``, ``eta`` and the
        blocks: one site after another, or with ``True`` all at once, faster and with more working memory. The sweeps (``mu``,
        ``nu``) go site by site either way. On the ragged layout, whose sites differ in shape, and on numpy it changes nothing.
    compiled: bool
        How a call on jax arrays runs: ``True``, compiled as one program; ``False``, operation by operation, each a small program
        that jax keeps and other calls share. One program compiles slowly for a ragged tensor with many modes, and can take more
        working memory on the ragged layout; a later call with the same shapes runs faster. A call in sequence (``chunk_ndim``) or
        over devices (``mesh``) is one program either way. On numpy, inside a caller's trace and under ``jax.disable_jit()`` it
        changes nothing.

    Returns
    -------
    tuple
        One entry per name of ``want``: a tuple of ``d`` over the index for an indexed variable, an array for ``f`` and
        ``r_block_norm_sq``, and for the apply and entries kinds' ``z``, ``r``, ``w_tilde``, ``Jp`` and ``JtJp_seed``, and a
        :py:class:`BoundaryMessage` for ``'outgoing_left'`` and ``'outgoing_right'``. An open leg is an axis of each variable that carries it (the
        module docstring, "The boundary").

    Raises
    ------
    ValueError
        For what the engine cannot run, as listed above; for ``centers`` given on a corewise point; on a uniform
        frame whose right basis has real slots at bond ``d`` beyond the left basis's padded width, when a row reads
        the base point; for a message of another size or stack, ``core_directions`` at a frame with a
        message that moves, a tilde part where the call has two seeds (``g`` and ``JtJp``), an end mask whose real length differs
        across ``C``, a held variable that is not a value or a sum with a leg open, and an entry of ``first_pairs`` that
        is not a three-operand string of the steps with one of its three pairs; for an unknown ``over_orders``; and with a
        ``mesh``, for a first sample axis that is not a multiple of the number of devices, or an array with sample axes that is
        not split over them.
    TypeError
        If ``order`` is not a tuple of integers, ``held`` is not a ``HeldVariables``, a boundary argument is
        not ``'ones'``, ``'open'``, an array or a ``BoundaryMessage`` (another string included), a block weight is a tuple or a
        list, an apply or entries ``y`` or full weight is a tuple or a list, a held variable whose form is one array is
        a sequence, or a per-mode argument (or, on a uniform frame, a direction or a center) is not in the form of the
        frame's layout: one array on a ragged frame, a tuple or a list on a uniform one, or a store of the frame is in
        the other layout's form than its first (one array among the ragged layout's tuples, a tuple or a list among the
        uniform layout's supercores), or a member of a ragged sample is not an array, or ``mesh`` is not a
        ``jax.sharding.Mesh``.
    NotImplementedError
        For a ``mesh`` on a jax without ``jax.lax.pcast``.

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
    [(7, 4), (7, 5), (7, 6)] [(7, 1), (7, 2), (7, 3)]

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
    >>> index = tuple(np.array([[0, 3, 3], [1, 1, 4], [5, 0, 2]]))        # d members, each of shape W = (3,)
    >>> z, xi = sv.sampling_variables('entries', frame, index, ('z', 'xi'), centers=(Vc, Hc))
    >>> print(z.shape, [x.shape for x in xi])                             # the leaves are columns of D
    (3,) [(3, 2), (3, 3), (3, 2)]
    >>> (z1,) = sv.sampling_variables('apply', frame, index_to_one_hot(index, N), ('z',), centers=(Vc, Hc))
    >>> print(bool(np.allclose(z, z1)))
    True
    >>> sv.sampling_variables('entries', frame, np.array(index), ('xi',))  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: sampling_variables: sample must be a tuple or a list (one member per mode); got one array of shape (3, 3). ...

    **Many samples in little memory.** The working memory grows with the number of samples contracted at once. Give the
    sample a stack ``W = (A, B)`` and ask for ``chunk_ndim=1``: the ``A`` chunks of ``B`` samples are run one after another. What
    is summed over the samples is added up, and what keeps ``W`` is written into place, so the result is the plain call's:

    >>> many = [rng.standard_normal((5, 7, n)) for n in N]                # W = (5, 7)
    >>> y = [rng.standard_normal((5, 7, n)) for n in N]
    >>> want = ('f', 'z')
    >>> f, z = sv.sampling_variables('probe', frame, many, want, y=y, centers=(Vc, Hc))
    >>> f1, z1 = sv.sampling_variables('probe', frame, many, want, y=y, centers=(Vc, Hc), chunk_ndim=1)
    >>> print(bool(np.allclose(f, f1)), [zi.shape for zi in z1], all(np.allclose(a, b) for a, b in zip(z, z1)))
    True [(5, 7, 4), (5, 7, 5), (5, 7, 6)] True

    **Samples on several devices.** Split the first sample axis of every array that has one over the devices, and pass the
    mesh (not run here, for want of devices)::

        mesh = jax.sharding.Mesh(np.array(jax.devices()), ('w',))
        split = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('w'))    # with jets: PartitionSpec(None, 'w')
        ww, y = ([jax.device_put(a, split) for a in arrays] for arrays in (ww, y))
        f, mu = sampling_variables('probe', frame, ww, ('f', 'mu'), y=y, centers=centers, mesh=mesh)

    A sum over the samples (here ``f``) comes back on every device; what keeps ``W`` (here ``mu``) comes back split as the sample
    is, and as a held variable goes back in as it is. No sample is moved between devices: an array with sample axes that is laid
    out otherwise raises, unless its first sample axis is 1, when it is wanted whole on every device. Inside ``jax.jit`` an
    array does not tell its layout, so there nothing is checked, and jax would move the samples of one laid out otherwise. The
    arrays without samples, such as the frame, jax copies to every device.

    **The order of a contraction.** In each step of ``mu``, the core and the leaf first:

    >>> (f2,) = sv.sampling_variables('probe', frame, many, ('f',), y=y, centers=(Vc, Hc),
    ...                               first_pairs={'PWCa,Caib,P~WCi->PWCb': (1, 2)})
    >>> print(bool(np.allclose(f, f2)))
    True
    """
    # 1. to 3. the facts of the call and its closure: the one reading computed_names shares
    facts = _closure_facts(kind, frame, want, order, y, coordinates, core_directions, centers, held, incoming_right)
    order, want, uniform, call, held_names, w_given, messages, rules = facts
    first_pairs = _read_first_pairs(first_pairs)
    if over_orders not in (None, 'loop', 'scan'):
        raise ValueError("sampling_variables: over_orders is 'loop', 'scan' or None; got %r" % (over_orders,))
    stores = dict(zip(('D', 'L') if call == '_corewise' else ('D', 'U', 'L', 'R'), frame))
    read = {name for rule in rules for name in _deps(rule)}
    if uniform:                                         # first: a traced mask is refused in its own words
        require_concrete_masks(*frame[-1])
    incoming_left, incoming_right = (_parts_read(message, end, rules, call) for message, end in
                                     ((incoming_left, 'left'), (incoming_right, 'right')))
    vector_or_word = lambda message: 'ones' if isinstance(message, _Parts) else message      # a message: _message_part's
    s = _parse_arguments(kind, frame, sample, order, centers, coordinates, core_directions, vector_or_word(incoming_left),
                         vector_or_word(incoming_right))
    masks = _families(frame) if uniform else None
    _require_data_form(kind, uniform, s['d'], np.shape(frame[0])[-1] if uniform else None, y, full_weight, held)
    graph = _GRAPHS[kind, call]
    sizes = _leg_sizes(stores, masks, (incoming_left, incoming_right))
    boundaries = (incoming_left, incoming_right)
    legs = tuple((leg, size) for leg, size, boundary in zip('LR', sizes, boundaries)
                 if not isinstance(boundary, tuple) and tt_operations.tt_boundary_is_open(boundary))
    seed_name = next((name for name in ('JtJp_seed', 'Jp') if held is not None and name in held), None)
    setting = _read_setting(s, kind, call, order, graph, frame_dot=core_directions is None,
                            keep_W=not sum_over_samples, masks=masks, legs=legs,
                            held_seed=None if seed_name is None else held[seed_name], held_seed_name=seed_name)
    if uniform:                                         # what the parse does not compare on the uniform layout
        _check_padded_widths(setting, sample, centers, coordinates, core_directions)
        for side, size, boundary in zip(('left', 'right'), sizes, boundaries):
            if is_ndarray(boundary) and np.shape(boundary)[-1] != size:
                raise ValueError('sampling_variables: incoming_%s has shape %s, where the leg has %d real %s (the end '
                                 "mask's): on the uniform layout a boundary vector has the leg's real length, not its "
                                 'padded width' % (side, tuple(np.shape(boundary)), size,
                                                   'slot' if size == 1 else 'slots'))
        if kind == 'entries':                           # its range, by the real mode sizes
            sample = _uniform_index(sample, frame[-2])
    elif kind == 'entries':                             # kept as a tuple
        sample = tuple(sample)
    for given, what in ((y, 'the data y'), (full_weight, 'the full weight')):
        if given is not None:                           # packing's rule core, its words, on both layouts
            _check_data_space(setting, given, what)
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
    given = tuple(part for message in boundaries for part in (message if isinstance(message, tuple) else (message,))
                  if is_ndarray(part))
    given_arrays = (frame, sample, y, block_weight, full_weight, coordinates, core_directions, centers,
                    tuple(held_values.values()), given)
    use_jax = tree_contains_jax(given_arrays)
    xnp, xmap, xscan = get_backend(uniform, use_jax)
    W_seq = () if chunk_ndim is None else _axes_in_sequence(chunk_ndim, setting.W)
    W_seq = () if 0 in W_seq else W_seq                 # no samples: no slice to run
    if mesh is not None:
        _check_mesh(mesh, setting.W)
    compiled = compiled and use_jax and not jax.config.jax_disable_jit and not any(     # a traced call is in the caller's program
        isinstance(x, jax.core.Tracer) for x in _leaves(given_arrays))
    if (mesh is not None or W_seq or compiled) and (rules or held_names):   # the same call on each part, combined; or compiled
        slice_want = tuple(name for name in want if not (name == 'w' and w_given))      # the sample is returned as given
        for side, boundary in zip(('left', 'right'), boundaries):       # what a run checks after this point
            for k, name in enumerate(_BOUNDARY[side]) if isinstance(boundary, tuple) else ():
                if boundary[k] is not None:
                    _check_message_part(boundary[k], k, side, _part_K(k, name, rules, setting),
                                        _part_leg(k, side, setting, call), setting)
        if kind == 'entries' and not uniform and use_jax and 'w' in want and not tree_contains_jax(sample):
            _uniform_index(np.stack(sample), frame_shape(frame))        # its range, which a scan cannot check
        axis_z, incoming = _sample_axis('z', setting), {}
        for end, boundary in zip(('incoming_left', 'incoming_right'), boundaries):
            if isinstance(boundary, tuple):             # a message: laid out as an outgoing one
                incoming[end] = (boundary, _sample_axis('outgoing_right', setting))
            elif not isinstance(boundary, str):         # a vector: (r,), or W + C + (r,)
                incoming[end] = (boundary, 0 if np.ndim(boundary) > 1 else None)
        words = {end: boundary for end, boundary in zip(('incoming_left', 'incoming_right'), boundaries)
                 if isinstance(boundary, str)}
        names = tuple(sorted(held_values))
        arrays = dict(frame=(tuple(frame[:-2]) if uniform else tuple(frame), None),     # argument: (its arrays, W's axis)
                      sample=(sample, _sample_axis('w', setting)), y=(y, axis_z), full_weight=(full_weight, None),
                      block_weight=(block_weight, None), coordinates=(coordinates, None),
                      core_directions=(core_directions, None), centers=(centers, None),
                      held=(tuple(held_values[name] for name in names),
                            tuple(_sample_axis(name, setting) for name in names)), **incoming)
        call_in_parts = _CallInParts(
            W_seq=() if mesh is not None else W_seq, arrays=tuple(arrays), axes=tuple(axis for _, axis in arrays.values()),
            combined=tuple(_how_combined(name, held_names, rules, setting) for name in slice_want),
            statics=tuple(dict(kind=kind, want=slice_want, order=order, sum_over_samples=bool(sum_over_samples),
                               first_pairs=first_pairs, over_orders=over_orders, sites_at_once=bool(sites_at_once),
                               **words, **({} if mesh is None else dict(chunk_ndim=chunk_ndim))).items()),
            tail=(tuple(int(n) for n in frame[-2]), readonly_mask_copies(frame[-1])) if uniform else (), held=names)
        values = tuple(value for value, _ in arrays.values())
        parts = iter(_run_in_sequence(call_in_parts, values, use_jax) if mesh is None else
                     _run_on_devices(call_in_parts, values, mesh, setting.W))
        echo = _mask_variable('w', sample, setting) if uniform and w_given and 'w' in want else sample
        return tuple(echo if name == 'w' and w_given else BoundaryMessage(*next(parts)) if name in messages else
                     next(parts) for name in want)
    if call == '_corewise':                             # a point: its TT cores are G, and L for the shared rows
        stores['G'] = stores['L']
    elif 'G' in read:                                   # the point's TT cores, from the frame and the centers
        stores['G'] = _point_cores(frame, centers, uniform)
    if uniform and call == '_manifold' and core_directions is not None:     # from ufv_point_cores' layout
        core_directions = (core_directions[0], _in_the_left_width(core_directions[1], frame, 'G_dot'))
    # the full weight is the same for every sample: an axis of 1 for each of W, which the rows broadcast
    at_W = (1 if uniform and kind == 'probe' else 0) + len(order)
    full_weight = _with_axes_of_1(full_weight, at_W, len(setting.W))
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
        held_values = {name: value if name in _SUMS else
                       _legs_in(value, setting, lead if kind == 'probe' else 0) for name, value in held_values.items()}
    V, H = coordinates if coordinates is not None else (None, None)
    D_dot, G_dot = core_directions if core_directions is not None else (None, None)
    y = _over_stack(y, setting, kind)                   # data shared by the stack: the same data at each base point
    inputs = dict(stores, y=y, block_weight=block_weight, full_weight=full_weight,
                  Vc=None if centers is None else centers[0], V=V, H=H, D_dot=D_dot, G_dot=G_dot,
                  **{name: None for end in _BOUNDARY.values() for name in end},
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
    for side, size, boundary in zip(('left', 'right'), sizes, boundaries):
        for k, name in enumerate(_BOUNDARY[side]):      # the starts of the sweeps at that end
            if name in read and isinstance(boundary, tuple):
                values[name] = _message_part(boundary[k], k, side, _part_K(k, name, rules, setting), setting, call, dtype,
                                             xnp)
            elif name in read:                          # one that does not move: the plain part alone
                values[name] = _boundary_vector(boundary, side, size, setting, dtype, xnp) if k == 0 else None

    # 5. to 7. run the rows
    m = len(order)
    lens = contractions.GroupLengths(P=m, W=len(inner.W), K=len(inner.K), C=len(inner.C))
    lens_no_K = dc.replace(lens, K=0)
    form = over_orders or ('scan' if uniform else 'loop')   # over the orders
    for rule in rules:
        values[rule.name] = _run(rule, values, lens if rule.carries_K else lens_no_K, inner, form, first_pairs,
                                 bool(sites_at_once and uniform and use_jax), dtype, xnp, xmap, xscan)

    # 8. the return, aligned with want; on the uniform layout every output selected, the 'w' echo included; the open
    #    legs in their places
    def output(name):
        if name in messages:
            return BoundaryMessage(*(
                None if node is None else _legs_out(node, _real_slots(node, values[node], graph, masks), setting)
                for node in messages[name]))
        if name == 'w' and w_given:
            return _mask_variable(name, given_sample, inner) if uniform else given_sample
        if name == 'Kp' and uniform and call == '_manifold':    # in G_dot's layout, ufv_point_cores'
            dD, dG = _mask_variable(name, values[name], inner)
            wider = max(np.shape(frame[2])[-1], np.shape(frame[3])[-1]) - np.shape(dG)[-1]
            return dD, xnp.pad(dG, [(0, 0)] * (np.ndim(dG) - 3) + [(0, wider), (0, 0), (0, wider)])
        return _legs_out(name, _mask_variable(name, values[name], inner) if uniform else values[name], setting)
    return tuple(output(name) for name in want)
