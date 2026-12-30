"""The engine queries of a uniform fit, run on three pieces of the chain: the first site, the middle sites, the last site.

    G - G G G G G - G          piece A: site 0, its left leg closed:      TT cores 1 x n x r
    |   | | | | |   |          piece M: sites 1 .. d-2, uniform:          TT supercore (d-2, r, n, r)
    B   B B B B B   B          piece Z: site d-1, its right leg closed:   TT cores r x n x 1

Why. A uniform T3 stores every TT core at ``r x n x r``, the two end cores included, whose boundary legs have one real
slot. The engine takes every slot as real, so each sample pays ``r n r`` at an end site where ``1 n r`` would do. Only the
engine's work grows with the number of samples; nothing else in a fit does.

What this is. One function, :py:func:`fit_variables`, with the contract of the library's
``t3toolbox.backend.optimization.fitting.fit_variables`` on a uniform frame or point with its masks: the same values, to
rounding. It cuts the end sites off the masked supercores, closes their boundary legs (a leg closed with ones is the sum
over its slots), and makes the engine's query on each piece. The pieces exchange messages
(``docs/boundary_legs.md``, "Pieces that exchange messages"): what a piece sends is the engine's ``'outgoing_left'`` and
``'outgoing_right'``, and it goes into its neighbour as ``incoming_right`` and ``incoming_left``. Every array a piece is
given has a shape that depends on the padded widths alone, so one compiled program serves every set of ranks.

The object does not change: the point is an ordinary uniform T3 with masks, and the frame an ordinary uniform frame. So
the geometry (the frame at a point, the Riesz map, the retraction, the lift) and the optimizers are the library's.

How it is switched on here. The library is not modified: :py:func:`install` replaces ``fitting.fit_variables`` by a
function that runs in pieces when the plan is a :py:class:`PiecesPlan`, and is the library's own otherwise. A plan is part
of the key of a compiled program, so the two never share one.

Limitations of this prototype: no stack of base points or of directions (``C = K = ()``); three sites or more (with
fewer the library's function runs); in exact mode the base point's own sweeps (``nu_L`` and the names made from it)
are not held, whatever the plan says.
"""
import dataclasses as dc
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.sampling.sampling_variables as svm
from t3toolbox.backend.base.common import get_backend, is_ndarray, tree_contains_jax

__all__ = ['PiecesPlan', 'fit_variables', 'install', 'uninstall']

_library_fit_variables = bfit.fit_variables

_OUTGOING = ('outgoing_left', 'outgoing_right')
_BLOCKS = ('g', 'JtJp', 'Kp')                                        # shaped like cores: every piece has its part
_RESIDUAL = ('f', 'r', 'g', 'y_norm_sq', 'r_block_norm_sq', 'y_block_norm_sq')
_DIRECTION = ('Jp', 'Jp_norm_sq', 'JtJp')
_SUMS = ('f', 'y_norm_sq', 'Jp_norm_sq')                             # numbers: a probe fit's are sums over the modes
_BLOCK_SUMS = ('r_block_norm_sq', 'y_block_norm_sq')                 # one number per block: probe (d,) + F
_DATA = ('y', 'block_weight', 'full_weight', 'centers')              # what a piece that only sends its sweeps is not given
_SWEEPS = ('xi', 'mu', 'nu')
# A frame piece's centers are not the point's cores at a cut, so the base point's own chains are not the whole chain's there.
_NOT_AT_A_FRAME_PIECE = ('nu_L', 'eta_D', 'nu_L_tilde', 'eta_D_tilde')
_SAME_AT_THE_POINT = ('xi', 'mu', 'r')                               # held at a frame piece, and right at the point's piece


@dc.dataclass(frozen=True, eq=False)
class PiecesPlan(bfit.Plan):
    """The library's ``Plan``, with every query of the fit made on three pieces. The numbers are the plan's, to rounding."""


# --------------------------------------------------------------------------------------------------
# Cutting and joining
# --------------------------------------------------------------------------------------------------
def _cut(supercores: Sequence[Any]) -> Tuple[Tuple, Tuple, Tuple]:
    """A Tucker supercore ``(d, n, N)`` and TT supercores ``(d, a, n, b)``, masked, as three pieces: site 0 with its left
    leg closed with ones, ragged; sites ``1 .. d-2``, uniform; site ``d-1`` with its right leg closed, ragged."""
    B, *GG = supercores
    first = ((B[0],),) + tuple((G[0].sum(axis=-3, keepdims=True),) for G in GG)
    middle = (B[1:-1],) + tuple(G[1:-1] for G in GG)
    last = ((B[-1],),) + tuple((G[-1].sum(axis=-1, keepdims=True),) for G in GG)
    return first, middle, last


def _cut_modes(a: Any) -> Tuple[Tuple, Any, Tuple]:
    """One array with the mode axis first (a packed sample, a probe's data), as the three pieces take it."""
    return (a[0],), a[1:-1], (a[-1],)


def _join(parts: Sequence[Any], xnp) -> Tuple[Any, Any]:
    """The blocks of the three pieces as a pair of supercores. An end piece's TT block has one slot on its closed leg: the
    block of the uniform core is the same on every slot of that leg (the leg was closed with ones)."""
    ((BA,), (GA,)), (BM, GM), ((BZ,), (GZ,)) = parts
    a, b = GM.shape[-3], GM.shape[-1]
    return (xnp.concatenate([BA[None], BM, BZ[None]]),
            xnp.concatenate([xnp.broadcast_to(GA, (a,) + GA.shape[1:])[None], GM,
                             xnp.broadcast_to(GZ, GZ.shape[:2] + (b,))[None]]))


def _whole(kind: str, name: str, parts: Sequence[Any], xnp) -> Any:
    """A wanted variable of the whole chain, from its three pieces. For apply and entries a value is one number per
    sample, and the middle piece, given what its neighbours send, has all of it."""
    if name in _BLOCKS:
        return _join(parts, xnp)
    if kind != 'probe':
        return parts[1]
    if name in _SUMS:
        return parts[0] + parts[1] + parts[2]
    if name in _BLOCK_SUMS:
        return xnp.concatenate(parts)
    return xnp.concatenate([parts[0][0][None], parts[1], parts[2][0][None]])       # r, Jp: one array per mode


# --------------------------------------------------------------------------------------------------
# One query on the three pieces
# --------------------------------------------------------------------------------------------------
def _three_pieces(
        kind:      str,
        X:         Sequence[Tuple],                     # the pieces: frames (D, U, L, R), or points (B, G)
        ww:        Sequence[Any],                       # their samples
        names:     Tuple[str, ...],                     # what is wanted
        args:      Sequence[Dict[str, Any]],            # each piece's arguments of the engine
        held:      Sequence[Optional[svm.HeldVariables]],
        hold:      Sequence[Tuple[str, ...]],           # more names to compute on each piece, to hold
        settings:  Dict[str, Any],                      # how the engine runs
        sent:      Optional[Tuple[svm.BoundaryMessage, svm.BoundaryMessage]] = None,  # the plain parts M sends to A and to Z,
                                                                                      #   if known: they belong to the frame
) -> Tuple[
    Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]],  # name -> value, for each piece
    Tuple[svm.BoundaryMessage, svm.BoundaryMessage],        # the plain parts M sent to A and to Z
]:
    """The engine's variables ``names`` on the pieces A, M, Z, with the messages between them.

    A and Z first send what they know alone: the plain part of a message, and the dot part when a direction is given.

    **Apply and entries.** A value is one number per sample, and M, given those two messages, has all of it: the residual,
    ``Jp``, and so the seed. So M is called once, and it hands the ends what it has whole (``r`` for the gradient,
    ``JtJp_seed`` for the Gauss-Newton product), with which each end makes its own block. An end also needs the plain part
    that M sends it, which does not depend on a direction: it is asked of M once (``sent``), when a model is built. The
    curvature block is the exception: an end needs M's dot part as well, so M sends again.

    **Probe.** A piece's seed is its own modes' residual (or ``Jp``), which it knows only once it has the plain and dot
    parts, and the tilde part of a message carries that seed. So a block takes two rounds: M sends its plain and dot parts
    and keeps what it computed; A and Z then send all their parts; M is called once more, with what it kept handed back, and
    then A and Z.
    """
    A, M, Z = 0, 1, 2

    def call(s, want, drop=(), more=None, **incoming):
        h = held[s] if not more else (held[s] or svm.HeldVariables()).with_values(**more)
        values = svm.sampling_variables(kind, X[s], ww[s], tuple(want), held=h, **incoming, **settings,
                                        **{key: value for key, value in args[s].items() if key not in drop})
        return dict(zip(want, values))

    blocks = tuple(name for name in names if name in _BLOCKS)
    if len(blocks) > 1:
        raise NotImplementedError('one block in a query of the pieces: each has its own seed')
    block = blocks[0] if blocks else None
    a = call(A, ('outgoing_right',), drop=_DATA)['outgoing_right']
    z = call(Z, ('outgoing_left',), drop=_DATA)['outgoing_left']
    again = ('coordinates', 'core_directions') if block == 'JtJp' else ()      # made from the seed: no dot sweep again

    if kind != 'probe':
        whole = tuple(name for name in {'g': ('r',), 'JtJp': ('JtJp_seed',)}.get(block, ()))
        sends = sent is None or block == 'Kp'
        asked = names + hold[M] + tuple(name for name in whole if name not in names + hold[M]) + (_OUTGOING if sends else ())
        vM = call(M, asked, incoming_left=a, incoming_right=z)
        m_l, m_r = (vM['outgoing_left'], vM['outgoing_right']) if sends else sent
        given = {name: vM[name] for name in whole}
        vA = call(A, blocks + hold[A], drop=again, more=given, incoming_right=m_l) if blocks + hold[A] else {}
        vZ = call(Z, blocks + hold[Z], drop=again, more=given, incoming_left=m_r) if blocks + hold[Z] else {}
    else:
        if block is None:                                                       # values and sums: one round
            vM = call(M, names + hold[M] + _OUTGOING, incoming_left=a, incoming_right=z)
            m_l, m_r, sA, sZ = vM['outgoing_left'], vM['outgoing_right'], {}, {}
        else:
            carry = tuple(name for name in _SWEEPS if held[M] is None or name not in held[M])
            carry += {'g': (), 'JtJp': ('Jp',), 'Kp': ('xi_dot', 'mu_dot', 'nu_dot')}[block]
            seed = ('JtJp_seed',) if block == 'JtJp' else ()
            kept = call(M, carry + _OUTGOING, drop=_DATA, incoming_left=a, incoming_right=z)
            sA = call(A, seed + ('outgoing_right',), incoming_right=kept.pop('outgoing_left'))
            sZ = call(Z, seed + ('outgoing_left',), incoming_left=kept.pop('outgoing_right'))
            a, z = sA.pop('outgoing_right'), sZ.pop('outgoing_left')
            vM = call(M, names + hold[M] + _OUTGOING, drop=again, more=kept, incoming_left=a, incoming_right=z)
            m_l, m_r = vM['outgoing_left'], vM['outgoing_right']
        vA = call(A, names + hold[A], drop=again, more=sA, incoming_right=m_l)
        vZ = call(Z, names + hold[Z], drop=again, more=sZ, incoming_left=m_r)
    plain = lambda message: svm.BoundaryMessage(plain=message.plain)
    return (vA, vM, vZ), (plain(m_l), plain(m_r))


def _names_to_hold(kind, X, w, names, later, plan, args) -> Tuple[str, ...]:
    """The names of ``plan.hold`` that a piece's call computes anyway or that ``later`` reads, as the library chooses them
    for a whole chain (``fitting.fit_variables``)."""
    if not plan.hold:
        return ()
    later = tuple(name for name in later if name != 'Kp')        # Kp is made at the point's pieces
    at_a_frame = len(X) == 4
    rules = svm._closure_facts(kind, X, later, args['order'], args.get('y'), () if at_a_frame else None,
                               None if at_a_frame else (), args.get('centers'), None, 'ones')[-1]
    read_later = {rule.name for rule in rules if not rule.carries_K}
    made = svm.computed_names(kind, X, w, names + tuple(name for name in plan.hold if name in read_later), **args)
    return tuple(name for name in plan.hold if name in made and name not in names and name not in _NOT_AT_A_FRAME_PIECE)


# --------------------------------------------------------------------------------------------------
# The function with fit_variables' contract
# --------------------------------------------------------------------------------------------------
def fit_variables(frame, batch, want, plan, centers=None, coordinates=None, core_directions=None, held=None, later=()):
    """``fitting.fit_variables``: in three pieces for a :py:class:`PiecesPlan` on a uniform frame or point with three
    sites or more, and the library's own function otherwise. Same arguments, same values to rounding. What it holds is
    a tuple: a ``HeldVariables`` for each piece, and the plain parts of the two messages the middle piece sends, which
    belong to the frame. It is handed back as ``held=`` like the library's."""
    if isinstance(plan, PiecesPlan) and is_ndarray(frame[0]) and frame[0].shape[0] >= 3:
        return _fit_variables_in_pieces(frame, batch, tuple(want), plan, centers, coordinates, core_directions, held, later)
    return _library_fit_variables(frame, batch, want, plan, centers=centers, coordinates=coordinates,
                                  core_directions=core_directions, held=held, later=later)


def _fit_variables_in_pieces(frame, batch, want, plan, centers, coordinates, core_directions, held, later):
    if frame[0].ndim != 3:
        raise NotImplementedError('fit_variables in pieces: no stack of base points')
    kind, at_a_frame, (shape, masks) = batch.kind, len(frame) == 6, frame[-2:]
    xnp, _, _ = get_backend(False, tree_contains_jax(frame[:-2]))
    if not (isinstance(held, tuple) and len(held) == 4):         # None, or a record that is not of three pieces
        held = (None, None, None, None)
    held, sent = held[:3], held[3]                               # each piece's, and the plain parts M sent at this frame

    # What goes in is masked, as the library's function does: the engine takes every slot as real.
    if at_a_frame:
        stores = ufv_masking.ufv_apply_frame_masks(frame[:4], shape, masks)
        centers = None if centers is None else bfit._masked_coordinates(frame, centers)
        coordinates = None if coordinates is None else bfit._masked_coordinates(frame, coordinates)
    else:
        stores = ut3_masking.ut3_apply_masks(frame[:2], shape, masks)
        if core_directions is None:
            core_directions, coordinates = coordinates, None     # a point has one form of a direction, the raw one
    core_directions = None if core_directions is None else bfit._masked_cores(frame, core_directions)
    sample = svm.uniform_index(batch.sample, shape) if kind == 'entries' else batch.sample

    # The arguments of each piece. A probe's data have the mode axis first; the others are the same for every piece.
    ww = _cut_modes(sample)
    data = [dict(order=batch.order) for _ in range(3)]
    per_mode = kind == 'probe'
    for name in ('y', 'full_weight'):
        value = getattr(batch, name)
        if value is not None:
            parts = _cut_modes(bfit._masked_data(value, shape)) if per_mode else (value,) * 3
            for s in range(3):
                data[s][name] = parts[s]
    if batch.block_weight is not None:
        b = batch.block_weight
        parts = (b[:1], b[1:-1], b[-1:]) if per_mode and np.ndim(b) > 0 else (b,) * 3
        for s in range(3):
            data[s]['block_weight'] = parts[s]

    def with_pieces(base, without=(), **cut_arguments):          # each piece's arguments: base, and its part of each given pair
        args = [{key: value for key, value in base[s].items() if key not in without} for s in range(3)]
        for name, pair in cut_arguments.items():
            if pair is not None:
                for s, part in enumerate(_cut(pair)):
                    args[s][name] = part
        return args

    settings = dict(chunk_ndim=plan.chunk_ndim, first_pairs=plan.first_pairs, over_orders=plan.over_orders,
                    sites_at_once=plan.sites_at_once, compiled=plan.compiled, mesh=plan.mesh)
    X = _cut(stores)
    engine_want = tuple(name for name in want if name != 'f_resolution')
    if 'f_resolution' in want:
        engine_want += tuple(name for name in ('f', 'y_norm_sq') if name not in engine_want)
    values, nothing = {}, ((), (), ())

    def run(names, pieces, args, held, hold=nothing, sent=None):
        if kind == 'probe':                                      # a block at a time, each with its seed
            groups = [tuple(n for n in names if n not in _BLOCKS[1:])] + [(n,) for n in names if n in _BLOCKS[1:]]
            groups = [group for group in groups if group] or [()]
        else:
            groups = [names]
        out, messages = [{}, {}, {}], None
        for k, group in enumerate(groups):
            parts, messages = _three_pieces(kind, pieces, ww, group, args, held, hold if k == 0 else nothing, settings, sent)
            for s in range(3):
                out[s].update(parts[s])
        values.update({name: _whole(kind, name, [out[s].get(name) for s in range(3)], xnp) for name in names})
        return out, messages

    residual = tuple(name for name in engine_want if name in _RESIDUAL)
    direction = tuple(name for name in engine_want if name in _DIRECTION)
    held_out = (*held, sent)
    if residual or (plan.hold and held[1] is None and later):
        args = with_pieces(data, centers=centers if at_a_frame else None)
        hold = tuple(_names_to_hold(kind, X[s], ww[s], residual, later, plan, args[s]) for s in range(3))
        out, messages = run(residual, X, args, held, hold, sent)
        if any(hold):
            held_out = tuple((held[s] or svm.HeldVariables()).with_values(**{name: out[s][name] for name in hold[s]})
                             for s in range(3)) + (messages,)
    if direction:
        moving = dict(coordinates=coordinates) if at_a_frame else dict(core_directions=core_directions)
        run(direction, X, with_pieces(data, without=('y',), **moving), held, sent=sent)
    if 'Kp' in engine_want:                                      # at the point's own pieces: (D, G) cut in three
        if at_a_frame:
            point = _cut(ufv_operations.ufv_point_cores(stores, centers))
            at_point = tuple(None if h is None else svm.HeldVariables(**{n: h[n] for n in _SAME_AT_THE_POINT if n in h})
                             for h in held)
        else:
            point, at_point = X, held
        run(('Kp',), point, with_pieces(data, core_directions=core_directions), at_point)

    # What comes out in the shape of cores is masked, as the library's function does.
    at_the_frame = bfit._masked_coordinates if at_a_frame else bfit._masked_cores
    for name, masked in (('g', at_the_frame), ('JtJp', at_the_frame), ('Kp', bfit._masked_cores)):
        if name in values:
            values[name] = masked(frame, values[name])
    if 'f_resolution' in want:
        f, yy = values['f'], values['y_norm_sq']
        eps = float(np.finfo(np.dtype(f.dtype)).eps)
        values['f_resolution'] = eps * (xnp.sqrt(yy) * xnp.sqrt(2.0 * f) + xnp.abs(f))
    return tuple(values[name] for name in want), held_out


def install() -> None:
    """Make the library's fitting module call :py:func:`fit_variables`: every model and optimizer then runs a
    :py:class:`PiecesPlan` in pieces. The library's files are not changed; :py:func:`uninstall` undoes it."""
    bfit.fit_variables = fit_variables


def uninstall() -> None:
    bfit.fit_variables = _library_fit_variables
