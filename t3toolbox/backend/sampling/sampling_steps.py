# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The step functions of the sampling engine, and the start values of its sweeps. Private.

A **step function** is one step of the recurrence of a sampling variable (the recurrences are in
:py:mod:`t3toolbox.backend.reference.sampling_definitions`), written for ONE site's arrays. It is named by the letter and the
grade of what it makes, and serves both bases: the basis of its result follows from the cores it is given
(``nu_step`` given the ``R`` cores makes ``nu``, given the ``L`` cores ``nu_L``). A step knows nothing of the layout,
the graph or the other sites: no loop over the sites, no mask, no slicing of a bond. The engine
(:py:mod:`t3toolbox.backend.sampling.sampling_variables`) runs the steps over the
sites, through ``xscan`` for a sweep and ``xmap`` for a map, and decides which arrays each step is given.

**Every term is one** ``contractions.jet_contract('<literal>', ...)`` **call**, the string written out at the call
site, passed the whole record of axis counts ``lens``, the jet shape of its output, the form over the orders and the
table of first pairs.
The strings are the final ones of the library (the ``C`` group written, and ``K`` on the operands that carry it),
so the stacks change the record, not the strings. The call goes through the module attribute
``contractions.jet_contract``, so that a test can record every call.

**A leaf's ``W`` is marked** ``~`` where it meets an operand that carries ``W`` (``'PWCa,Caib,P~WCi->PWCb'``): an open
boundary leg runs as extra sample axes, and the leaves (``w``, ``xi``, ``xi_dot``, ``xi_U_dot``) do not depend on the
legs, so they have size 1 on those axes (the boundary note of :py:mod:`t3toolbox.backend.sampling.sampling_variables`).
Every other size is exact: ``jet_contract`` refuses a size of 1 against another size where no ``~`` allows it.

**The jet shape of each output** is the declared one (the table of
:py:mod:`t3toolbox.backend.sampling.sampling_variables`): a full jet ``F`` (``order``) for every variable but the leaves, whose
jet shape is the input's, clipped to ``F`` axis by axis. A leaf step reads the input's jet sizes off the operand's
static shape, at each call, so nothing per site is closed over.

A step takes its arrays positionally, the carry first for a sweep, and the statics by keyword:

- ``lens``: the ``GroupLengths`` of the node (``P``, ``W``, ``K``, ``C``);
- ``order``: the jet shape of the call, a tuple; the box is ``F = tuple(n + 1 for n in order)``;
- ``form``: ``'loop'`` or ``'scan'``, how ``jet_contract`` takes a full partner one coefficient at a time;
- ``first_pairs``: the table ``((string, pair), ...)`` of the call, which two operands ``jet_contract`` contracts first at
  that string. ``THREE_OPERAND_STEPS`` lists the strings it may name.

The start values: ``start_vector``, the boundary vector of an end bond (the environment's plain vector there, ones
by default), as a constant polynomial on the full box; ``start_zeros``, the start of a sweep whose variable has
nothing at its end; ``start_seeded``, a node of the graph times the boundary vector (the apply kind's seed, on bond
``d``). Each row of the graph declares which.

**The tilde steps** carry ``K`` on their tilde operands in their strings (``'PWKCa,Caib,PWCi->PWKCb'``, ...): with a
record whose ``K`` is zero (the residual's adjoint) they are the plain strings, and with the call's ``K`` they serve
the adjoint seeded by a stack of directions. **The readouts** (the blocks ``V_tilde``, ``H_tilde``) are
``jet_contract`` calls with no ``P`` in the output: the coefficient at the corner of the product, the corner being the
jet shape passed.

The **whole steps** (``r_step``, ``f_step``, ``close_step``, ...) act on a whole variable, of the type of ``z``
where it is the kind's output (one array per mode with a mode edge for the probe kind, one array for apply), and take
one static more, ``kind``.

**The apply kind** reuses the steps of the plain and dot grades for its adjoint: the seed sits on the vector that
closes bond ``d``, so a right side or a trunk is the plain recurrence started from the seed, and its tilde-dot the dot
recurrence with the tilde forms in the plain ones' places. Its own steps are readouts of one term (``eta_top_step``,
``eta_dot_top_step``, ``V_top_step``, ``H_readout_step``), ``mu_close_step`` (its ``z``) and ``close_step`` (its
``Jp``). ``nu_step`` and ``eta_step`` carry ``K`` on the right side, for the adjoint seeded by ``Jp``.

Every name here is private: the module is the engine's, and its ``__all__`` is empty.
"""
import dataclasses as dc
import numbers
from typing import Annotated, Any, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.jets as jets
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec

__all__ = []

# The three-operand strings of the steps below: what a table of first pairs may name.
THREE_OPERAND_STEPS = frozenset({
    'PWCa,Caib,P~WCi->PWCb', 'PWKCa,Caib,P~WCi->PWKCb', 'PWCa,Caib,PWKCi->PWKCb', 'PWCa,KCaib,P~WCi->PWKCb',  # mu
    'PWCa,Caib,P~WKCi->PWKCb', 'PWKCa,Caib,PWCi->PWKCb', 'PWCa,KCaib,PWCi->PWKCb',
    'Caib,P~WCi,PWKCb->PWKCa', 'Caib,PWKCi,PWCb->PWKCa', 'KCaib,P~WCi,PWCb->PWKCa',                           # nu
    'Caib,P~WKCi,PWCb->PWKCa', 'Caib,PWCi,PWKCb->PWKCa', 'KCaib,PWCi,PWCb->PWKCa',
    'PWCa,Caib,PWKCb->PWKCi', 'PWKCa,Caib,PWCb->PWKCi', 'PWCa,KCaib,PWCb->PWKCi',                             # eta
    'PWKCa,Caib,PWCb->WKCi', 'PWCa,Caib,PWKCb->WKCi', 'PWCa,KCaib,PWCb->WKCi',                                # eta, one slot
    'PWKCa,P~WCi,PWCb->WKCaib', 'PWCa,P~WKCi,PWCb->WKCaib', 'PWCa,P~WCi,PWKCb->WKCaib',                       # H
    'PWKCa,P~WCi,PWCb->KCaib', 'PWCa,P~WKCi,PWCb->KCaib', 'PWCa,P~WCi,PWKCb->KCaib',
    'PWCa,PWKCi,PWCb->WKCaib', 'PWKCa,PWCi,PWCb->WKCaib', 'PWCa,PWCi,PWKCb->WKCaib',
    'PWCa,PWKCi,PWCb->KCaib', 'PWKCa,PWCi,PWCb->KCaib', 'PWCa,PWCi,PWKCb->KCaib',
})


def _leaf_order(
        w_PWo:  Annotated[NDArray, Spec(shape='F_in+W+(N,)')],  # an input jet, of jet sizes of its own
        order:  Annotated[Tuple[int, ...], Spec(len='m')],      # the jet shape of the call: m jet axes
) -> Annotated[Tuple[int, ...], Spec(len='m')]:  # the leaf's jet shape: the input's jet sizes clipped to F, minus one
    return tuple(min(a, n + 1) - 1 for a, n in zip(np.shape(w_PWo)[:len(order)], order))


###############################################
########    The plain grade (5.1)    ##########
###############################################

def xi_step(
        B_Cio:        Annotated[NDArray, Spec(shape='C+(n, N)')],     # a Tucker core: D[i] for xi
        w_PWo:        Annotated[NDArray, Spec(shape='F_in+W+(N,)')],  # the input jet of the site
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],                                # the jet shape of the call
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F_leaf+W+C+(n,)')]:  # xi[i], the leaf; F_leaf = min(F_in, F)
    '''``xi[i] = xi_term(D[i], w[i])``: the Tucker core applied to the input jet. A ride: exact, of the input's
    degree, with the input's slots beyond the box ``F`` dropped.'''
    return contractions.jet_contract('PWo,Cio->PWCi', w_PWo, B_Cio,
                                     lens=lens, order=_leaf_order(w_PWo, order), over_orders=form, first_pairs=first_pairs)


def mu_step(
        mu_PWCa:      Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],       # the carry: the left of bond i
        G_Caib:       Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],     # a TT core: L[i] for mu
        xi_PWCi:      Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],  # the leaf of site i; F_leaf = min(F_in, F)
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+C+(rb,)')]:  # the left of bond i+1
    '''``mu[i+1] = mu_term(mu[i], L[i], xi[i])``.'''
    return contractions.jet_contract('PWCa,Caib,P~WCi->PWCb', mu_PWCa, G_Caib, xi_PWCi,
                                     lens=lens, order=order, over_orders=form, first_pairs=first_pairs)


def nu_step(
        nu_PWKCb:     Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],     # the carry: the right of bond i+1
        G_Caib:       Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],     # a TT core: R[i] for nu, L[i] for nu_L
        xi_PWCi:      Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],  # the leaf of site i; F_leaf = min(F_in, F)
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')]:  # the right of bond i
    '''``nu[i-1] = nu_term(R[i], xi[i], nu[i])``; with the ``L`` cores, ``nu_L``. Started from the seed times the
    boundary vector it is the apply kind's ``nu_tilde`` (or ``nu_L_tilde``), the seed sitting on the vector that
    closes bond ``d``; the carry has ``K`` there in the adjoint seeded by ``Jp``.'''
    return contractions.jet_contract('Caib,P~WCi,PWKCb->PWKCa', G_Caib, xi_PWCi, nu_PWKCb,
                                     lens=lens, order=order, over_orders=form, first_pairs=first_pairs)


def eta_step(
        mu_PWCa:      Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],    # the left of bond i
        G_Caib:       Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],  # a TT core: U[i] for eta, L[i] for eta_D
        nu_PWKCb:     Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],  # the right of bond i+1
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')]:  # the trunk above Tucker edge i
    '''``eta[i] = eta_term(mu[i], U[i], nu[i])``; with ``L[i]`` and ``nu_L``, ``eta_D``. With the apply kind's
    ``nu_tilde`` (``K`` on it in the adjoint seeded by ``Jp``), the apply kind's ``eta_tilde``.'''
    return contractions.jet_contract('PWCa,Caib,PWKCb->PWKCi', mu_PWCa, G_Caib, nu_PWKCb,
                                     lens=lens, order=order, over_orders=form, first_pairs=first_pairs)


def z_step(
        eta_PWCi:     Annotated[NDArray, Spec(shape='F+W+C+(n,)')],  # a trunk: eta_D[i], or eta[i] with the Tucker center
        B_Cio:        Annotated[NDArray, Spec(shape='C+(n, N)')],    # a Tucker core: D[i], or Vc[i] with eta[i]
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+C+(N,)')]:  # z[i]
    '''``z[i] = z_term(eta_D[i], D[i])``, or ``z_term(eta[i], Vc[i])`` with the Tucker centers.'''
    return contractions.jet_contract('PWCi,Cio->PWCo', eta_PWCi, B_Cio,
                                     lens=lens, order=order, over_orders=form, first_pairs=first_pairs)


###############################################
########    The tilde grade (5.3)    ##########
###############################################

def xi_tilde_step(
        B_Cio:         Annotated[NDArray, Spec(shape='C+(n, N)')],      # a Tucker core: D[i]
        w_tilde_PWCo:  Annotated[NDArray, Spec(shape='F+W+K+C+(N,)')],  # the seed of mode i, stored flipped
        *,
        lens:          contractions.GroupLengths,
        order:         Tuple[int, ...],
        form:          Literal['loop', 'scan'],
        first_pairs:   Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')]:  # xi_tilde[i]
    '''``xi_tilde[i] = xi_term(D[i], w_tilde[i])``: the Tucker core applied to the seed, a full dual jet.'''
    return contractions.jet_contract('PWKCo,Cio->PWKCi', w_tilde_PWCo, B_Cio,
                                     lens=lens, order=order, over_orders=form, first_pairs=first_pairs)


def mu_tilde_step(
        mu_tilde_PWCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],     # the carry: mu_tilde at bond i
        G_Caib:         Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],     # L[i]
        mu_PWCa:        Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],       # mu at bond i
        xi_PWCi:        Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],  # the leaf of site i; F_leaf = min(F_in, F)
        xi_tilde_PWCi:  Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')],      # xi_tilde[i]
        *,
        lens:           contractions.GroupLengths,
        order:          Tuple[int, ...],
        form:           Literal['loop', 'scan'],
        first_pairs:    Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')]:  # mu_tilde at bond i+1
    '''``mu_tilde[i+1] = mu_term(mu_tilde[i], L[i], xi[i]) + mu_term(mu[i], L[i], xi_tilde[i])``.'''
    return (contractions.jet_contract('PWKCa,Caib,P~WCi->PWKCb', mu_tilde_PWCa, G_Caib, xi_PWCi,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,Caib,PWKCi->PWKCb', mu_PWCa, G_Caib, xi_tilde_PWCi,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def nu_tilde_step(
        nu_tilde_PWCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],     # the carry: nu_tilde at bond i+1
        G_Caib:         Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],     # R[i]
        nu_PWCb:        Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],       # nu at bond i+1
        xi_PWCi:        Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],  # the leaf of site i; F_leaf = min(F_in, F)
        xi_tilde_PWCi:  Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')],      # xi_tilde[i]
        *,
        lens:           contractions.GroupLengths,
        order:          Tuple[int, ...],
        form:           Literal['loop', 'scan'],
        first_pairs:    Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')]:  # nu_tilde at bond i
    '''``nu_tilde[i-1] = nu_term(R[i], xi[i], nu_tilde[i]) + nu_term(R[i], xi_tilde[i], nu[i])``.'''
    return (contractions.jet_contract('Caib,P~WCi,PWKCb->PWKCa', G_Caib, xi_PWCi, nu_tilde_PWCb,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('Caib,PWKCi,PWCb->PWKCa', G_Caib, xi_tilde_PWCi, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def eta_tilde_step(
        mu_tilde_PWCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],  # mu_tilde at bond i
        mu_PWCa:        Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],    # mu at bond i
        G_Caib:         Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],  # U[i]
        nu_tilde_PWCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],  # nu_tilde at bond i+1
        nu_PWCb:        Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],    # nu at bond i+1
        *,
        lens:           contractions.GroupLengths,
        order:          Tuple[int, ...],
        form:           Literal['loop', 'scan'],
        first_pairs:    Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')]:  # eta_tilde[i], every slot
    '''``eta_tilde[i] = eta_term(mu_tilde[i], U[i], nu[i]) + eta_term(mu[i], U[i], nu_tilde[i])``, every slot.'''
    return (contractions.jet_contract('PWKCa,Caib,PWCb->PWKCi', mu_tilde_PWCa, G_Caib, nu_PWCb,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,Caib,PWKCb->PWKCi', mu_PWCa, G_Caib, nu_tilde_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def eta_tilde_top_step(
        mu_tilde_PWCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],  # mu_tilde at bond i
        mu_PWCa:        Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],    # mu at bond i
        G_Caib:         Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],  # U[i]
        nu_tilde_PWCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],  # nu_tilde at bond i+1
        nu_PWCb:        Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],    # nu at bond i+1
        w_PWo:          Annotated[NDArray, Spec(shape='F_in+~W+(N,)')],   # the input jet of site i: its jet sizes only
        *,
        lens:           contractions.GroupLengths,
        order:          Tuple[int, ...],
        form:           Literal['loop', 'scan'],
        first_pairs:    Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F_leaf+W+K+C+(n,)')]:  # the top slots of eta_tilde[i]; F_leaf = min(F_in, F)
    '''The short form of ``eta_tilde[i]``: only the slots ``V_tilde`` reads, ``eta_tilde[i][c - a + 1 : c + 1]`` on
    every jet axis (``c`` the corner, ``a`` the input's jet sizes clipped to the box). Each slot is the coefficient of
    the two terms of ``eta_tilde`` at that slot: two readouts at a lowered corner.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((mu_tilde_PWCa, mu_PWCa, G_Caib, nu_tilde_PWCb, nu_PWCb)))
    a = tuple(f + 1 for f in _leaf_order(w_PWo, order))
    slots = []
    for j in np.ndindex(*a):
        corner = tuple(n - a_k + 1 + j_k for n, a_k, j_k in zip(order, a, j))
        slots.append(contractions.jet_contract('PWKCa,Caib,PWCb->WKCi', mu_tilde_PWCa, G_Caib, nu_PWCb,
                                               lens=lens, order=corner, over_orders=form, first_pairs=first_pairs)
                     + contractions.jet_contract('PWCa,Caib,PWKCb->WKCi', mu_PWCa, G_Caib, nu_tilde_PWCb,
                                                 lens=lens, order=corner, over_orders=form, first_pairs=first_pairs))
    return xnp.stack(slots).reshape(a + slots[0].shape)


def V_tilde_step(
        top_PWCi:      Annotated[NDArray, Spec(shape='F_leaf+W+K+C+(n,)')],  # the top slots of eta_tilde[i]
        eta_PWCi:      Annotated[NDArray, Spec(shape='F+W+C+(n,)')],         # eta[i]
        w_PWo:         Annotated[NDArray, Spec(shape='F_in+~W+(N,)')],       # the input jet of site i; F_leaf = min(F_in, F)
        w_tilde_PWCo:  Annotated[NDArray, Spec(shape='F+W+K+C+(N,)')],       # the seed of mode i
        *,
        lens:          contractions.GroupLengths,
        order:         Tuple[int, ...],
        form:          Literal['loop', 'scan'],
        first_pairs:   Tuple[Tuple[str, Tuple[int, int]], ...],
        keep_W:        bool = False,                                         # True: W kept (sum_over_samples=False)
) -> Annotated[NDArray, Spec(shape='[W if keep_W]+K+C+(n, N)')]:  # V_tilde[i], summed over W unless keep_W
    '''``V_tilde[i]``, the corner of ``V_term(eta_tilde[i], w[i]) + V_term(eta[i], w_tilde[i])``. The first term
    from the top slots of ``eta_tilde``: with ``S`` those slots, the corner of ``eta_tilde * w`` is the coefficient
    ``a - 1`` of ``S * w``, so it is a readout at the corner ``a - 1``, the leaf's jet shape.'''
    if keep_W:                              # W kept: the readouts with W first
        return (contractions.jet_contract('PWKCi,P~Wo->WKCio', top_PWCi, w_PWo,
                                          lens=lens, order=_leaf_order(w_PWo, order),
                                          over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWCi,PWKCo->WKCio', eta_PWCi, w_tilde_PWCo,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs))
    return (contractions.jet_contract('PWKCi,P~Wo->KCio', top_PWCi, w_PWo,
                                      lens=lens, order=_leaf_order(w_PWo, order), over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCi,PWKCo->KCio', eta_PWCi, w_tilde_PWCo,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def H_tilde_step(
        mu_tilde_PWCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],        # mu_tilde at bond i
        mu_PWCa:        Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],          # mu at bond i
        xi_tilde_PWCi:  Annotated[NDArray, Spec(shape='F_tilde+~W+K+C+(n,)')],  # xi_tilde[i], F_tilde = F; apply and entries
                                                                                #   pass the leaf xi_dot, F_tilde = F_leaf
        xi_PWCi:        Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],     # xi[i], the leaf; F_leaf = min(F_in, F)
        nu_tilde_PWCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],        # nu_tilde at bond i+1
        nu_PWCb:        Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],          # nu at bond i+1
        *,
        lens:           contractions.GroupLengths,
        order:          Tuple[int, ...],
        form:           Literal['loop', 'scan'],
        first_pairs:    Tuple[Tuple[str, Tuple[int, int]], ...],
        keep_W:         bool = False,                                           # True: W kept (sum_over_samples=False)
) -> Annotated[NDArray, Spec(shape='[W if keep_W]+K+C+(ra, n, rb)')]:  # H_tilde[i], summed over W unless keep_W
    '''``H_tilde[i]``, the corner of ``H_term(mu_tilde, xi, nu) + H_term(mu, xi_tilde, nu) + H_term(mu, xi,
    nu_tilde)`` at site ``i``: three readouts, the tilde on each of the three in turn. The apply and entries kinds
    pass the leaf ``xi_dot`` as ``xi_tilde`` (their tilde-dot), so its ``W`` is marked ``~`` too.'''
    if keep_W:                              # W kept: the readouts with W first
        return (contractions.jet_contract('PWKCa,P~WCi,PWCb->WKCaib', mu_tilde_PWCa, xi_PWCi, nu_PWCb,
                                          lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWCa,P~WKCi,PWCb->WKCaib', mu_PWCa, xi_tilde_PWCi, nu_PWCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWCa,P~WCi,PWKCb->WKCaib', mu_PWCa, xi_PWCi, nu_tilde_PWCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs))

    return (contractions.jet_contract('PWKCa,P~WCi,PWCb->KCaib', mu_tilde_PWCa, xi_PWCi, nu_PWCb,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,P~WKCi,PWCb->KCaib', mu_PWCa, xi_tilde_PWCi, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,P~WCi,PWKCb->KCaib', mu_PWCa, xi_PWCi, nu_tilde_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


###############################################
########    The dot grade (5.2)    ############
###############################################
# A dot step serves both forms of the direction: the frame's (V, H), and P8's raw (D_dot, G_dot) at the base point.
# The direction's core carries K in the strings; with the frame's form the core over the leaf of the direction's site
# is U (over xi_U_dot), with the raw form G (over xi_dot).

def xi_dot_step(
        B_dot_KCio:  Annotated[NDArray, Spec(shape='K+C+(n, N)')],   # the direction's Tucker core at site i: V[i]
        w_PWo:       Annotated[NDArray, Spec(shape='F_in+W+(N,)')],  # the input jet of the site
        *,
        lens:        contractions.GroupLengths,
        order:       Tuple[int, ...],
        form:        Literal['loop', 'scan'],
        first_pairs: Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F_leaf+W+K+C+(n,)')]:  # xi_U_dot[i], a leaf; F_leaf = min(F_in, F)
    '''``xi_U_dot[i] = xi_term(V[i], w[i])``: the direction's Tucker core applied to the input jet, a leaf.'''
    return contractions.jet_contract('PWo,KCio->PWKCi', w_PWo, B_dot_KCio,
                                     lens=lens, order=_leaf_order(w_PWo, order), over_orders=form, first_pairs=first_pairs)


def mu_dot_step(
        mu_dot_PWKCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],       # the carry at bond i: the direction at one of
                                                                              #   the sites 0 .. i-1
        G_Caib:        Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],       # the core the carry passes: R[i] (frame form)
        mu_PWCa:       Annotated[NDArray, Spec(shape='F+W+C+(qa,)')],         # mu at bond i
        xi_PWCi:       Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],    # the leaf of site i; F_leaf = min(F_in, F)
        xi_dot_PWKCi:  Annotated[NDArray, Spec(shape='F_leaf+~W+K+C+(u,)')],  # the direction's leaf at site i: xi_U_dot[i]
        G_up_Caib:     Annotated[NDArray, Spec(shape='C+(qa, u, rb)')],       # the TT core over it: U[i]
        H_KCaib:       Annotated[NDArray, Spec(shape='K+C+(qa, n, rb)')],     # the direction's TT core at site i: H[i]
        *,
        lens:          contractions.GroupLengths,
        order:         Tuple[int, ...],
        form:          Literal['loop', 'scan'],
        first_pairs:   Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')]:  # the carry at bond i+1
    '''``mu_R_dot[i+1] = mu_term(mu_R_dot[i], R[i], xi[i]) + mu_term(mu[i], H[i], xi[i])
    + mu_term(mu[i], U[i], xi_U_dot[i])``: the carry, or the direction at site ``i`` (``H``, or ``U`` over ``V``).'''
    return (contractions.jet_contract('PWKCa,Caib,P~WCi->PWKCb', mu_dot_PWKCa, G_Caib, xi_PWCi,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,KCaib,P~WCi->PWKCb', mu_PWCa, H_KCaib, xi_PWCi,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,Caib,P~WKCi->PWKCb', mu_PWCa, G_up_Caib, xi_dot_PWKCi,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def nu_dot_step(
        nu_dot_PWKCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],       # the carry at bond i+1: the direction at one
                                                                              #   of the sites i+1 .. d-1
        G_Caib:        Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],       # the core the carry passes: L[i] (frame form)
        nu_PWCb:       Annotated[NDArray, Spec(shape='F+W+C+(qb,)')],         # nu at bond i+1
        xi_PWCi:       Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],    # the leaf of site i; F_leaf = min(F_in, F)
        xi_dot_PWKCi:  Annotated[NDArray, Spec(shape='F_leaf+~W+K+C+(u,)')],  # xi_U_dot[i]
        G_up_Caib:     Annotated[NDArray, Spec(shape='C+(ra, u, qb)')],       # U[i]
        H_KCaib:       Annotated[NDArray, Spec(shape='K+C+(ra, n, qb)')],     # H[i]
        *,
        lens:          contractions.GroupLengths,
        order:         Tuple[int, ...],
        form:          Literal['loop', 'scan'],
        first_pairs:   Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')]:  # the carry at bond i
    '''``nu_L_dot[i-1] = nu_term(L[i], xi[i], nu_L_dot[i]) + nu_term(H[i], xi[i], nu[i])
    + nu_term(U[i], xi_U_dot[i], nu[i])``.'''
    return (contractions.jet_contract('Caib,P~WCi,PWKCb->PWKCa', G_Caib, xi_PWCi, nu_dot_PWKCb,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('KCaib,P~WCi,PWCb->PWKCa', H_KCaib, xi_PWCi, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('Caib,P~WKCi,PWCb->PWKCa', G_up_Caib, xi_dot_PWKCi, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def eta_dot_step(
        mu_dot_PWKCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],    # mu_R_dot at bond i
        G_left_Caib:   Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],    # R[i]: the core of site i when the direction is
                                                                           #   to its left
        mu_PWCa:       Annotated[NDArray, Spec(shape='F+W+C+(qa,)')],      # mu at bond i
        H_KCaib:       Annotated[NDArray, Spec(shape='K+C+(qa, n, rb)')],  # H[i]: the direction at site i itself
        G_right_Caib:  Annotated[NDArray, Spec(shape='C+(qa, n, qb)')],    # L[i]: the core of site i when the direction is
                                                                           #   to its right
        nu_dot_PWKCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(qb,)')],    # nu_L_dot at bond i+1
        nu_PWCb:       Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],      # nu at bond i+1
        *,
        lens:          contractions.GroupLengths,
        order:         Tuple[int, ...],
        form:          Literal['loop', 'scan'],
        first_pairs:   Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')]:  # eta_D_dot[i]
    '''``eta_D_dot[i] = eta_term(mu_R_dot[i], R[i], nu[i]) + eta_term(mu[i], H[i], nu[i])
    + eta_term(mu[i], L[i], nu_L_dot[i])``.'''
    return (contractions.jet_contract('PWKCa,Caib,PWCb->PWKCi', mu_dot_PWKCa, G_left_Caib, nu_PWCb,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,KCaib,PWCb->PWKCi', mu_PWCa, H_KCaib, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,Caib,PWKCb->PWKCi', mu_PWCa, G_right_Caib, nu_dot_PWKCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def Jp_step(
        eta_dot_PWKCi:  Annotated[NDArray, Spec(shape='F+W+K+C+(nD,)')],  # eta_D_dot[i]
        B_Cio:          Annotated[NDArray, Spec(shape='C+(nD, N)')],      # D[i]
        eta_PWCi:       Annotated[NDArray, Spec(shape='F+W+C+(nU,)')],    # eta[i]
        V_KCio:         Annotated[NDArray, Spec(shape='K+C+(nU, N)')],    # V[i]
        *,
        lens:           contractions.GroupLengths,
        order:          Tuple[int, ...],
        form:           Literal['loop', 'scan'],
        first_pairs:    Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(N,)')]:  # Jp[i]
    '''``Jp[i] = z_term(eta_D_dot[i], D[i]) + z_term(eta[i], V[i])``: the direction's output.'''
    return (contractions.jet_contract('PWKCi,Cio->PWKCo', eta_dot_PWKCi, B_Cio,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCi,KCio->PWKCo', eta_PWCi, V_KCio,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


###############################################
########    The tilde-dot grade (5.4)    ######
###############################################
# At the base point, with the raw form of the direction (D_dot, G_dot): the direction at one site and the seed in place
# of one input, summed over both. K sits on the dotted operand; the residual's seed and its tilde variables carry none.

def xi_tilde_dot_step(
        B_dot_KCio:    Annotated[NDArray, Spec(shape='K+C+(n, N)')],  # the direction's Tucker core at site i: D_dot[i]
        w_tilde_PWCo:  Annotated[NDArray, Spec(shape='F+W+C+(N,)')],  # the residual's seed of mode i
        *,
        lens:          contractions.GroupLengths,
        order:         Tuple[int, ...],
        form:          Literal['loop', 'scan'],
        first_pairs:   Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')]:  # xi_tilde_dot[i]
    '''``xi_tilde_dot[i] = xi_term(D_dot[i], w_tilde[i])``: the direction's Tucker core applied to the seed.'''
    return contractions.jet_contract('PWCo,KCio->PWKCi', w_tilde_PWCo, B_dot_KCio,
                                     lens=lens, order=order, over_orders=form, first_pairs=first_pairs)


def mu_tilde_dot_step(
        mu_tilde_dot_PWKCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],       # the carry at bond i
        G_Caib:              Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],       # G[i]
        mu_dot_PWKCa:        Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],       # mu_dot at bond i
        mu_tilde_PWCa:       Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],         # mu_tilde at bond i
        mu_PWCa:             Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],         # mu at bond i
        xi_tilde_dot_PWKCi:  Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')],        # xi_tilde_dot[i]
        xi_dot_PWKCi:        Annotated[NDArray, Spec(shape='F_leaf+~W+K+C+(n,)')],  # xi_dot[i]; F_leaf = min(F_in, F)
        xi_tilde_PWCi:       Annotated[NDArray, Spec(shape='F+W+C+(n,)')],          # xi_tilde[i]
        xi_PWCi:             Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],    # xi[i]
        G_dot_KCaib:         Annotated[NDArray, Spec(shape='K+C+(ra, n, rb)')],     # G_dot[i]
        *,
        lens:                contractions.GroupLengths,
        order:               Tuple[int, ...],
        form:                Literal['loop', 'scan'],
        first_pairs:         Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')]:  # the carry at bond i+1
    '''``mu_tilde_dot[i+1]``: six terms, the direction in the carry, the core or the leaf of site ``i``, and the seed
    in the carry or the leaf: ``mu_term`` of ``(mu_tilde_dot, G, xi)``, ``(mu_dot, G, xi_tilde)``, ``(mu_tilde, G,
    xi_dot)``, ``(mu, G, xi_tilde_dot)``, ``(mu_tilde, G_dot, xi)``, ``(mu, G_dot, xi_tilde)``.'''
    return (contractions.jet_contract('PWKCa,Caib,P~WCi->PWKCb', mu_tilde_dot_PWKCa, G_Caib, xi_PWCi,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWKCa,Caib,PWCi->PWKCb', mu_dot_PWKCa, G_Caib, xi_tilde_PWCi,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,Caib,P~WKCi->PWKCb', mu_tilde_PWCa, G_Caib, xi_dot_PWKCi,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,Caib,PWKCi->PWKCb', mu_PWCa, G_Caib, xi_tilde_dot_PWKCi,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,KCaib,P~WCi->PWKCb', mu_tilde_PWCa, G_dot_KCaib, xi_PWCi,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,KCaib,PWCi->PWKCb', mu_PWCa, G_dot_KCaib, xi_tilde_PWCi,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def nu_tilde_dot_step(
        nu_tilde_dot_PWKCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],       # the carry at bond i+1
        G_Caib:              Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],       # G[i]
        nu_dot_PWKCb:        Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],       # the raw nu_L_dot at bond i+1
        nu_tilde_PWCb:       Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],         # nu_L_tilde at bond i+1
        nu_PWCb:             Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],         # nu_L at bond i+1
        xi_tilde_dot_PWKCi:  Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')],        # xi_tilde_dot[i]
        xi_dot_PWKCi:        Annotated[NDArray, Spec(shape='F_leaf+~W+K+C+(n,)')],  # xi_dot[i]; F_leaf = min(F_in, F)
        xi_tilde_PWCi:       Annotated[NDArray, Spec(shape='F+W+C+(n,)')],          # xi_tilde[i]
        xi_PWCi:             Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],    # xi[i]
        G_dot_KCaib:         Annotated[NDArray, Spec(shape='K+C+(ra, n, rb)')],     # G_dot[i]
        *,
        lens:                contractions.GroupLengths,
        order:               Tuple[int, ...],
        form:                Literal['loop', 'scan'],
        first_pairs:         Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')]:  # the carry at bond i
    '''``nu_L_tilde_dot[i]``: the six mirror terms, ``nu_term`` of ``(G, xi, nu_L_tilde_dot)``, ``(G, xi_tilde,
    nu_L_dot)``, ``(G, xi_dot, nu_L_tilde)``, ``(G, xi_tilde_dot, nu_L)``, ``(G_dot, xi, nu_L_tilde)``, ``(G_dot,
    xi_tilde, nu_L)``.'''
    return (contractions.jet_contract('Caib,P~WCi,PWKCb->PWKCa', G_Caib, xi_PWCi, nu_tilde_dot_PWKCb,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('Caib,PWCi,PWKCb->PWKCa', G_Caib, xi_tilde_PWCi, nu_dot_PWKCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('Caib,P~WKCi,PWCb->PWKCa', G_Caib, xi_dot_PWKCi, nu_tilde_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('Caib,PWKCi,PWCb->PWKCa', G_Caib, xi_tilde_dot_PWKCi, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('KCaib,P~WCi,PWCb->PWKCa', G_dot_KCaib, xi_PWCi, nu_tilde_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('KCaib,PWCi,PWCb->PWKCa', G_dot_KCaib, xi_tilde_PWCi, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def eta_tilde_dot_step(
        mu_tilde_dot_PWKCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],    # mu_tilde_dot at bond i
        mu_dot_PWKCa:        Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],    # mu_dot at bond i
        mu_tilde_PWCa:       Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],      # mu_tilde at bond i
        mu_PWCa:             Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],      # mu at bond i
        G_Caib:              Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],    # G[i]
        nu_tilde_dot_PWKCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],    # nu_L_tilde_dot at bond i+1
        nu_dot_PWKCb:        Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],    # the raw nu_L_dot at bond i+1
        nu_tilde_PWCb:       Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],      # nu_L_tilde at bond i+1
        nu_PWCb:             Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],      # nu_L at bond i+1
        G_dot_KCaib:         Annotated[NDArray, Spec(shape='K+C+(ra, n, rb)')],  # G_dot[i]
        *,
        lens:                contractions.GroupLengths,
        order:               Tuple[int, ...],
        form:                Literal['loop', 'scan'],
        first_pairs:         Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')]:  # eta_D_tilde_dot[i], every slot
    '''``eta_D_tilde_dot[i]``: six ``eta_term`` of ``(mu_tilde_dot, G, nu_L)``, ``(mu_dot, G, nu_L_tilde)``,
    ``(mu_tilde, G, nu_L_dot)``, ``(mu, G, nu_L_tilde_dot)``, ``(mu_tilde, G_dot, nu_L)``, ``(mu, G_dot,
    nu_L_tilde)``.'''
    return (contractions.jet_contract('PWKCa,Caib,PWCb->PWKCi', mu_tilde_dot_PWKCa, G_Caib, nu_PWCb,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWKCa,Caib,PWCb->PWKCi', mu_dot_PWKCa, G_Caib, nu_tilde_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,Caib,PWKCb->PWKCi', mu_tilde_PWCa, G_Caib, nu_dot_PWKCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,Caib,PWKCb->PWKCi', mu_PWCa, G_Caib, nu_tilde_dot_PWKCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,KCaib,PWCb->PWKCi', mu_tilde_PWCa, G_dot_KCaib, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,KCaib,PWCb->PWKCi', mu_PWCa, G_dot_KCaib, nu_tilde_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def eta_tilde_dot_top_step(
        mu_tilde_dot_PWKCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],    # mu_tilde_dot at bond i
        mu_dot_PWKCa:        Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],    # mu_dot at bond i
        mu_tilde_PWCa:       Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],      # mu_tilde at bond i
        mu_PWCa:             Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],      # mu at bond i
        G_Caib:              Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],    # G[i]
        nu_tilde_dot_PWKCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],    # nu_L_tilde_dot at bond i+1
        nu_dot_PWKCb:        Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],    # the raw nu_L_dot at bond i+1
        nu_tilde_PWCb:       Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],      # nu_L_tilde at bond i+1
        nu_PWCb:             Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],      # nu_L at bond i+1
        G_dot_KCaib:         Annotated[NDArray, Spec(shape='K+C+(ra, n, rb)')],  # G_dot[i]
        w_PWo:               Annotated[NDArray, Spec(shape='F_in+~W+(N,)')],     # the input jet: its jet sizes only
        *,
        lens:                contractions.GroupLengths,
        order:               Tuple[int, ...],
        form:                Literal['loop', 'scan'],
        first_pairs:         Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F_leaf+W+K+C+(n,)')]:  # the top slots of eta_D_tilde_dot[i]; F_leaf = min(F_in, F)
    '''The short form of ``eta_D_tilde_dot[i]``: the slots ``V_tilde_dot`` reads, ``[c - a + 1 : c + 1]`` on every
    jet axis, each the six terms read at that slot (readouts at a lowered corner).'''
    xnp, _, _ = get_backend(False, tree_contains_jax((mu_tilde_dot_PWKCa, mu_dot_PWKCa, mu_tilde_PWCa, mu_PWCa,
                                                      G_Caib, nu_tilde_dot_PWKCb, nu_dot_PWKCb, nu_tilde_PWCb,
                                                      nu_PWCb, G_dot_KCaib)))
    a = tuple(f + 1 for f in _leaf_order(w_PWo, order))
    slots = []
    for j in np.ndindex(*a):
        corner = tuple(n - a_k + 1 + j_k for n, a_k, j_k in zip(order, a, j))
        slots.append(contractions.jet_contract('PWKCa,Caib,PWCb->WKCi', mu_tilde_dot_PWKCa, G_Caib, nu_PWCb,
                                               lens=lens, order=corner, over_orders=form, first_pairs=first_pairs)
                     + contractions.jet_contract('PWKCa,Caib,PWCb->WKCi', mu_dot_PWKCa, G_Caib, nu_tilde_PWCb,
                                                 lens=lens, order=corner, over_orders=form, first_pairs=first_pairs)
                     + contractions.jet_contract('PWCa,Caib,PWKCb->WKCi', mu_tilde_PWCa, G_Caib, nu_dot_PWKCb,
                                                 lens=lens, order=corner, over_orders=form, first_pairs=first_pairs)
                     + contractions.jet_contract('PWCa,Caib,PWKCb->WKCi', mu_PWCa, G_Caib, nu_tilde_dot_PWKCb,
                                                 lens=lens, order=corner, over_orders=form, first_pairs=first_pairs)
                     + contractions.jet_contract('PWCa,KCaib,PWCb->WKCi', mu_tilde_PWCa, G_dot_KCaib, nu_PWCb,
                                                 lens=lens, order=corner, over_orders=form, first_pairs=first_pairs)
                     + contractions.jet_contract('PWCa,KCaib,PWCb->WKCi', mu_PWCa, G_dot_KCaib, nu_tilde_PWCb,
                                                 lens=lens, order=corner, over_orders=form, first_pairs=first_pairs))
    return xnp.stack(slots).reshape(a + slots[0].shape)


def V_tilde_dot_step(
        top_PWKCi:      Annotated[NDArray, Spec(shape='F_leaf+W+K+C+(nD,)')],  # the top slots of eta_D_tilde_dot[i]
        eta_dot_PWKCi:  Annotated[NDArray, Spec(shape='F+W+K+C+(nD,)')],       # the raw eta_D_dot[i]
        w_PWo:          Annotated[NDArray, Spec(shape='F_in+~W+(N,)')],        # the input jet; F_leaf = min(F_in, F)
        w_tilde_PWCo:   Annotated[NDArray, Spec(shape='F+W+C+(N,)')],          # the residual's seed of mode i
        *,
        lens:           contractions.GroupLengths,
        order:          Tuple[int, ...],
        form:           Literal['loop', 'scan'],
        first_pairs:    Tuple[Tuple[str, Tuple[int, int]], ...],
        keep_W:         bool = False,                                          # True: W kept (sum_over_samples=False)
) -> Annotated[NDArray, Spec(shape='[W if keep_W]+K+C+(nD, N)')]:  # V_tilde_dot[i], summed over W unless keep_W
    '''``V_tilde_dot[i]``, the corner of ``V_term(eta_D_tilde_dot[i], w[i]) + V_term(eta_D_dot[i], w_tilde[i])``,
    the first from the top slots at the corner ``a - 1``.'''
    if keep_W:                              # W kept: the readouts with W first
        return (contractions.jet_contract('PWKCi,P~Wo->WKCio', top_PWKCi, w_PWo,
                                          lens=lens, order=_leaf_order(w_PWo, order),
                                          over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWKCi,PWCo->WKCio', eta_dot_PWKCi, w_tilde_PWCo,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs))
    return (contractions.jet_contract('PWKCi,P~Wo->KCio', top_PWKCi, w_PWo,
                                      lens=lens, order=_leaf_order(w_PWo, order), over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWKCi,PWCo->KCio', eta_dot_PWKCi, w_tilde_PWCo,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


def H_tilde_dot_step(
        mu_tilde_dot_PWKCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],       # at bond i
        mu_dot_PWKCa:        Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],
        mu_tilde_PWCa:       Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],
        mu_PWCa:             Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],
        xi_tilde_dot_PWKCi:  Annotated[NDArray, Spec(shape='F+W+K+C+(n,)')],        # at site i
        xi_dot_PWKCi:        Annotated[NDArray, Spec(shape='F_leaf+~W+K+C+(n,)')],  # F_leaf = min(F_in, F)
        xi_tilde_PWCi:       Annotated[NDArray, Spec(shape='F+W+C+(n,)')],
        xi_PWCi:             Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],
        nu_tilde_dot_PWKCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],       # at bond i+1, the L basis
        nu_dot_PWKCb:        Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],
        nu_tilde_PWCb:       Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],
        nu_PWCb:             Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],
        *,
        lens:                contractions.GroupLengths,
        order:               Tuple[int, ...],
        form:                Literal['loop', 'scan'],
        first_pairs:         Tuple[Tuple[str, Tuple[int, int]], ...],
        keep_W:              bool = False,                                          # True: W kept (sum_over_samples=False)
) -> Annotated[NDArray, Spec(shape='[W if keep_W]+K+C+(ra, n, rb)')]:  # H_tilde_dot[i], of G[i]'s shape
    '''``H_tilde_dot[i]``, nine readouts of ``(mu, xi, nu_L)``: the tilde on one and the dot on one, both on one
    (its tilde-dot) in three, on two different ones in six.'''
    if keep_W:                              # W kept: the readouts with W first
        return (contractions.jet_contract('PWKCa,P~WCi,PWCb->WKCaib', mu_tilde_dot_PWKCa, xi_PWCi, nu_PWCb,
                                          lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWCa,PWKCi,PWCb->WKCaib', mu_PWCa, xi_tilde_dot_PWKCi, nu_PWCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWCa,P~WCi,PWKCb->WKCaib', mu_PWCa, xi_PWCi, nu_tilde_dot_PWKCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWKCa,PWCi,PWCb->WKCaib', mu_dot_PWKCa, xi_tilde_PWCi, nu_PWCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWKCa,P~WCi,PWCb->WKCaib', mu_dot_PWKCa, xi_PWCi, nu_tilde_PWCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWCa,P~WKCi,PWCb->WKCaib', mu_tilde_PWCa, xi_dot_PWKCi, nu_PWCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWCa,P~WKCi,PWCb->WKCaib', mu_PWCa, xi_dot_PWKCi, nu_tilde_PWCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWCa,P~WCi,PWKCb->WKCaib', mu_tilde_PWCa, xi_PWCi, nu_dot_PWKCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
                + contractions.jet_contract('PWCa,PWCi,PWKCb->WKCaib', mu_PWCa, xi_tilde_PWCi, nu_dot_PWKCb,
                                            lens=lens, order=order, over_orders=form, first_pairs=first_pairs))

    return (contractions.jet_contract('PWKCa,P~WCi,PWCb->KCaib', mu_tilde_dot_PWKCa, xi_PWCi, nu_PWCb,
                                      lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,PWKCi,PWCb->KCaib', mu_PWCa, xi_tilde_dot_PWKCi, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,P~WCi,PWKCb->KCaib', mu_PWCa, xi_PWCi, nu_tilde_dot_PWKCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWKCa,PWCi,PWCb->KCaib', mu_dot_PWKCa, xi_tilde_PWCi, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWKCa,P~WCi,PWCb->KCaib', mu_dot_PWKCa, xi_PWCi, nu_tilde_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,P~WKCi,PWCb->KCaib', mu_tilde_PWCa, xi_dot_PWKCi, nu_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,P~WKCi,PWCb->KCaib', mu_PWCa, xi_dot_PWKCi, nu_tilde_PWCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,P~WCi,PWKCb->KCaib', mu_tilde_PWCa, xi_PWCi, nu_dot_PWKCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
            + contractions.jet_contract('PWCa,PWCi,PWKCb->KCaib', mu_PWCa, xi_tilde_PWCi, nu_dot_PWKCb,
                                        lens=lens, order=order, over_orders=form, first_pairs=first_pairs))


#####################################################
########    The adjoint of apply (5.3)    ###########
#####################################################
# For the apply kind the seed sits on the vector that closes bond d: a right side or a trunk is the plain recurrence
# started from the seed (nu_step, eta_step; the tilde-dot: nu_dot_step, eta_dot_step and H_tilde_step with the tilde
# forms in the plain ones' places), and a left side or a leaf has no tilde. What is new are the readouts of one
# term: the short forms of eta_step and eta_dot_step, and the blocks with no seed at a leaf.

def eta_top_step(
        mu_PWCa:      Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],    # mu at bond i
        G_Caib:       Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],  # U[i], or L[i] for eta_D_tilde
        nu_PWKCb:     Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],  # the apply kind's nu_tilde at bond i+1
        w_PWo:        Annotated[NDArray, Spec(shape='F_in+~W+(N,)')],   # the input jet of site i: its jet sizes only
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F_leaf+W+K+C+(n,)')]:  # the top slots of eta_tilde[i]; F_leaf = min(F_in, F)
    '''The short form of ``eta_step``: the slots ``[c - a + 1 : c + 1]`` of ``eta_term(mu[i], G[i], nu[i])`` on
    every jet axis (``c`` the corner, ``a`` the input's jet sizes clipped to the box), each a readout at a lowered
    corner. With the apply kind's ``nu_tilde`` it is the short form of its ``eta_tilde``.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((mu_PWCa, G_Caib, nu_PWKCb)))
    a = tuple(f + 1 for f in _leaf_order(w_PWo, order))
    slots = []
    for j in np.ndindex(*a):
        corner = tuple(n - a_k + 1 + j_k for n, a_k, j_k in zip(order, a, j))
        slots.append(contractions.jet_contract('PWCa,Caib,PWKCb->WKCi', mu_PWCa, G_Caib, nu_PWKCb,
                                               lens=lens, order=corner, over_orders=form, first_pairs=first_pairs))
    return xnp.stack(slots).reshape(a + slots[0].shape)


def eta_dot_top_step(
        mu_dot_PWKCa:  Annotated[NDArray, Spec(shape='F+W+K+C+(ra,)')],  # as for eta_dot_step
        G_left_Caib:   Annotated[NDArray, Spec(shape='C+(ra, n, rb)')],
        mu_PWCa:       Annotated[NDArray, Spec(shape='F+W+C+(qa,)')],
        H_KCaib:       Annotated[NDArray, Spec(shape='K+C+(qa, n, rb)')],
        G_right_Caib:  Annotated[NDArray, Spec(shape='C+(qa, n, qb)')],
        nu_dot_PWKCb:  Annotated[NDArray, Spec(shape='F+W+K+C+(qb,)')],
        nu_PWCb:       Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],
        w_PWo:         Annotated[NDArray, Spec(shape='F_in+~W+(N,)')],   # the input jet of site i: its jet sizes only
        *,
        lens:          contractions.GroupLengths,
        order:         Tuple[int, ...],
        form:          Literal['loop', 'scan'],
        first_pairs:   Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F_leaf+W+K+C+(n,)')]:  # the top slots; F_leaf = min(F_in, F)
    '''The short form of ``eta_dot_step``: its three terms read at the slots ``[c - a + 1 : c + 1]``. With the
    apply kind's ``nu_L_tilde`` and ``nu_L_tilde_dot`` in the places of ``nu`` and ``nu_dot``, the short form of its
    ``eta_D_tilde_dot``.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((mu_dot_PWKCa, G_left_Caib, mu_PWCa, H_KCaib, G_right_Caib,
                                                      nu_dot_PWKCb, nu_PWCb)))
    a = tuple(f + 1 for f in _leaf_order(w_PWo, order))
    slots = []
    for j in np.ndindex(*a):
        corner = tuple(n - a_k + 1 + j_k for n, a_k, j_k in zip(order, a, j))
        slots.append(contractions.jet_contract('PWKCa,Caib,PWCb->WKCi', mu_dot_PWKCa, G_left_Caib, nu_PWCb,
                                               lens=lens, order=corner, over_orders=form, first_pairs=first_pairs)
                     + contractions.jet_contract('PWCa,KCaib,PWCb->WKCi', mu_PWCa, H_KCaib, nu_PWCb,
                                                 lens=lens, order=corner, over_orders=form, first_pairs=first_pairs)
                     + contractions.jet_contract('PWCa,Caib,PWKCb->WKCi', mu_PWCa, G_right_Caib, nu_dot_PWKCb,
                                                 lens=lens, order=corner, over_orders=form, first_pairs=first_pairs))
    return xnp.stack(slots).reshape(a + slots[0].shape)


def V_top_step(
        top_PWKCi:    Annotated[NDArray, Spec(shape='F_leaf+W+K+C+(n,)')],  # the top slots of a trunk's tilde
        w_PWo:        Annotated[NDArray, Spec(shape='F_in+~W+(N,)')],       # the input jet of site i; F_leaf = min(F_in, F)
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        keep_W:       bool = False,                                         # True: W kept (sum_over_samples=False)
) -> Annotated[NDArray, Spec(shape='[W if keep_W]+K+C+(n, N)')]:  # the block, summed over W unless keep_W
    '''The block ``V_term`` of a trunk's tilde and the input, read at the corner: from the top slots, a readout at
    the corner ``a - 1``. The apply kind's ``V_tilde`` and ``V_tilde_dot`` (no seed at a leaf: one term).'''
    if keep_W:                              # W kept: the readouts with W first
        return contractions.jet_contract('PWKCi,P~Wo->WKCio', top_PWKCi, w_PWo,
                                         lens=lens, order=_leaf_order(w_PWo, order),
                                         over_orders=form, first_pairs=first_pairs)
    return contractions.jet_contract('PWKCi,P~Wo->KCio', top_PWKCi, w_PWo,
                                     lens=lens, order=_leaf_order(w_PWo, order), over_orders=form, first_pairs=first_pairs)


def H_readout_step(
        mu_PWCa:      Annotated[NDArray, Spec(shape='F+W+C+(ra,)')],       # mu at bond i
        xi_PWCi:      Annotated[NDArray, Spec(shape='F_leaf+~W+C+(n,)')],  # xi[i], the leaf; F_leaf = min(F_in, F)
        nu_PWKCb:     Annotated[NDArray, Spec(shape='F+W+K+C+(rb,)')],     # the apply kind's nu_tilde at bond i+1
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        keep_W:       bool = False,                                        # True: W kept (sum_over_samples=False)
) -> Annotated[NDArray, Spec(shape='[W if keep_W]+K+C+(ra, n, rb)')]:  # H_tilde[i], summed over W unless keep_W
    '''The apply kind's ``H_tilde[i]``, the corner of ``H_term(mu[i], xi[i], nu_tilde[i])``: one readout, the
    seed being only on the right.'''
    if keep_W:                              # W kept: the readouts with W first
        return contractions.jet_contract('PWCa,P~WCi,PWKCb->WKCaib', mu_PWCa, xi_PWCi, nu_PWKCb,
                                         lens=lens, order=order, over_orders=form, first_pairs=first_pairs)

    return contractions.jet_contract('PWCa,P~WCi,PWKCb->KCaib', mu_PWCa, xi_PWCi, nu_PWKCb,
                                     lens=lens, order=order, over_orders=form, first_pairs=first_pairs)


#####################################################
########    The entries kind's leaf (5.1, 6)    #####
#####################################################
# The entries kind's input at a site is the unit vector e_index: the leaf is a gather (a slice of the Tucker core,
# not a product), and a block of the Tucker core's shape is a scatter-add of the trunk's tilde into the columns
# index. No jets: the entries kind has order () only.

def xi_gather_step(
        B_Cio:        Annotated[NDArray, Spec(shape='K+C+(n, N)')],     # a Tucker core, or a direction in its shape
        index_W:      Annotated[NDArray, Spec(tags='int', shape='W')],  # the grid points' coordinate at this site
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],                                  # () (the entries kind has no jets)
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='W+K+C+(n,)')]:  # the leaf
    '''The entries kind's leaf, ``xi[i] = D[i][..., index[i]]`` moved to ``W + C + (n,)``: the columns of the core at
    the grid points (a gather, no contraction). Of ``V`` it is ``xi_U_dot``, of ``D_dot`` the raw ``xi_dot``.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((B_Cio, index_W)))
    n_W = np.ndim(index_W)
    taken = B_Cio[..., index_W]                                     # [K]+C+(n,)+W
    return xnp.moveaxis(taken, tuple(range(taken.ndim - n_W, taken.ndim)), tuple(range(n_W)))


def w_one_hot_step(
        index: Annotated[RaggedOrUniform, Spec(space='index^d', tags='int', len='d', elm_shape='W')],

        D:            Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(n[i], N[i])')],  # the Tucker cores, read for the mode
                                                                                              #   sizes N[i] and the dtype
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],                                                        # ()
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Annotated[RaggedOrUniform, Spec(len='d', elm_shape='W+(N[i],)')]:  # w = e_index, in D's dtype
    '''The entries kind's input vectors, by their definition: the one-hot vectors ``e_index[i]``
    (:py:func:`~t3toolbox.backend.sampling.jets.index_to_one_hot`, so its index semantics: a numpy index outside ``[-N_i, N_i)``
    raises an ``IndexError``, as the gather does), in the dtype of ``D`` (the result dtype, ``D`` being cast). The
    index as the engine holds it: the tuple of ``d`` members on the ragged layout
    (:py:func:`~t3toolbox.backend.sampling.jets.index_to_one_hot`), one array on the uniform one, where the vectors are one
    comparison of the index against ``arange(N)`` (the engine has checked it against the real ``N_i`` and wrapped a
    negative one), zero beyond each mode's size. Made only when ``'w'`` is wanted: nothing else reads it.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((index, D)))
    if is_ndarray(D):                                   # the uniform layout: one comparison against arange(N), the
        N = np.shape(D)[-1]                             #   index real (the engine wrapped a negative one by its N_i)
        return xnp.asarray(xnp.asarray(index)[..., None] == xnp.arange(N), dtype=D.dtype)
    vectors = jets.index_to_one_hot(index, [np.shape(B)[-1] for B in D])
    return tuple(xnp.asarray(e, dtype=D[0].dtype) for e in vectors)


def V_scatter_step(
        eta_WKCi:     Annotated[NDArray, Spec(shape='W+K+C+(n,)')],      # a trunk's tilde at site i
        index_W:      Annotated[NDArray, Spec(tags='int', shape='~W')],  # the grid points' coordinate at this site: an axis 1
                                                                         #   where the trunk's is wider (it broadcasts)
        B_Cio:        Annotated[NDArray, Spec(shape='C+(nD, N)')],       # D[i]: read for its mode size N only
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],                                   # ()
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        keep_W:       bool = False,                                      # True: one block per sample (sum_over_samples=False)
) -> Annotated[NDArray, Spec(shape='[W if keep_W]+K+C+(n, N)')]:  # the block, summed over the samples unless keep_W
    '''The entries kind's ``V_tilde`` (and ``V_tilde_dot``): ``V_term(eta_tilde[i], e_index[i])``, the trunk's tilde
    added into the column ``index[i]`` of each sample. A scatter-add, ``W x n`` in memory (not the one-hot product's
    ``W x N``); duplicate indices add up (``.at[].add`` on jax, ``np.add.at`` on numpy; a plain ``+=`` would keep
    one of them). With ``keep_W`` each sample has its own block, so nothing collides and it is a scatter.'''
    use_jax = tree_contains_jax((eta_WKCi, index_W, B_Cio))
    xnp, _, _ = get_backend(False, use_jax)
    n_W, N = np.ndim(index_W), np.shape(B_Cio)[-1]
    index_W = xnp.broadcast_to(xnp.asarray(index_W), np.shape(eta_WKCi)[:n_W])     # a sample axis of 1 broadcasts
    rest = tuple(np.shape(eta_WKCi)[n_W:])                         # [K]+C+(n,)
    if keep_W:
        W = tuple(np.shape(eta_WKCi)[:n_W])
        grids = tuple(xnp.arange(size).reshape((size,) + (1,) * (n_W - 1 - k)) for k, size in enumerate(W))
        where = grids + (xnp.asarray(index_W),)
        out_WN = xnp.zeros(W + (N,) + rest, dtype=eta_WKCi.dtype)
        out_WN = out_WN.at[where].set(eta_WKCi) if use_jax else _numpy_set(out_WN, where, eta_WKCi)
        return xnp.moveaxis(out_WN, n_W, -1)                       # W+[K]+C+(n, N)
    out_N = xnp.zeros((N,) + rest, dtype=eta_WKCi.dtype)
    if use_jax:
        out_N = out_N.at[index_W].add(eta_WKCi)
    else:
        np.add.at(out_N, np.asarray(index_W), eta_WKCi)
    return xnp.moveaxis(out_N, 0, -1)                              # [K]+C+(n, N)


def _numpy_set(out: NDArray, where: Tuple[NDArray, ...], values: NDArray) -> NDArray:
    out[where] = values
    return out


###############################################
########    The whole steps    ################
###############################################

# A whole step takes the kind as a static too, a string: the probe kind's type of z is one array per mode with a mode
# edge, the apply kind's one array with neither. A data-space object (y, the full weight, r, Jp) is of the type of z:
# each array of z's rank, each axis z's size or, on a stack axis, 1 (the engine checks y and the weights on entry);
# the block weight is one number per block, on the leading axes (the mode and the jet axes). _modes gives the arrays
# of a value of the type of z (one per mode of a tuple, or the one packed array whole, its mode axis leading), each
# with its block row (the whole table for a packed array), its full weight's array, the number of mode-edge axes
# after its stacks and the number of mode axes before its jets; _with_K places the stack of directions K in the full
# weight, which never carries it (the block weight needs no placement: K comes after W, behind its axes). Every
# product of a weight is jets._metric's.

def _modes(
        kind: Literal['probe', 'apply', 'entries'],

        value: Union[
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+K+C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+W+K+C+edge')],
        ],  # of the type of z; lead, edge: (d,), (N,) for a packed probe value; (), () for apply and entries
        block_weight: Optional[Annotated[NDArray, Spec(shape='D+F')]],  # one per block; D: probe (d,), else (); None = ones
        full_weight: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~W+~K+~C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+~W+~K+~C+edge')],
        ],  # of the type of z, K placed (_with_K); None = ones
        xnp,
) -> List[Tuple[                                 # one per array of the value:
        NDArray,                                #   the array,
        Optional[NDArray],                      #   its block row,
        Optional[NDArray],                      #   its full weight's array,
        int,                                    #   its edge axes
        int,                                    #   the mode axes leading: 1 for a packed probe object, else 0
]]:
    '''The arrays of a value of the type of ``z`` (one per mode for probe, packed or not), each with its row of the
    block weight (``block_weight[i]`` for probe, the table for apply, the number for entries; ``None`` for ones),
    its full weight's array (``None`` for ones) and the number of mode-edge axes after its stacks. A packed probe
    object is one entry, the whole block table with it, the mode axis summed or kept by the caller: the map over the
    modes is one array operation.'''
    if kind == 'probe' and isinstance(value, (tuple, list)):     # ragged: one per mode
        return [(xnp.asarray(value[i]), None if block_weight is None else block_weight[i],
                 None if full_weight is None else full_weight[i], 1, 0) for i in range(len(value))]
    if kind == 'probe':                                 # packed: one array, its mode axis leading, the whole table
        return [(xnp.asarray(value), block_weight, full_weight, 1, 1)]
    return [(xnp.asarray(value), block_weight, full_weight, 0, 0)]


def _with_K(
        full_weight: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~W+~C+(N[i],)')],
            Annotated[NDArray, Spec(shape='lead+F+~W+~C+edge')],
        ],  # of the type of z, no K; lead, edge: (d,), (N,) for a packed probe value; (), () for apply and entries
        kind:  Literal['probe', 'apply', 'entries'],
        lens:  contractions.GroupLengths,
) -> Union[
    None,
    Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='F+~W+~K+~C+(N[i],)')],
    Annotated[NDArray, Spec(shape='lead+F+~W+~K+~C+edge')],
]:  # its form, with lens.K axes of 1 after F + W
    '''The full weight placed against a variable that carries the stack of directions ``K`` (``Jp`` and the adjoint it
    seeds): ``lens.K`` axes of size 1 inserted at index ``lead + m + len(W)``, ``lead`` 1 for a mode-leading array
    (a probe full weight packed, or given as one array) and 0 for each array of a tuple or a list and for apply and
    entries. A weight is constant over the directions; ``K`` is the engine's to place, never the caller's. The block
    weight is not placed: it sits on the leading axes, before ``W`` and ``K``.'''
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


def _weighted_sum(
        kind: Literal['probe', 'apply', 'entries'],

        value: Union[
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+K+C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+W+K+C+edge')],
        ],  # of the type of z, r or Jp; lead, edge: (d,), (N,) for a packed probe value; (), () for apply and entries
        block_weight: Optional[Annotated[NDArray, Spec(shape='D+F')]],  # D: probe (d,), else (); None = ones
        full_weight: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~W+~K+~C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+~W+~K+~C+edge')],
        ],  # placed against value (with K where value has it); None = ones
        n_sum: int,  # the leading axes summed: the jet axes and W
        xnp,
) -> Annotated[NDArray, Spec(shape='K+C')]:  # sum of value * M value over F, W and the edge
    '''``<value, M value>``, summed over the modes, the slots, the samples and the mode edge, keeping
    the stacks after ``W`` (``[K] + C``). ``M = block_weight**2 * full_weight**2``, formed by ``jets._metric``, the
    library's one place for it.'''
    total = None
    for array, block, full, edge, lead in _modes(kind, value, block_weight, full_weight, xnp):
        weighted = jets._metric(array, block, full, xnp)
        summed = xnp.sum(array * weighted,
                         axis=tuple(range(lead + n_sum)) + tuple(range(array.ndim - edge, array.ndim)))
        total = summed if total is None else total + summed
    return total


def identity_step(
        value:        Any,                        # a whole variable
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Any:  # the same object
    '''A route row over a private node: the public name of a variable whose value another node makes (the frame form
    of ``nu_L_dot`` and ``eta_D_dot``).'''
    return value


def _closed(
        x:            Annotated[NDArray, Spec(shape='F+W+K+C+(r,)')],  # a side at an end bond; K where it carries the direction
        b:            Annotated[NDArray, Spec(shape='stack+(rb,)')],  # the other side: a boundary vector, or one with jets; rb = r up to padding;
                                                                      #   stack = ~W+~C for a vector, F+W+C for a part of a message
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
) -> Annotated[NDArray, Spec(shape='F+W+K+C')]:
    '''The two sides of a bond paired: summed over it, the jet axes multiplied as polynomials.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((x, b)))
    if _moves(b, lens):
        b = _at_width(b, np.shape(x)[-1], xnp)
        return contractions.jet_contract('PWKCa,PWCa->PWKC', x, b,
                                         lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
    return xnp.sum(x * _placed(b, lens, np.shape(x)[-1], xnp), axis=-1)


def close_step(
        out: Annotated[NDArray, Spec(shape='F+W+K+C+(r,)')],  # the outgoing end of a left side, at bond d

        b:            Annotated[NDArray, Spec(shape='stack+(rb,)')],  # what arrives at bond d: a vector, or the plain part of a message; rb = r[d] up to padding;
                                                                      #   stack = ~W+~C for a vector, F+W+C for a part of a message
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Annotated[NDArray, Spec(shape='F+W+K+C')]:  # bond d closed by the vector
    '''The apply kind's ``Jp``: the direction's left side at bond ``d``, ``mu_R_dot`` (or ``mu_dot``), closed by the
    boundary vector of bond ``d`` in the right basis (a product and a sum over the last axis).'''
    return _closed(out, b, lens, order, form, first_pairs)


def close_moving_step(
        out_dot:      Annotated[NDArray, Spec(shape='F+W+K+C+(r,)')],  # the outgoing dot of the left side, at bond d
        b:            Annotated[NDArray, Spec(shape='F+W+C+(rb,)')],   # the plain part of what arrives there
        out:          Annotated[NDArray, Spec(shape='F+W+C+(q,)')],    # the outgoing left side, in the other basis
        b_dot:        Annotated[NDArray, Spec(shape='F+W+K+C+(qb,)')],  # the dot part of what arrives
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Annotated[NDArray, Spec(shape='F+W+K+C')]:
    '''The apply kind's ``Jp`` where cores beyond bond ``d`` move too: the product rule, the direction on the left of the
    bond or on its right.'''
    return (_closed(out_dot, b, lens, order, form, first_pairs)
            + _closed(b_dot, out, lens, order, form, first_pairs))


def mu_close_step(
        mu:  Annotated[RaggedOrUniform, Spec(len='d', elm_shape='F+W+C+(rL[i],)')],             # the frame's left side
        G:   Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(rG[i], nD[i], rG[i+1])')],  # the point's TT cores
        xi:  Annotated[RaggedOrUniform, Spec(len='d', elm_shape='F_leaf[i]+~W+C+(nD[i],)')],    # the leaves; F_leaf[i] =
                                                                                                #   min(F_in[i], F)

        b:            Annotated[NDArray, Spec(shape='stack+(rb,)')],  # what arrives at bond d: a vector, or the plain part of a message; rb = rG[d] up to padding;
                                                                      #   stack = ~W+~C for a vector, F+W+C for a part of a message
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Annotated[NDArray, Spec(shape='F+W+C')]:  # z
    '''The apply kind's ``z``: the last step of the left side through the point's last core ``G[d-1] = Hc[d-1]``,
    ``mu_term(mu[d-1], G[d-1], xi[d-1])``, closed by the boundary vector of bond ``d`` in the right basis. (The step
    through the frame's own ``L[d-1]`` is not the point.)'''
    last = mu_step(mu[-1], G[-1], xi[-1], lens=lens, order=order, form=form, first_pairs=first_pairs)
    return _closed(last, b, lens, order, form, first_pairs)


def Jp_norm_sq_step(
        Jp: Union[
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+K+C+(N[i],)')],
            Annotated[NDArray, Spec(shape='lead+F+W+K+C+edge')],
        ],  # of the type of z; lead, edge: (d,), (N,) for a packed probe value; (), () for apply and entries
        block_weight: Optional[Annotated[NDArray, Spec(shape='D+F')]],  # one per block; D: probe (d,), else (); None = ones
        full_weight: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~W+~C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+~W+~C+edge')],
        ],  # of the type of z, no K (placed here); None = ones
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Annotated[NDArray, Spec(shape='K+C')]:  # <Jp, M Jp>
    '''The weighted sum of squares of the direction's output, ``<Jp, M Jp>`` with ``M = block_weight**2 *
    full_weight**2``, summed over the modes, the slots, the samples and the mode
    edge, keeping ``K + C`` (no half). The full weight is placed against ``K`` (``_with_K``); the block weight is
    not.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((Jp, block_weight, full_weight)))
    return xnp.asarray(_weighted_sum(kind, Jp, block_weight, _with_K(full_weight, kind, lens), lens.P + lens.W, xnp))


def w_tilde_step(
        r: Union[
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+K+C+(N[i],)')],
            Annotated[NDArray, Spec(shape='lead+F+W+K+C+edge')],
        ],  # of the type of z; lead, edge: (d,), (N,) for a packed probe value; (), () for apply and entries
        block_weight: Optional[Annotated[NDArray, Spec(shape='D+F')]],  # one per block; D: probe (d,), else (); None = ones
        full_weight: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~W+~C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+~W+~C+edge')],
        ],  # of the type of z, no K (placed here); None = ones
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Union[
    Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='F+W+K+C+(N[i],)')],
    Annotated[NDArray, Spec(shape='lead+F+W+K+C+edge')],
]:  # the seed: Y in the engine's flipped coordinates, in r's form
    '''The seed of the adjoint: the data metric, ``block_weight**2 * full_weight**2 * r``, then
    the flip of every jet axis. The probe kind's is one array per mode (packed in, packed out on the uniform
    layout); the apply kind's one number per sample and slot, which sits on the vector that closes bond ``d``.
    Seeded by ``Jp`` (``JtJp_seed``), ``r`` carries ``K`` and the full weight is placed against it (``_with_K``). The
    weights are applied before the flip: slot ``k`` of the seed is ``M r`` at slot ``order - k``.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight)))
    seed = [jets._metric(array, block, full, xnp)[(slice(None),) * lead + (slice(None, None, -1),) * lens.P]
            for array, block, full, _, lead in _modes(kind, r, block_weight, _with_K(full_weight, kind, lens), xnp)]
    if kind != 'probe' or not isinstance(r, (tuple, list)):     # one array: apply, entries, a packed probe r
        return seed[0]
    return tuple(seed)


def g_step(
        V_tilde:      Annotated[RaggedOrUniform, Spec(len='d', elm_shape='stack+(nU[i], N[i])')],
        H_tilde:      Annotated[RaggedOrUniform, Spec(len='d', elm_shape='stack+(rL[i], nD[i], rR[i+1])')],
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Tuple[
    Annotated[RaggedOrUniform, Spec(name='V_tilde', len='d', elm_shape='stack+(nU[i], N[i])')],
    Annotated[RaggedOrUniform, Spec(name='H_tilde', len='d', elm_shape='stack+(rL[i], nD[i], rR[i+1])')],
]:  # g = (V_tilde, H_tilde), in their form; stack = [W]+K+C; Kp's blocks have the sizes of D and G
    '''The gradient: the two families of blocks, paired (a tuple of ``d`` blocks each on ragged, a supercore each on
    the uniform layout, as given).'''
    if is_ndarray(V_tilde):
        return V_tilde, H_tilde
    return tuple(V_tilde), tuple(H_tilde)


def r_step(
        z: Union[
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+C+(N[i],)')],
            Annotated[NDArray, Spec(shape='lead+F+W+C+edge')],
        ],  # of the type of z; lead, edge: (d,), (N,) for a packed probe value; (), () for apply and entries
        y: Union[
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+~C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+W+~C+edge')],
        ],  # the data, of the type of z: its C axes 1 or full (checked on entry)
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Union[
    Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='F+W+C+(N[i],)')],
    Annotated[NDArray, Spec(shape='lead+F+W+C+edge')],
]:  # r = z - y, in z's form
    '''The residual, the library's sign: ``r = z - y``, mode by mode for the probe kind (one array on the uniform
    layout). ``y`` has ``z``'s shape but for ``C`` axes of 1, so ``z - y`` places it by position: data shared by a
    stack has size-1 ``C`` axes.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((z, y)))
    if kind != 'probe' or is_ndarray(z):
        return xnp.asarray(z) - xnp.asarray(y)
    return tuple(z_FWCo - xnp.asarray(y_FWCo) for z_FWCo, y_FWCo in zip(z, (y[i] for i in range(len(z)))))


def f_step(
        r: Union[
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+W+C+edge')],
        ],  # of the type of z; lead, edge: (d,), (N,) for a packed probe value; (), () for apply and entries
        block_weight: Optional[Annotated[NDArray, Spec(shape='D+F')]],  # one per block; D: probe (d,), else (); None = ones
        full_weight: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~W+~C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+~W+~C+edge')],
        ],  # of the type of z; None = ones
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Annotated[NDArray, Spec(shape='C')]:  # f = 1/2 <r, M r>
    '''The misfit: ``1/2 <r, M r>`` with ``M = block_weight**2 * full_weight**2``, summed over the
    modes, the slots, the samples and the mode edge. The stack ``C`` is kept.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight)))
    total = _weighted_sum(kind, r, block_weight, full_weight, lens.P + lens.W, xnp)
    half = xnp.asarray(0.5, dtype=xnp.asarray(total).dtype)    # numpy 1.x: a Python float lifts a float32 sum
    return xnp.asarray(half * total)                            # an array, not a numpy scalar


def y_norm_sq_step(
        y: Union[
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+W+C+edge')],
        ],  # Y*, of the type of z (a y shared by the stack is broadcast to C on entry)
        block_weight: Optional[Annotated[NDArray, Spec(shape='D+F')]],  # one per block; D: probe (d,), else (); None = ones
        full_weight: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~W+~C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+~W+~C+edge')],
        ],  # of the type of z; None = ones
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Annotated[NDArray, Spec(shape='C')]:  # <y, M y>
    '''The data's squared norm under the data metric, ``<y, M y>`` with ``M = block_weight**2 * full_weight**2``,
    summed over the modes, the slots, the samples and the mode edge; the stack ``C`` is kept. It is ``2 f`` at the zero
    tensor, where ``r = -y``.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((y, block_weight, full_weight)))
    return xnp.asarray(_weighted_sum(kind, y, block_weight, full_weight, lens.P + lens.W, xnp))


def r_block_norm_sq_step(
        r: Union[
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+W+C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+W+C+edge')],
        ],  # Y*, of the type of z; lead, edge: (d,), (N,) for a packed probe value; (), () for apply and entries
        block_weight: Optional[Annotated[NDArray, Spec(shape='D+F')]],  # one per block; D: probe (d,), else (); None = ones
        full_weight: Union[
            None,
            Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~W+~C+(N[i],)')],
            Annotated[Union[NDArray, numbers.Number], Spec(shape='lead+F+~W+~C+edge')],
        ],  # of the type of z; None = ones
        *,
        lens:         contractions.GroupLengths,
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        kind:         Literal['probe', 'apply', 'entries'],
) -> Annotated[NDArray, Spec(shape='D+F')]:  # <r, M r> per block
    '''``<r, M r>`` per block, with ``M = block_weight**2 * full_weight**2``: per mode and slot for
    the probe kind (the block shape ``(d,) + F``), per slot for the apply kind (``F``), one number for entries.
    Summed over the samples, the stack ``C`` and the mode edge. With no weight it is the sum of squares of ``r``.'''
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight)))
    m = lens.P
    sums = [xnp.sum(r_FWCo * jets._metric(r_FWCo, block, full, xnp), axis=tuple(range(lead + m, r_FWCo.ndim)))
            for r_FWCo, block, full, _, lead in _modes(kind, r, block_weight, full_weight, xnp)]
    return xnp.stack(sums) if (kind == 'probe' and isinstance(r, (tuple, list))) else sums[0]


###############################################
########    The start values    ###############
###############################################

def _at_width(
        b:     Annotated[NDArray, Spec(shape='stack+(r,)')],  # a boundary vector: stack = W + C, each axis its size or 1
        size:  int,                                           # the padded width of the bond it meets
        xnp,
) -> Annotated[NDArray, Spec(shape='stack+(size,)')]:
    '''The boundary vector at the padded width of the bond it meets. The widths differ only on the uniform layout,
    where the point's chains are read in the left basis's width and the vector of bond ``d`` is in the right basis's;
    its real slots lie within both (checked on entry), so the slots cut or added are padding.'''
    width = np.shape(b)[-1]
    if width >= size:
        return b[..., :size]
    return xnp.concatenate([b, xnp.zeros(np.shape(b)[:-1] + (size - width,), dtype=b.dtype)], axis=-1)


def _placed(
        b:     Annotated[NDArray, Spec(shape='~W+~C+(r,)')],  # a boundary vector
        lens:  contractions.GroupLengths,                     # of the variable it meets: its P, W, K and C
        size:  int,                                           # the padded width of that variable's bond
        xnp,
) -> Annotated[NDArray, Spec(shape='~F+~W+~K+~C+(size,)')]:  # b at the width size; its F and K axes are 1
    '''The boundary vector placed against a variable on its bond: no jet axes (a constant jet), size-1 axes for the
    stack of directions.'''
    b = _at_width(b, size, xnp)
    W = np.shape(b)[:lens.W]
    return xnp.reshape(b, (1,) * lens.P + W + (1,) * lens.K + np.shape(b)[lens.W:])


def _moves(b: NDArray, lens: contractions.GroupLengths) -> bool:
    '''Whether what arrives at an end is given with jet axes, ``F+W+[K]+C+(r,)``, and is not one vector, constant in the
    jets, ``~W+~C+(r,)``. With no jets and no ``K`` the two are one shape, and the same arithmetic.'''
    return np.ndim(b) > lens.W + lens.C + 1


def start_vector(
        b:  Annotated[NDArray, Spec(shape='stack+(r,)')],  # what arrives at the sweep's end: a boundary vector, or a part of a message;
                                                           #   stack = ~W+~C for a vector, F+W+K+C for a part of a message
        box:     Annotated[Tuple[int, ...], Spec(value='F')],      # the full jet sizes
        stacks:  Annotated[Tuple[int, ...], Spec(value='W+K+C')],  # K for a row that carries it
        size:    int,                                              # the end bond, in the basis of the sweep's own store
        lens:    contractions.GroupLengths,                        # of the sweep
        dtype:   Any,
        xnp,
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(size,)')]:  # a vector in slot (0, ..., 0), zero in every other slot
    '''The start of a sweep: what arrives at its end, on the full box (a scan carry has one shape at every site). A
    boundary vector is a constant polynomial.'''
    if _moves(b, lens):
        return xnp.broadcast_to(_at_width(b, size, xnp), box + stacks + (size,))
    corner = np.zeros(box)                                         # host: 1 in slot (0, ..., 0)
    corner[(0,) * len(box)] = 1.0
    slots_F = xnp.asarray(corner, dtype=dtype).reshape(box + (1,) * (len(stacks) + 1))
    b_SCr = _placed(b, dc.replace(lens, P=0), size, xnp)
    return slots_F * xnp.broadcast_to(b_SCr, stacks + (size,))


def start_zeros(
        box:    Annotated[Tuple[int, ...], Spec(value='F')],
        W:      Annotated[Tuple[int, ...], Spec(value='W')],
        KC:     Annotated[Tuple[int, ...], Spec(value='K+C')],  # K + C for a row that carries K, else C
        size:   int,
        dtype:  Any,
        xnp,
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(size,)')]:  # all zero
    '''The start of a sweep whose variable is zero at its end: a tilde sweep of the probe kind, a dot sweep (the
    direction is at one of the sites the carry has passed).'''
    return xnp.zeros(box + W + KC + (size,), dtype=dtype)


def start_seeded(
        node:         Annotated[NDArray, Spec(shape='F+W+K_seed+C')],  # a whole variable of the graph: the apply kind's seed;
                                                                       #   K_seed = K, or () where only b carries K
        b:            Annotated[NDArray, Spec(shape='stack+(r,)')],  # what arrives at the sweep's end: a boundary vector, or a part of a message;
                                                                     #   stack = ~W+~C for a vector, F+W+K+C for a part of a message
        stacks:       Annotated[Tuple[int, ...], Spec(value='W+K+C')],  # K for a row that carries it
        lens:         contractions.GroupLengths,                        # of the sweep
        size:         int,                                              # the end bond, in the basis of the sweep's own store
        order:        Tuple[int, ...],
        form:         Literal['loop', 'scan'],
        first_pairs:  Tuple[Tuple[str, Tuple[int, int]], ...],
        xnp,
) -> Annotated[NDArray, Spec(shape='F+W+K+C+(size,)')]:
    '''The start of a sweep that is a node times the boundary vector of its end. The apply kind's seed sits on the
    vector that closes bond ``d``, so its right sides start from the product.'''
    if not _moves(b, lens):
        return node[..., None] * _placed(b, lens, size, xnp)
    b = _at_width(b, size, xnp)
    if np.ndim(node) < lens.P + len(stacks):                       # a seed with no K, and the part of b that has it
        return contractions.jet_contract('PWC,PWKCa->PWKCa', node, b,
                                         lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
    return contractions.jet_contract('PWKC,PWCa->PWKCa', node, b,
                                     lens=lens, order=order, over_orders=form, first_pairs=first_pairs)
