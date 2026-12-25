"""One-core least squares from the sampling engine as it stands. Reconnaissance, not library code.

With every core but one fixed, z is linear in that core. So the core's normal operator needs no direction and no dot
variable: it is one or two calls of the engine on a chain of ONE site, whose two ends receive what the rest of the chain
contributes (the messages). Everything here is numpy, no stacks C; order is () or (n,).

    TT core G[i]      the site (I, P), inputs xi[i],  messages mu[i], nu[i]             I is n x n
    Tucker core B[i]  the site (P, I), inputs w[i],   message  eta[i] on the left       I is (n, n, 1)

apply, entries: the measurement is one number, so mu, xi, nu are all there is.
probe: every other mode is an output too. Its part of the normal operator is a small symmetric matrix per sample on each
bond, the GRAM MESSAGE: S_R[i] = A' M A, where A maps what enters bond i from the left to the outputs of modes i .. d-1.
"""
import numpy as np
import t3toolbox.backend.sampling.sampling_variables as sv
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, HeldVariables

flip = lambda x, order: x[::-1] if order else x


def site(kind, B, G, w, want, left, right, order=(), **kw):
    """The engine on a chain of one site. left, right: arrays F+W+(r,), what arrives at each end; or messages."""
    message = lambda m: m if isinstance(m, BoundaryMessage) else BoundaryMessage(m)
    return sv.sampling_variables(kind, ((B,), (G,)), (w,), want, order=order, incoming_left=message(left),
                                 incoming_right=message(right), **kw)


# ---------------------------------------------------------------- apply and entries: one call is one product by J' M J
def tt_operator(P, mu, xi, nu, order=(), block_weight=None):
    """(<P, J'MJ P>, J'MJ P) for a TT core. For entries too: the leaf xi is then a column of B, and the site is an apply."""
    n = P.shape[1]
    zero = np.zeros(mu.shape[:-1])
    f, H = site('apply', np.eye(n), P, xi, ('f', 'H_tilde'), mu, nu, order, y=zero, block_weight=block_weight)
    return 2 * f, H[0]


def tucker_operator(P, eta, w, order=(), block_weight=None, kind='apply'):
    """The same for a Tucker core: the trunk eta comes in as the left message, over the TT core I."""
    n = P.shape[0]
    zero, one = np.zeros(eta.shape[:-1]), np.zeros(eta.shape[:-1] + (1,))
    one[(0,) * len(order)] = 1.
    f, V = site(kind, P, np.eye(n)[:, :, None], w, ('f', 'V_tilde'), eta, one, order, y=zero, block_weight=block_weight)
    return 2 * f, V[0]


# ---------------------------------------------------------------- probe: the Gram messages
def _jets(x, order):                                    # the jet axis, present or not, as a leading axis
    return x if order else x[None]


def gram_step(S, G_apb, D, xi, inner, omega, order=()):
    """The Gram message one site further: S on the far bond (F, F, W, b, b) -> on the near bond (F, F, W, a, a).

    G_apb: the TT core as (near bond, Tucker edge, far bond). inner: nu for a sweep from the right, mu for one from the
    left (what the site's own output reads). omega: the data metric of this mode, one number per order."""
    F = S.shape[0]
    T = np.einsum('apb,kwp->kwab', G_apb, _jets(xi, order))             # what passes on to the far bond
    E = np.einsum('apb,kwb->kwap', G_apb, _jets(inner, order))          # what goes to this mode's own output
    C = D @ D.T                                                         # I in an orthonormal frame
    out = np.zeros((F, F) + T.shape[1:3] + T.shape[2:3])
    for j in range(F):
        for l in range(F):
            for k in range(max(j, l), F):
                out[j, l] += omega[k] * np.einsum('wap,wbp->wab', np.einsum('wap,pq->waq', E[k - j], C), E[k - l])
            for a in range(min(len(T), F - j)):
                for b in range(min(len(T), F - l)):
                    out[j, l] += np.einsum('wac,wbc->wab', np.einsum('wab,wbc->wac', T[a], S[j + a, l + b]), T[b])
    return out


def gram_sweeps(D, L, R, xi, mu, nu, omega, order=()):
    """S_L[i] on bond i (outputs of modes 0 .. i-1) and S_R[i] on bond i+1 (outputs of modes i+1 .. d-1)."""
    d, F, W = len(D), (order[0] + 1 if order else 1), mu[0].shape[-2]
    S_L = [np.zeros((F, F, W) + (L[0].shape[0],) * 2)]
    for i in range(d - 1):
        S_L.append(gram_step(S_L[-1], L[i].transpose(2, 1, 0), D[i], xi[i], mu[i], omega[i], order))
    S_R = [np.zeros((F, F, W) + (R[-1].shape[-1],) * 2)]
    for i in range(d - 1, 0, -1):
        S_R.insert(0, gram_step(S_R[0], R[i], D[i], xi[i], nu[i], omega[i], order))
    return S_L, S_R


def gram_apply(S, m, order=()):                         # S m, a dual jet, stored flipped as the engine's tilde variables are
    out = np.einsum('jlwab,lwb->jwa', S, _jets(m, order))
    return out[::-1] if order else out[0]


def tt_operator_probe(P, D, mu, xi, nu, S_L, S_R, omega, order=()):
    """J'MJ P for a TT core of the probe kind: two calls. The first says what P sends to the two neighbours and to its own
    mode; the Grams turn what the neighbours were sent into what they send back; the second collects it.
    Limitation: the metric within a mode is one number per order (a block weight), and D is orthonormal."""
    I = np.eye(P.shape[1])
    eta, right, left = site('probe', I, P, xi, ('eta', 'outgoing_right', 'outgoing_left'), mu, nu, order)
    seed = flip(np.asarray(omega).reshape((-1,) + (1,) * (eta[0].ndim - 1)) * eta[0] if order else omega[0] * eta[0], order)
    (H,) = site('probe', I, P, xi, ('H_tilde',),
                BoundaryMessage(mu, tilde=gram_apply(S_L, left.plain, order)),
                BoundaryMessage(nu, tilde=gram_apply(S_R, right.plain, order)), order, held=HeldVariables(w_tilde=(seed,)))
    return H[0]


def gram_at_tucker_edge(S_L, S_R, G, mu, nu, order=()):
    """The Gram message on Tucker edge i (F, F, W, n, n): what the leaf of site i sends to the outputs of all other modes."""
    A = np.einsum('kwa,apb->kwpb', _jets(mu, order), G)                 # leaf -> bond i+1
    B = np.einsum('apb,kwb->kwpa', G, _jets(nu, order))                 # leaf -> bond i
    F, out = len(S_L), 0.
    out = np.zeros((F, F) + A.shape[1:3] + A.shape[2:3])
    for S, T in ((S_R, A), (S_L, B)):
        for j in range(F):
            for l in range(F):
                for a in range(F - j):
                    for b in range(F - l):
                        out[j, l] += np.einsum('wac,wbc->wab', np.einsum('wab,wbc->wac', T[a], S[j + a, l + b]), T[b])
    return out


def tucker_operator_probe(P, eta, w, S_T, omega, order=()):
    """J'MJ P for a Tucker core of the probe kind: two calls, over the TT core I = (n, n, 1)."""
    n = P.shape[0]; I = np.eye(n)[:, :, None]
    one = np.zeros(eta.shape[:-1] + (1,)); one[(0,) * len(order)] = 1.
    z, x = site('probe', P, I, w, ('z', 'xi'), eta, one, order)
    z, x = z[0], x[0]
    if order and len(x) <= order[0]:                                    # the leaf keeps the input's own jet sizes
        x = np.concatenate([x, np.zeros((order[0] + 1 - len(x),) + x.shape[1:])])
    seed = flip(np.asarray(omega).reshape((-1,) + (1,) * (z.ndim - 1)) * z if order else omega[0] * z, order)
    (V,) = site('probe', P, I, w, ('V_tilde',), BoundaryMessage(eta, tilde=gram_apply(S_T, x, order)), one, order,
                held=HeldVariables(w_tilde=(seed,)))
    return V[0]
