"""Reviewer 5's dense pins of THE ENGINE's weighted variables (K1 part 2), written before part 2's build.

    PYTHONPATH=<tree> python -B engine_dense_pins.py --api old     # before part 2: one weight (validates the model)
    PYTHONPATH=<tree> python -B engine_dense_pins.py --api new     # part 2 on: block_weight= and full_weight=
    options: --kind probe|apply|entries, --layout ragged|uniform, --config N, -v (list every check)

The expectations are a dense model with no t3toolbox code (numpy, explicit loops over every index), extending
reviewer 4's `ref_dense_pins.py` to what the engine has and the reference has not:

- a stack of base points C (each element its own random frame), y with C axes of 1 (shared by the stack) or full;
- a stack of directions K (each element its own direction), so Jp, Jp_norm_sq, JtJp carry K + C;
- the corewise point (B, G) beside the manifold frame (D, U, L, R): its z, its raw Jp along (D_dot, L_dot), its
  blocks in the point's own basis;
- Kp (the curvature term): <Kp_k, e> = sum M r * d2z[p_k, e], the mixed second derivative of the multilinear
  network along the raw direction p_k and the unit raw direction e, by summing over the pairs of distinct cores;
- sum_over_samples=False: every block per sample, W first;
- the uniform layout: the same ragged cores packed with one more slot on every axis, FINITE junk (1e3 * randn) in
  every padded slot of every core and direction, in the mode padding of the sample, of y and of the full weight;
  every output compared on its real block and its padding required to be exactly zero.

M = b**2 f**2 entry by entry: b the block row of the mode at the slot (left-aligned: the leading axes of z), f the
full weight read at the entry (index 0 on a size-1 axis); K never in either. The checks: w_tilde (turned), f,
r_block_sumsq, Jp_norm_sq, g, JtJp, Kp, and the residual r (y's padding must not reach it).

The weights: `--api old` passes the one weight of the tree before part 2 (block alone: `blocks_to_weight` of it;
full alone: the full weight itself; both: the product written out by loops to z's shape). `--api new` passes
block_weight= and full_weight=. The numbers expected are the same dense ones; only the call changes.

Sizes coincide so that a misplaced axis cannot fail by shape: d = 3 = n + 1 at order (2,); F = W = (3,) or, at (2, 1),
F = W = (3, 2); every N_i = 3 (equal); K = C = (2,) where present. Block tables random (asymmetric on every axis).
"""
import argparse
import itertools
import sys

import numpy as np

import t3toolbox.backend.sampling_variables as sv

TOL = 1e-10
JUNK = 1e3
FAILS = []
COUNT = [0]
VERBOSE = [False]


def report(label, ok, detail=''):
    COUNT[0] += 1
    if not ok:
        FAILS.append(label)
        print('FAIL', label, detail)
    elif VERBOSE[0]:
        print('ok  ', label)


def rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return np.inf
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1.0))


def at(a, idx):
    """a at idx, index 0 on every size-1 axis of a (a 1 on a stack axis), by hand."""
    a = np.asarray(a)
    return a[tuple(0 if s == 1 else j for s, j in zip(a.shape, idx))]


# ====================================================================================================================
# the dense model
# ====================================================================================================================

def dense(tt, tucker):
    """Every TT core over its Tucker core, the end bonds closed with ones."""
    X = np.ones(tt[0].shape[0])
    for G, B in zip(tt, tucker):
        core = np.einsum('anb,nx->axb', G, B)
        X = np.tensordot(X, core, axes=([-1], [0]))
    return np.tensordot(X, np.ones(tt[-1].shape[2]), axes=([-1], [0]))


def contract(T, vecs, open_mode):
    X = T
    for j in reversed(range(T.ndim)):
        if j != open_mode:
            X = np.tensordot(X, vecs[j], axes=([j], [0]))
    return X


def sample(kind, T, ww, order, index):
    """z of one dense tensor: probe a list over the modes of F+W+(Ni,); apply F+W; entries W."""
    d = T.ndim
    if kind == 'entries':
        W = index.shape[1:]
        z = np.zeros(W)
        for w in np.ndindex(*W):
            z[w] = T[tuple(index[(j,) + w] for j in range(d))]
        return z
    m = len(order)
    F = tuple(n + 1 for n in order)
    W = ww[0].shape[m:-1]
    slots = [[k for k in np.ndindex(*w.shape[:m]) if all(a < b for a, b in zip(k, F))] for w in ww]
    opens = range(d) if kind == 'probe' else [None]
    out = []
    for i in opens:
        z = np.zeros(F + W + ((T.shape[i],) if i is not None else ()))
        others = [j for j in range(d) if j != i]
        for w in np.ndindex(*W):
            for combo in itertools.product(*(slots[j] for j in others)):
                k = tuple(sum(c[a] for c in combo) for a in range(m))
                if any(a > n for a, n in zip(k, order)):
                    continue
                vecs = [None] * d
                for j, kj in zip(others, combo):
                    vecs[j] = ww[j][kj + w]
                z[k + w] += contract(T, vecs, i)
        out.append(z)
    return out if kind == 'probe' else out[0]


def manifold_tangent(D, U, L, R, V, H):
    """The dense tangent of (V, H) at the frame: H[j] between L (before) and R (after) over D; U[j] over V[j]."""
    T = 0.0
    for j in range(len(D)):
        T = T + dense(L[:j] + [H[j]] + R[j + 1:], D)
        T = T + dense(L[:j] + [U[j]] + R[j + 1:], D[:j] + [V[j]] + D[j + 1:])
    return T


def raw_tangent(D, L, Dd, Ld):
    """The dense tangent of the raw direction (D_dot, L_dot) at the base point (D, L): one core at a time."""
    T = 0.0
    for j in range(len(D)):
        T = T + dense(L[:j] + [Ld[j]] + L[j + 1:], D) + dense(L, D[:j] + [Dd[j]] + D[j + 1:])
    return T


def raw_slots(D, L, Dd, Ld):
    """The 2d slots of the base point (D, L), each (name, j, core, the direction's core there)."""
    return [('D', j, D[j], Dd[j]) for j in range(len(D))] + [('L', j, L[j], Ld[j]) for j in range(len(D))]


def with_cores(D, L, repl):
    """(D, L) with the cores of repl, {(name, j): core}, put in."""
    DD = [repl.get(('D', j), D[j]) for j in range(len(D))]
    LL = [repl.get(('L', j), L[j]) for j in range(len(L))]
    return dense(LL, DD)


def unit_cores(shape):
    for idx in np.ndindex(*shape):
        E = np.zeros(shape)
        E[idx] = 1.0
        yield idx, E


def manifold_units(D, U, L, R):
    """[(family, i, idx, dense tangent)]: V units (U[i] over E at D's place i), H units (E between L and R)."""
    out = []
    for i in range(len(D)):
        for idx, E in unit_cores((U[i].shape[1], D[i].shape[1])):
            out.append((0, i, idx, dense(L[:i] + [U[i]] + R[i + 1:], D[:i] + [E] + D[i + 1:])))
    for i in range(len(D)):
        for idx, E in unit_cores((L[i].shape[0], D[i].shape[0], R[i].shape[2])):
            out.append((1, i, idx, dense(L[:i] + [E] + R[i + 1:], D)))
    return out


def raw_units(D, L):
    """[(family, i, idx, dense tangent)] in the raw coordinates of (D, L): family 0 the D cores, 1 the L cores."""
    out = []
    for i in range(len(D)):
        for idx, E in unit_cores(D[i].shape):
            out.append((0, i, idx, with_cores(D, L, {('D', i): E})))
    for i in range(len(D)):
        for idx, E in unit_cores(L[i].shape):
            out.append((1, i, idx, with_cores(D, L, {('L', i): E})))
    return out


def second_units(D, L, Dd, Ld):
    """[(family, i, idx, d2z[p, e] as a dense tensor)]: the multilinear network's mixed second derivative along the
    raw direction p = (Dd, Ld) and the unit e, the sum over the slots a != b of p in slot a and e in slot b."""
    slots = raw_slots(D, L, Dd, Ld)
    out = []
    for fam, name in ((0, 'D'), (1, 'L')):
        for i in range(len(D)):
            shape = (D if name == 'D' else L)[i].shape
            for idx, E in unit_cores(shape):
                T = 0.0
                for (pname, pj, _, pcore) in slots:
                    if (pname, pj) == (name, i):
                        continue
                    T = T + with_cores(D, L, {(pname, pj): pcore, (name, i): E})
                out.append((fam, i, idx, T))
    return out


def modes(kind, v):
    return list(v) if kind == 'probe' else [v]


def put_C(kind, per_c, C, extra_before_C=()):
    """Assemble an object of the type of z from per-element ones: c's axes go after F + W (+ extra), before the edge."""
    elements = list(np.ndindex(*C)) or [()]
    first = modes(kind, per_c[elements[0]])
    out = []
    for i, a in enumerate(first):
        edge = 1 if kind == 'probe' else 0
        lead = a.shape[:a.ndim - edge]
        shape = lead + C + a.shape[a.ndim - edge:]
        arr = np.zeros(shape)
        for c in elements:
            arr[(slice(None),) * len(lead) + c] = modes(kind, per_c[c])[i]
        out.append(arr)
    return out if kind == 'probe' else out[0]


class Model:
    """One configuration: its ragged frames per element of C, directions per (k, c), sample, and dense expectations."""

    def __init__(self, kind, call, order, W, C, K, F_in, seed, N=(3, 3, 3)):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.kind, self.call, self.order, self.W, self.C, self.K = kind, call, order, W, C, K
        self.m, self.F = len(order), tuple(n + 1 for n in order)
        self.d, self.N = 3, N
        d = self.d
        self.nD, self.nU, self.rL, self.rR = (2, 3, 2), (3, 2, 2), (2, 2, 3, 1), (1, 3, 2, 2)    # tails at both ends
        if call == 'corewise':
            self.nU, self.rR = self.nD, self.rL
        nD, nU, rL, rR = self.nD, self.nU, self.rL, self.rR
        self.elements = list(np.ndindex(*C)) or [()]
        self.dirs = list(np.ndindex(*K)) or [()]
        g = lambda s: rng.standard_normal(s)
        self.cores = {}
        for c in self.elements:
            self.cores[c] = dict(D=[g((nD[i], N[i])) for i in range(d)],
                                 U=[g((rL[i], nU[i], rR[i + 1])) for i in range(d)],
                                 L=[g((rL[i], nD[i], rL[i + 1])) for i in range(d)],
                                 R=[g((rR[i], nD[i], rR[i + 1])) for i in range(d)])
            if call == 'corewise':
                self.cores[c]['U'], self.cores[c]['R'] = None, None
            for k in self.dirs:
                self.cores[k, c] = dict(V=[g((nU[i], N[i])) for i in range(d)],
                                        H=[g((rL[i], nD[i], rR[i + 1])) for i in range(d)],
                                        Dd=[g((nD[i], N[i])) for i in range(d)],
                                        Ld=[g((rL[i], nD[i], rL[i + 1])) for i in range(d)])
        if kind == 'entries':
            self.index = np.stack([rng.integers(0, n, size=W) for n in N])
            self.ww = None
        else:
            self.index = None
            self.ww = [g(tuple(F_in[i]) + W + (N[i],)) for i in range(d)]
        self._dense()

    def _dense(self):
        kind, order, ww, index = self.kind, self.order, self.ww, self.index
        z_c, Jp_kc, units_c, second_kc = {}, {}, {}, {}
        for c in self.elements:
            cc = self.cores[c]
            D, U, L, R = cc['D'], cc['U'], cc['L'], cc['R']
            z_c[c] = sample(kind, dense(L, D), ww, order, index)
            us = manifold_units(D, U, L, R) if self.call == 'manifold' else raw_units(D, L)
            units_c[c] = [(fam, i, idx, sample(kind, T, ww, order, index)) for fam, i, idx, T in us]
            for k in self.dirs:
                dk = self.cores[k, c]
                T = (manifold_tangent(D, U, L, R, dk['V'], dk['H']) if self.call == 'manifold'
                     else raw_tangent(D, L, dk['Dd'], dk['Ld']))
                Jp_kc[k, c] = sample(kind, T, ww, order, index)
                second_kc[k, c] = [(fam, i, idx, sample(kind, T2, ww, order, index))
                                   for fam, i, idx, T2 in second_units(D, L, dk['Dd'], dk['Ld'])]
        self.z_c, self.Jp_kc, self.units_c, self.second_kc = z_c, Jp_kc, units_c, second_kc
        self.z = put_C(kind, z_c, self.C)
        self.zshapes = [a.shape for a in modes(kind, self.z)]

    # ---- the data and the weights
    def data(self, y_C_one):
        shapes = [tuple(1 if (y_C_one and self.m + len(self.W) <= a < self.m + len(self.W) + len(self.C)) else n
                        for a, n in enumerate(sh)) for sh in self.zshapes]
        y = [self.rng.standard_normal(sh) for sh in shapes]
        return y if self.kind == 'probe' else y[0]

    def weight_cases(self, y):
        kind, m, W, C, d = self.kind, self.m, self.W, self.C, self.d
        F = self.F
        b = 0.5 + self.rng.random((d,) + F if kind == 'probe' else F)
        stack_lo, stack_hi = m, m + len(W) + len(C)

        def full(one_axes):
            out = [0.5 + self.rng.random(tuple(1 if a in one_axes else n for a, n in enumerate(sh)))
                   for sh in self.zshapes]
            return out if kind == 'probe' else out[0]
        W_axes = set(range(m, m + len(W)))
        C_axes = set(range(m + len(W), stack_hi))
        cases = {'none': (None, None), 'block': (b, None), 'full': (None, full(set())),
                 'full W of 1': (None, full(W_axes)), 'both': (b, full(set())),
                 'both, W and C of 1': (b, full(W_axes | C_axes))}
        if len(W) > 1:
            cases['full, one W axis of 1'] = (None, full({m}))
        if C:
            cases['full C of 1'] = (None, full(C_axes))
        if kind == 'entries':
            cases['block, a Python float'] = (float(0.5 + self.rng.random()), None)
        return cases

    def metric(self, b, f):
        """M entry by entry, of the type of z (a list over the modes)."""
        out = []
        for i, sh in enumerate(self.zshapes):
            Mi = np.zeros(sh)
            for idx in np.ndindex(*sh):
                bb = 1.0 if b is None else float(np.asarray(b)[((i,) if self.kind == 'probe' else ()) + idx[:self.m]])
                ff = 1.0 if f is None else float(at(modes(self.kind, f)[i], idx))
                Mi[idx] = bb * bb * ff * ff
            out.append(Mi)
        return out

    def old_weight(self, b, f, y):
        """The one weight of the tree before part 2: blocks_to_weight of a block alone; a full alone as it is; both
        written out by loops to z's shape."""
        if b is None and f is None:
            return None
        if f is None:
            import t3toolbox.backend.jets as jets
            return jets.blocks_to_weight(self.kind, self.order, b, y)
        if b is None:
            return f
        out = []
        for i, sh in enumerate(self.zshapes):
            w = np.zeros(sh)
            for idx in np.ndindex(*sh):
                bb = float(np.asarray(b)[((i,) if self.kind == 'probe' else ()) + idx[:self.m]])
                w[idx] = bb * float(at(modes(self.kind, f)[i], idx))
            out.append(w)
        return out if self.kind == 'probe' else out[0]

    def expected(self, y, b, f, keep_W):
        """Every pinned variable, by loops."""
        kind, m, W, C, K = self.kind, self.m, self.W, self.C, self.K
        nW, nC = len(W), len(C)
        Ms = self.metric(b, f)
        zs = modes(kind, self.z)
        rs = []
        for zi, yi in zip(zs, modes(kind, y)):
            ri = np.zeros(zi.shape)
            for idx in np.ndindex(*zi.shape):
                ri[idx] = zi[idx] - float(at(yi, idx))
            rs.append(ri)
        ex = {'r': rs if kind == 'probe' else rs[0]}
        seeds = []
        for Mi, ri in zip(Ms, rs):
            si = np.zeros(ri.shape)
            for idx in np.ndindex(*ri.shape):
                turned = tuple(n - k for n, k in zip(self.order, idx[:m])) + idx[m:]
                si[idx] = Mi[turned] * ri[turned]
            seeds.append(si)
        ex['w_tilde'] = seeds if kind == 'probe' else seeds[0]
        cpos = lambda idx: tuple(idx[m + nW:m + nW + nC])
        wpos = lambda idx: tuple(idx[m:m + nW])
        fC = np.zeros(C)
        for Mi, ri in zip(Ms, rs):
            for idx in np.ndindex(*ri.shape):
                fC[cpos(idx)] += 0.5 * Mi[idx] * ri[idx] ** 2
        ex['f'] = fC
        bs = np.zeros(((len(rs),) if kind == 'probe' else ()) + self.F)
        for i, (Mi, ri) in enumerate(zip(Ms, rs)):
            for idx in np.ndindex(*ri.shape):
                bs[((i,) if kind == 'probe' else ()) + idx[:m]] += Mi[idx] * ri[idx] ** 2
        ex['r_block_sumsq'] = bs
        # Jp with K: element (k, c); M and z carry no K
        jn = np.zeros(K + C)
        for k in self.dirs:
            for c in self.elements:
                for i, (Mi, Ji) in enumerate(zip(Ms, modes(kind, self.Jp_kc[k, c]))):
                    for idx in np.ndindex(*Ji.shape):
                        full_idx = idx[:m + nW] + c + idx[m + nW:]
                        jn[k + c] += Mi[full_idx] * Ji[idx] ** 2
        ex['Jp_norm_sq'] = jn
        # the blocks: g (no K), JtJp and Kp (K); keep_W: per sample, W first
        ex['g'] = self._blocks(Ms, lambda c, k, i, idx: rs[i][idx[:m + nW] + c + idx[m + nW:]],
                               self.units_c, with_K=False, keep_W=keep_W)
        ex['JtJp'] = self._blocks(Ms, lambda c, k, i, idx: modes(kind, self.Jp_kc[k, c])[i][idx],
                                  self.units_c, with_K=True, keep_W=keep_W)
        ex['Kp'] = self._blocks(Ms, lambda c, k, i, idx: rs[i][idx[:m + nW] + c + idx[m + nW:]],
                                None, with_K=True, keep_W=keep_W)
        return ex

    def _blocks(self, Ms, value_at, units_c, with_K, keep_W):
        """{(family, i, kc_or_wkc, idx): sum over the entries of M * value * Z_unit}."""
        kind, m, W, nW = self.kind, self.m, self.W, len(self.W)
        out = {}
        for c in self.elements:
            for k in (self.dirs if with_K else [()]):
                units = units_c[c] if units_c is not None else self.second_kc[k, c]
                for fam, i, uidx, Zs in units:
                    Zs = modes(kind, Zs)
                    acc = {} if keep_W else 0.0
                    for mode, (Mi, Zi) in enumerate(zip(Ms, Zs)):
                        for idx in np.ndindex(*Zi.shape):
                            full_idx = idx[:m + nW] + c + idx[m + nW:]
                            v = Mi[full_idx] * value_at(c, k, mode, idx) * Zi[idx]
                            if keep_W:
                                w = idx[m:m + nW]
                                acc[w] = acc.get(w, 0.0) + v
                            else:
                                acc += v
                    if keep_W:
                        for w in np.ndindex(*W):
                            out[fam, i, w + k + c, uidx] = acc.get(w, 0.0)
                    else:
                        out[fam, i, k + c, uidx] = acc
        return out


# ====================================================================================================================
# the engine's call, ragged and uniform
# ====================================================================================================================

def ragged_stack(cores_of, d, lead):
    """Stack per-element cores into lead + core shape (lead = K + C or C), site by site."""
    out = []
    for i in range(d):
        first = cores_of(next(iter(itertools.product(*(range(n) for n in lead)))) if lead else ())[i]
        arr = np.zeros(lead + first.shape)
        for e in (np.ndindex(*lead) if lead else [()]):
            arr[e] = cores_of(e)[i]
        out.append(arr)
    return out


class Call:
    """The engine's arguments for a model, ragged or uniform (junk in every padded slot)."""

    def __init__(self, M, layout, rng):
        self.M, self.layout, self.rng = M, layout, rng
        d, C, K = M.d, M.C, M.K
        nC = len(C)
        st = lambda name: ragged_stack(lambda e: M.cores[e][name], d, C)
        dst = lambda name: ragged_stack(lambda e: M.cores[e[:len(K)], e[len(K):]][name], d, K + C)
        self.rag = dict(D=st('D'), L=st('L'), Dd=dst('Dd'), Ld=dst('Ld'))
        if M.call == 'manifold':
            self.rag.update(U=st('U'), R=st('R'), V=dst('V'), H=dst('H'))
        if layout == 'uniform':
            self.Np = max(M.N) + 1
            pD = (max(M.nD) + 1, self.Np)
            pU = (max(M.rL) + 1, max(M.nU) + 1, max(M.rR) + 1)
            pL = (max(M.rL) + 1, max(M.nD) + 1, max(M.rL) + 1)
            pR = (max(M.rR) + 1, max(M.nD) + 1, max(M.rR) + 1)
            pads = dict(D=pD, U=pU, L=pL, R=pR, V=(pU[1], self.Np), H=(pL[0], pL[1], pR[0]), Dd=pD, Ld=pL)
            self.sup = {name: self.junk_pack(arrs, pads[name]) for name, arrs in self.rag.items()}

            def mask(sizes, pad):
                out = np.zeros((len(sizes),) + C + (pad,), dtype=bool)
                for b, s in enumerate(sizes):
                    out[b, ..., :s] = True
                return out
            self.masks = (mask(M.nD, pD[0]), mask(M.nU, pU[1]), mask(M.rL, pL[0]), mask(M.rR, pR[0]))

    def junk_pack(self, arrs, pad):
        lead = arrs[0].shape[:arrs[0].ndim - len(pad)]
        out = JUNK * self.rng.standard_normal((len(arrs),) + lead + pad)
        for i, a in enumerate(arrs):
            out[(i,) + (slice(None),) * len(lead) + tuple(slice(0, s) for s in a.shape[len(lead):])] = a
        return out

    def frame(self):
        M = self.M
        if self.layout == 'ragged':
            r = self.rag
            return (r['D'], r['U'], r['L'], r['R']) if M.call == 'manifold' else (r['D'], r['L'])
        s = self.sup
        if M.call == 'manifold':
            return (s['D'], s['U'], s['L'], s['R'], M.N, self.masks)
        return (s['D'], s['L'], M.N, (self.masks[0], self.masks[2]))

    def sample(self):
        M = self.M
        if M.kind == 'entries':
            return M.index
        if self.layout == 'ragged':
            return M.ww
        F_in = tuple(max(w.shape[j] for w in M.ww) for j in range(M.m))
        out = np.zeros((M.d,) + F_in + M.W + (self.Np,))
        for i, w in enumerate(M.ww):
            out[(i,) + tuple(slice(0, s) for s in w.shape)] = w             # jet zeros are coefficients: kept zero
            out[(i,) + (slice(None),) * (M.m + len(M.W)) + (slice(M.N[i], None),)] = \
                JUNK * self.rng.standard_normal(out[(i,) + (slice(None),) * (M.m + len(M.W))
                                                    + (slice(M.N[i], None),)].shape)
        return out

    def data_space(self, value, junk=JUNK):
        """y or a full weight, in the layout's form: probe packed with junk in the mode padding on uniform (``junk``
        its scale: 1e200 makes a square overflow, so only a mask applied before the square keeps it out)."""
        M = self.M
        if value is None or self.layout == 'ragged' or M.kind != 'probe':
            return value
        if not isinstance(value, (tuple, list)):        # a mode-leading array (blocks_to_weight): as it is
            return value
        lead = value[0].shape[:-1]
        out = np.zeros((M.d,) + lead + (self.Np,))
        for i, a in enumerate(value):
            out[i, ..., :a.shape[-1]] = a
            out[i, ..., a.shape[-1]:] = junk * self.rng.standard_normal(out[i, ..., a.shape[-1]:].shape)
        return out

    def directions(self):
        src = self.rag if self.layout == 'ragged' else self.sup
        out = dict(core_directions=(src['Dd'], src['Ld']))
        if self.M.call == 'manifold':
            out['variations'] = (src['V'], src['H'])
        return out


# ====================================================================================================================
# comparing
# ====================================================================================================================

def real_and_zero(label, got, want_shape_real, layout):
    """On uniform: (the real block, the padding's max abs); on ragged: (got, 0)."""
    got = np.asarray(got)
    if layout == 'ragged':
        return got, 0.0
    real = tuple(slice(0, s) for s in want_shape_real)
    rest = got.copy()
    rest[real] = 0.0
    return got[real], float(np.abs(rest).max(initial=0.0))


def compare_typez(label, got, want, M, layout, with_K=False):
    """An object of the type of z (w_tilde, r): probe per mode (uniform packed (d,)+...), else one array."""
    if M.kind == 'probe':
        for i, wi in enumerate(want):
            gi = got[i]
            if with_K:
                pass
            g_real, pad = real_and_zero(label, gi, wi.shape, layout)
            report('%s mode %d' % (label, i), rel(g_real, wi) <= TOL and pad == 0.0,
                   'rel %.2e, padding max %.3g' % (rel(g_real, wi), pad))
    else:
        report(label, rel(got, want) <= TOL, 'rel %.2e' % rel(got, want))


def compare_blocks(label, got_pair, want, M, layout, keep_W, with_K):
    """g, JtJp, Kp: the pair of families of d blocks, [W] + [K] + C + core; uniform (d,) + that, padded."""
    worst, pad_worst = 0.0, 0.0
    scale = max([1.0] + [abs(v) for v in want.values()])
    for (fam, i, lead, uidx), v in want.items():
        block = got_pair[fam][i]
        g = float(np.asarray(block)[lead + uidx])
        worst = max(worst, abs(g - v) / scale)
    if layout == 'uniform':
        for fam in (0, 1):
            sup = np.asarray(got_pair[fam])
            for i in range(M.d):
                real_core = {k[3] for k in want if k[0] == fam and k[1] == i}
                core_shape = tuple(max(u[a] for u in real_core) + 1 for a in range(len(next(iter(real_core)))))
                block = sup[i]
                n_lead = block.ndim - len(core_shape)
                real = (slice(None),) * n_lead + tuple(slice(0, s) for s in core_shape)
                rest = block.copy()
                rest[real] = 0.0
                pad_worst = max(pad_worst, float(np.abs(rest).max(initial=0.0)))
    report(label, worst <= TOL and pad_worst == 0.0, 'worst %.2e, padding max %.3g' % (worst, pad_worst))


# ====================================================================================================================
# the configurations
# ====================================================================================================================

# (kind, call, order, W, C, K, F_in, y_C_one, keep_W)
CONFIGS = [
    ('probe', 'manifold', (2,), (3,), (), (), [(2,), (3,), (4,)], False, False),
    ('probe', 'corewise', (2, 1), (3, 2), (2,), (2,), [(2, 2), (3, 1), (1, 3)], True, True),
    ('probe', 'manifold', (2,), (3,), (2,), (2,), [(3,), (3,), (2,)], False, True),
    ('apply', 'manifold', (2, 1), (3, 2), (2,), (2,), [(2, 2), (3, 1), (1, 3)], True, False),
    ('apply', 'corewise', (2,), (3,), (), (2,), [(2,), (3,), (4,)], False, True),
    ('entries', 'manifold', (), (3,), (2,), (2,), None, True, False),
    ('entries', 'corewise', (), (3,), (), (), None, False, True),
]


def run(api, only_kind=None, only_layout=None, only_config=None):
    for n, (kind, call, order, W, C, K, F_in, y_C_one, keep_W) in enumerate(CONFIGS):
        if (only_kind and kind != only_kind) or (only_config is not None and n != only_config):
            continue
        M = Model(kind, call, order, W, C, K, F_in, seed=100 + n)
        y = M.data(y_C_one)
        cases = M.weight_cases(y)
        for layout in ('ragged', 'uniform'):
            if only_layout and layout != only_layout:
                continue
            call_args = Call(M, layout, np.random.default_rng(1000 + n))
            frame, smp = call_args.frame(), call_args.sample()
            run_cases = dict(cases)
            if layout == 'uniform' and kind == 'probe':     # the full weight's mask must come before its square
                run_cases['both, 1e200 in the full weight\'s padding'] = cases['both']
            for name, (b, f) in run_cases.items():
                ex = M.expected(y, b, f, keep_W)
                junk = 1e200 if '1e200' in name else JUNK
                if api == 'new':
                    wargs = dict(block_weight=b, full_weight=call_args.data_space(f, junk))
                else:
                    ow = M.old_weight(b, f, y)
                    wargs = dict(weight=call_args.data_space(ow, junk))
                label = '#%d %s %s %s %s W=%s C=%s K=%s keep_W=%s y_C1=%s [%s]' % (
                    n, layout, kind, call, order, W, C, K, keep_W, y_C_one, name)
                want = ('r', 'w_tilde', 'f', 'r_block_sumsq', 'g', 'Jp_norm_sq', 'JtJp', 'Kp')
                try:
                    out = dict(zip(want, sv.sampling_variables(kind, frame, smp, want, order=order,
                                                               y=call_args.data_space(y), sum_over_samples=not keep_W,
                                                               **wargs, **call_args.directions())))
                except Exception as e:                  # noqa: BLE001 -- a raise is a failed case, not a crash
                    report(label + ' (the call)', False, '%s: %s' % (type(e).__name__, str(e)[:200]))
                    continue
                compare_typez(label + ' r', out['r'], ex['r'], M, layout)
                compare_typez(label + ' w_tilde', out['w_tilde'], ex['w_tilde'], M, layout)
                report(label + ' f', rel(out['f'], ex['f']) <= TOL, 'rel %.2e' % rel(out['f'], ex['f']))
                report(label + ' r_block_sumsq', rel(out['r_block_sumsq'], ex['r_block_sumsq']) <= TOL,
                       'rel %.2e' % rel(out['r_block_sumsq'], ex['r_block_sumsq']))
                report(label + ' Jp_norm_sq', rel(out['Jp_norm_sq'], ex['Jp_norm_sq']) <= TOL,
                       'rel %.2e' % rel(out['Jp_norm_sq'], ex['Jp_norm_sq']))
                compare_blocks(label + ' g', out['g'], ex['g'], M, layout, keep_W, False)
                compare_blocks(label + ' JtJp', out['JtJp'], ex['JtJp'], M, layout, keep_W, True)
                compare_blocks(label + ' Kp', out['Kp'], ex['Kp'], M, layout, keep_W, True)
                for nm in ('f', 'Jp_norm_sq'):
                    report(label + ' %s dtype float64' % nm, np.asarray(out[nm]).dtype == np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--api', choices=('old', 'new'), required=True)
    ap.add_argument('--kind')
    ap.add_argument('--layout', choices=('ragged', 'uniform'))
    ap.add_argument('--config', type=int)
    ap.add_argument('-v', action='store_true')
    args = ap.parse_args()
    VERBOSE[0] = args.v
    run(args.api, args.kind, args.layout, args.config)
    print('%d checks, %d failed' % (COUNT[0], len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
