"""The environment model, checked from first principles with WIDE and GAPPY boundary legs.

Run: PYTHONPATH=<repo root> <env python> checks_legs.py
"""
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.backend.algebra.utv_operations as utv_operations

import functions as F
import frames as Fr
from uniform import UniformT3, Masks

T0 = time.perf_counter()
d, N, n, r, W = 4, 8, 5, 6, 30
SHAPE = (8, 7, 6, 8)
rng = np.random.default_rng(1)
TOL = 1e-10
CUT = 2
OPEN = ('open', 'open')

rows, failures, notes = [], [], []


def check(section, name, value, tol=TOL, expect='zero'):
    """expect='zero': value <= tol; 'nonzero': value > tol (a negative that must show); None: printed only."""
    value = float(value)
    ok = {'zero': value <= tol, 'nonzero': value > tol, None: True}[expect]
    rows.append((section, name, value, {'zero': 'ok', 'nonzero': 'ok (nonzero)', None: 'info'}[expect] if ok else 'FAIL'))
    if not ok:
        failures.append('%s %s: %.2e (expected %s)' % (section, name, value, expect))


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return np.inf
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)


def neq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return 0.0 if a.shape == b.shape and np.array_equal(a, b) else 1.0


def bits(*x):
    return np.array(x, bool)


def masks(tucker, interior, left, right):
    """Masks with prefix Tucker edges, the given interior TT rows (as ranks) and the given leg rows."""
    ttm = np.stack([left] + [np.arange(r) < k for k in interior] + [right])
    return Masks(SHAPE, np.arange(n) < np.asarray(tucker)[:, None], ttm)


def junk():
    return UniformT3(rng.standard_normal((d, n, N)) / 2, rng.standard_normal((d, r, n, r)) / 2)


L, R = bits(1, 0, 1, 1, 0, 0), bits(0, 1, 0, 0, 1, 0)
m = masks((3, 4, 2, 3), (4, 5, 4), L, R)
interior_gaps = np.array(m.tt_edge_mask)
interior_gaps[1:-1] = bits(1, 0, 1, 1, 0, 1), bits(0, 1, 1, 1, 1, 1), bits(1, 1, 0, 1, 1, 0)
m = Masks(SHAPE, m.tucker_edge_mask, interior_gaps)                       # interior gaps too
my = masks((2, 3, 3, 2), (3, 4, 3), bits(0, 1, 0, 1, 0, 1), bits(1, 0, 0, 0, 0, 1))
x, y, y2 = junk(), junk(), junk()                                          # y2: another chain on x's masks
a, b, ay, by = (rng.standard_normal(r) for _ in range(4))


def open_dense(u, mu):
    """(r,) + SHAPE + (r,), zeros off the marked slots."""
    return np.asarray(u.masked(mu).to_dense(*OPEN, shape=mu.shape))


def closed(u, mu, left=None, right=None):
    return np.asarray(F.to_dense(u, mu, 'ones' if left is None else left, 'ones' if right is None else right))


def scatter(T, left, right):
    """A ragged open-leg tensor put into the marked slots of r-wide legs."""
    out = np.zeros((r,) + T.shape[1:-1] + (r,))
    out[np.ix_(left, *[range(s) for s in T.shape[1:-1]], right)] = T
    return out


def cut(u, mu, k=CUT):
    return (u.segment(0, k), mu.segment(0, k)), (u.segment(k, d), mu.segment(k, d))


def join(p, q):
    return p[0].concatenate(q[0]), p[1].concatenate(q[1])


# ================================================================== A. cutting
(x1, m1), (x2, m2) = cut(x, m)
(y1, my1), (y2_, my2) = cut(y, my)
X = open_dense(x, m)

xx, mm = join((x1, m1), (x2, m2))
check('A', 'segment then concatenate: tensor', rel(open_dense(xx, mm), X))
check('A', 'segment then concatenate: masks', neq(mm.tt_edge_mask, m.tt_edge_mask) + neq(mm.tucker_edge_mask, m.tucker_edge_mask), 0)
S = 2.5
check('A', 'scalar on ONE piece, joined', rel(open_dense(*join((S * x1, m1), (x2, m2))), S * X))
check('A', 'scalar on BOTH pieces (s^2): difference', rel(open_dense(*join((S * x1, m1), (S * x2, m2))), S * X), expect='nonzero')
whole = x.masked(m)
pieces = join((x1.masked(m1), m1), (x2.masked(m2), m2))
check('A', 'masked: pieces joined = whole (arrays)',
      max(np.abs(np.asarray(pieces[0].tucker_supercore - whole.tucker_supercore)).max(),
          np.abs(np.asarray(pieces[0].tt_supercore - whole.tt_supercore)).max()), 0.0)

direct = x.direct_sum(y), m.direct_sum(my)
sum_pieces = join((x1.direct_sum(y1), m1.direct_sum(my1)), (x2.direct_sum(y2_), m2.direct_sum(my2)))
check('A', 'direct_sum: pieces joined = whole, open legs', rel(open_dense(*sum_pieces), open_dense(*direct)))
check('A', 'direct_sum: masks of joined pieces = masks of whole',
      neq(sum_pieces[1].tt_edge_mask, direct[1].tt_edge_mask) + neq(sum_pieces[1].tucker_edge_mask, direct[1].tucker_edge_mask), 0)

# the negative: the ragged x + y shares the legs, so at a cut bond it has cross terms
rx, ry = F.to_t3(x, m), F.to_t3(y2, m)
add_pieces = t3.TuckerTensorTrain.concatenate([rx.segment(0, CUT) + ry.segment(0, CUT), rx.segment(CUT, d) + ry.segment(CUT, d)])
add_whole = rx + ry
check('A', 'RAGGED x + y: sum of pieces vs sum of wholes', rel(add_pieces.to_dense(), add_whole.to_dense()), 0.1, 'nonzero')
dp = t3.TuckerTensorTrain.concatenate([rx.segment(0, CUT).direct_sum(ry.segment(0, CUT)),
                                       rx.segment(CUT, d).direct_sum(ry.segment(CUT, d))])
check('A', 'RAGGED direct_sum: sum of pieces vs direct sum of wholes',
      rel(dp.to_dense(*OPEN), rx.direct_sum(ry).to_dense(*OPEN)))

# ------------------------------------------------------------------ the tangent chain
frame, centers, fm = Fr.frame_at(x, m)


def frame_data(frame, fm):
    return (frame.down, frame.up, frame.left, frame.right, fm.shape,
            tuple(np.asarray(z) for z in (fm.down, fm.up, fm.left, fm.right)))


def random_tangent(scale):
    """A gauged tangent at (frame, fm) of Frobenius size `scale` (open legs: the coordinate norm)."""
    v = fm.masked(tuple(jnp.asarray(rng.standard_normal(c.shape)) for c in centers))
    v = utv_operations.utv_orthogonal_gauge_projection(frame_data(frame, fm), v)
    v = fm.masked(v)
    size = float(jnp.sqrt(Fr.inner(v, v, fm)))
    return tuple(c * (scale / size) for c in v)


def ragged_tangent(frame, centers, fm, v):
    """The prototype's frame, centers and coordinates cut to today's ragged frontend objects."""
    D, U, Lf, Rf = (np.asarray(z) for z in (frame.down, frame.up, frame.left, frame.right))
    dm, um, lm, rm = (np.asarray(z) for z in (fm.down, fm.up, fm.left, fm.right))
    sh = fm.shape
    f = bvf.T3Frame(tuple(D[i][dm[i]][:, :sh[i]] for i in range(d)),
                    tuple(U[i][np.ix_(lm[i], um[i], rm[i + 1])] for i in range(d)),
                    tuple(Lf[i][np.ix_(lm[i], dm[i], lm[i + 1])] for i in range(d)),
                    tuple(Rf[i][np.ix_(rm[i], dm[i], rm[i + 1])] for i in range(d)))
    coords = lambda VH: (tuple(np.asarray(VH[0])[i][um[i]][:, :sh[i]] for i in range(d)),
                         tuple(np.asarray(VH[1])[i][np.ix_(lm[i], dm[i], rm[i + 1])] for i in range(d)))
    return bvf.T3BasePoint(f, coords(centers)), bvf.T3Tangent(f, coords(v))


XNORM = np.linalg.norm(X)
v = random_tangent(0.3 * XNORM)
chain, cm = Fr.tangent_chain(frame, centers, v), Fr._shifted_tensor_masks(fm)
cm_all = Fr.tangent_chain_masks(fm)                     # both blocks of every bond, the legs included


def slice_fm(fm, i, j):
    return Fr.FrameMasks(fm.shape[i:j], fm.down[i:j], fm.up[i:j], fm.left[i:j + 1], fm.right[i:j + 1])


def piece(i, j, keep_point):
    """The two-block chain of the sites i..j-1. The point's last center Hc[d-1] belongs to the last piece only."""
    f = Fr.UniformFrame(*(z[i:j] for z in (frame.down, frame.up, frame.left, frame.right)))
    Vc, Hc = (z[i:j] for z in centers)
    Hc = Hc if keep_point else jnp.zeros_like(Hc)
    return Fr.tangent_chain(f, (Vc, Hc), tuple(z[i:j] for z in v)), Fr.tangent_chain_masks(slice_fm(fm, i, j))


p1, p2 = piece(0, CUT, False), piece(CUT, d, True)
joined = join(p1, p2)
check('A', 'tangent chain: cores of pieces joined = cores of whole',
      max(np.abs(np.asarray(joined[0].tucker_supercore - chain.tucker_supercore)).max(),
          np.abs(np.asarray(joined[0].tt_supercore - chain.tt_supercore)).max()), 0.0)
seam_marked = int(np.asarray(joined[1].tt_edge_mask[CUT]).sum())
whole_marked = int(np.asarray(cm.tt_edge_mask[CUT]).sum())
check('A', 'tangent chain: slots marked at the seam after mask concatenate (whole has %d)' % whole_marked,
      seam_marked, expect=None)
check('A', 'tangent chain: (cores, tangent_chain_masks) of pieces joined = whole, open legs',
      rel(open_dense(*joined), open_dense(chain, cm_all)))
la, rb = Fr.tangent_closing(fm)
check('B', 'tangent chain closed with tangent_closing(fm) = masked to its blocks, closed with ones',
      rel(closed(chain, cm_all, np.asarray(la), np.asarray(rb)), closed(chain, cm, np.ones(2 * r), np.ones(2 * r))))

# pieces with every slot in use marked, [left | right] on all bonds, the ends included
in_use = lambda f: Masks(f.shape, jnp.concatenate([f.down, f.up], axis=-1), jnp.concatenate([f.left, f.right], axis=-1))
u1, u2 = (p1[0], in_use(slice_fm(fm, 0, CUT))), (p2[0], in_use(slice_fm(fm, CUT, d)))
ju = join(u1, u2)
zeros = np.zeros(r)
env = lambda a_, b_: (np.concatenate([a_, zeros]), np.concatenate([zeros, b_]))     # (a, 0) left, (0, b) right
check('A', 'tangent chain, masks [L|R] at the ends too: joined = whole under (a,0),(0,b)',
      rel(closed(*ju, *env(a, b)), closed(chain, cm, *env(a, b))))

# ================================================================== B. environment algebra
w, mw = direct
two = closed(x, m, a, b) + closed(y, my, ay, by)
check('B', 'direct_sum, env (ax|ay),(bx|by) = x env x + y env y',
      rel(closed(w, mw, np.concatenate([a, ay]), np.concatenate([b, by])), two))
z, mz = x.direct_sum(y2), m.direct_sum(m)
check('B', 'direct_sum, env (a|a),(b|b) = ragged (x + y) closed (a,b)',
      rel(closed(z, mz, np.concatenate([a, a]), np.concatenate([b, b])), add_whole.to_dense(a[L], b[R])))
check('B', 'direct_sum of different leg masks, one env (a|a) = x (a) + y (a)',
      rel(closed(w, mw, np.concatenate([a, a]), np.concatenate([b, b])), closed(x, m, a, b) + closed(y, my, a, b)))

px, pv = ragged_tangent(frame, centers, fm, v)
shifted_ab = rx.to_dense(a[L], b[R]) + pv.to_dense(a[L], b[R])
check('B', 'tangent chain closed (a,0),(0,b) = point + tangent (frontend) closed (a,b)',
      rel(closed(chain, cm, *env(a, b)), shifted_ab))
check('B', 'tangent chain, BOTH blocks of each leg in use, closed (a,a),(b,b): difference',
      rel(closed(chain, in_use(fm), np.concatenate([a, a]), np.concatenate([b, b])), shifted_ab), 0.1, 'nonzero')

check('B', 'default closing, direct_sum: ones on marked = sum of defaults',
      rel(closed(w, mw), closed(x, m) + closed(y, my)))
check('B', 'default closing, tangent chain: ones on marked = point + tangent closed ones',
      rel(closed(chain, cm), rx.to_dense() + pv.to_dense()))
sq = x.masked(m).squash_tails(a, b)
sqm = m.squash_tails()
check('B', 'squash_tails(a,b), closed with ones = x closed (a,b)', rel(closed(sq, sqm), rx.to_dense(a[L], b[R])))
check('B', 'squash_tails: each leg is slot 0 only',
      neq(sqm.left_end(), np.arange(r) == 0) + neq(sqm.right_end(), np.arange(r) == 0), 0)
check('B', 'squash_tails one side, other open',
      rel(np.asarray(F.to_dense(x.masked(m).squash_tails(a, 'open'), m.squash_tails(right_boundary='open'), 'ones', b)),
          rx.to_dense(a[L], b[R])))
check('B', 'squash_tails WITHOUT masked first (junk on the legs): difference',
      rel(closed(x.squash_tails(a, b), sqm), rx.to_dense(a[L], b[R])), 0.1, 'nonzero')

# ================================================================== C. legs untouched
full_X = scatter(rx.to_dense(*OPEN), L, R)
check('C', 'masked open tensor = ragged scattered into the same slots', rel(X, full_X))


def legs_of(mo):
    return neq(mo.left_end(), L) + neq(mo.right_end(), R)


for name in ('down_orthogonalize', 'up_orthogonalize', 'left_orthogonalize', 'right_orthogonalize'):
    out, mo = getattr(F, name)(x, m)
    check('C', '%s: end masks' % name, legs_of(mo), 0)
    check('C', '%s: open tensor unchanged' % name, rel(open_dense(out, mo), full_X))

CAPS_N, CAPS_R = np.array([2, 3, 2, 2]), np.array([1, 2, 3, 2, 1])       # the legs' entries are ignored
out, mo, ss_n, ss_r = F.t3svd(x, m, CAPS_N, CAPS_R)
k0, kd = int(L.sum()), int(R.sum())
rsvd, rss_n, rss_r = rx.t3svd(max_tucker_ranks=tuple(int(c) for c in CAPS_N),
                              max_tt_ranks=(k0,) + tuple(int(c) for c in CAPS_R[1:-1]) + (kd,))
check('C', 't3svd (truncating): end masks', legs_of(mo), 0)
check('C', 't3svd: open tensor = ragged t3svd scattered', rel(open_dense(out, mo), scatter(rsvd.to_dense(*OPEN), L, R)))
check('C', 't3svd: truncation error (must truncate)', rel(open_dense(out, mo), full_X), 0.05, 'nonzero')

check('C', 'frame_at: left[0], right[d] masks', neq(fm.left[0], L) + neq(fm.right[-1], R), 0)
D_, U_, L_, R_ = (np.asarray(z_) for z_ in (frame.down, frame.up, frame.left, frame.right))
gram = lambda G, mask: np.abs(G - np.eye(mask.shape[-1]) * mask[:, None, :]).max()
check('C', 'frame_at: orthonormal stores on the marked slots',
      max(gram(np.einsum('dxo,dyo->dxy', D_, D_), np.asarray(fm.down)),
          gram(np.einsum('daxb,dayb->dxy', U_, U_), np.asarray(fm.up)),
          gram(np.einsum('daxb,daxc->dbc', L_, L_), np.asarray(fm.left[1:])),
          gram(np.einsum('daxb,dcxb->dac', R_, R_), np.asarray(fm.right[:-1]))))
zero_v = tuple(jnp.zeros_like(c) for c in centers)
T0_chain = open_dense(Fr.tangent_chain(frame, centers, zero_v), cm)
check('C', 'frame_at: point from the centers, legs open = x', rel(T0_chain[:r][..., r:], full_X))

u_ret, m_ret = Fr.retract(frame, centers, v, fm, n, r)
check('C', 'retract: end masks', legs_of(m_ret), 0)
check('C', 'retract: widths (n, r) out', neq(u_ret.tt_supercore.shape, (d, r, n, r)) + neq(u_ret.tucker_supercore.shape, (d, n, N)), 0)


# the gradient closes the legs with ones on the marked slots: <g, v> = df(x)[v]
ww = rng.standard_normal((d, W, N))
bb = rng.standard_normal(W)


def apply_dense(T):
    return np.einsum('ijkl,wi,wj,wk,wl->w', T, *[w_[:, :Ni] for w_, Ni in zip(ww, SHAPE)])


g, f = Fr.riemannian_gradient(frame, centers, fm, ww, bb)
resid = apply_dense(rx.to_dense()) - bb
check('C', 'gradient: objective = dense, legs closed with ones', rel(f, 0.5 * np.sum(resid ** 2)))
check('C', 'gradient: <g, v> = derivative (dense)', rel(Fr.inner(g, v, fm), resid @ apply_dense(pv.to_dense())))

# ================================================================== D. the retraction takes no environment
rret = t3m.MANIFOLD.retract(px, pv)
check('D', '(i) retract = ragged MANIFOLD.retract, legs open, same slots',
      rel(open_dense(u_ret, m_ret), scatter(rret.to_dense(*OPEN), L, R)))


def extend(z):
    """The legs of a ragged T3 made into two more modes: identity Tucker cores, identity TT cores, legs of size 1."""
    k, l = z.tt_ranks[0], z.tt_ranks[-1]
    return t3.TuckerTensorTrain((np.eye(k),) + z.tucker_cores + (np.eye(l),),
                                (np.eye(k).reshape((1, k, k)),) + z.tt_cores + (np.eye(l).reshape((l, l, 1)),))


check('D', '(ii) extended T3 closed = x with legs open', rel(extend(rx).to_dense(), rx.to_dense(*OPEN)))
frame_tucker = tuple(int(c) for c in np.asarray(fm.down).sum(axis=-1))
frame_tt = tuple(int(c) for c in np.asarray(fm.left[:-1]).sum(axis=-1)) + (kd,)
ext_tucker, ext_tt = (k0,) + frame_tucker + (kd,), (1,) + frame_tt + (1,)
direction = random_tangent(1.0)
for scale in (1.0, 0.1, 0.01):
    vs = tuple(c * scale * XNORM for c in direction)
    ps, rv = ragged_tangent(frame, centers, fm, vs)
    target_ext = extend(rx + rv.to_t3())                                     # the shifted tensor, today's sum
    trunc = target_ext.t3svd(max_tucker_ranks=ext_tucker, max_tt_ranks=ext_tt)[0].to_dense()
    mine = open_dense(*Fr.retract(frame, centers, vs, fm, n, r))[np.ix_(L, *[range(s) for s in SHAPE], R)]
    check('D', '(ii) legs-as-axes truncation = prototype retract, tangent x %g' % scale, rel(mine, trunc))
    check('D', '(ii) wide-leg MANIFOLD.retract = legs-as-axes, tangent x %g' % scale,
          rel(t3m.MANIFOLD.retract(ps, rv).to_dense(*OPEN), trunc))
    check('D', '     size of what was truncated, / |x|, tangent x %g' % scale,
          np.linalg.norm(target_ext.to_dense() - trunc) / XNORM, expect=None)

# (iii) closing does not commute with the retraction
caps_closed = (1,) + frame_tt[1:-1] + (1,)
for scale in (1.0, 0.1, 0.01):
    vs = tuple(c * scale * XNORM for c in direction)
    ch, chm = Fr.tangent_chain(frame, centers, vs), Fr._shifted_tensor_masks(fm)
    after = closed(*Fr.retract(frame, centers, vs, fm, n, r), a, b)
    sq_chain = ch.masked(chm).squash_tails(*env(a, b))
    first = closed(*F.t3svd(sq_chain, chm.squash_tails(), np.array(frame_tucker), np.array(caps_closed))[:2])
    check('D', '(iii) retract-then-close vs close-then-truncate, / |v closed|, tangent x %g' % scale,
          np.linalg.norm(after - first) / np.linalg.norm(closed(ch, chm, *env(a, b)) - closed(x, m, a, b)),
          1e-8, 'nonzero')
closed_point = rx.squash_tails(a[L], b[R]).t3svd()[0]
notes.append('TT ranks of the point with its legs: %s; of the closed point: %s' % (rx.t3svd()[0].tt_ranks, closed_point.tt_ranks))

# ================================================================== E. one trace over several leg patterns
one = lambda i: np.arange(r) == i
LEGS = {'single slot': (one(3), one(1)),
        'wide prefix': (np.arange(r) < 3, np.arange(r) < 2),
        'wide gappy':  (L, R)}
PAT = {}
for key, (lm_, rm_) in LEGS.items():
    ttm = np.array(m.tt_edge_mask)
    ttm[0], ttm[-1] = lm_, rm_
    PAT[key] = Masks(SHAPE, m.tucker_edge_mask, ttm)

traces = {}


def jitted(name, f):
    def g_(*args):
        traces[name] = traces.get(name, 0) + 1
        return f(*args)
    return jax.jit(g_)


J = {name: jitted(name, getattr(F, name)) for name in
     ('to_dense', 'down_orthogonalize', 'up_orthogonalize', 'left_orthogonalize', 'right_orthogonalize', 't3svd')}
J.update(frame_at=jitted('frame_at', Fr.frame_at),
         retract=jitted('retract', lambda fr, c, v_, fm_: Fr.retract(fr, c, v_, fm_, n, r)),
         riemannian_gradient=jitted('riemannian_gradient', Fr.riemannian_gradient),
         inner=jitted('inner', Fr.inner))

worst = {}


def keep(name, value):
    worst[name] = max(worst.get(name, 0.0), float(value))


for key, mk in PAT.items():
    lm_, rm_ = LEGS[key]
    rz = F.to_t3(x, mk)
    Z = scatter(rz.to_dense(*OPEN), lm_, rm_)
    keep('to_dense', rel(J['to_dense'](x, mk), rz.to_dense()))
    for name in ('down_orthogonalize', 'up_orthogonalize', 'left_orthogonalize', 'right_orthogonalize'):
        out, mo = J[name](x, mk)
        keep(name, rel(open_dense(out, mo), Z) + neq(mo.left_end(), lm_) + neq(mo.right_end(), rm_))
    out, mo = J['t3svd'](x, mk, CAPS_N, CAPS_R)[:2]
    ref = rz.t3svd(max_tucker_ranks=tuple(int(c) for c in CAPS_N),
                   max_tt_ranks=(int(lm_.sum()),) + tuple(int(c) for c in CAPS_R[1:-1]) + (int(rm_.sum()),))[0]
    keep('t3svd', rel(open_dense(out, mo), scatter(ref.to_dense(*OPEN), lm_, rm_)) + neq(mo.left_end(), lm_) + neq(mo.right_end(), rm_))
    fr_, c_, fm_ = J['frame_at'](x, mk)
    keep('frame_at', rel(open_dense(Fr.tangent_chain(fr_, c_, zero_v), Fr._shifted_tensor_masks(fm_))[:r][..., r:], Z))
    v_ = fm_.masked(tuple(jnp.asarray(rng.standard_normal(c.shape)) for c in c_))
    v_ = fm_.masked(utv_operations.utv_orthogonal_gauge_projection(frame_data(fr_, fm_), v_))
    pz, vz = ragged_tangent(fr_, c_, fm_, v_)
    u_, mu_ = J['retract'](fr_, c_, v_, fm_)
    keep('retract', rel(open_dense(u_, mu_), scatter(t3m.MANIFOLD.retract(pz, vz).to_dense(*OPEN), lm_, rm_))
         + neq(mu_.left_end(), lm_) + neq(mu_.right_end(), rm_))
    g_, f_ = J['riemannian_gradient'](fr_, c_, fm_, ww, bb)
    res = apply_dense(rz.to_dense()) - bb
    keep('riemannian_gradient', rel(J['inner'](g_, v_, fm_), res @ apply_dense(vz.to_dense())))
    keep('inner', rel(J['inner'](v_, v_, fm_), np.sum(vz.to_dense(*OPEN) ** 2)))
for name in J:
    check('E', '%s: error over 3 leg patterns (traces %d)' % (name, traces[name]),
          worst[name] + (0.0 if traces[name] == 1 else 1.0))

# ================================================================== report
print('d=%d, N=%d, n=%d, r=%d, shape=%s. Legs: left %s, right %s. Junk off the masks on input.\n'
      % (d, N, n, r, SHAPE, L.astype(int).tolist(), R.astype(int).tolist()))
print('%-3s %-92s %10s  %s' % ('', 'check', 'value', 'verdict'))
for section, name, value, verdict in rows:
    print('%-3s %-92s %10.1e  %s' % (section, name, value, verdict))
for note in notes:
    print(note)
print('wall time %.0f s\n' % (time.perf_counter() - T0))
print('ALL CHECKS PASSED' if not failures else 'FAILURES:\n  ' + '\n  '.join(failures))
