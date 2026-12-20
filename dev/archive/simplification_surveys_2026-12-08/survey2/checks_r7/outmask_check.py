# Does the pad-safe chain need out_mask? Instrument pad_safe_svd inputs; run with and without out_mask.
import numpy as np
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.ut3_orthogonalization as uo
import t3toolbox.backend.algebra.ut3_svd as usvd
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.ufv_operations as ufo
import t3toolbox.backend.algebra.ut3_conversions as uc
import t3toolbox.backend.algebra.t3_constructors as t3k
import t3toolbox.backend.algebra.t3_operations as t3o
import t3toolbox.backend.algebra.tt_operations as tto
import t3toolbox.backend.algebra.sharing as sharing

orig_psvd = linalg.pad_safe_svd
orig_down = uo.down_orthogonalize_tucker_supercores
orig_up = uo.up_orthogonalize_tt_supercores
orig_masks = uo._tt_left_sweep_pad_masks
dirt = []

def psvd(A, row_mask, col_mask):
    A_ = np.asarray(A); rm = np.broadcast_to(np.asarray(row_mask, bool), A_.shape[:-1]); cm = np.broadcast_to(np.asarray(col_mask, bool), A_.shape[:-2] + A_.shape[-1:])
    pad = ~(rm[..., :, None] & cm[..., None, :])
    dirt.append(float(np.max(np.abs(A_ * pad))) if A_.size else 0.0)
    return orig_psvd(A, row_mask, col_mask)

def down_no(tk, tt, row_mask=None, col_mask=None, out_mask=None):
    return orig_down(tk, tt, row_mask, col_mask, None)
def up_no(tk, tt, row_mask=None, col_mask=None, out_mask=None):
    return orig_up(tk, tt, row_mask, col_mask, None)
def masks_no(*a):
    m = orig_masks(*a)
    return None if m is None else (m[0], m[1], np.ones_like(m[2]))

def degenerate_point(shape, tk_r, tt_r, tk_R, tt_R, n, r, seed, tie=None):
    np.random.seed(seed)
    x = t3k.t3_corewise_randn(shape, tk_r, tt_r)
    if tie is not None:
        x = sharing.t3_tie_tucker_factors(x, tie)
    B = t3o.tucker_change_core_shapes(x[0], shape, tk_R)          # zero real slots: numerical rank < structural
    G = tto.tt_change_core_shapes(x[1], tk_R, tt_R)
    return uc.t3_to_ut3((B, G), n=n, r=r)

def run(label, data, sharing_labels=None):
    out = {}
    dirt.clear()
    y, _, _ = usvd.ut3svd(data, max_tucker_ranks=None, max_tt_ranks=None, sharing=sharing_labels)
    out['svd_dirt'] = max(dirt); dirt.clear()
    out['svd_left_res'] = float(uo.ut3_orthogonality_residual(y, 'left'))
    out['svd_dense'] = uc.ut3_to_dense(y)
    fr, _ = ufc.ut3_orthogonal_representations(data)
    out['frame_dirt'] = max(dirt); dirt.clear()
    out['frame_res'] = float(ufo.ufv_frame_orthogonality_residual(fr))
    out['frame_cons'] = float(ufo.ufv_frame_consistency_residual(fr))
    return out

linalg.pad_safe_svd = psvd
cases = [
    ('unshared', degenerate_point((5, 6, 7, 4), (2, 3, 2, 2), (1, 2, 2, 2, 1), (3, 4, 3, 3), (1, 3, 3, 3, 1), 6, 5, 0), None),
    ('shared',   degenerate_point((6, 6, 4), (3, 3, 2), (1, 2, 2, 1), (4, 4, 3), (1, 3, 3, 1), 5, 4, 1, tie=(0, 0, 1)), (0, 0, 1)),
]
for label, data, lab in cases:
    a = run(label, data, lab)
    uo.down_orthogonalize_tucker_supercores = down_no; uo.up_orthogonalize_tt_supercores = up_no; uo._tt_left_sweep_pad_masks = masks_no
    b = run(label, data, lab)
    uo.down_orthogonalize_tucker_supercores = orig_down; uo.up_orthogonalize_tt_supercores = orig_up; uo._tt_left_sweep_pad_masks = orig_masks
    print(label)
    for k in ('svd_dirt', 'svd_left_res', 'frame_dirt', 'frame_res', 'frame_cons'):
        print('   %-13s with out_mask %.2e   without %.2e' % (k, a[k], b[k]))
    print('   dense diff between the two: %.2e' % np.max(np.abs(a['svd_dense'] - b['svd_dense'])))
