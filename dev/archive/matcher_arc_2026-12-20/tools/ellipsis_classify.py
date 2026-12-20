"""Hand classification (by reading code + signature comments) of the public functions the census flags.
Categories: i = one named stack C on every operand; ii = two groups told apart (K+C vs C, or W+C);
iii = prefix unspecified by design; iv = numpy broadcasting between operands whose same-named group differs.
'+iv' marks a secondary broadcasting argument (scale, rcond, eps, masks) on a function whose main category is shown.
Run after ellipsis_census.py; reads ellipsis_census.json; prints counts and lists."""
import json, collections, os
here = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(here, 'ellipsis_census.json')))
EL = {'broadcast_call','einsum','ellipsis_index','swapaxes_neg','reshape_shape_prefix','concat_negaxis','linalg'}
I = 'i'; II = 'ii'; III = 'iii'; IV = 'iv'; NA = 'n/a'
cls = {
 'PackedVectors.allclose': III, 'UT3Weights.from_ut3svd': I, 't3_apply_ambient_transpose': II, 'prefix_mask': III,
 'contract': NA, 't3_orthogonal_representations': I, 'fv_absorb_weights': II, 'fv_frame_orthogonality_residual': I,
 'fv_concatenate_weights': I, 'UniformManifoldGeometryOps.require_frame_structure': I, 'index_to_one_hot': III,
 'truncated_svd': III, 'right_svd': III, 'up_svd': III, 'left_svd_pair': III, 'up_svd_pair': III, 'down_svd_pair': III,
 'pad_safe_svd': III, 'filtered_reciprocal': III, 'damped_pseudo_inverse': III, 'pinned_completion': III,
 'pinned_leading_columns': III, 'pad_safe_pinned_completion': III, 'right_svd_pair': III, 'unpack_vectors': III,
 'tv_align_padded_frame': I, 't3_probe_ambient_transpose': II, 'fv_shared_frame_data': I, 'fv_share_tucker_variations': II,
 't3_to_tensor_train': I, 't3_inner_product': I, 't3_add': I, 't3_sum_stack': I, 't3_mult': I, 't3m_inplace_fused': I,
 't3_broadcast_to_common_stack': IV, 't3_absorb_tucker_into_tt': I, 't3_sum': I, 't3_absorb_weights': IV,
 't3_concatenate_weights': I, 't3_down_svd_tt_core': I, 't3_orthogonality_residual': I, 't3_left_svd_tt_core': I,
 't3_right_svd_tt_core': I, 'dense_t3svd': I, 't3_share_tucker_factors': I, 'dense_ttsvd': I,
 'tt_zipper_tangent_left_to_right': II, 'tt_reverse': I, 'tv_to_t3': II, 'tv_orthogonal_gauge_projection': II,
 'tv_oblique_gauge_projection': II, 'tv_project_dense_onto_tangent_space': II, 'tv_gauge_residual': II,
 'ufv_lift_factors': I, 'ufv_absorb_weights': II, 'ufv_weights_consistent': II, 'ufv_frame_orthogonality_residual': I,
 'ufv_concatenate_weights': I, 'ufv_padded_frame': I, 'utv_align_padded_frame': I, 'ufv_compact_frame': I,
 'ut3_add': I, 'ut3_inner_product': I, 'ut3_apply_masks': I, 'ut3_squash_tails': I, 'ut3_absorb_weights': I,
 'ut3_concatenate_weights': I, 'ut3_orthogonality_residual': I, 'down_orthogonalize_tucker_supercores': III,
 'up_orthogonalize_tt_supercores': III, 'ut3_up_orthogonalize_tt_cores': I, 'ut3svd': I, 'ut3svd_supercores': I,
 'utv_to_ut3': II, 'utv_orthogonal_gauge_projection': II, 'utv_oblique_gauge_projection': II, 'utv_gauge_residual': II,
 'utv_project_ut3_onto_tangent_space': II,
}
secondary_iv = {'filtered_reciprocal','pad_safe_svd','pad_safe_pinned_completion','pinned_completion','damped_pseudo_inverse',
                'down_orthogonalize_tucker_supercores','up_orthogonalize_tt_supercores','tv_gauge_residual','utv_gauge_residual',
                'fv_share_tucker_variations'}
# supplementary: public functions that broadcast without an einsum/'...' token the census keys on
supp = {'t3_to_dense (backend/t3_conversions.py:38)': IV, 'fv_to_t3 (backend/fv_conversions.py:44, returns a mixed-stack T3)': IV,
        't3_kronecker_weights (backend/t3_operations.py:417-420, broadcast_shapes)': IV,
        'ut3_kronecker_weights (backend/ut3_operations.py:420-421)': IV}
pub = collections.OrderedDict()
for r in rows:
    if r['public'] and r['kind'] in EL:
        pub.setdefault(r['func'], r['file'] + ':' + str(r['line']))
missing = [f for f in pub if f not in cls]
assert not missing, missing
cnt = collections.Counter(cls[f] for f in pub)
print('Public functions flagged by the census:', len(pub))
for k in (I, II, III, IV, NA): print(' category', k, ':', cnt[k])
print(' plus supplementary (broadcast without an einsum token):', len(supp), '-> iv')
print(' secondary iv argument on a function of another category:', len(secondary_iv))
for k in (I, II, III, IV):
    print('\n== category', k)
    for f, loc in pub.items():
        if cls[f] == k: print('  %s  %s%s' % (loc, f, '  (+iv)' if f in secondary_iv else ''))
    if k == IV:
        for f in supp: print('  ', f)
