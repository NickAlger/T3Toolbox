exec(open('outmask_check.py').read().split("linalg.pad_safe_svd = psvd")[0])
data = degenerate_point((5, 6, 7, 4), (2, 3, 2, 2), (1, 2, 2, 2, 1), (3, 4, 3, 3), (1, 3, 3, 3, 1), 6, 5, 0)
fa, _ = ufc.ut3_orthogonal_representations(data)
ya, _, _ = usvd.ut3svd(data)
uo.down_orthogonalize_tucker_supercores = down_no; uo.up_orthogonalize_tt_supercores = up_no; uo._tt_left_sweep_pad_masks = masks_no
fb, _ = ufc.ut3_orthogonal_representations(data)
yb, _, _ = usvd.ut3svd(data)
for name, a, b in zip(('down', 'up', 'left', 'right'), fa[:4], fb[:4]):
    print('frame %-5s max |diff| %.2e  (max |entry| %.2e)' % (name, np.max(np.abs(a - b)), np.max(np.abs(a))))
for name, a, b in zip(('tucker', 'tt'), ya[:2], yb[:2]):
    print('ut3svd %-6s max |diff| %.2e' % (name, np.max(np.abs(a - b))))
