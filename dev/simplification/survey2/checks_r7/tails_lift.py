exec(open('tails_check.py').read().split("for shift in")[0])
import t3toolbox.backend.algebra.ufv_operations as ufo
kw = dict(N=6, nD=3, nU=3, rL=4, rR=4)
uf = ufc.t3frame_to_ut3frame(frame, **kw); uv = ufc.t3variations_to_ut3variations(v, **kw)
rag = tvo.tv_corewise_lift(frame, v, fvo.fv_lift_factors(frame, 0.0))
uni = utvo.utv_corewise_lift(uf, uv, ufo.ufv_lift_factors(uf, 0.0))
for i, G in enumerate(rag[1]):
    print('TT core %d: ragged shape %s, max diff on the real block %.2e' % (i, G.shape, np.max(np.abs(uni[1][i][:G.shape[0], :G.shape[1], :G.shape[2]] - G))))
