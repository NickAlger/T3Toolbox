"""K4 part T: ``tests/test_optimizers_frontend.py`` (20 nodes of the red list: 13 CALL-B, 5 PACK, 2 part R's).

- CALL-B (13), by flow: an ``F.old_vocabulary`` batch (a backend batch) handed to a frontend optimizer gets
  ``F.frontend_batch(batch, x)`` at that call (``stepT_fits.py``: the frontend batch of the same members, packed to
  ``x.N`` for a uniform point); the backend twin (``_twin``, ``bopt.newton_cg``) keeps the backend batch. The
  ``TestFrontendExactNewton``, ``...PlainKinds``, ``...DerivativeKinds`` runs, ``_switch_problem``'s warm start and
  ``test_a_switch_run_is_the_backend_run``; ``TestFrontendSwitchNewton.setUp``'s batch, whose every use is a frontend
  call, is converted where it is made. ``test_the_old_model_shim_needs_one_y_over_the_stack`` goes through
  ``F.old_model`` (``stepT_fits.py``).
- PACK (5): a ragged frontend batch handed to a uniform point gets ``pack(N=x.N)`` at the uniform call (the ragged
  call keeps it): ``test_newton_cg_timing_runs``, ``test_verbose_display_matches_ragged`` (the batch and the
  validation batch), ``test_a_drawn_batch_of_another_kind_or_order`` (the full batch and the batches the draws take
  from), ``test_a_shared_geometrys_given_frame_must_be_tied``, ``test_shared_retract_reuses_the_builds_companion``.
- Left for part R (2): ``TestReview4aChecks::test_the_batch_is_checked_unless_packed_for_a_uniform_point`` (its
  subject is ``prepare_batch``'s handling of the backend batch and of a ragged batch on a uniform point: the forms
  part R refuses; part A's EXPECT conversion) and ``TestFrontendOnlyAndUserOracles::test_a_user_batch_without_a_draw``
  (``_NoDrawBatch`` subclasses the backend batch: part R makes it a type of its own).

    python3 -B stepT_optimizers_frontend.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_optimizers_frontend.py'
t = F[P]

# ---- PACK
t = sub(t, """            xu, su = topt.newton_cg(ut3m.UNIFORM_MANIFOLD, oracle, batch, self.uX0,
                                    verbose=True, val_batch=val_batch, max_newton=6)
""", """            xu, su = topt.newton_cg(ut3m.UNIFORM_MANIFOLD, oracle, batch.pack(N=self.uX0.N), self.uX0,
                                    verbose=True, val_batch=val_batch.pack(N=self.uX0.N), max_newton=6)
""")
t = sub(t, """        for geometry, x0 in ((t3m.MANIFOLD, self.x0), (ut3m.UNIFORM_MANIFOLD, ux0)):
            with self.subTest(layer=type(x0).__name__):
                _, plain = topt.newton_cg(geometry, self.oracle, self.batch, x0, max_newton=4)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    _, timed = topt.newton_cg(geometry, self.oracle, self.batch, x0, max_newton=4, timing=True,
                                              verbose=True)
""", """        for geometry, x0 in ((t3m.MANIFOLD, self.x0), (ut3m.UNIFORM_MANIFOLD, ux0)):
            with self.subTest(layer=type(x0).__name__):
                batch = self.batch.pack(N=x0.N) if isinstance(x0, ut3.UniformTuckerTensorTrain) else self.batch
                _, plain = topt.newton_cg(geometry, self.oracle, batch, x0, max_newton=4)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    _, timed = topt.newton_cg(geometry, self.oracle, batch, x0, max_newton=4, timing=True,
                                              verbose=True)
""")
t = sub(t, """        for (layer, geometry, x0), (label, other) in itertools.product(
                x0s, (('order', self.other_order), ('kind', self.other_kind))):
            with self.subTest(layer=layer, other=label):
                draw = lambda rng: other.take(rng.choice(30, size=8, replace=False))
                with self.assertRaisesRegex(ValueError, 'the batch a draw returned is of kind'):
                    topt.mc_sgd(geometry, self.oracle, self.batch, x0, np.random.default_rng(0), 8, draw=draw,
                                max_iter=2)
            with self.subTest(layer=layer, other='the same'):
                draw = lambda rng: self.batch.take(rng.choice(30, size=8, replace=False))
                x, _ = topt.mc_sgd(geometry, self.oracle, self.batch, x0, np.random.default_rng(0), 8, draw=draw,
                                   max_iter=2)
""", """        for (layer, geometry, x0), (label, other) in itertools.product(
                x0s, (('order', self.other_order), ('kind', self.other_kind))):
            batch = self.batch.pack(N=x0.N) if layer == 'uniform' else self.batch     # a uniform point: packed
            other = other.pack(N=x0.N) if layer == 'uniform' else other
            with self.subTest(layer=layer, other=label):
                draw = lambda rng: other.take(rng.choice(30, size=8, replace=False))
                with self.assertRaisesRegex(ValueError, 'the batch a draw returned is of kind'):
                    topt.mc_sgd(geometry, self.oracle, batch, x0, np.random.default_rng(0), 8, draw=draw,
                                max_iter=2)
            with self.subTest(layer=layer, other='the same'):
                draw = lambda rng: batch.take(rng.choice(30, size=8, replace=False))
                x, _ = topt.mc_sgd(geometry, self.oracle, batch, x0, np.random.default_rng(0), 8, draw=draw,
                                   max_iter=2)
""")
t = sub(t, """            geometry = sg.shared(base, sharing)
            calls = (('local_model', lambda x, f: fitting.local_model(geometry, self.oracle, self.batch, x, frame=f)),
                     ('newton_cg', lambda x, f: topt.newton_cg(geometry, self.oracle, self.batch, x, start_frame=f,
                                                               max_newton=1)))
""", """            geometry = sg.shared(base, sharing)
            batch = self.batch.pack(N=untied.N) if base is ut3m.UNIFORM_MANIFOLD else self.batch   # uniform: packed
            calls = (('local_model', lambda x, f: fitting.local_model(geometry, self.oracle, batch, x, frame=f)),
                     ('newton_cg', lambda x, f: topt.newton_cg(geometry, self.oracle, batch, x, start_frame=f,
                                                               max_newton=1)))
""")
t = sub(t, """                geometry = sg.shared(base, sharing)
                model = fitting.local_model(geometry, self.oracle, self.batch, x)
""", """                geometry = sg.shared(base, sharing)
                batch = self.batch.pack(N=x.N) if isinstance(x, ut3.UniformTuckerTensorTrain) else self.batch
                model = fitting.local_model(geometry, self.oracle, batch, x)
""")

# ---- CALL-B: an old_vocabulary (backend) batch at a frontend optimizer
FRONT = [   # (old, new, count)
    ("                xf, sf = topt.newton_cg(t3m.MANIFOLD, oracle, batch, restart,\n",
     "                xf, sf = topt.newton_cg(t3m.MANIFOLD, oracle, F.frontend_batch(batch, restart), restart,\n", 1),
    ("        xf, sf = topt.newton_cg(ut3m.UNIFORM_MANIFOLD, oracle, batch, ux,\n",
     "        xf, sf = topt.newton_cg(ut3m.UNIFORM_MANIFOLD, oracle, F.frontend_batch(batch, ux), ux,\n", 1),
    ("            _, ex = topt.newton_cg(t3m.MANIFOLD, oracle, batch, restart, max_newton=40, hessian='exact', verbose=True)\n",
     "            _, ex = topt.newton_cg(t3m.MANIFOLD, oracle, F.frontend_batch(batch, restart), restart, max_newton=40,\n"
     "                                   hessian='exact', verbose=True)\n", 1),
    ("        _, gn = topt.newton_cg(t3m.MANIFOLD, oracle, batch, restart, max_newton=40)\n",
     "        _, gn = topt.newton_cg(t3m.MANIFOLD, oracle, F.frontend_batch(batch, restart), restart, max_newton=40)\n", 1),
    ("        call = lambda geom, x, **kw: topt.newton_cg(geom, oracle, batch, x,\n",
     "        call = lambda geom, x, **kw: topt.newton_cg(geom, oracle, F.frontend_batch(batch, x), x,\n", 1),
    ("        xf, sf = topt.newton_cg(geom, oracle, batch, restart, max_newton=40, hessian='exact')\n",
     "        xf, sf = topt.newton_cg(geom, oracle, F.frontend_batch(batch, restart), restart, max_newton=40, hessian='exact')\n", 1),
    ("        xf, sf = topt.newton_cg(geom, oracle, batch, urestart, max_newton=40, hessian='exact')\n",
     "        xf, sf = topt.newton_cg(geom, oracle, F.frontend_batch(batch, urestart), urestart, max_newton=40,\n"
     "                                hessian='exact')\n", 1),
    ("        _, sr = topt.newton_cg(sg.shared_manifold((0, 0, 1)), oracle, batch, restart,\n",
     "        _, sr = topt.newton_cg(sg.shared_manifold((0, 0, 1)), oracle, F.frontend_batch(batch, restart), restart,\n", 1),
    ("            xf, ex = topt.newton_cg(t3m.MANIFOLD, oracle, batch, x0, max_newton=60,\n",
     "            xf, ex = topt.newton_cg(t3m.MANIFOLD, oracle, F.frontend_batch(batch, x0), x0, max_newton=60,\n", 2),
    ("            _, gn = topt.newton_cg(t3m.MANIFOLD, oracle, batch, x0, max_newton=40)\n",
     "            _, gn = topt.newton_cg(t3m.MANIFOLD, oracle, F.frontend_batch(batch, x0), x0, max_newton=40)\n", 1),
    ("            _, gn = topt.newton_cg(t3m.MANIFOLD, oracle, batch, x0, max_newton=60)\n",
     "            _, gn = topt.newton_cg(t3m.MANIFOLD, oracle, F.frontend_batch(batch, x0), x0, max_newton=60)\n", 1),
    ("            xu, uf_ = topt.newton_cg(ut3m.UNIFORM_MANIFOLD, oracle, batch, ux, max_newton=8, hessian='exact')\n",
     "            xu, uf_ = topt.newton_cg(ut3m.UNIFORM_MANIFOLD, oracle, F.frontend_batch(batch, ux), ux, max_newton=8,\n"
     "                                     hessian='exact')\n", 2),
    ("    x0, _ = topt.newton_cg(t3m.MANIFOLD, oracle, batch, t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)),\n",
     "    x0, _ = topt.newton_cg(t3m.MANIFOLD, oracle, F.frontend_batch(batch),\n"
     "                           t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)),\n", 1),
    ("                    xf, sf = topt.newton_cg(geometry, oracle, batch, x, max_newton=12,\n",
     "                    xf, sf = topt.newton_cg(geometry, oracle, F.frontend_batch(batch, x), x, max_newton=12,\n", 1),
    ("        self.oracle, self.batch = F.old_vocabulary('apply', self.ww, self.b, x_true.shape)\n",
     "        self.oracle, batch = F.old_vocabulary('apply', self.ww, self.b, x_true.shape)\n"
     "        self.batch = F.frontend_batch(batch)                      # every use of it is a frontend call\n", 1),
]
for old, new, count in FRONT:
    t = sub(t, old, new, count=count)
F[P] = t
F.write()
