# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``sampling_variables(..., mesh=mesh)``: the first sample axis is split over the devices of ``mesh``.

The statement tested: the call is the plain numpy call on the same data, output by output; a sum is on every device, what
keeps ``W`` is split as the sample is, and no sample moves (an array laid out otherwise is refused, and no compiled program
gathers). The plain call does not use the code under test, and is itself checked against the dense reference elsewhere.

Runs on 4 VIRTUAL CPU devices, which the environment variable below asks for before jax starts: hence the skip where another
module of the same process started jax first (run the file alone).
"""
import os
import sys
import unittest
import unittest.mock

import numpy as np

import t3toolbox.backend.base.common as common

os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_force_host_platform_device_count=4').strip()

import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, HeldVariables

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_plan as tp
import test_samples_in_sequence as tis
from test_samples_in_sequence import KINDS, MAKERS, arrays_of, uniform_case

if common.jax_available:
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec


def split_at(mesh, axis):
    """The layout with ``axis`` split over all the devices of ``mesh``; ``None``: a copy on each."""
    return NamedSharding(mesh, PartitionSpec() if axis is None else PartitionSpec(*(None,) * axis, mesh.axis_names))


@unittest.skipUnless(common.jax_available, 'jax not available')
class OnDevices(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if jax.device_count() < 4:
            raise unittest.SkipTest('need 4 devices; XLA_FLAGS was ignored (jax already initialized in this process)')
        if not hasattr(jax.lax, 'pcast'):
            raise unittest.SkipTest('mesh= is refused on this jax (TestAnOlderJax)')
        before = jax.config.jax_enable_x64
        jax.config.update('jax_enable_x64', True)
        cls.addClassCleanup(jax.config.update, 'jax_enable_x64', before)
        devices = np.array(jax.devices())
        cls.two, cls.four = Mesh(devices[:2], ('w',)), Mesh(devices[:4], ('w',))
        cls.square = Mesh(devices[:4].reshape(2, 2), ('a', 'b'))

    def place(self, mesh, value, axis):
        """Every array of ``value`` split at ``axis``, where its ``W`` starts; one of size 1 there on every device."""
        if value is None or isinstance(value, (tuple, list)):
            return None if value is None else tuple(self.place(mesh, item, axis) for item in value)
        axis = None if axis is None or np.shape(value)[axis] == 1 else axis
        return jax.device_put(jnp.asarray(value), split_at(mesh, axis))

    def case(self, make, kind, call, W=(4, 2), **options):
        """A case as ``(kind, tail, order, m, arrays)``: ``arrays`` those of the call, by argument; ``m`` the axis of ``W`` in
        apply and entries data and on the ragged layout, one more in a packed array."""
        case, frame, sample = make(kind, call, W, **options)
        packed = make is uniform_case
        arguments = case.arguments()
        order = arguments.pop('order')
        frame, tail = (tuple(frame[:-2]), tuple(frame[-2:])) if packed else (tuple(frame), ())
        m = len(order)
        axes = dict(sample=m + packed, y=m + (packed and kind == 'probe'), full_weight=m + (packed and kind == 'probe'))
        return case, tail, order, axes, dict(arguments, frame=frame, sample=sample)

    def put(self, mesh, axes, arrays):
        return {name: self.place(mesh, value, axes.get(name)) for name, value in arrays.items()}

    @staticmethod
    def call(kind, tail, order, want, arrays, **options):
        arrays = dict(arrays)
        return sv.sampling_variables(kind, arrays.pop('frame') + tail, arrays.pop('sample'), want, order=order, **arrays, **options)

    def assert_agree(self, got, plain, label, layout=None):
        got, plain = arrays_of(got), arrays_of(plain)
        self.assertEqual(len(got), len(plain), label)
        for a, b in zip(got, plain):
            self.assertEqual(a is None, b is None, label)
            if b is None:
                continue
            self.assertEqual((a.shape, a.dtype), (np.shape(b), b.dtype), label)
            self.assertLessEqual(np.linalg.norm(np.ravel(np.asarray(a) - b)), 1e-12 * np.linalg.norm(np.ravel(b)), label)
            if layout is not None:
                self.assertTrue(layout.is_equivalent_to(a.sharding, a.ndim), '%s: %s' % (label, a.sharding))
                if layout.is_fully_replicated:                          # equal in fact, not only by its type
                    for shard in a.addressable_shards:
                        np.testing.assert_array_equal(np.asarray(shard.data), np.asarray(a), label)

    def check(self, kind, tail, order, axes, arrays, want, W_axis, runs, **shared):
        """Each of ``runs``, ``(mesh, 'eager' or 'jit', options)``, against the plain numpy call. ``W_axis(name)``: where ``W``
        starts in an output, None in a sum."""
        plain = self.call(kind, tail, order, want, arrays, **shared)
        for mesh, how, options in runs:
            run = lambda arrays: self.call(kind, tail, order, want, arrays, mesh=mesh, **shared, **options)
            got = (jax.jit(run) if how == 'jit' else run)(self.put(mesh, axes, arrays))
            for name, a, b in zip(want, got, plain):
                self.assert_agree(a, b, '%s %s %s %s' % (name, dict(mesh.shape), options, how), split_at(mesh, W_axis(name)))


def axis_of_W(kind, make, order, summed=True):
    """Where ``W`` starts in a variable, by the documented layouts: a sum has none; a block kept per sample has it first; all
    else after the jet axes; one later in a packed variable that has an index."""
    packed = make is uniform_case
    blocks = ('g', 'JtJp', 'Kp', 'V_tilde', 'H_tilde', 'V_tilde_dot', 'H_tilde_dot')
    values = ('z', 'r', 'w_tilde', 'Jp', 'JtJp_seed')

    def axis(name):
        if name in ('f', 'r_block_norm_sq', 'Jp_norm_sq', 'y_norm_sq', 'y_block_norm_sq') or (summed and name in blocks):
            return None
        indexed = not (name.startswith('outgoing') or (name in values and kind != 'probe'))
        return (0 if name in blocks else len(order)) + (packed and indexed)
    return axis


class TestTheIdentity(OnDevices):

    def test_every_variable(self):
        """Every name, the three kinds, both layouts, jets, ``K`` and ``C``; eager and at once, jitted and in sequence."""
        for make in MAKERS:
            for kind in KINDS:
                for call, summed in (('_manifold', True), ('_corewise', False)):
                    with self.subTest(make=make.__name__, kind=kind, call=call):
                        case, tail, order, axes, arrays = self.case(make, kind, call)
                        self.check(kind, tail, order, axes, arrays, tuple(sv._names(kind, call)),
                                   axis_of_W(kind, make, order, summed),
                                   ((self.four, 'eager', {}), (self.four, 'jit', dict(chunk_ndim=1))), sum_over_samples=summed)

    def test_meshes_and_settings(self):
        """Two devices, and four as a mesh with two axes, under the other settings of a call."""
        want = ('f', 'z', 'g', 'JtJp', 'Kp', 'Jp', 'mu', 'r_block_norm_sq')
        for make in MAKERS:
            with self.subTest(make=make.__name__):
                case, tail, order, axes, arrays = self.case(make, 'probe', '_manifold', (4, 3))
                self.check('probe', tail, order, axes, arrays, want, axis_of_W('probe', make, order),
                           ((self.two, 'eager', dict(chunk_ndim=1, over_orders='loop', sites_at_once=True)),
                            (self.square, 'eager', dict(over_orders='scan', sites_at_once=True))))

    def test_other_stacks_and_jets(self):
        for make in MAKERS:
            for C, K, order_, W in (((), (), (), (4,)), ((2, 3), (), (1, 1), (4,)), ((), (2, 3), (3,), (4, 1))):
                with self.subTest(make=make.__name__, C=C, K=K, order=order_):
                    case, tail, order, axes, arrays = self.case(make, 'probe', '_manifold', W, C=C, K=K, order=order_)
                    self.check('probe', tail, order, axes, arrays, ('f', 'z', 'g', 'JtJp', 'Kp', 'Jp'),
                               axis_of_W('probe', make, order), ((self.four, 'eager', dict(chunk_ndim=0)),))

    def test_a_weight_shared_by_the_samples(self):
        """A first sample axis of 1 is not split; the second may be 1 too."""
        for make in MAKERS:
            for kind in KINDS:
                for which in ((0,), (0, 1)):
                    with self.subTest(make=make.__name__, kind=kind, axes_of_size_1=which):
                        case, tail, order, axes, arrays = self.case(make, kind, '_manifold')
                        at = axes['full_weight']
                        cut = lambda a: a[(slice(None),) * at + tuple(slice(0, 1) if j in which else slice(None) for j in (0, 1))]
                        weight = arrays['full_weight']
                        arrays['full_weight'] = tuple(map(cut, weight)) if isinstance(weight, (tuple, list)) else cut(weight)
                        self.check(kind, tail, order, axes, arrays, ('f', 'g', 'JtJp'), lambda name: None,
                                   ((self.four, 'eager', dict(chunk_ndim=1)),))

    def test_held_variables(self):
        """Split when they come out, split when they go back in, eager and jitted; a held sum comes back as it was given."""
        names = ('xi', 'mu', 'nu', 'eta', 'r', 'V_tilde', 'f')
        for make in MAKERS:
            for kind in KINDS:
                case, tail, order, axes, arrays = self.case(make, kind, '_manifold')
                placed = self.put(self.four, axes, arrays)
                double = lambda held: jax.tree_util.tree_map(lambda a: 2 * a, held)                   # to see that it is read
                plain_held = double(HeldVariables(**dict(zip(names, self.call(kind, tail, order, names, arrays)))))
                want = ('f', 'g', 'Kp', 'r', 'JtJp')
                plain = self.call(kind, tail, order, want, arrays, held=plain_held)
                make_held = lambda placed: HeldVariables(**dict(zip(names, self.call(kind, tail, order, names, placed,
                                                                                     mesh=self.four))))
                for how, first, chunk_ndim in (('eager', make_held, None), ('jit', jax.jit(make_held), 1)):
                    with self.subTest(make=make.__name__, kind=kind, how=how, chunk_ndim=chunk_ndim):
                        got = self.call(kind, tail, order, want, placed, held=double(first(placed)), mesh=self.four,
                                        chunk_ndim=chunk_ndim)
                        axis = axis_of_W(kind, make, order)
                        for name, a, b in zip(want, got, plain):
                            self.assert_agree(a, b, name, split_at(self.four, axis(name)))

    def test_boundaries(self):
        """A vector for each sample is split with the sample, one for all is not; a message goes in and out; an open leg."""
        rng = np.random.default_rng(0)
        for make in MAKERS:
            case, tail, order, axes, arrays = self.case(make, 'apply', '_corewise')
            left, right = (tis.stacked.rL[0], tis.stacked.rR[-1]) if make is tis.ragged_case else (tis.uniform.rL[0], tis.uniform.rL[-1])
            a, b = rng.standard_normal((4, 2) + tis.C + (left,)), rng.standard_normal(right)
            message = rng.standard_normal((3, 4, 2) + tis.C + (left,))
            dot = rng.standard_normal((3, 4, 2) + tis.K + tis.C + (left,))
            put = lambda x, axis: self.place(self.four, x, axis)
            want = ('z', 'g', 'Jp', 'outgoing_right', 'outgoing_left')
            for label, ends, on_devices in (
                    ('vectors', dict(incoming_left=a, incoming_right=b), dict(incoming_left=put(a, 0), incoming_right=b)),
                    ('message', dict(incoming_left=BoundaryMessage(message, dot=dot)),
                     dict(incoming_left=BoundaryMessage(put(message, 1), dot=put(dot, 1))))):
                for chunk_ndim in (None, 1):
                    with self.subTest(make=make.__name__, ends=label, chunk_ndim=chunk_ndim):
                        plain = self.call('apply', tail, order, want, arrays, **ends)
                        got = self.call('apply', tail, order, want, self.put(self.four, axes, arrays), mesh=self.four,
                                        chunk_ndim=chunk_ndim, **on_devices)
                        for name, x, y in zip(want, got, plain):
                            self.assert_agree(x, y, name, split_at(self.four, None if name == 'g' else 1))
            with self.subTest(make=make.__name__, ends='open'):
                some = {name: value for name, value in arrays.items() if name not in ('y', 'full_weight')}
                plain = self.call('apply', tail, order, ('z', 'mu'), some, incoming_right='open')
                got = self.call('apply', tail, order, ('z', 'mu'), self.put(self.four, axes, some), incoming_right='open',
                                mesh=self.four)
                self.assert_agree(got, plain, 'open')


class TestNoSampleMoves(OnDevices):

    def test_no_gather_in_the_program(self):
        """The compiled program adds up the sums (an all-reduce) and has no other exchange between devices."""
        for make in MAKERS:
            for kind in KINDS:
                case, tail, order, axes, arrays = self.case(make, kind, '_manifold')
                placed = self.put(self.four, axes, arrays)
                for chunk_ndim in (None, 1) if kind == 'entries' else (1,):
                    run = lambda arrays: self.call(kind, tail, order, ('f', 'g', 'JtJp', 'Kp', 'mu', 'z'), arrays,
                                                   mesh=self.four, chunk_ndim=chunk_ndim)
                    with self.subTest(make=make.__name__, kind=kind, chunk_ndim=chunk_ndim):
                        text = jax.jit(run).lower(placed).compile().as_text()
                        self.assertIn('all-reduce', text)
                        for exchange in ('all-gather', 'all-to-all', 'collective-permute'):
                            self.assertNotIn(exchange, text)

    def test_an_array_laid_out_otherwise_is_refused_by_name(self):
        for make in MAKERS:
            case, tail, order, axes, arrays = self.case(make, 'probe', '_manifold', (4, 4))
            placed = self.put(self.four, axes, arrays)
            mu, = self.call('probe', tail, order, ('mu',), arrays)
            run = lambda **changes: self.call('probe', tail, order, ('f', 'g'), dict(placed, **changes), mesh=self.four)
            put = lambda value, axis: self.place(self.four, value, axis)
            on_one = lambda value: jax.tree_util.tree_map(jnp.asarray, value)
            W = axes['sample']
            for what, name, changes in (
                    ('numpy', r'sample', dict(sample=arrays['sample'])),
                    ('on one device', r'sample', dict(sample=on_one(arrays['sample']))),
                    ('split along the second sample axis', r'y', dict(y=put(arrays['y'], W + 1))),
                    ('a copy on every device', r'full_weight', dict(full_weight=put(arrays['full_weight'], None))),
                    ('split over two devices', r'y', dict(y=self.place(self.two, arrays['y'], W))),
                    ('held, on one device', r"held\['mu'\]", dict(held=HeldVariables(mu=on_one(mu)))),
                    ('one vector per sample', r'incoming_left', dict(incoming_left=jnp.ones((4, 4) + tis.C + (case.ends['left'][0],))))):
                with self.subTest(make=make.__name__, what=what), self.assertRaisesRegex(ValueError, ': ' + name + '.*device_put'):
                    run(**changes)

    def test_a_weight_of_one_sample_split_along_the_next_axis(self):
        case, tail, order, axes, arrays = self.case(uniform_case, 'apply', '_manifold', (4, 4))
        weight = arrays['full_weight'][:, :1]
        placed = self.put(self.four, axes, arrays)
        with self.assertRaisesRegex(ValueError, 'full_weight.*same on every device'):
            self.call('apply', tail, order, ('f',), dict(placed, full_weight=jax.device_put(weight, split_at(self.four, 2))),
                      mesh=self.four)

    def test_a_mesh_that_does_not_fit(self):
        for W in ((6, 2), ()):
            case, tail, order, axes, arrays = self.case(tis.ragged_case, 'probe', '_manifold', W)
            with self.subTest(W=W), self.assertRaisesRegex(ValueError, 'evenly over its 4 devices'):
                self.call('probe', tail, order, ('f',), arrays, mesh=self.four)
        with self.assertRaisesRegex(TypeError, 'mesh'):
            self.call('probe', tail, order, ('f',), arrays, mesh=4)

    def test_a_second_eager_call_traces_nothing(self):
        case, tail, order, axes, arrays = self.case(uniform_case, 'probe', '_manifold')
        placed = self.put(self.four, axes, arrays)
        run = lambda: self.call('probe', tail, order, ('f', 'g'), placed, mesh=self.four, chunk_ndim=1)
        run()
        with unittest.mock.patch.object(sv, '_on_part', side_effect=AssertionError('traced again')):
            run()


@unittest.skipUnless(common.jax_available, 'jax not available')
class TestAnOlderJax(unittest.TestCase):

    def test_a_jax_without_pcast_is_refused(self):
        with unittest.mock.patch.object(jax, 'lax', object()), self.assertRaisesRegex(NotImplementedError, 'newer jax'):
            sv._check_mesh(Mesh(np.array(jax.devices()[:1]), ('w',)), (4,))


class TestAFit(OnDevices):

    def split_batch(self, layer, batch, mesh):
        m = len(batch.order)
        lead = layer == 'uniform'
        W = dict(sample=m + lead, y=m + (lead and batch.kind == 'probe'), full_weight=m + (lead and batch.kind == 'probe'))
        put = lambda value, axis: jax.tree_util.tree_map(lambda a: jax.device_put(jnp.asarray(a), split_at(mesh, axis)), value)
        return tp.dc.replace(batch, **{name: put(getattr(batch, name), axis) for name, axis in W.items()
                                       if getattr(batch, name) is not None})

    def test_newton_cg(self):
        """A batch split over the devices, the mesh in the plan: the steps of the plain numpy fit, Gauss-Newton and exact."""
        for layer, kind, hessian, use_jit in (
                ('ragged', 'probe', 'exact', True), ('uniform', 'probe', 'gauss_newton', True), ('uniform', 'apply', 'exact', True),
                ('ragged', 'entries', 'gauss_newton', True), ('ragged', 'apply', 'exact', False), ('uniform', 'entries', 'exact', False)):
            with self.subTest(layer=layer, kind=kind, hessian=hessian, use_jit=use_jit):
                np.random.seed(0)
                target, x = tp.point(), tp.point()
                batch, x = tp.on_layer(layer, tp.batch_of(kind, 32, target, noise=0.05, **tp.weights_of(kind, 32)), x)
                batch = batch.chunked(4)                                                             # W = (8, 4)
                fit = lambda batch, **options: optimizers.newton_cg(t3m.MANIFOLD, batch, x, max_newton=2, hessian=hessian, **options)
                want, expected = fit(batch)
                got, stats = fit(self.split_batch(layer, batch, self.four), use_jit=use_jit,
                                 plan=fitting.Plan(chunk_ndim=1, mesh=self.four))
                for a, b in ((got.to_dense(), want.to_dense()), (stats['losses'], expected['losses'])):
                    self.assertLess(np.linalg.norm(np.asarray(a) - b), 1e-8 * np.linalg.norm(b))

    def test_what_a_model_holds_stays_on_its_device(self):
        batch, x = tp.on_layer('uniform', tp.batch_of('probe', 32, tp.point()), tp.point())
        model = fitting.local_model(t3m.MANIFOLD, self.split_batch('uniform', batch, self.four), x, plan=fitting.Plan(mesh=self.four))
        held = model.backend.held
        self.assertEqual(held.keys(), fitting.Plan().hold)
        for name in held:
            self.assertTrue(split_at(self.four, 2).is_equivalent_to(held[name].sharding, held[name].ndim), name)


if __name__ == '__main__':
    unittest.main()
