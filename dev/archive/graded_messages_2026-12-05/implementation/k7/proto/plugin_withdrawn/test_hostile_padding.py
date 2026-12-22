# K7 DESIGN PROTOTYPE, revision 1 (dev/ only): the plugin's own test, as the build would write it in
# tests/test_hostile_padding.py. Run on a scratch copy with the plugin installed from conftest.py:
#   PYTHONPATH=<tree> python -B -m pytest -q -p no:cacheprovider tests/test_hostile_padding.py
"""The hostile default's own test (``_hostile_padding.py``): that it runs, that its junk lands in every padded slot,
that it cannot turn itself off silently, that nothing in the library bypasses it, and that its switch and opt-out
work. A broken guard must fail here, not look like a green suite."""
import inspect
import os
import subprocess
import sys
import types
import unittest
import unittest.mock

import numpy as np

import _hostile_padding as hp
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_frame_variations_format as ufvf
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.ut3_sampling as ut3s
import t3toolbox.backend.uniform_fitting as uf
from t3toolbox.backend.fitting import LeastSquaresBatch

SHAPE, W = (4, 5, 3), (6,)
ON = hp._MODE != 'off'


def _ragged(seed=0):
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
    rng = np.random.default_rng(seed)
    return x, [rng.standard_normal(W + (n,)) for n in SHAPE]


def _pad_of_point(ux):
    fam = hp.families(ux.data)
    return [(ux.data[0], hp.real(ux.data[0].shape, hp.SPEC['B'], fam)),
            (ux.data[1], hp.real(ux.data[1].shape, hp.SPEC['G'], fam))]


@unittest.skipUnless(ON, 'T3TOOLBOX_HOSTILE_PADDING=off: the plugin is installed but does nothing')
class TestTheJunkLands(unittest.TestCase):
    """Layer 1: what a test makes has junk in every padded slot, finite in cores and inf, -inf, nan in data, and its
    real slots are the library's, bitwise."""

    def test_a_point_from_t3(self):
        x, _ = _ragged()
        junk = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
        with hp.canonical_padding('canonical output: the reference of the junk'):
            clean = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
        for (a, real), (b, _) in zip(_pad_of_point(junk), _pad_of_point(clean)):
            self.assertTrue(np.array_equal(a[real], b[real]))
            self.assertTrue(np.all(a[~real] != 0) and np.all(np.isfinite(a[~real])))
            self.assertTrue(np.all(b[~real] == 0))

    def test_packed_data(self):
        _, ww = _ragged()
        for name, make in (('pack_vectors', lambda: packing.pack_vectors(ww, N=7)),
                           ('PackedVectors.pack', lambda: ut3.PackedVectors.pack(ww, N=7).array),
                           ('pack_batch', lambda: uf.pack_batch(LeastSquaresBatch('probe', (), tuple(ww), tuple(ww)),
                                                                 N=7).y)):
            with self.subTest(name=name):
                a = make()
                real = hp.edge(a.shape, SHAPE)
                pad = a[~real]
                self.assertTrue(np.all(~(pad == 0)))                        # nan != 0: every slot has junk
                self.assertTrue(np.isnan(pad).any() and np.isposinf(pad).any() and np.isneginf(pad).any())
                self.assertTrue(np.array_equal(a[real], packing.pack_vectors.__hostile_padding_original__(
                    ww, N=7)[real]))

    def test_the_library_calling_a_wrapped_function_gets_zeros(self):
        """``PackedVectors.pack`` calls ``packing.pack_vectors`` from the library: junk is written once, by the
        outer wrapper, never by the inner (the library's own call stays canonical)."""
        _, ww = _ragged()
        before = dict(hp.STATS)
        ut3.PackedVectors.pack(ww)
        made = {k: v - before.get(k, 0) for k, v in hp.STATS.items() if k[0] == 'made' and v != before.get(k, 0)}
        self.assertEqual(made, {('made', 'uniform_tucker_tensor_train.PackedVectors.pack'): 1})


@unittest.skipUnless(ON, 'T3TOOLBOX_HOSTILE_PADDING=off')
class TestTheDoor(unittest.TestCase):
    """Layer 2: the engine receives inf and nan in every padded slot of every input, whatever its caller made."""

    def test_the_engine_sees_junk_in_every_padded_slot(self):
        x, ww = _ragged()
        with hp.canonical_padding('canonical output: the door alone, on canonical inputs'):
            ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
            pww = packing.pack_vectors(ww, N=7)
        name, seen = 'backend.sampling_variables.sampling_variables', {}
        adapter = hp.ADAPTERS[name]

        def spy(arguments):                                  # what the door hands the engine
            seen.update(adapter(arguments))
            return seen
        with unittest.mock.patch.dict(hp.ADAPTERS, {name: spy}):
            out = ut3s.ut3_probe(ux.data, pww)
        with hp.canonical_padding('negative control: the reference call, without the door'):
            self.assertTrue(np.array_equal(out, ut3s.ut3_probe(ux.data, pww)))
        fam = hp.families(seen['frame'])
        for k, store in enumerate('BG'):
            a, real = seen['frame'][k], hp.real(seen['frame'][k].shape, hp.SPEC[store], fam)
            with self.subTest(store=store):
                self.assertTrue(np.array_equal(a[real], ux.data[k][real]))
                self.assertTrue(np.all(~np.isfinite(a[~real])))
        sample = seen['sample']
        self.assertTrue(np.all(~np.isfinite(sample[~hp.edge(sample.shape, SHAPE)])))

    def test_a_broken_door_fails_the_call_naming_the_plugin(self):
        """B1: the adapter raising on a well-formed call is the test's failure, in the plugin's words."""
        x, ww = _ragged()
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        pww = packing.pack_vectors(ww)
        name = 'backend.sampling_variables.sampling_variables'
        with unittest.mock.patch.dict(hp.ADAPTERS, {name: unittest.mock.Mock(side_effect=KeyError('broken'))}):
            with self.assertRaisesRegex(hp.HostilePaddingError, r'^tests/_hostile_padding\.py: the door of %s could '
                                        r'not write junk into a call that the library accepts' % name):
                ut3s.ut3_probe(ux.data, pww)

    def test_a_broken_door_on_a_call_the_library_refuses_is_the_librarys_refusal(self):
        x, ww = _ragged()
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        name = 'backend.sampling_variables.sampling_variables'
        with unittest.mock.patch.dict(hp.ADAPTERS, {name: unittest.mock.Mock(side_effect=KeyError('broken'))}):
            with self.assertRaisesRegex(ValueError, '^sampling_variables: unknown sampling kind'):
                sv.sampling_variables('nonsense', ux.data, packing.pack_vectors(ww), ('z',))


class TestNothingBypassesTheWrappers(unittest.TestCase):
    """S3: no loaded module of the library holds an unwrapped original under any name (a ``from ... import f`` made
    before the install would send its module's calls around the door)."""

    @staticmethod
    def holders(originals, modules):
        found = []
        for mname, module in modules:
            spaces = [('', vars(module))] + [(c.__name__ + '.', vars(c)) for c in vars(module).values()
                                              if inspect.isclass(c) and c.__module__ == mname]
            for prefix, space in spaces:
                for attr, value in space.items():
                    values = [value.__func__] if isinstance(value, (staticmethod, classmethod)) else [value]
                    if isinstance(value, dict):
                        values += list(value.values())
                    elif isinstance(value, (tuple, list, set, frozenset)):
                        values += list(value)
                    for v in values:
                        for oname, original in originals.items():
                            if v is original:
                                found.append('%s.%s%s holds %s' % (mname, prefix, attr, oname))
        return found

    def library(self):
        return [(n, m) for n, m in list(sys.modules.items()) if n.split('.')[0] == 't3toolbox' and m is not None]

    def test_every_original_is_wrapped_everywhere(self):
        self.assertGreaterEqual(len(hp.ORIGINALS), 20)                          # installed
        self.assertEqual(self.holders(hp.ORIGINALS, self.library()), [])

    def test_the_scan_finds_a_binding_by_name(self):
        fake = types.ModuleType('t3toolbox._a_module_that_imports_by_name')
        fake.sampling_variables = hp.ORIGINALS['backend.sampling_variables.sampling_variables']
        self.assertEqual(self.holders(hp.ORIGINALS, [(fake.__name__, fake)]),
                         ['t3toolbox._a_module_that_imports_by_name.sampling_variables holds '
                          'backend.sampling_variables.sampling_variables'])

    def test_its_table_is_its_own(self):
        source = inspect.getsource(hp)
        self.assertNotIn('_UNIFORM_MASKS', source)
        self.assertNotIn('_SIZE_MASKS', source)


class TestTheSwitchAndTheOptOut(unittest.TestCase):

    def run_python(self, mode, code):
        env = dict(os.environ, T3TOOLBOX_HOSTILE_PADDING=mode, PYTHONPATH=os.pathsep.join(sys.path))
        return subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=300)

    def test_off_finite_and_a_typo(self):
        code = 'import _hostile_padding as h; h.install(); print(h.header()); print(h._on())'
        off = self.run_python('off', code)
        self.assertEqual(off.stdout.splitlines()[-1], 'False')
        self.assertTrue(off.stdout.startswith('hostile padding: OFF'))
        finite = self.run_python('finite', code + '; import numpy as np; '
                                 'print(bool(np.isfinite(h._junk((50,), "hostile", np.dtype("float64"))).all()))')
        self.assertEqual(finite.stdout.splitlines()[-1], 'True')
        typo = self.run_python('of', code)
        self.assertIn("ValueError: T3TOOLBOX_HOSTILE_PADDING is one of ('on', 'finite', 'off'); got 'of'", typo.stderr)

    def test_the_report_header_says_the_mode(self):
        self.assertTrue(hp.pytest_report_header(None).startswith('hostile padding: ' + ('ON' if ON else 'OFF')))

    @unittest.skipUnless(ON, 'T3TOOLBOX_HOSTILE_PADDING=off')
    def test_the_opt_out_as_a_block_and_as_a_decorator(self):
        x, _ = _ragged()

        @hp.canonical_padding('canonical output: the decorator form')
        def made():
            return ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
        for name, ux in (('decorator', made()), ('after it', None)):
            if ux is None:
                ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
                self.assertTrue(any(np.any(a[~r] != 0) for a, r in _pad_of_point(ux)), name)
            else:
                self.assertTrue(all(np.all(a[~r] == 0) for a, r in _pad_of_point(ux)), name)

    def test_a_reason_of_no_category_is_refused(self):
        for reason in ('because', 'canonical output:', 'canonical output:  ', 'Canonical output: x'):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, '^canonical_padding: the reason starts with one of'):
                    hp.canonical_padding(reason)

    @unittest.skipUnless(ON, 'T3TOOLBOX_HOSTILE_PADDING=off')
    def test_the_same_node_id_gives_the_same_junk(self):
        saved = list(hp._TEST)
        try:
            draws = []
            for node in ('a::b', 'a::b', 'a::c'):
                hp._TEST[:] = [node, 0]
                draws.append(hp._junk((8,), 'finite', np.dtype('float64')))
            self.assertTrue(np.array_equal(draws[0], draws[1]))
            self.assertFalse(np.array_equal(draws[0], draws[2]))
        finally:
            hp._TEST[:] = saved
