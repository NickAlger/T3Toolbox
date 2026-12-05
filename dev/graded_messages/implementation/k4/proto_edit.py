#!/usr/bin/env python3
"""K4's MEASURING prototype (not the build): the central changes of K4 applied to a scratch copy of the tree.

    git archive HEAD t3toolbox tests examples docs pyproject.toml README.md | tar -x -C DIR
    python3 proto_edit.py DIR

What it does: PackedVectors (k4/proto_packed_vectors.py.txt) in uniform_tucker_tensor_train, exported at the top level;
every uniform frontend sampling method (UniformTuckerTensorTrain, UT3Tangent) takes a PackedVectors (ww, c, scales) or
one index array, compares the mode sizes and N, passes .array, wraps a probe-type result; _check_sample and _as_index
deleted; the frontend LeastSquaresBatch (k4/proto_batch.py.txt) in t3toolbox.fitting, prepare_batch refusing the
backend batch and handing over .data, _is_packed deleted; the LocalModel's batch, residual and jacobian; the
optimizers' _frontend_draw a hand-over; the translation building the frontend batch and packing it for a uniform x0.
Each replacement is asserted to occur exactly once. The texts are placeholders (k4/prose_edits.md has the real ones).
"""
import os
import re
import sys

ROOT = os.path.abspath(sys.argv[1])
HERE = os.path.dirname(os.path.abspath(__file__))


def read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


def write(rel, text):
    with open(os.path.join(ROOT, rel), 'w') as f:
        f.write(text)


def sub(text, old, new, count=1):
    n = text.count(old)
    assert n == count, (n, old[:200])
    return text.replace(old, new)


def method_span(text, name, start=0):
    m = re.search(r'\n    def %s\(' % re.escape(name), text[start:])
    assert m, name
    a = start + m.start()
    nxt = re.search(r'\n    (def |@)', text[a + 10:])
    b = a + 10 + nxt.start() if nxt else len(text)
    return a, b


def edit_method(text, name, pairs, cls_marker=None):
    start = text.index(cls_marker) if cls_marker else 0
    a, b = method_span(text, name, start)
    body = text[a:b]
    for old, new in pairs:
        body = sub(body, old, new)
    return text[:a] + body + text[b:]


# ---------------------------------------------------------------- uniform_tucker_tensor_train
p = 't3toolbox/uniform_tucker_tensor_train.py'
t = read(p)
t = sub(t, 'import typing as typ\nimport numpy as np\n', 'import numbers\nimport typing as typ\nimport numpy as np\n')
t = sub(t, 'import t3toolbox.backend.packing as packing\n',
        'import t3toolbox.backend.packing as packing\nimport t3toolbox.backend.contractions as contractions\n')
t = sub(t, "__all__ = [\n    'UT3Masks',\n", "__all__ = [\n    'PackedVectors',\n    'UT3Masks',\n")
a = t.index('def _check_sample(')
b = t.index('@dataclass(frozen=True, eq=False)  # eq=False -> the mixin')
t = t[:a] + open(os.path.join(HERE, 'proto_packed_vectors.py.txt')).read() + '\n\n' + t[b:]
U = 'UniformTuckerTensorTrain.'
IDX = ("        index = t3._as_index(index)\n        _check_sample('entries', (), index, self.shape)\n",
       "        index = _require_index_array(index, '%s%s')\n")
for name in ('entries', 'entries_corewise_transpose', 'entries_corewise_tangent', 'entries_corewise_hessian'):
    t = edit_method(t, name, [(IDX[0], IDX[1] % (U, name))], 'class UniformTuckerTensorTrain(')
for name in ('apply', 'apply_corewise_transpose', 'apply_corewise_tangent', 'apply_corewise_hessian'):
    t = edit_method(t, name, [("        _check_sample('apply', order, ww, self.shape)\n",
                               "        ww = _require_packed(ww, 'ww', '%s%s', self.shape, self.N, order)\n" % (U, name))],
                    'class UniformTuckerTensorTrain(')
WW = "        _check_sample('probe', order, ww, self.shape)\n"
t = edit_method(t, 'probe', [(WW, "        ww = _require_packed(ww, 'ww', '%sprobe', self.shape, self.N, order)\n" % U),
                             ('        return ut3_sampling.ut3_probe(self.data, ww, order=order)',
                              '        return PackedVectors(ut3_sampling.ut3_probe(self.data, ww, order=order), self.shape)')],
                'class UniformTuckerTensorTrain(')
t = edit_method(t, 'probe_corewise_tangent', [
    (WW, "        ww = _require_packed(ww, 'ww', '%sprobe_corewise_tangent', self.shape, self.N, order)\n" % U),
    ('        return ut3_sampling.ut3_probe_corewise_tangent(self.data, ww, core_directions, order=order)',
     '        return PackedVectors(ut3_sampling.ut3_probe_corewise_tangent(self.data, ww, core_directions, order=order),\n'
     '                             self.shape)')], 'class UniformTuckerTensorTrain(')
for name in ('probe_corewise_transpose', 'probe_corewise_hessian'):
    t = edit_method(t, name, [(WW, "        ww = _require_packed(ww, 'ww', '%s%s', self.shape, self.N, order)\n"
                                   "        c = _require_packed(c, 'c', '%s%s', self.shape, self.N)\n" % (U, name, U, name))],
                    'class UniformTuckerTensorTrain(')
t = edit_method(t, 'unscale_coordinates', [
    ('        data_preparation.check_coordinate_scales(scales, self.shape)\n',
     "        scales = _require_packed(scales, 'scales', '%sunscale_coordinates', self.shape, self.N)\n"
     "        if scales.ndim != 2:\n"
     "            raise ValueError('%sunscale_coordinates: scales has shape %%s; one scale per coordinate, packed '\n"
     "                             '(d, N)' %% (tuple(scales.shape),))\n" % (U, U))], 'class UniformTuckerTensorTrain(')
t = sub(t, "        >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x_fitted).unscale_coordinates(scales)\n",
        "        >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x_fitted).unscale_coordinates(ut3.PackedVectors.pack(scales))\n")
t = sub(t, "    jax.tree_util.register_pytree_node(\n        UniformTuckerTensorTrain,\n",
        "    jax.tree_util.register_pytree_node(\n        PackedVectors,\n        lambda v: ((v.array,), v.mode_sizes),\n"
        "        lambda aux, children: PackedVectors(children[0], aux),\n    )\n"
        "    jax.tree_util.register_pytree_node(\n        UniformTuckerTensorTrain,\n")
assert '_check_sample' not in t and '_as_index' not in t, 'left'
write(p, t)

# ---------------------------------------------------------------- uniform_manifold
p = 't3toolbox/uniform_manifold.py'
t = read(p)
V = 'UT3Tangent.'
t = edit_method(t, 'probe', [
    ("        ut3._check_sample('probe', order, ww, self.shape)\n",
     "        ww = ut3._require_packed(ww, 'ww', '%sprobe', self.shape, self.frame.N, order)\n" % V),
    ('        return utv_sampling.utv_probe(self.frame.data, self.variations.data, ww, order=order)',
     '        return ut3.PackedVectors(utv_sampling.utv_probe(self.frame.data, self.variations.data, ww, order=order),\n'
     '                                 self.shape)')], 'class UT3Tangent(')
t = edit_method(t, 'apply', [("        ut3._check_sample('apply', order, ww, self.shape)\n",
                              "        ww = ut3._require_packed(ww, 'ww', '%sapply', self.shape, self.frame.N, order)\n" % V)],
                'class UT3Tangent(')
t = edit_method(t, 'entries', [("        index = t3._as_index(index)\n        ut3._check_sample('entries', (), index, self.shape)\n",
                                "        index = ut3._require_index_array(index, '%sentries')\n" % V)], 'class UT3Tangent(')
t = edit_method(t, 'probe_transpose', [
    ("        ut3._check_sample('probe', order, ww, frame.shape)\n",
     "        ww = ut3._require_packed(ww, 'ww', '%sprobe_transpose', frame.shape, frame.N, order)\n"
     "        c = ut3._require_packed(c, 'c', '%sprobe_transpose', frame.shape, frame.N)\n" % (V, V))], 'class UT3Tangent(')
t = edit_method(t, 'apply_transpose', [
    ("        ut3._check_sample('apply', order, ww, frame.shape)\n",
     "        ww = ut3._require_packed(ww, 'ww', '%sapply_transpose', frame.shape, frame.N, order)\n" % V)], 'class UT3Tangent(')
t = edit_method(t, 'entries_transpose', [
    ("        index = t3._as_index(index)\n        ut3._check_sample('entries', (), index, frame.shape)\n",
     "        index = ut3._require_index_array(index, '%sentries_transpose')\n" % V)], 'class UT3Tangent(')
assert '_check_sample' not in t and '_as_index' not in t
write(p, t)

# ---------------------------------------------------------------- tucker_tensor_train: _as_index deleted
p = 't3toolbox/tucker_tensor_train.py'
t = read(p)
a = t.index('def _as_index(')
b = t.index('def _sample_shape(')
t = t[:a] + t[b:]
write(p, t)

# ---------------------------------------------------------------- the top level
p = 't3toolbox/__init__.py'
t = read(p)
t = sub(t, 'from t3toolbox.uniform_tucker_tensor_train import (\n',
        'from t3toolbox.uniform_tucker_tensor_train import (\n    PackedVectors,\n')
t = sub(t, "    'UniformTuckerTensorTrain',\n", "    'UniformTuckerTensorTrain',\n    'PackedVectors',\n")
write(p, t)

# ---------------------------------------------------------------- fitting: the frontend batch, prepare_batch, LocalModel
p = 't3toolbox/fitting.py'
t = read(p)
t = sub(t, 'from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch   # one class each, both tiers\n',
        'from t3toolbox.backend.fitting import LeastSquaresOracle   # one oracle class for both tiers\n')
a = t.index('def _is_packed(batch)')
b = t.index('def check_given_frame(')
t = t[:a] + t[b:]
anchor = 'def rescale_coordinates(\n'
t = sub(t, anchor, open(os.path.join(HERE, 'proto_batch.py.txt')).read() + '\n\n' + anchor)
t = edit_method(t, 'batch', [("        return self.backend.batch\n",
                              "        b = self.backend.batch\n"
                              "        if not isinstance(b, fb.LeastSquaresBatch):\n"
                              "            return b\n"
                              "        sizes = tuple(self.frame.shape) if _is_uniform_frame(self.frame) else None\n"
                              "        return LeastSquaresBatch._from_data(b, sizes)\n")], 'class LocalModel:')
t = edit_method(t, 'residual', [("        return self.backend.residual\n",
                                 "        return self._per_mode(self.backend.residual)\n")], 'class LocalModel:')
t = edit_method(t, 'jacobian', [("        return self.backend.jacobian(self._coordinates(p))\n",
                                 "        return self._per_mode(self.backend.jacobian(self._coordinates(p)))\n")],
                'class LocalModel:')
t = sub(t, "    def _tangent(self, raw):                     # raw backend coordinates -> a tangent at frame\n",
        "    def _per_mode(self, value):                  # a probe object on a uniform frame: a PackedVectors\n"
        "        b = self.backend.batch\n"
        "        if (_is_uniform_frame(self.frame) and isinstance(b, fb.LeastSquaresBatch) and b.kind == 'probe'\n"
        "                and is_ndarray(value)):\n"
        "            return ut3.PackedVectors(value, tuple(self.frame.shape))\n"
        "        return value\n\n"
        "    def _tangent(self, raw):                     # raw backend coordinates -> a tangent at frame\n")
write(p, t)

# ---------------------------------------------------------------- optimizers: the hand-over; the translation packs
p = 't3toolbox/optimizers.py'
t = read(p)
t = sub(t, 'from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch\n',
        'from t3toolbox.backend.fitting import LeastSquaresOracle\nfrom t3toolbox.fitting import LeastSquaresBatch\n')
t = sub(t, """    if draw is None:
        return draw
    uniform = isinstance(x0, ut3.UniformTuckerTensorTrain)

    def checked(rng):
        drawn = draw(rng)
        _same_kind_and_order(batch, drawn, 'the batch a draw returned')
        return _fitting.prepare_batch(drawn, x0, check=False) if uniform else drawn
    return checked""", """    if draw is None:
        return draw

    def checked(rng):
        drawn = draw(rng)
        _same_kind_and_order(batch, drawn, 'the batch a draw returned')
        return _fitting.prepare_batch(drawn, x0, check=False)
    return checked""")
# _old_draw: pack each batch for a uniform x0 (N given)
t = sub(t, "def _old_draw(draw, kind, shape, order, weight, scale, who, stack_shape=()):",
        "def _old_draw(draw, kind, shape, order, weight, scale, who, stack_shape=(), N=None):")
t = sub(t, "        return dc.replace(b, minibatch_scale=scale)\n    return new_draw",
        "        b = dc.replace(b, minibatch_scale=scale)\n        return b if N is None else b.pack(N=N)\n    return new_draw")
t = sub(t, "    oracle, batch = _old_fit(a['kind'], a['sample'], a['data'], shape, a['order'], a['weight'], name, stack)\n",
        "    oracle, batch = _old_fit(a['kind'], a['sample'], a['data'], shape, a['order'], a['weight'], name, stack)\n"
        "    N = x0.N if isinstance(x0, ut3.UniformTuckerTensorTrain) else None\n"
        "    if N is not None:\n"
        "        batch = batch.pack(N=N)\n")
t = sub(t, "                             stack)\n        new_kw.update(draw=draw",
        "                             stack, N)\n        new_kw.update(draw=draw")
t = sub(t, "        _, val_batch = _old_fit(a['kind'], a['val_sample'], a['val_data'], shape, a['order'], None, name, stack)\n",
        "        _, val_batch = _old_fit(a['kind'], a['val_sample'], a['val_data'], shape, a['order'], None, name, stack)\n"
        "        if N is not None:\n"
        "            val_batch = val_batch.pack(N=N)\n")
write(p, t)
print('proto_edit: done', ROOT)
