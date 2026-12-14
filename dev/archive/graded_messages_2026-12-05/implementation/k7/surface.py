"""K7 design: the public surface the meta-test would enumerate, on a tree (PYTHONPATH). Prints every name, by source."""
import inspect
import importlib

MODULES = ['t3toolbox.backend.ut3_sampling', 't3toolbox.backend.utv_sampling', 't3toolbox.backend.sampling_variables',
           't3toolbox.backend.data_preparation', 't3toolbox.backend.packing', 't3toolbox.backend.uniform_fitting',
           't3toolbox.backend.fitting', 't3toolbox.backend.jets', 't3toolbox.fitting', 't3toolbox.optimizers']
CLASSES = [('t3toolbox.uniform_tucker_tensor_train', 'UniformTuckerTensorTrain'),
           ('t3toolbox.uniform_tucker_tensor_train', 'PackedVectors'),
           ('t3toolbox.uniform_manifold', 'UT3Tangent'),
           ('t3toolbox.uniform_manifold', 'UniformManifoldGeometry'),
           ('t3toolbox.uniform_manifold', 'UniformCorewiseGeometry'),
           ('t3toolbox.fitting', 'LeastSquaresBatch'), ('t3toolbox.fitting', 'LocalModel'),
           ('t3toolbox.backend.fitting', 'LeastSquaresBatch'), ('t3toolbox.backend.fitting', 'LeastSquaresOracle'),
           ('t3toolbox.backend.geometry', 'UniformManifoldGeometryOps'),
           ('t3toolbox.backend.geometry', 'UniformCorewiseGeometryOps'),
           ('t3toolbox.backend.optimizers', 'LocalModel')]
total = 0
for m in MODULES:
    mod = importlib.import_module(m)
    names = [n for n in mod.__all__]
    total += len(names)
    print('%s (%d): %s' % (m, len(names), ' '.join(names)))
for m, c in CLASSES:
    cls = getattr(importlib.import_module(m), c, None)
    if cls is None:
        print('%s.%s: MISSING' % (m, c)); continue
    names = [n for n, v in vars(cls).items() if not n.startswith('_') and (callable(v) or isinstance(v, (property, classmethod, staticmethod)) or hasattr(v, '__get__'))]
    total += len(names)
    print('%s.%s (%d): %s' % (m, c, len(names), ' '.join(names)))
print('total', total)
