"""K7 part ABC reviewer (Claude), 2026-12-05: the public methods of the uniform frontend classes, to compare with FRONTEND.
   PYTHONPATH=TREE python -B c_enum.py"""
import inspect, sys
import t3toolbox.uniform_tucker_tensor_train as ut3, t3toolbox.uniform_manifold as um, t3toolbox.fitting as fitting
import t3toolbox.uniform_frame_variations_format as ubv, t3toolbox.optimizers as fopt
import t3toolbox
for cls in (ut3.UniformTuckerTensorTrain, ut3.PackedVectors, um.UT3Tangent, ubv.UT3Frame, ubv.UT3Variations,
            fitting.LocalModel, fitting.LeastSquaresBatch, type(um.UNIFORM_MANIFOLD), type(um.UNIFORM_COREWISE)):
    names = [n for n, v in vars(cls).items() if not n.startswith('_')]
    print(cls.__module__ + '.' + cls.__name__, ':', ' '.join(sorted(names)))
for mod in (fitting, fopt, um, ut3):
    print(mod.__name__, 'functions:', ' '.join(sorted(n for n, v in vars(mod).items() if inspect.isfunction(v) and v.__module__ == mod.__name__ and not n.startswith('_'))))
