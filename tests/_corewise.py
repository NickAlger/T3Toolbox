'''Test helpers for the corewise sampling methods: a direction given as arrays, wrapped as the corewise tangent of the
receiver's layer.'''
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.corewise_vectors as cv


def direction(x, arrays):
    '''The corewise tangent of ``x``'s layer holding ``arrays``: ragged core tuples ``(dB, dG)``, or on the uniform layer
    the two supercores (with ``x``'s mode sizes and masks).'''
    if isinstance(arrays, (cv.T3CorewiseTangent, cv.UT3CorewiseTangent)):
        return arrays
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        return cv.UT3CorewiseTangent((arrays[0], arrays[1]), x.shape, x.masks)
    return cv.T3CorewiseTangent(arrays)


