"""K7 revision 1 (m1): a measuring plugin, loaded beside the design's plugin (``-p m1_variant``), that ALSO puts
layer-1 junk where the design's rule leaves it out, to see which tests that costs: the direct constructors
(``UniformTuckerTensorTrain(...)``, ``UT3Frame(...)``, ``UT3Variations(...)``, ``UT3Tangent(...)``,
``PackedVectors(...)``, called from a file of ``tests/``) and the operations on a uniform input
(``UT3Frame.from_ut3``, ``ufv_conversions.ut3_corewise_frame``, both ``ut3_orthogonal_representations``).
``K7_M1=constructors`` wraps the first group only, ``operations`` the second, ``both`` (default) both.
Not the design; only a measurement."""
import dataclasses
import os
import sys


def pytest_configure(config):
    import _hostile_padding as hp
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.uniform_frame_variations_format as ubv
    import t3toolbox.uniform_manifold as um
    import t3toolbox.backend.ufv_conversions as ufc
    which = os.environ.get('K7_M1', 'both')
    STATS = hp.STATS

    def from_tests():
        return sys._getframe(2).f_code.co_filename.startswith(hp._TESTS_DIR)

    def set_fields(obj, new):
        for name, value in new.items():
            object.__setattr__(obj, name, value)
        obj.__dict__.pop('data', None)                                   # a cached .data of the old arrays

    def point(self):
        j = hp._point(self)
        set_fields(self, dict(tucker_supercore=j.tucker_supercore, tt_supercore=j.tt_supercore))

    def frame(self):
        j = hp._frame(self)
        set_fields(self, {f: getattr(j, f) for f in ('down_tucker_supercore', 'up_tt_supercore', 'left_tt_supercore',
                                                     'right_tt_supercore')})

    def variations(self):
        j = hp._variations(self)
        set_fields(self, dict(tucker_variations=j.tucker_variations, tt_variations=j.tt_variations))

    def tangent(self):                           # the reviewer's tool's choice: the tangent's own frame and
        j = hp._tangent(self)                    # variations re-junked, whoever made them
        set_fields(self, dict(frame=j.frame, variations=j.variations))

    def packed(self):
        set_fields(self, dict(array=hp._packed_vectors(self).array))

    if which in ('both', 'constructors'):
        for cls, post in ((ut3.UniformTuckerTensorTrain, point), (ubv.UT3Frame, frame),
                          (ubv.UT3Variations, variations), (ut3.PackedVectors, packed), (um.UT3Tangent, tangent)):
            original = cls.__init__

            def init(self, *a, _original=original, _post=post, _name=cls.__name__, **k):
                _original(self, *a, **k)
                if hp._on() and from_tests():
                    STATS[('m1', _name)] = STATS.get(('m1', _name), 0) + 1
                    _post(self)
            cls.__init__ = init
    if which in ('both', 'operations'):
        raw = ubv.UT3Frame.__dict__['from_ut3']
        ubv.UT3Frame.from_ut3 = staticmethod(hp._made(raw.__func__ if isinstance(raw, staticmethod) else raw,
                                                      hp._frame, 'm1.UT3Frame.from_ut3'))
        ufc.ut3_corewise_frame = hp._made(ufc.ut3_corewise_frame, hp._frame_data, 'm1.ut3_corewise_frame')
        ufc.ut3_orthogonal_representations = hp._made(
            ufc.ut3_orthogonal_representations,
            lambda out, *_: (hp._frame_data(out[0]), hp._variations_data(out[1])) + tuple(out[2:]),
            'm1.ufc.ut3_orthogonal_representations')
        ubv.ut3_orthogonal_representations = hp._made(
            ubv.ut3_orthogonal_representations,
            lambda out, *_: (hp._frame(out[0]), hp._variations(out[1])) + tuple(out[2:]),
            'm1.ubv.ut3_orthogonal_representations')
