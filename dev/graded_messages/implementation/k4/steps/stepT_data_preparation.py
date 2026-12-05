"""K4 part T: ``tests/test_data_preparation.py``. Of the red list's 2 nodes, 1 is converted here; the other
(``TestRescaleCoordinates::test_the_methods_raise_on_scales_of_the_wrong_form``, whose subject is the refusal of
ragged scales of the wrong form through the backend checker on both classes) is left for part R.

- ``TestUniformUnscaleCoordinates::test_the_method_equals_the_function_and_the_ragged_method`` (CALL-U): the
  method gets ``PackedVectors.pack(self.scales, N=ux.N)`` (the forced padding is N = 8); the backend function and the
  ragged method keep the ragged scales they take.

    python3 -B stepT_data_preparation.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_data_preparation.py'
F[P] = sub(F[P], """            ux = ut3.UniformTuckerTensorTrain.from_t3(x, **(_PAD if force_pad else {}))
            from_method = ux.unscale_coordinates(self.scales)
""", """            ux = ut3.UniformTuckerTensorTrain.from_t3(x, **(_PAD if force_pad else {}))
            from_method = ux.unscale_coordinates(ut3.PackedVectors.pack(self.scales, N=ux.N))
""")
F.write()
