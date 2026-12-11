"""The centers ``(Vc, Hc)`` of a carrier frame, for tests whose frames come from the frontend or from the
orthogonalization: read back through the frame's carriers (the bridge of ``backend/algebra``); ``None`` on a corewise
point, which is given its own cores.

Temporary, and right only while the frames the library builds are carrier frames (``L[d-1]`` the last TT center).
Once the end cores are unit cores, these centers would be those of ``x / ||x||``, and a test that hands them to both
the engine and the dense reference would see the same wrong point twice and keep passing. Tests that need the true
point then take the centers the frame was built with.
"""
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.ufv_operations as ufvo
import t3toolbox.backend.sampling.sampling_variables as sv


def of(frame):
    layout, call = sv.frame_form(frame)
    if call == 'corewise':
        return None
    return (ufvo.ufv_centers_from_carrier_frame if layout == 'uniform' else fvo.fv_centers_from_carrier_frame)(frame)
