# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The functions of ``uniform_augmented_frames`` for tests that hold a uniform frame as one value, ``(D, U, L, R, shape, frame_masks)`` (a
``UT3Frame``'s ``.data``), to stack, perturb and compare it. Each only takes the frame apart, calls the library, and puts the result
together. ``project`` is ``project(frame_data, hint) -> (V, H)`` here. A test helper (not a test file)."""
import functools

import t3toolbox.backend.algebra.uniform_augmented_frames as library


def _parts(frame):
    return tuple(frame[:4]), frame[4], frame[5]


def ufv_empty_frame(shape, *args, **kwargs):
    frame, masks = library.ufv_empty_frame(shape, *args, **kwargs)
    return (*frame, tuple(shape), masks)


def ufv_augmented_frame(old, *args, **kwargs):
    frame, masks, split = library.ufv_augmented_frame(*_parts(old), *args, **kwargs)
    return (*frame, old[4], masks), split


def ufv_augmented_centers(old_centers, old_masks, frame):
    supercores, shape, masks = _parts(frame)
    return library.ufv_augmented_centers(old_centers, supercores, shape, old_masks, masks)


def ufv_compact_frame(frame, level_widths):
    supercores, masks = library.ufv_compact_frame(*_parts(frame), level_widths)
    return (*supercores, frame[4], masks)


def utv_align_augmented_frame(frame, coordinates, split, *args, **kwargs):
    supercores, shape, masks = _parts(frame)
    out, out_masks, movement = library.utv_align_augmented_frame(supercores, coordinates, shape, masks, split, *args, **kwargs)
    return (*out, shape, out_masks), movement


@functools.lru_cache(maxsize=None)                   # one function per projection: the jitted loop is compiled for it
def _on_parts(project):
    return lambda frame, hint, shape, masks: project((*frame, shape, masks), hint)


def ufv_aligned_augmented_frame(old, tucker_ranks, tt_ranks, hint, project, level_widths, **kwargs):
    frame, masks, movements = library.ufv_aligned_augmented_frame(*_parts(old), tucker_ranks, tt_ranks, hint, _on_parts(project), level_widths, **kwargs)
    return (*frame, old[4], masks), movements
