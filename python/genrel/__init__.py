# SPDX-License-Identifier: GPL-3.0-or-later
"""genrel: General Relativity on GPUs.

Thin Python layer over the C++/Kokkos engine (``genrel._core``) plus the
symbolic Einstein-equation layer (``genrel.symbolic``, needs SageManifolds).
Hot loops never run in Python.
"""
import atexit as _atexit

try:
    from . import _core
except ImportError as _err:  # the symbolic layer works without the compiled engine
    _core = None
    _core_error = _err
else:
    from ._core import (Background, CameraSpec, CosmoParams, IntegratorConfig, MetricSpec, RenderOptions,
                        SceneSpec, Trajectory, MPC_TO_GYR, camera_at, device_name, integrate, invariants, kerr,
                        raytrace, read_trajectories, render_movie, state_from_constants, state_from_velocity,
                        write_trajectories)

    _core.initialize()
    _atexit.register(_core.finalize)

__all__ = ["CameraSpec", "SceneSpec", "camera_at", "raytrace", "Background", "CosmoParams", "IntegratorConfig", "MetricSpec", "RenderOptions", "Trajectory",
           "MPC_TO_GYR", "device_name", "integrate", "invariants", "kerr", "read_trajectories", "render_movie",
           "state_from_constants", "state_from_velocity", "write_trajectories"]
