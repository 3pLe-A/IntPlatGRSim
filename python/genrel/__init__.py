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

    if _core.has_class:
        from ._core import PerturbationOptions, Perturbations

    try:
        _core.initialize()
        _atexit.register(_core.finalize)
    except RuntimeError as _e:  # e.g. a stray libcuda on LD_LIBRARY_PATH: see scripts/env.sh
        import warnings as _w
        _w.warn(f"genrel engine (Kokkos) not initialised: {_e}. genrel.gw and genrel.symbolic still work.")

__all__ = ["CameraSpec", "SceneSpec", "camera_at", "raytrace", "Background", "CosmoParams", "IntegratorConfig", "MetricSpec", "RenderOptions", "Trajectory",
           "MPC_TO_GYR", "device_name", "integrate", "invariants", "kerr", "read_trajectories", "render_movie",
           "state_from_constants", "state_from_velocity", "write_trajectories"]
if _core is not None and _core.has_class:
    __all__ += ["PerturbationOptions", "Perturbations"]
