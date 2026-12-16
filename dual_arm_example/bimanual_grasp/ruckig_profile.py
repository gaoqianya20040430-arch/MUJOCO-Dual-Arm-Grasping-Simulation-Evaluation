"""Ruckig progress on a fixed geometric segment; no cloud API or implicit fallback.

Uses the Python package when installed, otherwise our small Windows C ABI bridge.
This constrains Cartesian progress, NOT joint-space acceleration/jerk after IK.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path

_DLL = None


def _library():
    global _DLL
    if _DLL is None:
        path = Path(__file__).resolve().parents[1]/'.planning-build/ruckig_bridge.dll'
        if not path.exists():
            raise RuntimeError('Ruckig unavailable: install ruckig or run python tools/build_ruckig.py')
        lib = ctypes.CDLL(str(path))
        lib.progress_create.argtypes = [ctypes.c_double]*4
        lib.progress_create.restype = ctypes.c_void_p
        lib.progress_duration.argtypes = [ctypes.c_void_p]
        lib.progress_duration.restype = ctypes.c_double
        lib.progress_sample.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.progress_destroy.argtypes = [ctypes.c_void_p]
        _DLL = lib
    return _DLL


class RuckigProgress:
    def __init__(self, velocity, acceleration, jerk, minimum_duration=0.0):
        if not all(math.isfinite(x) and x > 0 for x in (velocity, acceleration, jerk)):
            raise ValueError('Ruckig limits must be finite and positive')
        self._handle = None
        self._trajectory = None
        try:
            import ruckig
        except ImportError:
            self._lib = _library()
            self._handle = self._lib.progress_create(velocity, acceleration, jerk, minimum_duration)
            if not self._handle:
                raise ValueError('Ruckig rejected progress limits')
            self.duration = self._lib.progress_duration(self._handle)
        else:
            generator = ruckig.Ruckig(1)
            inp = ruckig.InputParameter(1)
            inp.current_position, inp.current_velocity, inp.current_acceleration = [0.0], [0.0], [0.0]
            inp.target_position, inp.target_velocity, inp.target_acceleration = [1.0], [0.0], [0.0]
            inp.max_velocity, inp.max_acceleration, inp.max_jerk = [velocity], [acceleration], [jerk]
            inp.minimum_duration = minimum_duration
            self._trajectory = ruckig.Trajectory(1)
            if generator.calculate(inp, self._trajectory) < 0:
                raise ValueError('Ruckig rejected progress limits')
            self.duration = self._trajectory.duration

    def sample(self, t):
        if t <= 0:
            return 0.0, 0.0, 0.0
        if t >= self.duration:
            return 1.0, 0.0, 0.0
        if self._trajectory is not None:
            p, v, a = self._trajectory.at_time(float(t))
            return p[0], v[0], a[0]
        out = (ctypes.c_double*3)()
        self._lib.progress_sample(self._handle, float(t), out)
        return tuple(out)

    def __del__(self):
        if getattr(self, '_handle', None):
            self._lib.progress_destroy(self._handle)
            self._handle = None
