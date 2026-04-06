"""
Lorentz operations for hyperbolic geometry.

This module re-exports functions from MERU's lorentz module.
See: meru/meru/lorentz.py for the original implementation.

The Lorentz model represents hyperbolic space on the upper sheet of a
two-sheeted hyperboloid in Euclidean space. This model represents a hyperbolic
space of `d` dimensions on the upper-half of a two-sheeted hyperboloid in a
Euclidean space of `(d+1)` dimensions.

Hyperbolic geometry has a direct connection to the study of special relativity
theory -- implementations in this module borrow some of its terminology. The axis
of symmetry of the Hyperboloid is called the _time dimension_, while all other
axes are collectively called _space dimensions_.

All functions implemented here only input/output the space components, while
calculating the time component according to the Hyperboloid constraint:

    `x_time = torch.sqrt(1 / curv + torch.norm(x_space) ** 2)`
"""
from __future__ import annotations

# Import functions from MERU's lorentz module
try:
    from meru.lorentz import (
        pairwise_inner,
        pairwise_dist,
        exp_map0,
        log_map0,
        half_aperture,
        oxy_angle,
    )
except ImportError:
    # Fallback: add MERU path if not installed as package
    import sys
    from pathlib import Path
    _meru_path = str(Path(__file__).parent.parent.parent / "meru")
    if _meru_path not in sys.path:
        sys.path.insert(0, _meru_path)
    from meru.lorentz import (
        pairwise_inner,
        pairwise_dist,
        exp_map0,
        log_map0,
        half_aperture,
        oxy_angle,
    )

# Re-export for backward compatibility
__all__ = [
    "pairwise_inner",
    "pairwise_dist",
    "exp_map0",
    "log_map0",
    "half_aperture",
    "oxy_angle",
]
