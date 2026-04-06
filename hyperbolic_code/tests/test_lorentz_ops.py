"""
Unit tests for Lorentz (hyperbolic) operations.
"""
import pytest
import torch
import math

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.lorentz_ops import (
    exp_map0,
    log_map0,
    pairwise_dist,
    pairwise_inner,
    half_aperture,
    oxy_angle,
)


class TestExpMap:
    """Tests for exponential map operation."""

    def test_exp_map_output_shape(self):
        """Test that exp_map preserves input shape."""
        x = torch.randn(10, 512)
        curv = torch.tensor(1.0)

        y = exp_map0(x, curv)

        assert y.shape == x.shape

    def test_exp_map_on_hyperboloid(self):
        """Test that exp_map produces points on the hyperboloid."""
        x = torch.randn(10, 512) * 0.1  # Small values for stability
        curv = torch.tensor(1.0)

        y = exp_map0(x, curv)

        # Check hyperboloid constraint: x_time^2 - ||x_space||^2 = 1/curv
        x_time = torch.sqrt(1 / curv + (y**2).sum(dim=-1))
        constraint = x_time**2 - (y**2).sum(dim=-1)

        assert torch.allclose(
            constraint,
            (1 / curv) * torch.ones_like(constraint),
            atol=1e-5
        )

    def test_exp_map_zero_input(self):
        """Test exp_map with zero input produces origin."""
        x = torch.zeros(5, 512)
        curv = torch.tensor(1.0)

        y = exp_map0(x, curv)

        # Should be close to zero (origin on hyperboloid)
        assert torch.allclose(y, torch.zeros_like(y), atol=1e-6)

    def test_exp_map_different_curvatures(self):
        """Test exp_map with different curvature values."""
        x = torch.randn(10, 512) * 0.1

        for curv_val in [0.5, 1.0, 2.0]:
            curv = torch.tensor(curv_val)
            y = exp_map0(x, curv)

            # Verify on hyperboloid
            x_time = torch.sqrt(1 / curv + (y**2).sum(dim=-1))
            constraint = x_time**2 - (y**2).sum(dim=-1)

            assert torch.allclose(
                constraint,
                (1 / curv) * torch.ones_like(constraint),
                atol=1e-5
            )


class TestLogMap:
    """Tests for logarithmic map operation."""

    def test_log_map_inverse_of_exp_map(self):
        """Test that log_map is the inverse of exp_map."""
        x = torch.randn(10, 512) * 0.1  # Small values for stability
        curv = torch.tensor(1.0)

        y = exp_map0(x, curv)
        x_recovered = log_map0(y, curv)

        assert torch.allclose(x, x_recovered, atol=1e-4)

    def test_log_map_output_shape(self):
        """Test that log_map preserves input shape."""
        # Create points on hyperboloid
        x = torch.randn(10, 512) * 0.1
        curv = torch.tensor(1.0)
        y = exp_map0(x, curv)

        z = log_map0(y, curv)

        assert z.shape == y.shape


class TestPairwiseDistance:
    """Tests for pairwise geodesic distance."""

    def test_distance_positive(self):
        """Test that distances are non-negative."""
        x = torch.randn(5, 512) * 0.1
        y = torch.randn(7, 512) * 0.1
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)
        y_hyp = exp_map0(y, curv)

        dist = pairwise_dist(x_hyp, y_hyp, curv)

        assert (dist >= 0).all()

    def test_distance_shape(self):
        """Test output shape of pairwise distance."""
        x = torch.randn(5, 512) * 0.1
        y = torch.randn(7, 512) * 0.1
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)
        y_hyp = exp_map0(y, curv)

        dist = pairwise_dist(x_hyp, y_hyp, curv)

        assert dist.shape == (5, 7)

    def test_self_distance_zero(self):
        """Test that distance to self is zero."""
        x = torch.randn(5, 512) * 0.1
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)

        dist = pairwise_dist(x_hyp, x_hyp, curv)

        # Diagonal should be approximately zero
        diagonal = torch.diag(dist)
        assert torch.allclose(diagonal, torch.zeros_like(diagonal), atol=1e-5)

    def test_distance_symmetric(self):
        """Test that distance is symmetric."""
        x = torch.randn(5, 512) * 0.1
        y = torch.randn(7, 512) * 0.1
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)
        y_hyp = exp_map0(y, curv)

        dist_xy = pairwise_dist(x_hyp, y_hyp, curv)
        dist_yx = pairwise_dist(y_hyp, x_hyp, curv)

        assert torch.allclose(dist_xy, dist_yx.T, atol=1e-5)


class TestPairwiseInner:
    """Tests for pairwise Lorentzian inner product."""

    def test_inner_shape(self):
        """Test output shape of pairwise inner product."""
        x = torch.randn(5, 512) * 0.1
        y = torch.randn(7, 512) * 0.1
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)
        y_hyp = exp_map0(y, curv)

        inner = pairwise_inner(x_hyp, y_hyp, curv)

        assert inner.shape == (5, 7)

    def test_self_inner_negative(self):
        """Test that self inner product is negative (Lorentzian signature)."""
        x = torch.randn(5, 512) * 0.1
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)

        inner = pairwise_inner(x_hyp, x_hyp, curv)

        # Diagonal should be negative (Lorentzian signature)
        diagonal = torch.diag(inner)
        assert (diagonal < 0).all()


class TestHalfAperture:
    """Tests for half aperture of entailment cones."""

    def test_aperture_range(self):
        """Test that aperture is in valid range (0, pi/2)."""
        x = torch.randn(10, 512) * 0.5  # Not too small
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)
        aperture = half_aperture(x_hyp, curv)

        assert (aperture > 0).all()
        assert (aperture < math.pi / 2).all()

    def test_aperture_shape(self):
        """Test output shape of half aperture."""
        x = torch.randn(10, 512) * 0.5
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)
        aperture = half_aperture(x_hyp, curv)

        assert aperture.shape == (10,)

    def test_larger_norm_smaller_aperture(self):
        """Test that points farther from origin have smaller apertures."""
        curv = torch.tensor(1.0)

        # Create points with different norms
        x_small = torch.randn(1, 512) * 0.1
        x_large = torch.randn(1, 512) * 0.5

        x_small_hyp = exp_map0(x_small, curv)
        x_large_hyp = exp_map0(x_large, curv)

        aperture_small = half_aperture(x_small_hyp, curv)
        aperture_large = half_aperture(x_large_hyp, curv)

        # Larger norm should have smaller aperture
        assert aperture_small > aperture_large


class TestOxyAngle:
    """Tests for exterior angle computation."""

    def test_angle_range(self):
        """Test that angle is in valid range (0, pi)."""
        x = torch.randn(10, 512) * 0.3
        y = torch.randn(10, 512) * 0.3
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)
        y_hyp = exp_map0(y, curv)

        angle = oxy_angle(x_hyp, y_hyp, curv)

        assert (angle >= 0).all()
        assert (angle <= math.pi).all()

    def test_angle_shape(self):
        """Test output shape of oxy_angle."""
        x = torch.randn(10, 512) * 0.3
        y = torch.randn(10, 512) * 0.3
        curv = torch.tensor(1.0)

        x_hyp = exp_map0(x, curv)
        y_hyp = exp_map0(y, curv)

        angle = oxy_angle(x_hyp, y_hyp, curv)

        assert angle.shape == (10,)


class TestNumericalStability:
    """Tests for numerical stability with edge cases."""

    def test_small_inputs(self):
        """Test operations with very small inputs."""
        x = torch.randn(5, 512) * 1e-6
        curv = torch.tensor(1.0)

        y = exp_map0(x, curv)

        assert not torch.isnan(y).any()
        assert not torch.isinf(y).any()

    def test_large_inputs(self):
        """Test operations with large inputs."""
        x = torch.randn(5, 512) * 10
        curv = torch.tensor(1.0)

        y = exp_map0(x, curv)

        assert not torch.isnan(y).any()
        assert not torch.isinf(y).any()

    def test_extreme_curvature(self):
        """Test operations with extreme curvature values."""
        x = torch.randn(5, 512) * 0.1

        for curv_val in [0.1, 10.0]:
            curv = torch.tensor(curv_val)
            y = exp_map0(x, curv)

            assert not torch.isnan(y).any()
            assert not torch.isinf(y).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
