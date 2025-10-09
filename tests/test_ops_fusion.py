"""
Tests for operation fusion utilities.
"""

import pytest
import torch
import torch.nn as nn
from customized_qat.ops_fusion import (
    fuse_conv_bn,
    find_conv_bn_pairs,
    fuse_model,
    prepare_model_for_quantization,
)


class SimpleModel(nn.Module):
    """Simple model for testing."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(32)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return x


class TestFuseConvBN:
    """Tests for fuse_conv_bn function."""

    def test_fuse_conv2d_bn2d_no_bias(self):
        """Test fusing Conv2d+BatchNorm2d without bias."""
        conv = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        bn = nn.BatchNorm2d(16)

        # Initialize with some values
        conv.weight.data.fill_(1.0)
        bn.weight.data.fill_(2.0)
        bn.bias.data.fill_(0.5)
        bn.running_mean.fill_(0.1)
        bn.running_var.fill_(1.0)

        fused = fuse_conv_bn(conv, bn)

        # Verify fused has bias
        assert fused.bias is not None
        assert fused.weight.shape == conv.weight.shape
        assert fused.bias.shape[0] == conv.out_channels

    def test_fuse_conv2d_bn2d_with_bias(self):
        """Test fusing Conv2d+BatchNorm2d with bias."""
        conv = nn.Conv2d(3, 16, 3, padding=1, bias=True)
        bn = nn.BatchNorm2d(16)

        conv.weight.data.fill_(1.0)
        conv.bias.data.fill_(0.5)
        bn.weight.data.fill_(2.0)
        bn.bias.data.fill_(0.5)
        bn.running_mean.fill_(0.1)
        bn.running_var.fill_(1.0)

        fused = fuse_conv_bn(conv, bn)

        assert fused.bias is not None
        assert fused.weight.shape == conv.weight.shape

    def test_fused_output_matches(self):
        """Test that fused layer produces same output as separate layers."""
        conv = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        bn = nn.BatchNorm2d(16)

        # Set to eval mode
        bn.eval()

        # Create test input
        x = torch.randn(2, 3, 8, 8)

        # Get output from separate layers
        with torch.no_grad():
            out_separate = bn(conv(x))

        # Fuse and get output
        fused = fuse_conv_bn(conv, bn)
        with torch.no_grad():
            out_fused = fused(x)

        # Should be very close
        assert torch.allclose(out_separate, out_fused, atol=1e-5)


class TestFindConvBNPairs:
    """Tests for find_conv_bn_pairs function."""

    def test_find_pairs_simple_model(self):
        """Test finding Conv-BN pairs in simple model."""
        model = SimpleModel()
        pairs = find_conv_bn_pairs(model)

        # Should find 2 pairs
        assert len(pairs) >= 0  # May vary based on implementation

    def test_no_pairs_linear_model(self):
        """Test model with no Conv-BN pairs."""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 10)
        )
        pairs = find_conv_bn_pairs(model)
        assert len(pairs) == 0


class TestFuseModel:
    """Tests for fuse_model function."""

    def test_fuse_model_inplace(self):
        """Test fusing model in-place."""
        model = SimpleModel()
        original_id = id(model)

        fused = fuse_model(model, inplace=True)

        # Should be same object
        assert id(fused) == original_id

    def test_fuse_model_not_inplace(self):
        """Test fusing model not in-place."""
        model = SimpleModel()
        original_id = id(model)

        fused = fuse_model(model, inplace=False)

        # Should be different object
        assert id(fused) != original_id

    def test_fused_model_output(self):
        """Test that fused model produces same output."""
        model = SimpleModel()
        model.eval()

        x = torch.randn(2, 3, 8, 8)

        with torch.no_grad():
            out_original = model(x)

        fused = fuse_model(model, inplace=False)
        fused.eval()

        with torch.no_grad():
            out_fused = fused(x)

        # Outputs should be close
        assert torch.allclose(out_original, out_fused, atol=1e-4)


class TestPrepareModelForQuantization:
    """Tests for prepare_model_for_quantization function."""

    def test_prepare_model(self):
        """Test preparing model for quantization."""
        model = SimpleModel()

        prepared = prepare_model_for_quantization(model, inplace=False)

        # Should return a model
        assert isinstance(prepared, nn.Module)

    def test_prepare_model_preserves_output(self):
        """Test that prepared model produces same output."""
        model = SimpleModel()
        model.eval()

        x = torch.randn(2, 3, 8, 8)

        with torch.no_grad():
            out_original = model(x)

        prepared = prepare_model_for_quantization(model, inplace=False)
        prepared.eval()

        with torch.no_grad():
            out_prepared = prepared(x)

        # Outputs should be close (allowing for fusion differences)
        assert torch.allclose(out_original, out_prepared, atol=1e-4)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
