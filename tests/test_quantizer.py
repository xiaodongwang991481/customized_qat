"""
Tests for quantization engine.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from customized_qat.quantizer import (
    FakeQuantize,
    QuantizationEngine,
    calibrate_model,
    evaluate_quantized_model,
)
from customized_qat.constraints import TensorConstraint, ModelConstraint


class SimpleNet(nn.Module):
    """Simple network for testing."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class TestFakeQuantize:
    """Tests for FakeQuantize module."""

    def test_initialization(self):
        """Test FakeQuantize initialization."""
        constraint = TensorConstraint(quant_bits=8)
        fq = FakeQuantize(constraint)

        assert fq.scale.item() == 1.0
        assert fq.zero_point.item() == 0.0
        assert fq.enabled is True

    def test_forward_disabled(self):
        """Test forward pass when disabled."""
        constraint = TensorConstraint(quant_bits=8)
        fq = FakeQuantize(constraint)
        fq.enabled = False

        x = torch.randn(10)
        y = fq(x)

        # Should pass through unchanged
        assert torch.equal(x, y)

    def test_forward_eval_mode(self):
        """Test forward pass in eval mode."""
        constraint = TensorConstraint(quant_bits=8)
        fq = FakeQuantize(constraint)
        fq.eval()

        x = torch.randn(10)
        y = fq(x)

        # Should pass through unchanged in eval mode
        assert torch.equal(x, y)

    def test_calibrate(self):
        """Test calibration."""
        constraint = TensorConstraint(quant_bits=8, symmetric=True)
        fq = FakeQuantize(constraint)

        x = torch.randn(100) * 10  # Range roughly -30 to 30

        fq.calibrate(x)

        # Scale should be positive
        assert fq.scale.item() > 0
        # Zero point should be 0 for symmetric
        assert fq.zero_point.item() == 0.0

    def test_update_params(self):
        """Test updating parameters."""
        constraint = TensorConstraint(quant_bits=8)
        fq = FakeQuantize(constraint)

        fq.update_params(0.5, 10.0)

        assert fq.scale.item() == 0.5
        assert fq.zero_point.item() == 10.0

    def test_power_of_2_adjustment(self):
        """Test power-of-2 scale adjustment."""
        constraint = TensorConstraint(quant_bits=8, power_of_2=True)
        fq = FakeQuantize(constraint)

        fq.update_params(1.5, 0.0)

        # Should be adjusted to nearest power of 2
        assert fq.scale.item() in [1.0, 2.0]


class TestQuantizationEngine:
    """Tests for QuantizationEngine."""

    def test_initialization(self):
        """Test QuantizationEngine initialization."""
        model = SimpleNet()
        constraint = ModelConstraint()
        engine = QuantizationEngine(model, constraint)

        assert engine.model == model
        assert engine.model_constraint == constraint
        assert engine._is_prepared is False

    def test_prepare(self):
        """Test model preparation."""
        model = SimpleNet()
        constraint = ModelConstraint()
        engine = QuantizationEngine(model, constraint)

        engine.prepare()

        assert engine._is_prepared is True

    def test_calibrate(self):
        """Test calibration."""
        model = SimpleNet()
        constraint = ModelConstraint()
        engine = QuantizationEngine(model, constraint)
        engine.prepare()

        # Create dummy data
        x = torch.randn(32, 1, 8, 8)
        y = torch.randint(0, 10, (32,))
        dataset = TensorDataset(x, y)
        dataloader = DataLoader(dataset, batch_size=8)

        engine.calibrate(dataloader, num_batches=2)

        # Should have some quantizers
        assert len(engine.quantizers) > 0

    def test_get_quantization_params(self):
        """Test getting quantization parameters."""
        model = SimpleNet()
        constraint = ModelConstraint()
        engine = QuantizationEngine(model, constraint)
        engine.prepare()

        # Add a quantizer manually
        test_constraint = TensorConstraint()
        quantizer = FakeQuantize(test_constraint)
        quantizer.update_params(0.5, 0.0)
        engine.quantizers['test'] = quantizer

        params = engine.get_quantization_params()

        assert 'test' in params
        assert params['test']['scale'] == 0.5
        assert params['test']['zero_point'] == 0.0

    def test_export_quantized_model(self):
        """Test exporting quantized model."""
        model = SimpleNet()
        constraint = ModelConstraint()
        engine = QuantizationEngine(model, constraint)

        exported = engine.export_quantized_model()

        assert isinstance(exported, nn.Module)


class TestCalibrateModel:
    """Tests for calibrate_model function."""

    def test_calibrate_model(self):
        """Test calibrate_model function."""
        model = SimpleNet()
        constraint = ModelConstraint()

        # Create dummy data
        x = torch.randn(32, 1, 8, 8)
        y = torch.randint(0, 10, (32,))
        dataset = TensorDataset(x, y)
        dataloader = DataLoader(dataset, batch_size=8)

        engine = calibrate_model(
            model,
            constraint,
            dataloader,
            num_batches=2,
            device='cpu'
        )

        assert isinstance(engine, QuantizationEngine)
        assert len(engine.quantizers) > 0


class TestEvaluateQuantizedModel:
    """Tests for evaluate_quantized_model function."""

    def test_evaluate(self):
        """Test model evaluation."""
        model = SimpleNet()
        criterion = nn.CrossEntropyLoss()

        # Create dummy data
        x = torch.randn(32, 1, 8, 8)
        y = torch.randint(0, 10, (32,))
        dataset = TensorDataset(x, y)
        dataloader = DataLoader(dataset, batch_size=8)

        metrics = evaluate_quantized_model(model, dataloader, criterion, device='cpu')

        assert 'loss' in metrics
        assert 'accuracy' in metrics
        assert 0 <= metrics['accuracy'] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
