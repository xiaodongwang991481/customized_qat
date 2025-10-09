"""
Tests for constraint classes.
"""

import pytest
import numpy as np
from customized_qat.constraints import (
    TensorConstraint,
    NodeConstraint,
    ConvNodeConstraint,
    AddNodeConstraint,
    ModelConstraint,
)


class TestTensorConstraint:
    """Tests for TensorConstraint class."""

    def test_default_constraint(self):
        """Test default constraint initialization."""
        constraint = TensorConstraint()
        assert constraint.symmetric is True
        assert constraint.power_of_2 is False
        assert constraint.datatype == "int8"
        assert constraint.quant_bits == 8

    def test_custom_constraint(self):
        """Test custom constraint initialization."""
        constraint = TensorConstraint(
            symmetric=False,
            power_of_2=True,
            datatype="uint8",
            quant_bits=8,
            max_scale=10.0,
            min_scale=0.1
        )
        assert constraint.symmetric is False
        assert constraint.power_of_2 is True
        assert constraint.max_scale == 10.0
        assert constraint.min_scale == 0.1

    def test_quant_range_int8_symmetric(self):
        """Test quantization range for symmetric int8."""
        constraint = TensorConstraint(symmetric=True, datatype="int8", quant_bits=8)
        qmin, qmax = constraint.get_quant_range()
        assert qmin == -128
        assert qmax == 127

    def test_quant_range_uint8(self):
        """Test quantization range for uint8."""
        constraint = TensorConstraint(symmetric=False, datatype="uint8", quant_bits=8)
        qmin, qmax = constraint.get_quant_range()
        assert qmin == 0
        assert qmax == 255

    def test_validate_scale(self):
        """Test scale validation."""
        constraint = TensorConstraint(min_scale=0.1, max_scale=10.0)
        assert constraint.validate_scale(1.0) is True
        assert constraint.validate_scale(0.05) is False
        assert constraint.validate_scale(15.0) is False

    def test_validate_scale_power_of_2(self):
        """Test power-of-2 scale validation."""
        constraint = TensorConstraint(power_of_2=True)
        assert constraint.validate_scale(1.0) is True
        assert constraint.validate_scale(2.0) is True
        assert constraint.validate_scale(0.5) is True
        assert constraint.validate_scale(1.5) is False

    def test_validate_bias_symmetric(self):
        """Test bias validation for symmetric quantization."""
        constraint = TensorConstraint(symmetric=True)
        assert constraint.validate_bias(0.0) is True
        assert constraint.validate_bias(1.0) is False

    def test_validate_bias_asymmetric(self):
        """Test bias validation for asymmetric quantization."""
        constraint = TensorConstraint(symmetric=False, min_bias=-10, max_bias=10)
        assert constraint.validate_bias(0.0) is True
        assert constraint.validate_bias(5.0) is True
        assert constraint.validate_bias(15.0) is False

    def test_adjust_scale_to_power_of_2(self):
        """Test adjusting scale to power of 2."""
        constraint = TensorConstraint(power_of_2=True)
        assert constraint.adjust_scale_to_power_of_2(1.5) == 2.0
        assert constraint.adjust_scale_to_power_of_2(0.3) == 0.25
        assert constraint.adjust_scale_to_power_of_2(2.0) == 2.0


class TestConvNodeConstraint:
    """Tests for ConvNodeConstraint class."""

    def test_initialization(self):
        """Test ConvNodeConstraint initialization."""
        constraint = ConvNodeConstraint(node_type="Conv2d", min_shift=0, max_shift=16)
        assert constraint.node_type == "Conv2d"
        assert constraint.min_shift == 0
        assert constraint.max_shift == 16

    def test_validate_valid(self):
        """Test validation with valid scales."""
        constraint = ConvNodeConstraint(min_shift=0, max_shift=16)
        node_info = {
            'input_scale': 1.0,
            'weight_scale': 2.0,
            'output_scale': 1.0
        }
        # shift = log2(1.0) + log2(2.0) - log2(1.0) = 0 + 1 - 0 = 1
        assert constraint.validate(node_info) is True

    def test_validate_invalid_shift_too_large(self):
        """Test validation with shift too large."""
        constraint = ConvNodeConstraint(min_shift=0, max_shift=16)
        node_info = {
            'input_scale': 256.0,
            'weight_scale': 256.0,
            'output_scale': 1.0
        }
        # shift = log2(256) + log2(256) - log2(1) = 8 + 8 - 0 = 16 (valid)
        assert constraint.validate(node_info) is True

        node_info['input_scale'] = 512.0
        # shift = log2(512) + log2(256) - log2(1) = 9 + 8 - 0 = 17 (invalid)
        assert constraint.validate(node_info) is False

    def test_validate_invalid_shift_too_small(self):
        """Test validation with shift too small."""
        constraint = ConvNodeConstraint(min_shift=0, max_shift=16)
        node_info = {
            'input_scale': 1.0,
            'weight_scale': 1.0,
            'output_scale': 4.0
        }
        # shift = log2(1) + log2(1) - log2(4) = 0 + 0 - 2 = -2 (invalid)
        assert constraint.validate(node_info) is False

    def test_apply_adjust_output_scale(self):
        """Test applying constraint to adjust output scale."""
        constraint = ConvNodeConstraint(min_shift=0, max_shift=16)
        node_info = {
            'input_scale': 256.0,
            'weight_scale': 512.0,
            'output_scale': 1.0
        }
        # shift = log2(256) + log2(512) - log2(1) = 8 + 9 - 0 = 17 (too large)

        adjusted = constraint.apply(node_info)
        # Should adjust output_scale to make shift = 16
        # 16 = 8 + 9 - log2(output_scale)
        # log2(output_scale) = 17 - 16 = 1
        # output_scale = 2^1 = 2
        assert abs(adjusted['output_scale'] - 2.0) < 0.01


class TestAddNodeConstraint:
    """Tests for AddNodeConstraint class."""

    def test_initialization(self):
        """Test AddNodeConstraint initialization."""
        constraint = AddNodeConstraint(node_type="Add", max_scale_diff=1.0)
        assert constraint.node_type == "Add"
        assert constraint.max_scale_diff == 1.0

    def test_validate_valid(self):
        """Test validation with valid scales."""
        constraint = AddNodeConstraint(max_scale_diff=1.0)
        node_info = {
            'input1_scale': 2.0,
            'input2_scale': 2.0
        }
        # diff = abs(log2(2) - log2(2)) = 0
        assert constraint.validate(node_info) is True

    def test_validate_invalid(self):
        """Test validation with invalid scale difference."""
        constraint = AddNodeConstraint(max_scale_diff=1.0)
        node_info = {
            'input1_scale': 8.0,
            'input2_scale': 1.0
        }
        # diff = abs(log2(8) - log2(1)) = abs(3 - 0) = 3 (invalid)
        assert constraint.validate(node_info) is False

    def test_apply_adjust_scales(self):
        """Test applying constraint to adjust scales."""
        constraint = AddNodeConstraint(max_scale_diff=1.0)
        node_info = {
            'input1_scale': 8.0,
            'input2_scale': 2.0
        }
        # diff = abs(log2(8) - log2(2)) = abs(3 - 1) = 2 (invalid)

        adjusted = constraint.apply(node_info)
        # Should adjust to geometric mean = sqrt(8 * 2) = sqrt(16) = 4
        assert abs(adjusted['input1_scale'] - 4.0) < 0.01
        assert abs(adjusted['input2_scale'] - 4.0) < 0.01


class TestModelConstraint:
    """Tests for ModelConstraint class."""

    def test_initialization(self):
        """Test ModelConstraint initialization."""
        default = TensorConstraint(quant_bits=8)
        model_constraint = ModelConstraint(default_tensor_constraint=default)
        assert model_constraint.default_tensor_constraint == default

    def test_get_tensor_constraint_default(self):
        """Test getting default tensor constraint."""
        default = TensorConstraint(quant_bits=8)
        model_constraint = ModelConstraint(default_tensor_constraint=default)
        constraint = model_constraint.get_tensor_constraint("some_tensor")
        assert constraint == default

    def test_get_tensor_constraint_specific(self):
        """Test getting specific tensor constraint."""
        default = TensorConstraint(quant_bits=8)
        specific = TensorConstraint(quant_bits=16)
        model_constraint = ModelConstraint(default_tensor_constraint=default)
        model_constraint.add_tensor_constraint("special_tensor", specific)

        constraint = model_constraint.get_tensor_constraint("special_tensor")
        assert constraint == specific

    def test_add_node_constraint(self):
        """Test adding node constraint."""
        model_constraint = ModelConstraint()
        conv_constraint = ConvNodeConstraint(node_type="Conv2d")

        model_constraint.add_node_constraint(conv_constraint)
        assert len(model_constraint.node_constraints) == 1
        assert model_constraint.node_constraints[0] == conv_constraint

    def test_add_node_type_constraint(self):
        """Test adding node type constraint."""
        model_constraint = ModelConstraint()
        conv_constraint = ConvNodeConstraint(node_type="Conv2d")

        model_constraint.add_node_type_constraint("Conv2d", conv_constraint)
        assert "Conv2d" in model_constraint.node_type_constraints

    def test_get_node_constraints(self):
        """Test getting node constraints."""
        model_constraint = ModelConstraint()

        # Add specific node constraint
        specific_constraint = ConvNodeConstraint(node_name="conv1")
        model_constraint.add_node_constraint(specific_constraint)

        # Add node type constraint
        type_constraint = ConvNodeConstraint(node_type="Conv2d")
        model_constraint.add_node_type_constraint("Conv2d", type_constraint)

        # Get constraints for a specific node
        constraints = model_constraint.get_node_constraints("Conv2d", "conv1")
        assert len(constraints) >= 1  # Should have at least the specific constraint


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
