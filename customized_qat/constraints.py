"""
Constraint definitions for quantization parameters.

This module defines constraints for tensors and nodes in the quantization process.
"""

from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
import numpy as np


@dataclass
class TensorConstraint:
    """
    Constraint for a single tensor's quantization parameters.

    Attributes:
        symmetric: Whether to use symmetric quantization
        power_of_2: Whether scales must be power of 2
        datatype: Target quantization datatype ('int8', 'uint8', 'int16', etc.)
        quant_bits: Number of quantization bits (e.g., 8 for int8)
        max_scale: Maximum allowed scale value
        min_scale: Minimum allowed scale value
        max_bias: Maximum allowed zero-point/bias
        min_bias: Minimum allowed zero-point/bias
    """
    symmetric: bool = True
    power_of_2: bool = False
    datatype: str = "int8"
    quant_bits: int = 8
    max_scale: Optional[float] = None
    min_scale: Optional[float] = None
    max_bias: Optional[float] = None
    min_bias: Optional[float] = None

    def validate_scale(self, scale: float) -> bool:
        """Validate if a scale value meets the constraints."""
        if self.power_of_2:
            # Check if scale is power of 2
            log2_scale = np.log2(scale)
            if not np.isclose(log2_scale, np.round(log2_scale)):
                return False

        if self.max_scale is not None and scale > self.max_scale:
            return False

        if self.min_scale is not None and scale < self.min_scale:
            return False

        return True

    def validate_bias(self, bias: float) -> bool:
        """Validate if a bias/zero-point value meets the constraints."""
        if self.symmetric and bias != 0:
            return False

        if self.max_bias is not None and bias > self.max_bias:
            return False

        if self.min_bias is not None and bias < self.min_bias:
            return False

        return True

    def get_quant_range(self) -> tuple:
        """Get the quantization range based on datatype and bits."""
        if self.datatype.startswith('int'):
            if self.symmetric:
                max_val = 2 ** (self.quant_bits - 1) - 1
                min_val = -(2 ** (self.quant_bits - 1))
            else:
                max_val = 2 ** (self.quant_bits - 1) - 1
                min_val = -(2 ** (self.quant_bits - 1))
        elif self.datatype.startswith('uint'):
            max_val = 2 ** self.quant_bits - 1
            min_val = 0
        else:
            raise ValueError(f"Unsupported datatype: {self.datatype}")

        return min_val, max_val

    def adjust_scale_to_power_of_2(self, scale: float) -> float:
        """Adjust scale to nearest power of 2 if required."""
        if self.power_of_2:
            log2_scale = np.log2(scale)
            return 2 ** np.round(log2_scale)
        return scale


class NodeConstraint:
    """
    Base class for node-specific quantization constraints.

    Subclasses should implement the validate() method to check
    if the quantization parameters for a node meet the constraints.
    """

    def __init__(self, node_type: Optional[str] = None, node_name: Optional[str] = None):
        """
        Initialize node constraint.

        Args:
            node_type: Type of node (e.g., 'Conv2d', 'Linear', 'Add')
            node_name: Specific node name/identifier
        """
        self.node_type = node_type
        self.node_name = node_name

    def validate(self, node_info: Dict[str, Any]) -> bool:
        """
        Validate if node quantization parameters meet constraints.

        Args:
            node_info: Dictionary containing node quantization information
                      (scales, zero_points, etc.)

        Returns:
            True if constraints are met, False otherwise
        """
        raise NotImplementedError("Subclasses must implement validate()")

    def apply(self, node_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply constraints and potentially adjust quantization parameters.

        Args:
            node_info: Dictionary containing node quantization information

        Returns:
            Adjusted node_info dictionary
        """
        return node_info


class ConvNodeConstraint(NodeConstraint):
    """
    Constraint for convolution nodes.

    Enforces: log2(input_scale) + log2(weight_scale) - log2(output_scale) in [0, 16]
    """

    def __init__(self, node_type: str = "Conv2d", node_name: Optional[str] = None,
                 min_shift: int = 0, max_shift: int = 16):
        """
        Initialize convolution constraint.

        Args:
            node_type: Type of convolution node
            node_name: Specific node name
            min_shift: Minimum allowed shift value
            max_shift: Maximum allowed shift value
        """
        super().__init__(node_type, node_name)
        self.min_shift = min_shift
        self.max_shift = max_shift

    def validate(self, node_info: Dict[str, Any]) -> bool:
        """
        Validate convolution node constraint.

        Args:
            node_info: Must contain 'input_scale', 'weight_scale', 'output_scale'
        """
        input_scale = node_info.get('input_scale')
        weight_scale = node_info.get('weight_scale')
        output_scale = node_info.get('output_scale')

        if None in [input_scale, weight_scale, output_scale]:
            return False

        # Avoid log of zero or negative values
        if input_scale <= 0 or weight_scale <= 0 or output_scale <= 0:
            return False

        shift = np.log2(input_scale) + np.log2(weight_scale) - np.log2(output_scale)

        return self.min_shift <= shift <= self.max_shift

    def apply(self, node_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply constraint by adjusting output_scale if needed.
        """
        input_scale = node_info.get('input_scale')
        weight_scale = node_info.get('weight_scale')
        output_scale = node_info.get('output_scale')

        if None in [input_scale, weight_scale, output_scale]:
            return node_info

        if input_scale <= 0 or weight_scale <= 0 or output_scale <= 0:
            return node_info

        shift = np.log2(input_scale) + np.log2(weight_scale) - np.log2(output_scale)

        # Adjust output_scale if shift is out of range
        if shift < self.min_shift:
            # Need to decrease output_scale
            target_shift = self.min_shift
            node_info['output_scale'] = (input_scale * weight_scale) / (2 ** target_shift)
        elif shift > self.max_shift:
            # Need to increase output_scale
            target_shift = self.max_shift
            node_info['output_scale'] = (input_scale * weight_scale) / (2 ** target_shift)

        return node_info


class AddNodeConstraint(NodeConstraint):
    """
    Constraint for addition/elementwise nodes.

    Enforces: abs(log2(input1_scale) - log2(input2_scale)) <= max_scale_diff
    """

    def __init__(self, node_type: str = "Add", node_name: Optional[str] = None,
                 max_scale_diff: float = 1.0):
        """
        Initialize addition constraint.

        Args:
            node_type: Type of addition node
            node_name: Specific node name
            max_scale_diff: Maximum allowed log2 scale difference
        """
        super().__init__(node_type, node_name)
        self.max_scale_diff = max_scale_diff

    def validate(self, node_info: Dict[str, Any]) -> bool:
        """
        Validate addition node constraint.

        Args:
            node_info: Must contain 'input1_scale', 'input2_scale'
        """
        input1_scale = node_info.get('input1_scale')
        input2_scale = node_info.get('input2_scale')

        if None in [input1_scale, input2_scale]:
            return False

        if input1_scale <= 0 or input2_scale <= 0:
            return False

        scale_diff = abs(np.log2(input1_scale) - np.log2(input2_scale))

        return scale_diff <= self.max_scale_diff

    def apply(self, node_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply constraint by adjusting scales if needed.
        """
        input1_scale = node_info.get('input1_scale')
        input2_scale = node_info.get('input2_scale')

        if None in [input1_scale, input2_scale]:
            return node_info

        if input1_scale <= 0 or input2_scale <= 0:
            return node_info

        scale_diff = abs(np.log2(input1_scale) - np.log2(input2_scale))

        if scale_diff > self.max_scale_diff:
            # Adjust to use the geometric mean of the two scales
            avg_scale = np.sqrt(input1_scale * input2_scale)
            node_info['input1_scale'] = avg_scale
            node_info['input2_scale'] = avg_scale

        return node_info


@dataclass
class ModelConstraint:
    """
    Global model-level constraints for quantization.

    Attributes:
        default_tensor_constraint: Default constraint for all tensors
        tensor_constraints: Per-tensor name constraints
        node_constraints: List of node-specific constraints
        node_type_constraints: Per-node type default constraints
    """
    default_tensor_constraint: TensorConstraint = field(default_factory=TensorConstraint)
    tensor_constraints: Dict[str, TensorConstraint] = field(default_factory=dict)
    node_constraints: List[NodeConstraint] = field(default_factory=list)
    node_type_constraints: Dict[str, NodeConstraint] = field(default_factory=dict)

    def get_tensor_constraint(self, tensor_name: str) -> TensorConstraint:
        """
        Get constraint for a specific tensor.

        Args:
            tensor_name: Name of the tensor

        Returns:
            TensorConstraint for this tensor
        """
        return self.tensor_constraints.get(tensor_name, self.default_tensor_constraint)

    def get_node_constraints(self, node_type: str, node_name: str) -> List[NodeConstraint]:
        """
        Get all applicable constraints for a node.

        Args:
            node_type: Type of the node
            node_name: Name of the node

        Returns:
            List of applicable NodeConstraints
        """
        constraints = []

        # Add node-specific constraints
        for constraint in self.node_constraints:
            if constraint.node_name == node_name or constraint.node_type == node_type:
                constraints.append(constraint)

        # Add node type default constraint
        if node_type in self.node_type_constraints:
            constraints.append(self.node_type_constraints[node_type])

        return constraints

    def add_tensor_constraint(self, tensor_name: str, constraint: TensorConstraint):
        """Add a constraint for a specific tensor."""
        self.tensor_constraints[tensor_name] = constraint

    def add_node_constraint(self, constraint: NodeConstraint):
        """Add a node-specific constraint."""
        self.node_constraints.append(constraint)

    def add_node_type_constraint(self, node_type: str, constraint: NodeConstraint):
        """Add a default constraint for a node type."""
        self.node_type_constraints[node_type] = constraint
