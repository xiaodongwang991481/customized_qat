"""
Quantization parameter management for QAT (Quantization Aware Training).

This module focuses ONLY on:
1. Setting up quantization parameters (scale, zero_point)
2. Enforcing constraints
3. Providing fake quantization modules

Training/evaluation loops are left to the user for maximum flexibility.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Any
import numpy as np
import copy

from .constraints import ModelConstraint, TensorConstraint


class FakeQuantize(nn.Module):
    """
    Fake quantization module that simulates quantization during training.

    This module quantizes and dequantizes tensors to simulate the effect
    of quantization without actually reducing precision.
    """

    def __init__(self, constraint: TensorConstraint):
        super().__init__()
        self.constraint = constraint
        self.register_buffer('scale', torch.tensor(1.0))
        self.register_buffer('zero_point', torch.tensor(0.0))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply fake quantization to input tensor."""
        if not self.enabled or not self.training:
            return x

        # Quantize
        qmin, qmax = self.constraint.get_quant_range()

        # x_q = clamp(round(x / scale + zero_point), qmin, qmax)
        x_q = torch.clamp(
            torch.round(x / self.scale + self.zero_point),
            qmin,
            qmax
        )

        # Dequantize: x_dq = (x_q - zero_point) * scale
        x_dq = (x_q - self.zero_point) * self.scale

        return x_dq

    def update_params(self, scale: float, zero_point: float):
        """Update quantization parameters."""
        if self.constraint.power_of_2:
            scale = self.constraint.adjust_scale_to_power_of_2(scale)

        self.scale.fill_(scale)
        self.zero_point.fill_(zero_point)

    def calibrate(self, x: torch.Tensor):
        """Calibrate quantization parameters from tensor statistics."""
        x_min = x.min().item()
        x_max = x.max().item()

        qmin, qmax = self.constraint.get_quant_range()

        if self.constraint.symmetric:
            abs_max = max(abs(x_min), abs(x_max))
            scale = abs_max / (2 ** (self.constraint.quant_bits - 1) - 1)
            zero_point = 0.0
        else:
            scale = (x_max - x_min) / (qmax - qmin)
            zero_point = qmin - x_min / scale

        if scale == 0:
            scale = 1.0

        self.update_params(scale, zero_point)


class QuantizationEngine:
    """
    Engine for managing quantization parameters and constraints.

    This class focuses ONLY on quantization parameter setup and constraint
    enforcement. Training loops are left to the user.

    Usage:
        # Setup
        engine = QuantizationEngine(model, model_constraint)
        engine.prepare()

        # Calibrate from sample data
        for batch in calibration_loader:
            inputs = batch[0]
            engine.collect_stats(inputs)
        engine.finalize_calibration()

        # Apply constraints
        engine.apply_constraints()

        # Training loop (user's responsibility)
        for epoch in range(num_epochs):
            for batch in train_loader:
                inputs, targets = batch
                outputs = engine.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

            # Re-apply constraints after each epoch
            engine.apply_constraints()
    """

    def __init__(self, model: nn.Module, model_constraint: ModelConstraint):
        """
        Initialize quantization engine.

        Args:
            model: PyTorch model to quantize
            model_constraint: Quantization constraints for the model
        """
        self.model = model
        self.model_constraint = model_constraint
        self.quantizers: Dict[str, FakeQuantize] = {}
        self.calibration_stats: Dict[str, list] = {}
        self.original_model = None
        self._is_prepared = False

    def prepare(self, inplace: bool = False):
        """
        Prepare model for quantization.

        Inserts quantization parameter tracking for model weights.

        Args:
            inplace: If True, modify the model in place
        """
        if self._is_prepared:
            return

        if not inplace:
            self.original_model = copy.deepcopy(self.model)

        # Add weight quantizers
        self._add_weight_quantizers()

        self._is_prepared = True

    def _add_weight_quantizers(self):
        """Add fake quantization tracking for weights."""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                weight_name = f"{name}.weight"
                constraint = self.model_constraint.get_tensor_constraint(weight_name)
                quantizer = FakeQuantize(constraint)
                self.quantizers[weight_name] = quantizer

    def collect_stats(self, inputs: torch.Tensor):
        """
        Collect activation statistics for calibration.

        Call this in a loop over calibration data:
            for batch in calibration_loader:
                inputs = batch[0]
                engine.collect_stats(inputs)

        Args:
            inputs: Input tensor to the model
        """
        if not self._is_prepared:
            raise RuntimeError("Must call prepare() before calibration")

        # Hook to collect activation statistics
        def collect_hook(name):
            def hook(module, input, output):
                if name not in self.calibration_stats:
                    self.calibration_stats[name] = []
                if isinstance(output, torch.Tensor):
                    self.calibration_stats[name].append(output.detach().cpu())
            return hook

        # Register hooks
        hooks = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Conv1d, nn.Linear, nn.ReLU, nn.ReLU6)):
                hook = module.register_forward_hook(collect_hook(name))
                hooks.append(hook)

        # Forward pass
        self.model.eval()
        with torch.no_grad():
            self.model(inputs)

        # Remove hooks
        for hook in hooks:
            hook.remove()

    def finalize_calibration(self):
        """
        Finalize calibration by computing quantization parameters.

        Call this after collecting stats from all calibration batches.
        """
        print(f"Finalizing calibration from {len(self.calibration_stats)} activation tensors...")

        # Calculate quantization parameters from collected stats
        for name, tensors in self.calibration_stats.items():
            if not tensors:
                continue

            # Concatenate all collected tensors
            all_data = torch.cat([t.flatten() for t in tensors])

            # Get constraint
            constraint = self.model_constraint.get_tensor_constraint(name)
            quantizer = FakeQuantize(constraint)
            quantizer.calibrate(all_data)

            self.quantizers[name] = quantizer

        # Calibrate weights
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                if hasattr(module, 'weight'):
                    weight_name = f"{name}.weight"
                    constraint = self.model_constraint.get_tensor_constraint(weight_name)
                    quantizer = FakeQuantize(constraint)
                    quantizer.calibrate(module.weight.detach())
                    self.quantizers[weight_name] = quantizer

        # Clear calibration stats to free memory
        self.calibration_stats.clear()

        print(f"Calibrated {len(self.quantizers)} tensors")

    def get_quantization_params(self) -> Dict[str, Dict[str, float]]:
        """
        Get current quantization parameters.

        Returns:
            Dictionary mapping tensor names to their scale and zero_point
        """
        params = {}
        for name, quantizer in self.quantizers.items():
            params[name] = {
                'scale': quantizer.scale.item(),
                'zero_point': quantizer.zero_point.item(),
            }
        return params

    def apply_constraints(self):
        """
        Apply model constraints to adjust quantization parameters.

        Call this after calibration and after each training epoch to
        ensure all constraints are satisfied.
        """
        params = self.get_quantization_params()

        # Apply node constraints
        for name, module in self.model.named_modules():
            node_type = module.__class__.__name__
            constraints = self.model_constraint.get_node_constraints(node_type, name)

            for constraint in constraints:
                # Build node_info from current params
                node_info = self._build_node_info(name, module, params)

                # Apply constraint
                adjusted_info = constraint.apply(node_info)

                # Update quantizers with adjusted params
                self._update_from_node_info(name, adjusted_info)

    def _build_node_info(self, name: str, module: nn.Module, params: Dict) -> Dict[str, Any]:
        """Build node info dict for constraint checking."""
        node_info = {}

        if isinstance(module, (nn.Conv2d, nn.Conv1d)):
            # Conv node needs input_scale, weight_scale, output_scale
            input_name = f"{name}.input"
            weight_name = f"{name}.weight"
            output_name = name

            if input_name in params:
                node_info['input_scale'] = params[input_name]['scale']
            if weight_name in params:
                node_info['weight_scale'] = params[weight_name]['scale']
            if output_name in params:
                node_info['output_scale'] = params[output_name]['scale']

        return node_info

    def _update_from_node_info(self, name: str, node_info: Dict[str, Any]):
        """Update quantizers from adjusted node info."""
        for key, value in node_info.items():
            if key.endswith('_scale'):
                tensor_name = key.replace('_scale', '')
                full_name = f"{name}.{tensor_name}" if tensor_name != name else name

                if full_name in self.quantizers:
                    quantizer = self.quantizers[full_name]
                    quantizer.update_params(value, quantizer.zero_point.item())

    def set_quant_mode(self, enabled: bool):
        """
        Enable or disable fake quantization.

        Args:
            enabled: True to enable quantization, False to disable
        """
        for quantizer in self.quantizers.values():
            quantizer.enabled = enabled

    def get_quantized_state_dict(self) -> Dict[str, torch.Tensor]:
        """
        Get quantization parameters as a state dict for saving.

        Returns:
            State dict containing all quantization scales and zero points
        """
        state_dict = {}
        for name, quantizer in self.quantizers.items():
            state_dict[f"{name}.scale"] = quantizer.scale
            state_dict[f"{name}.zero_point"] = quantizer.zero_point
        return state_dict

    def load_quantized_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        """
        Load quantization parameters from a state dict.

        Args:
            state_dict: State dict containing quantization parameters
        """
        for name in self.quantizers.keys():
            scale_key = f"{name}.scale"
            zp_key = f"{name}.zero_point"
            if scale_key in state_dict and zp_key in state_dict:
                self.quantizers[name].scale.copy_(state_dict[scale_key])
                self.quantizers[name].zero_point.copy_(state_dict[zp_key])


__all__ = [
    'FakeQuantize',
    'QuantizationEngine',
]
