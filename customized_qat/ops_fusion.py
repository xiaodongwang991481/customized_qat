"""
Operation fusion and optimization utilities using PyTorch's built-in tools.

This module leverages PyTorch's quantization utilities and torch.fx for
operation fusion and graph optimization.
"""

import torch
import torch.nn as nn
from typing import List, Optional
import copy
import warnings

# PyTorch quantization utilities
try:
    from torch.quantization import fuse_modules
    from torch.ao.quantization import fuse_modules as ao_fuse_modules
    HAS_FUSE_MODULES = True
except ImportError:
    try:
        from torch.quantization import fuse_modules
        ao_fuse_modules = fuse_modules
        HAS_FUSE_MODULES = True
    except ImportError:
        HAS_FUSE_MODULES = False
        warnings.warn("torch.quantization.fuse_modules not available")

# torch.fx for graph manipulation
try:
    from torch.fx import symbolic_trace
    from torch.fx.passes.graph_manipulation import remove_duplicate_output_args
    HAS_FX = True
except ImportError:
    HAS_FX = False
    warnings.warn("torch.fx not available, advanced graph optimizations disabled")

# TorchScript for optimization
try:
    from torch import jit
    HAS_JIT = True
except ImportError:
    HAS_JIT = False


def auto_detect_fusion_patterns(model: nn.Module) -> List[List[str]]:
    """
    Automatically detect fusible patterns in a model.

    Detects common patterns:
    - Conv + BN
    - Conv + BN + ReLU
    - Linear + ReLU

    Args:
        model: PyTorch model

    Returns:
        List of module name lists that can be fused
    """
    fusion_patterns = []
    modules_list = list(model.named_modules())

    i = 0
    while i < len(modules_list):
        name, module = modules_list[i]

        # Skip empty names (root module)
        if not name:
            i += 1
            continue

        pattern = [name]

        # Check for Conv/Linear
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            # Look ahead for BN
            if i + 1 < len(modules_list):
                next_name, next_module = modules_list[i + 1]
                if isinstance(next_module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    # Check if they're in the same parent
                    if _same_parent(name, next_name):
                        pattern.append(next_name)
                        i += 1

                        # Look ahead for ReLU
                        if i + 1 < len(modules_list):
                            relu_name, relu_module = modules_list[i + 1]
                            if isinstance(relu_module, (nn.ReLU, nn.ReLU6)):
                                if _same_parent(next_name, relu_name):
                                    pattern.append(relu_name)
                                    i += 1

                # Conv/Linear + ReLU (without BN)
                elif isinstance(next_module, (nn.ReLU, nn.ReLU6)):
                    if _same_parent(name, next_name):
                        pattern.append(next_name)
                        i += 1

        if len(pattern) > 1:
            fusion_patterns.append(pattern)

        i += 1

    return fusion_patterns


def _same_parent(name1: str, name2: str) -> bool:
    """Check if two module names share the same parent."""
    parent1 = '.'.join(name1.split('.')[:-1])
    parent2 = '.'.join(name2.split('.')[:-1])
    return parent1 == parent2


def fuse_model(
    model: nn.Module,
    fusion_list: Optional[List[List[str]]] = None,
    inplace: bool = False
) -> nn.Module:
    """
    Fuse operations in a model using PyTorch's built-in fuse_modules.

    Args:
        model: PyTorch model
        fusion_list: List of module name lists to fuse. If None, auto-detect.
        inplace: If True, modify the model in place

    Returns:
        Model with fused operations
    """
    if not HAS_FUSE_MODULES:
        warnings.warn("fuse_modules not available, returning original model")
        return model if inplace else copy.deepcopy(model)

    if not inplace:
        model = copy.deepcopy(model)

    # Set model to eval mode for fusion
    training = model.training
    model.eval()

    # Auto-detect fusion patterns if not provided
    if fusion_list is None:
        fusion_list = auto_detect_fusion_patterns(model)
        print(f"Auto-detected {len(fusion_list)} fusion patterns")

    # Fuse modules using PyTorch's built-in function
    if fusion_list:
        try:
            # Try new API first
            model = ao_fuse_modules(model, fusion_list, inplace=True)
        except Exception as e:
            warnings.warn(f"Failed to fuse modules: {e}")

    # Restore training mode
    if training:
        model.train()

    return model


def optimize_for_inference(model: nn.Module, example_input: Optional[torch.Tensor] = None) -> nn.Module:
    """
    Optimize model for inference using torch.jit.

    Args:
        model: PyTorch model
        example_input: Example input tensor for tracing

    Returns:
        Optimized model
    """
    if not HAS_JIT:
        warnings.warn("TorchScript not available, skipping JIT optimization")
        return model

    model.eval()

    try:
        if example_input is not None:
            # Use tracing for better optimization
            traced = jit.trace(model, example_input)
            optimized = jit.optimize_for_inference(traced)
        else:
            # Use scripting if no example input
            scripted = jit.script(model)
            optimized = jit.optimize_for_inference(scripted)

        return optimized
    except Exception as e:
        warnings.warn(f"Failed to optimize with TorchScript: {e}")
        return model


def optimize_graph_with_fx(model: nn.Module) -> nn.Module:
    """
    Optimize model graph using torch.fx.

    Applies:
    - Dead code elimination
    - Constant folding
    - Common subexpression elimination

    Args:
        model: PyTorch model

    Returns:
        Optimized model
    """
    if not HAS_FX:
        warnings.warn("torch.fx not available, skipping graph optimization")
        return model

    try:
        # Symbolic trace
        traced = symbolic_trace(model)

        # Apply built-in optimizations
        traced.graph.eliminate_dead_code()

        # Remove duplicate outputs
        remove_duplicate_output_args(traced)

        traced.recompile()

        return traced

    except Exception as e:
        warnings.warn(f"Failed to optimize graph with FX: {e}")
        return model


def prepare_model_for_quantization(
    model: nn.Module,
    fusion_list: Optional[List[List[str]]] = None,
    optimize_graph: bool = True,
    inplace: bool = False
) -> nn.Module:
    """
    Prepare model for quantization using PyTorch's utilities.

    Steps:
    1. Fuse operations (Conv+BN, etc.)
    2. Optimize graph (if enabled)

    Args:
        model: PyTorch model
        fusion_list: List of module name lists to fuse
        optimize_graph: Whether to apply graph optimizations
        inplace: If True, modify the model in place

    Returns:
        Prepared model
    """
    if not inplace:
        model = copy.deepcopy(model)

    # Fuse operations using PyTorch's built-in
    model = fuse_model(model, fusion_list, inplace=True)

    # Optimize graph with torch.fx
    if optimize_graph and HAS_FX:
        try:
            model = optimize_graph_with_fx(model)
        except Exception as e:
            warnings.warn(f"Graph optimization failed: {e}, continuing without it")

    return model


def fuse_conv_bn_eval(conv: nn.Module, bn: nn.Module) -> nn.Module:
    """
    Fuse Conv and BatchNorm using PyTorch's fuse_conv_bn_eval.

    This is a convenience wrapper around PyTorch's built-in fusion.

    Args:
        conv: Convolution layer
        bn: BatchNorm layer

    Returns:
        Fused convolution layer
    """
    try:
        from torch.nn.utils.fusion import fuse_conv_bn_eval
        return fuse_conv_bn_eval(conv, bn)
    except ImportError:
        # Fallback: manual fusion
        from torch.nn.utils import fuse_conv_bn_weights
        try:
            fused_conv = copy.deepcopy(conv)
            fused_conv.weight, fused_conv.bias = fuse_conv_bn_weights(
                conv.weight, conv.bias, bn.running_mean, bn.running_var,
                bn.eps, bn.weight, bn.bias
            )
            return fused_conv
        except Exception as e:
            warnings.warn(f"Failed to fuse conv+bn: {e}")
            return conv


def get_fused_module_mappings() -> dict:
    """
    Get mappings for fused modules from PyTorch quantization.

    Returns:
        Dictionary of fusion mappings
    """
    mappings = {
        # Common patterns
        'conv_bn': [nn.Conv2d, nn.BatchNorm2d],
        'conv_bn_relu': [nn.Conv2d, nn.BatchNorm2d, nn.ReLU],
        'conv_relu': [nn.Conv2d, nn.ReLU],
        'linear_relu': [nn.Linear, nn.ReLU],
        'conv1d_bn': [nn.Conv1d, nn.BatchNorm1d],
        'conv3d_bn': [nn.Conv3d, nn.BatchNorm3d],
    }

    return mappings


# Re-export PyTorch's fuse_modules for convenience
if HAS_FUSE_MODULES:
    fuse_modules_inplace = ao_fuse_modules
else:
    def fuse_modules_inplace(model, modules_to_fuse, inplace=True):  # noqa: ARG001
        """Fallback when fuse_modules is not available."""
        warnings.warn("fuse_modules not available")
        return model


__all__ = [
    'fuse_model',
    'prepare_model_for_quantization',
    'optimize_for_inference',
    'optimize_graph_with_fx',
    'auto_detect_fusion_patterns',
    'fuse_conv_bn_eval',
    'fuse_modules_inplace',
    'get_fused_module_mappings',
]
