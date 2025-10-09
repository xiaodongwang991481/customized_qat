"""
Customized QAT (Quantization Aware Training) API for PyTorch

This package provides flexible per-tensor quantization constraints and
node-specific constraints for quantization aware training.
"""

from .constraints import (
    TensorConstraint,
    NodeConstraint,
    ConvNodeConstraint,
    AddNodeConstraint,
    ModelConstraint,
)
from .quantizer import (
    FakeQuantize,
    QuantizationEngine,
)
from .ops_fusion import (
    fuse_model,
    prepare_model_for_quantization,
    optimize_for_inference,
    optimize_graph_with_fx,
    auto_detect_fusion_patterns,
    fuse_conv_bn_eval,
    fuse_modules_inplace,
    get_fused_module_mappings,
)

__version__ = "0.1.0"
__all__ = [
    # Constraints
    "TensorConstraint",
    "NodeConstraint",
    "ConvNodeConstraint",
    "AddNodeConstraint",
    "ModelConstraint",
    # Quantization
    "FakeQuantize",
    "QuantizationEngine",
    # Op Fusion
    "fuse_model",
    "prepare_model_for_quantization",
    "optimize_for_inference",
    "optimize_graph_with_fx",
    "auto_detect_fusion_patterns",
    "fuse_conv_bn_eval",
    "fuse_modules_inplace",
    "get_fused_module_mappings",
]
