# Customized QAT - Quantization Aware Training API for PyTorch

A flexible and powerful PyTorch library for Quantization Aware Training (QAT) with customizable per-tensor and per-node constraints.

## Features

- **Flexible Tensor Constraints**: Configure quantization parameters per-tensor with support for:
  - Symmetric/Asymmetric quantization
  - Power-of-2 scale constraints
  - Custom data types (int8, uint8, int16, etc.)
  - Configurable quantization bits
  - Min/max scale and bias constraints

- **Node-Specific Constraints**: Apply hardware-aware constraints at the operator level:
  - Conv nodes: Control shift ranges (log2(input_scale) + log2(weight_scale) - log2(output_scale))
  - Add nodes: Enforce scale alignment between inputs
  - Extensible for custom node types

- **Model-Level Configuration**: Centralized constraint management:
  - Default constraints for all tensors
  - Per-tensor name overrides
  - Per-node type and per-node name constraints

- **Complete QAT Workflow**:
  - Automatic operation fusion (Conv+BN)
  - Graph optimizations (remove redundant ops, consecutive transposes)
  - Calibration for initial quantization parameters
  - QAT training with constraint enforcement
  - Model evaluation and comparison
  - ONNX export for deployment

- **Production Ready**:
  - Pure Python and optional C++ extension builds
  - Comprehensive test suite
  - Docker support for reproducible environments
  - Interactive Jupyter notebook examples
  - ONNX export for inference deployment

## Installation

### Quick Install (Pure Python)

```bash
pip install -e .
```

### Install with Development Dependencies

```bash
pip install -e ".[dev]"
```

### Install with C++ Extensions (for performance)

```bash
BUILD_CPYTHON=1 pip install -e .
```

### Using Docker

```bash
# Build and run
docker-compose up -d qat-dev

# Enter container
docker exec -it customized-qat-dev bash

# Run tests
docker exec -it customized-qat-dev pytest tests/ -v
```

## Quick Start

### Basic Usage

```python
import torch
import torch.nn as nn
from customized_qat import (
    TensorConstraint,
    ConvNodeConstraint,
    ModelConstraint,
    calibrate_model,
    qat_train,
    evaluate_quantized_model,
)

# 1. Create your model
model = YourModel()

# 2. Configure quantization constraints
default_constraint = TensorConstraint(
    symmetric=True,
    power_of_2=True,  # Force power-of-2 scales for hardware efficiency
    datatype="int8",
    quant_bits=8
)

model_constraint = ModelConstraint(default_tensor_constraint=default_constraint)

# Add Conv node constraints
conv_constraint = ConvNodeConstraint(
    node_type="Conv2d",
    min_shift=0,
    max_shift=16  # Hardware shift range
)
model_constraint.add_node_type_constraint("Conv2d", conv_constraint)

# 3. Calibrate the model
qat_engine = calibrate_model(
    model,
    model_constraint,
    calibration_dataloader,
    num_batches=10,
    device='cuda'
)

# 4. Perform QAT
optimizer = torch.optim.Adam(qat_engine.model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

history = qat_train(
    qat_engine,
    train_loader,
    criterion,
    optimizer,
    num_epochs=10,
    device='cuda',
    val_loader=val_loader
)

# 5. Evaluate
metrics = evaluate_quantized_model(
    qat_engine.model,
    test_loader,
    criterion,
    device='cuda'
)
print(f"Quantized Accuracy: {metrics['accuracy']*100:.2f}%")
```

### Advanced: Custom Per-Tensor Constraints

```python
# Use higher precision for first layer
first_layer_constraint = TensorConstraint(
    symmetric=True,
    power_of_2=False,  # Allow non-power-of-2 for better accuracy
    quant_bits=8
)
model_constraint.add_tensor_constraint("conv1.weight", first_layer_constraint)

# Use asymmetric quantization for activations
activation_constraint = TensorConstraint(
    symmetric=False,
    quant_bits=8,
    datatype="uint8"
)
model_constraint.add_tensor_constraint("relu1.output", activation_constraint)
```

### Advanced: Custom Node Constraints

```python
from customized_qat import NodeConstraint

class CustomNodeConstraint(NodeConstraint):
    """Custom constraint for specific hardware requirements."""

    def validate(self, node_info):
        # Implement your validation logic
        input_scale = node_info.get('input_scale')
        output_scale = node_info.get('output_scale')
        # Check your custom constraint
        return True  # or False

    def apply(self, node_info):
        # Adjust parameters to meet constraints
        return node_info

# Add to model constraint
custom_constraint = CustomNodeConstraint(node_type="MyCustomOp")
model_constraint.add_node_constraint(custom_constraint)
```

## Examples

### ResNet18 on MNIST

```bash
# Quick demo (recommended first time)
python examples/resnet18_mnist.py --quick-demo

# Train float model and perform QAT
python examples/resnet18_mnist.py \
    --train-float \
    --float-epochs 10 \
    --qat-epochs 5 \
    --use-cuda

# QAT with ONNX export
python examples/resnet18_mnist.py \
    --qat-epochs 5 \
    --calib-batches 20 \
    --export-onnx \
    --use-cuda
```

### Interactive Jupyter Notebook

```bash
# Start Jupyter notebook
jupyter notebook examples/interactive_qat_demo.ipynb

# Or in Docker
docker exec -it customized-qat-dev jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
# Then open http://localhost:8888 in your browser
```

## API Reference

### TensorConstraint

Defines quantization constraints for individual tensors.

**Parameters:**
- `symmetric` (bool): Use symmetric quantization (default: True)
- `power_of_2` (bool): Force scales to be power of 2 (default: False)
- `datatype` (str): Target data type (default: "int8")
- `quant_bits` (int): Number of quantization bits (default: 8)
- `max_scale` (float, optional): Maximum allowed scale value
- `min_scale` (float, optional): Minimum allowed scale value
- `max_bias` (float, optional): Maximum allowed zero-point/bias
- `min_bias` (float, optional): Minimum allowed zero-point/bias

**Methods:**
- `validate_scale(scale)`: Check if scale meets constraints
- `validate_bias(bias)`: Check if bias meets constraints
- `get_quant_range()`: Get quantization range (qmin, qmax)
- `adjust_scale_to_power_of_2(scale)`: Adjust scale to nearest power of 2

### ConvNodeConstraint

Enforces hardware-aware constraints on convolution operations.

**Constraint:** `log2(input_scale) + log2(weight_scale) - log2(output_scale) ∈ [min_shift, max_shift]`

**Parameters:**
- `node_type` (str): Type of node (default: "Conv2d")
- `node_name` (str, optional): Specific node name
- `min_shift` (int): Minimum shift value (default: 0)
- `max_shift` (int): Maximum shift value (default: 16)

### AddNodeConstraint

Enforces scale alignment for addition/elementwise operations.

**Constraint:** `|log2(input1_scale) - log2(input2_scale)| ≤ max_scale_diff`

**Parameters:**
- `node_type` (str): Type of node (default: "Add")
- `node_name` (str, optional): Specific node name
- `max_scale_diff` (float): Maximum log2 scale difference (default: 1.0)

### ModelConstraint

Global model-level constraint configuration.

**Attributes:**
- `default_tensor_constraint`: Default constraint for all tensors
- `tensor_constraints`: Dict of per-tensor name constraints
- `node_constraints`: List of node-specific constraints
- `node_type_constraints`: Dict of per-node type constraints

**Methods:**
- `add_tensor_constraint(name, constraint)`: Add per-tensor constraint
- `add_node_constraint(constraint)`: Add node-specific constraint
- `add_node_type_constraint(type, constraint)`: Add per-node-type constraint

### QuantizationEngine

Main engine for the QAT workflow.

**Methods:**
- `prepare()`: Prepare model (fusion, insert quantizers)
- `calibrate(dataloader, num_batches, device)`: Calibrate quantization parameters
- `apply_constraints()`: Apply and enforce constraints
- `get_quantization_params()`: Get current quantization parameters
- `export_quantized_model()`: Export for inference

## Testing

Run the full test suite:

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_constraints.py -v

# Run with coverage
pytest tests/ --cov=customized_qat --cov-report=html
```

## Development

### Project Structure

```
customized_qat/
├── customized_qat/          # Main package
│   ├── __init__.py
│   ├── constraints.py       # Constraint definitions
│   ├── ops_fusion.py        # Operation fusion and optimization
│   └── quantizer.py         # QAT engine
├── examples/                # Example scripts and notebooks
│   ├── resnet18_mnist.py
│   └── interactive_qat_demo.ipynb
├── tests/                   # Test suite
│   ├── test_constraints.py
│   ├── test_ops_fusion.py
│   └── test_quantizer.py
├── setup.py                 # Package setup
├── requirements.txt         # Dependencies
├── Dockerfile              # Docker image
├── docker-compose.yml      # Docker Compose config
└── README.md               # This file
```

### Building C++ Extensions

For performance-critical operations, you can build C++ extensions:

1. Create C++ kernels in `csrc/`
2. Build with: `BUILD_CPYTHON=1 pip install -e .`

### Code Quality

```bash
# Format code
black customized_qat/ tests/ examples/

# Lint
flake8 customized_qat/ tests/

# Type checking
mypy customized_qat/
```

## Hardware Deployment

The quantization constraints in this library are designed to match common hardware accelerator requirements:

- **Power-of-2 scales**: Many accelerators use shift operations instead of multiplication
- **Conv shift constraints**: Match hardware MAC unit bit-width requirements
- **Add scale alignment**: Ensure inputs can be added without rescaling

Adjust constraints based on your target hardware specifications.

## FAQ

### Q: What's the difference between PTQ and QAT?

**Post-Training Quantization (PTQ)**: Quantize a trained model without retraining. Faster but may lose accuracy.

**Quantization Aware Training (QAT)**: Fine-tune the model with quantization in the loop. Better accuracy but requires training.

This library focuses on QAT for maximum accuracy.

### Q: Why power-of-2 scales?

Power-of-2 scales can be implemented as bit shifts on hardware, which is much faster than multiplication. Set `power_of_2=True` if targeting hardware accelerators.

### Q: How do I handle custom operations?

Extend the `NodeConstraint` class to create custom constraints for your operations. See the "Advanced: Custom Node Constraints" example above.

### Q: What about mixed precision?

You can use different `quant_bits` for different tensors. For example, use 16-bit for sensitive layers and 8-bit for others.

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this library in your research, please cite:

```bibtex
@software{customized_qat,
  title = {Customized QAT: Flexible Quantization Aware Training for PyTorch},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/customized_qat}
}
```

## Acknowledgments

- Built on PyTorch quantization infrastructure
- Inspired by hardware-aware quantization research
- Thanks to all contributors!

## Support

- GitHub Issues: [Report bugs or request features](https://github.com/yourusername/customized_qat/issues)
- Documentation: See `examples/` and docstrings
- Email: your.email@example.com
