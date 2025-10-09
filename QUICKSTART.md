# Quick Start Guide

This guide will help you get started with the Customized QAT package in 5 minutes.

## Installation

```bash
# Clone or navigate to the repository
cd customized_qat

# Install the package
pip install -e .
```

## Run Tests

Verify the installation:

```bash
pytest tests/ -v
```

## Run Example

Train a ResNet18 on MNIST with quantization:

```bash
# Quick demo (uses pretrained if available)
python examples/resnet18_mnist.py --qat-epochs 2 --calib-batches 5

# Full training from scratch
python examples/resnet18_mnist.py --train-float --float-epochs 5 --qat-epochs 3
```

## Interactive Notebook

Launch the interactive example:

```bash
jupyter notebook examples/interactive_qat_demo.ipynb
```

## Using Docker

The easiest way to get everything set up:

```bash
# Build and start container
docker-compose up -d qat-dev

# Enter container
docker exec -it customized-qat-dev bash

# Inside container, run tests
pytest tests/ -v

# Run example
python examples/resnet18_mnist.py --qat-epochs 2
```

## Basic Code Example

```python
from customized_qat import (
    TensorConstraint,
    ConvNodeConstraint,
    ModelConstraint,
    calibrate_model,
)

# Define constraints
constraint = TensorConstraint(
    symmetric=True,
    power_of_2=True,
    quant_bits=8
)

model_constraint = ModelConstraint(
    default_tensor_constraint=constraint
)

# Add Conv constraint
conv_constraint = ConvNodeConstraint(min_shift=0, max_shift=16)
model_constraint.add_node_type_constraint("Conv2d", conv_constraint)

# Calibrate your model
qat_engine = calibrate_model(
    your_model,
    model_constraint,
    calibration_loader,
    num_batches=10
)

# Get quantization parameters
params = qat_engine.get_quantization_params()
print(f"Calibrated {len(params)} tensors")
```

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Check out [examples/resnet18_mnist.py](examples/resnet18_mnist.py) for a complete example
- Explore the [interactive notebook](examples/interactive_qat_demo.ipynb)
- Review [tests/](tests/) to understand API usage

## Troubleshooting

**Import Error**: Make sure you installed with `pip install -e .`

**CUDA Error**: Use `--use-cuda` only if CUDA is available, otherwise run on CPU

**Docker Issues**: Ensure Docker is running and you have sufficient resources allocated

For more help, see the README.md or open an issue on GitHub.
