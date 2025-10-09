# customized_qat

Utilities for preparing and converting PyTorch models with quantization-aware
training (QAT) while enforcing customized scale constraints per node type or
per node name.

## Features

- Attach different scale rules to module types (e.g., all `nn.Conv2d`) or to
  specific module names inside an FX-prepared model.
- Constrain activation input/output or weight quantization independently.
- Support for power-of-two, min/max, step size, or allowed-value scale limits.
- Simple end-to-end helper to prepare, (optionally) calibrate, and convert a
  model to a quantized version that respects the declared constraints.

## Basic Usage

```python
import torch
from torch import nn

from customized_qat import (
    NodeConstraint,
    QuantizationConstraintSet,
    TensorConstraint,
    quantize_model_with_constraints,
)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.head = nn.Linear(8 * 32 * 32, 10)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = torch.flatten(x, 1)
        return self.head(x)


model = ToyModel()
example_input = torch.randn(1, 3, 32, 32)

# Build a constraint set: clamp all Conv2d weights to power-of-two scales,
# and enforce an activation range for the named "head" layer.
conv_output_rule = NodeConstraint()
conv_output_rule.updateActivationConstraint(
    outputs=[TensorConstraint(max_scale=0.2)]
)

constraint_set = QuantizationConstraintSet(
    default_tensor_constraint=TensorConstraint(
        power_of_two=True,
        min_scale=1e-4,
    ),
    tensor_constraint_by_node_type={
        nn.Conv2d: {
            "inputs": [],
            "weights": [TensorConstraint(power_of_two=True, min_scale=1e-4)],
            "outputs": [],
        }
    },
    tensor_constraint_by_node_name={
        "head": {
            "inputs": [],
            "weights": [],
            "outputs": [TensorConstraint(min_scale=1e-3, max_scale=0.1)],
        }
    },
    node_constraint_by_node_type={
        nn.Conv2d: conv_output_rule,
    },
)

# Tensor identifiers follow the pattern input[index], output[index], or weight.
# When no index is provided (e.g. "output"), the first tensor is targeted.
# To set richer per-node rules, pass NodeConstraint instances via
# node_constraint_by_node_type / node_constraint_by_node_name and call
# NodeConstraint.updateActivationConstraint(...) to adjust inputs/weights/outputs.

prepared = prepare_model_for_constrained_qat(
    model,
    example_input,
    constraints=constraint_set,
)

# Run a user-controlled subset of data through the prepared model to collect
# observer statistics (and optionally perform QAT training). Afterwards convert:
quantized_model = convert_qat_model_with_constraints(prepared, constraints=constraint_set)
quantized_model.eval()
```

### Using the staged API

If you already manage the QAT training loop, the API can be used in stages:

```python
from customized_qat import (
    prepare_model_for_constrained_qat,
    convert_qat_model_with_constraints,
)

prepared = prepare_model_for_constrained_qat(model, example_input, constraints=constraint_set)
# ... train prepared model with QAT ...
quantized = convert_qat_model_with_constraints(prepared, constraints=constraint_set)
```

## Notes

- The helpers rely on the FX quantization workflow (`prepare_fx` / `convert_fx`).
  Models must therefore be traceable with the provided example inputs.
- Input activation constraints are applied to candidate pre-activation observers
  when they exist; otherwise, the constraint should be associated with the
  upstream module that produces the desired input tensor.
- Constraints are enforced every time observers recompute quantization
  parameters, ensuring they remain active during training and calibration.
- Use `ConvNodeConstraint` when you need convolution-like nodes to respect a
  hardware-specific log-window constraint
  (`log2(input) + log2(weight) - log2(output) ∈ [0, 16]`); it automatically
  adjusts the output scales after constraints are applied.
- If you need to traverse the module hierarchy in the opposite direction, pass
  `constraint_application_order="bottom_up"` to
  `quantize_model_with_constraints` (and matching helpers) or to
  `QuantizationConstraintSet.updateConstraints`.
- The MNIST/ResNet18 example ships with knobs to pick the exact number of
  training examples (default 100) used for scale collection, QAT tuning, and
  evaluation so you can iterate quickly.
- Quantized executables require a CPU backend such as FBGEMM or QNNPACK; the
  MNIST example auto-selects an available backend via `torch.backends.quantized.engine`.
  set.

## Packaging and Build Options

- Pure Python install:
  ```bash
  python3 -m pip install .
  ```

- CPython extension build (requires Cython):
  ```bash
  python3 -m pip install .[dev]
  CUSTOMIZED_QAT_BUILD_EXT=1 python3 setup.py build_ext --inplace
  ```
  When the `CUSTOMIZED_QAT_BUILD_EXT` environment variable is set to a truthy value,
  setup will cythonize `customized_qat.api` and `customized_qat.constraints`. Leave it
  unset (or set to `0`) to keep the pure Python implementation.

## Dockerized Environment

Build a local image that contains the package, dev dependencies, and Jupyter:
```bash
docker build -t customized-qat-dev .
```

Run the container and expose Jupyter Lab on port `8888`:
```bash
docker run --rm -p 8888:8888 customized-qat-dev
```

The container starts Jupyter Lab with the project workspace mounted; use the printed
tokenized URL to access it from your browser. Alternatively, run
`scripts/run_jupyter.sh` on a machine with the dependencies installed to launch
Jupyter locally with the examples directory as the working tree.
