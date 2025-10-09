import torch
from torch import nn

from customized_qat.constraints import (
    ConvNodeConstraint,
    QuantizationConstraintSet,
    TensorConstraint,
)
from customized_qat.api import apply_constraints_to_prepared_model


class DummyObserver(nn.Module):
    def __init__(self, scale: torch.Tensor):
        super().__init__()
        self.scale = nn.Parameter(scale.clone())

    def calculate_qparams(self):
        return self.scale, torch.zeros_like(self.scale)


class DummyModule(nn.Conv2d):
    def __init__(self):
        super().__init__(3, 3, kernel_size=1, bias=False)
        self.activation_post_process = DummyObserver(torch.tensor([1e-2]))
        self.weight_fake_quant = DummyObserver(torch.tensor([1e-2]))
        self.output_fake_quant = DummyObserver(torch.tensor([1e-5]))


def test_conv_node_constraint_enforces_log_window():
    module = DummyModule()
    container = nn.Sequential(module)

    conv_constraint = ConvNodeConstraint()
    conv_constraint.updateActivationConstraint(
        inputs=[TensorConstraint(min_scale=1e-6)],
        weights=[TensorConstraint(min_scale=1e-6)],
        outputs=[TensorConstraint(min_scale=1e-6)],
    )

    constraint_set = QuantizationConstraintSet(
        node_constraint_by_node_type={nn.Conv2d: conv_constraint},
    )

    apply_constraints_to_prepared_model(container, constraint_set)

    input_scale = module.activation_post_process.scale.detach()
    weight_scale = module.weight_fake_quant.scale.detach()
    output_scale = module.output_fake_quant.scale.detach()

    log_window = (
        torch.log2(input_scale) + torch.log2(weight_scale) - torch.log2(output_scale)
    )

    assert torch.all(log_window >= conv_constraint.log_window_min - 1e-5)
    assert torch.all(log_window <= conv_constraint.log_window_max + 1e-5)
