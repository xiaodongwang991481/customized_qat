import torch
from torch import nn

from customized_qat.constraints import (
    NodeConstraint,
    QuantizationConstraintSet,
    TensorConstraint,
)


class DummyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)


class SpecializedModule(DummyModule):
    pass


def test_quantization_constraint_set_resolution_order():
    default_tensor = {"weights": [TensorConstraint(min_scale=0.01)]}
    tensor_by_type = {
        DummyModule: {"outputs": [TensorConstraint(max_scale=0.5)]}
    }
    tensor_by_name = {
        "special": {"inputs": [TensorConstraint(step=0.1)]}
    }

    constraint_set = QuantizationConstraintSet(
        default_tensor_constraint=default_tensor,
        tensor_constraint_by_node_type=tensor_by_type,
        tensor_constraint_by_node_name=tensor_by_name,
    )
    constraint_set.updateConstraints()

    module = SpecializedModule()
    resolved = constraint_set.resolve("special", module)

    assert resolved is not None
    weight_constraint = resolved.resolve_for_tensor(["weight"])
    output_constraint = resolved.resolve_for_tensor(["output"])
    input_constraint = resolved.resolve_for_tensor(["input[0]", "input:0"])

    assert weight_constraint is not None and weight_constraint.min_scale == 0.01
    assert output_constraint is not None and output_constraint.max_scale == 0.5
    assert input_constraint is not None and input_constraint.step == 0.1


def test_module_type_constraints_merge_when_not_overwritten():
    constraint_a = NodeConstraint()
    constraint_a.updateActivationConstraint(
        weights=[TensorConstraint(min_scale=0.1)]
    )

    constraint_b = NodeConstraint()
    constraint_b.updateActivationConstraint(
        outputs=[TensorConstraint(max_scale=1.0)]
    )

    constraint_set = QuantizationConstraintSet()
    constraint_set.add_for_module_type(nn.Linear, constraint_a)
    constraint_set.add_for_module_type(nn.Linear, constraint_b, overwrite=False)

    linear = nn.Linear(2, 2)
    resolved = constraint_set.resolve("linear", linear)

    assert resolved is not None
    weight_constraint = resolved.resolve_for_tensor(["weight"])
    output_constraint = resolved.resolve_for_tensor(["output"])

    assert weight_constraint is not None and weight_constraint.min_scale == 0.1
    assert output_constraint is not None and output_constraint.max_scale == 1.0
    assert resolved.resolve_for_tensor(["input[0]", "input:0"]) is None
