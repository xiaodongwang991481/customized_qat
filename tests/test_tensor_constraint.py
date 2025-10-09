import pytest
import torch

from customized_qat.constraints import TensorConstraint


def test_tensor_constraint_power_of_two_and_limits_and_symmetry():
    constraint = TensorConstraint(
        power_of_two=True,
        min_scale=1e-3,
        max_scale=1.0,
        symmetric=True,
    )
    scale = torch.tensor([5e-4, 0.12, 2.4, 8.0])
    zero = torch.tensor([1, -2, 5, 0])

    adjusted_scale, adjusted_zero = constraint.apply(scale, zero)

    assert torch.all(adjusted_scale >= 1e-3)
    assert torch.all(adjusted_scale <= 1.0)

    mid_region = adjusted_scale[(adjusted_scale > 1e-3) & (adjusted_scale < 1.0)]
    if mid_region.numel():
        log2_values = torch.log2(mid_region)
        assert torch.allclose(log2_values.round(), log2_values)

    assert torch.equal(adjusted_zero, torch.zeros_like(adjusted_zero))


def test_tensor_constraint_allowed_values_precedence():
    constraint = TensorConstraint(allowed_scales=[0.25, 0.5, 2.0], max_scale=1.0)
    scale = torch.tensor([0.2, 0.6, 1.8, 5.0])

    adjusted_scale = constraint.apply_scale(scale)

    expected = torch.tensor([0.25, 0.5, 0.5, 1.0])
    assert torch.allclose(adjusted_scale, expected)


def test_tensor_constraint_merge_combines_min_max():
    constraint_a = TensorConstraint(min_scale=0.01, max_scale=1.0)
    constraint_b = TensorConstraint(min_scale=0.1, max_scale=0.5)

    merged = constraint_a.merged_with(constraint_b)

    assert merged.min_scale == pytest.approx(0.1)
    assert merged.max_scale == pytest.approx(0.5)


def test_tensor_constraint_merge_conflicting_bool_raises():
    constraint_a = TensorConstraint(power_of_two=True)
    constraint_b = TensorConstraint(power_of_two=False)

    with pytest.raises(ValueError):
        constraint_a.merged_with(constraint_b)
